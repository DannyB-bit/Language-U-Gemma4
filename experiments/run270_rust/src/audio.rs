//! Native Gemma 4 E4B Conformer Audio Ear & Token-`258881` (`<|audio|>`) 31B Bridge (`audio`).
//!
//! Decodes 16 kHz mono/stereo PCM WAV audio into 128-bin log-Mel filterbanks and runs the
//! E4B `audio_tower` Conformer + `output_proj` + `bridge_to_31b.e4b_audio1536_to_31b_tok258881`
//! layer-by-layer directly from a `.safetensors` bridge container (`< 60 MiB` transient RAM,
//! `0 B` retained after encoding).

use crate::codec::bf16_to_f32;
use crate::safetensors::SafeTensors;
use std::f32::consts::PI;
use std::path::Path;
use std::time::Instant;

pub const GEMMA4_BOA_TOKEN_ID: u32 = 256_000; // `<|audio>`
pub const GEMMA4_AUDIO_TOKEN_ID: u32 = 258_881; // `<|audio|>`
pub const GEMMA4_EOA_TOKEN_ID: u32 = 258_883; // `<audio|>`

#[derive(Clone, Debug)]
pub struct AudioEncodeStats {
    pub n_samples: usize,
    pub sample_rate: u32,
    pub n_mel_frames: usize,
    pub n_soft_tokens: usize,
    pub n_layers_run: usize,
    pub encode_s: f64,
    pub rms: f32,
}

/// Parse a canonical RIFF/WAVE PCM (`audio_format=1` 16-bit, or IEEE float `3` 32-bit) into
/// normalized mono `16,000 Hz` `f32` samples in `[-1.0, 1.0]`.
pub fn load_wav_mono_16k(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let raw = std::fs::read(path).map_err(|e| format!("read wav {}: {e}", path.display()))?;
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err(format!("invalid WAV header in {}", path.display()));
    }
    let mut off = 12usize;
    let mut audio_fmt: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut pcm_bytes: Option<&[u8]> = None;

    while off + 8 <= raw.len() {
        let cid = &raw[off..off + 4];
        let csz = u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]) as usize;
        off += 8;
        let end = off.checked_add(csz).ok_or_else(|| "WAV chunk overflow".to_string())?;
        if end > raw.len() {
            return Err(format!("WAV chunk {:?} exceeds file length", cid));
        }
        if cid == b"fmt " && csz >= 16 {
            audio_fmt = Some(u16::from_le_bytes([raw[off], raw[off + 1]]));
            channels = u16::from_le_bytes([raw[off + 2], raw[off + 3]]);
            sample_rate = u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]);
            bits_per_sample = u16::from_le_bytes([raw[off + 14], raw[off + 15]]);
        } else if cid == b"data" {
            pcm_bytes = Some(&raw[off..end]);
            break;
        }
        off = end + (csz & 1);
    }

    let fmt = audio_fmt.ok_or_else(|| format!("WAV {} missing fmt chunk", path.display()))?;
    let data = pcm_bytes.ok_or_else(|| format!("WAV {} missing data chunk", path.display()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(format!("WAV {} invalid channels={channels} rate={sample_rate}", path.display()));
    }

    let ch = channels as usize;
    let mut mono = match (fmt, bits_per_sample) {
        (1, 16) => {
            let frames = data.len() / (2 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let b = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([data[b], data[b + 1]]);
                    acc += (s as f32) / 32768.0;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let b = (f * ch + c) * 4;
                    acc += f32::from_le_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]]);
                }
                out.push(acc / ch as f32);
            }
            out
        }
        _ => {
            return Err(format!(
                "WAV {} unsupported format={fmt} bits={bits_per_sample} (expected PCM16 or IEEE F32)",
                path.display()
            ));
        }
    };
    if mono.is_empty() {
        return Err(format!("WAV {} contains 0 samples", path.display()));
    }
    if sample_rate != 16_000 {
        let ratio = sample_rate as f64 / 16_000.0;
        let new_len = ((mono.len() as f64 / ratio).round() as usize).max(1);
        let mut res = Vec::with_capacity(new_len);
        for i in 0..new_len {
            let src_pos = (i as f64) * ratio;
            let i0 = (src_pos.floor() as usize).min(mono.len() - 1);
            let i1 = (i0 + 1).min(mono.len() - 1);
            let frac = (src_pos - i0 as f64) as f32;
            res.push(mono[i0] * (1.0 - frac) + mono[i1] * frac);
        }
        mono = res;
    }
    Ok((mono, 16_000))
}

#[inline]
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// In-place radix-2 Cooley-Tukey complex FFT (`re.len() == im.len() == 512`).
fn fft512(re: &mut [f32; 512], im: &mut [f32; 512]) {
    let n = 512usize;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let half = len >> 1;
        for i in (0..n).step_by(len) {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let tr = re[i + k + half];
                let ti = im[i + k + half];
                let v_r = tr * wr - ti * wi;
                let v_i = tr * wi + ti * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
        len <<= 1;
    }
}

/// Compute `[n_frames, 128]` log-Mel spectrogram (`win=400`, `hop=160`, `n_fft=512`, `0..8 kHz`).
pub fn compute_log_mel_128(samples: &[f32], sample_rate: u32) -> (usize, Vec<f32>) {
    let win = 400usize;
    let hop = 160usize;
    let n_fft = 512usize;
    let n_bins = n_fft / 2 + 1;
    let n_mels = 128usize;

    let mut padded = samples.to_vec();
    if padded.len() < win {
        padded.resize(win, 0.0);
    }
    let n_frames = (padded.len() - win) / hop + 1;

    let mut hann = [0.0f32; 400];
    for i in 0..win {
        hann[i] = 0.5 * (1.0 - (2.0 * PI * i as f32 / (win as f32 - 1.0)).cos());
    }

    let sr = sample_rate as f32;
    let m_low = hz_to_mel(0.0);
    let m_high = hz_to_mel(sr * 0.5);
    let mut bin_pts = Vec::with_capacity(n_mels + 2);
    for m in 0..n_mels + 2 {
        let mel = m_low + (m_high - m_low) * (m as f32) / ((n_mels + 1) as f32);
        let hz = mel_to_hz(mel);
        bin_pts.push(((n_fft as f32 + 1.0) * hz / sr).floor() as usize);
    }

    let mut mel_out = vec![0.0f32; n_frames * n_mels];
    let mut re = [0.0f32; 512];
    let mut im = [0.0f32; 512];
    let mut pow = [0.0f32; 257];

    for t in 0..n_frames {
        re.fill(0.0);
        im.fill(0.0);
        let base = t * hop;
        for i in 0..win {
            re[i] = padded[base + i] * hann[i];
        }
        fft512(&mut re, &mut im);
        for k in 0..n_bins {
            pow[k] = re[k] * re[k] + im[k] * im[k];
        }
        let dst = &mut mel_out[t * n_mels..(t + 1) * n_mels];
        for m in 0..n_mels {
            let l = bin_pts[m].min(n_bins - 1);
            let c = bin_pts[m + 1].min(n_bins - 1);
            let r = bin_pts[m + 2].min(n_bins - 1);
            let mut sum = 0.0f32;
            if c > l {
                for k in l..c {
                    sum += pow[k] * ((k - l) as f32 / (c - l) as f32);
                }
            }
            if r > c {
                for k in c..=r {
                    sum += pow[k] * ((r - k) as f32 / (r - c) as f32);
                }
            } else {
                sum += pow[c];
            }
            dst[m] = sum.max(1e-5).ln();
        }
    }
    (n_frames, mel_out)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn rms_norm_rows(x: &[f32], w: &[f32], rows: usize, dim: usize) -> Result<Vec<f32>, String> {
    if x.len() != rows * dim || w.len() != dim {
        return Err(format!("rms_norm_rows dim mismatch: x={} rows*dim={} w={}", x.len(), rows * dim, w.len()));
    }
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut sq = 0.0f64;
        for &v in src {
            sq += (v as f64) * (v as f64);
        }
        let inv = (1.0 / ((sq / dim as f64) + 1e-6).sqrt()) as f32;
        for j in 0..dim {
            dst[j] = src[j] * inv * w[j];
        }
    }
    Ok(out)
}

fn linear_rows_bf16(
    x: &[f32],
    w_bf16: &[u16],
    bias: Option<&[f32]>,
    rows: usize,
    d_out: usize,
    d_in: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != rows * d_in || w_bf16.len() != d_out * d_in {
        return Err(format!(
            "linear_rows_bf16 shape mismatch: x={} vs {}*{}, w={} vs {}*{}",
            x.len(), rows, d_in, w_bf16.len(), d_out, d_in
        ));
    }
    if let Some(b) = bias {
        if b.len() != d_out {
            return Err(format!("linear_rows_bf16 bias {} != {d_out}", b.len()));
        }
    }
    let mut out = vec![0.0f32; rows * d_out];
    for o in 0..d_out {
        let wr = &w_bf16[o * d_in..(o + 1) * d_in];
        let b0 = bias.map_or(0.0, |bv| bv[o]);
        for r in 0..rows {
            let xr = &x[r * d_in..(r + 1) * d_in];
            let mut acc = 0.0f32;
            for k in 0..d_in {
                acc += xr[k] * bf16_to_f32(wr[k]);
            }
            out[r * d_out + o] = acc + b0;
        }
    }
    Ok(out)
}

/// Conv2d with `kernel=3x3, stride=2, pad=1` over `[c_in, t_in, f_in]` -> `[c_out, t_out, f_out]`.
fn conv2d_k3_s2_p1(
    inp: &[f32],
    w: &[f32],
    c_in: usize,
    t_in: usize,
    f_in: usize,
    c_out: usize,
) -> (usize, usize, Vec<f32>) {
    let t_out = (t_in + 1) / 2;
    let f_out = (f_in + 1) / 2;
    let mut out = vec![0.0f32; c_out * t_out * f_out];
    for oc in 0..c_out {
        for ot in 0..t_out {
            let it0 = (ot * 2) as isize - 1;
            for of in 0..f_out {
                let if0 = (of * 2) as isize - 1;
                let mut acc = 0.0f32;
                for ic in 0..c_in {
                    for kt in 0..3isize {
                        let it = it0 + kt;
                        if it < 0 || it >= t_in as isize {
                            continue;
                        }
                        for kf in 0..3isize {
                            let ivf = if0 + kf;
                            if ivf < 0 || ivf >= f_in as isize {
                                continue;
                            }
                            let x_idx = (ic * t_in + it as usize) * f_in + ivf as usize;
                            let w_idx = ((oc * c_in + ic) * 3 + kt as usize) * 3 + kf as usize;
                            acc += inp[x_idx] * w[w_idx];
                        }
                    }
                }
                out[(oc * t_out + ot) * f_out + of] = acc;
            }
        }
    }
    (t_out, f_out, out)
}

/// Streamed E4B Conformer Audio Ear & Token-`258881` 31B projection bridge.
pub struct E4BAudioBridge;

impl E4BAudioBridge {
    /// Stream all E4B audio Conformer weights from `sf_path` layer-by-layer (`< 60 MiB` transient RAM)
    /// and encode `wav_path` into `[n_soft_tokens, d_31b]` 31B token-`258881` soft embeddings.
    pub fn encode_wav_to_31b_soft_tokens(
        sf_path: &Path,
        wav_path: &Path,
        d_31b: usize,
    ) -> Result<(usize, Vec<f32>, AudioEncodeStats), String> {
        let t0 = Instant::now();
        let sf = SafeTensors::open(sf_path)?;
        let (samples, sample_rate) = load_wav_mono_16k(wav_path)?;
        let (n_mel_frames, mel) = compute_log_mel_128(&samples, sample_rate);

        // Reshape mel [n_mel_frames, 128] -> [c_in=1, t_in=n_mel_frames, f_in=128]
        let c0_w = sf.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer0.conv.weight")?;
        let c0_n = sf.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer0.norm.weight")?;
        let (t1, f1, mut h_c) = conv2d_k3_s2_p1(&mel, &c0_w, 1, n_mel_frames, 128, 128);
        for t in 0..t1 {
            for f in 0..f1 {
                let mut sq = 0.0f64;
                for c in 0..128 {
                    let v = h_c[(c * t1 + t) * f1 + f] as f64;
                    sq += v * v;
                }
                let inv = (1.0 / ((sq / 128.0) + 1e-6).sqrt()) as f32;
                for c in 0..128 {
                    let idx = (c * t1 + t) * f1 + f;
                    h_c[idx] = (h_c[idx] * inv * c0_n[c]).max(0.0);
                }
            }
        }

        let c1_w = sf.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer1.conv.weight")?;
        let c1_n = sf.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer1.norm.weight")?;
        let (t2, f2, mut h_c2) = conv2d_k3_s2_p1(&h_c, &c1_w, 128, t1, f1, 32);
        drop(h_c);
        for t in 0..t2 {
            for f in 0..f2 {
                let mut sq = 0.0f64;
                for c in 0..32 {
                    let v = h_c2[(c * t2 + t) * f2 + f] as f64;
                    sq += v * v;
                }
                let inv = (1.0 / ((sq / 32.0) + 1e-6).sqrt()) as f32;
                for c in 0..32 {
                    let idx = (c * t2 + t) * f2 + f;
                    h_c2[idx] = (h_c2[idx] * inv * c1_n[c]).max(0.0);
                }
            }
        }

        // Flatten [t2, 32 * f2] (32 * 32 = 1024)
        let d_flat = 32 * f2;
        if d_flat != 1024 {
            return Err(format!("E4B audio subsample dim {d_flat} != 1024"));
        }
        let mut x_flat = vec![0.0f32; t2 * 1024];
        for t in 0..t2 {
            for c in 0..32 {
                for f in 0..f2 {
                    x_flat[t * 1024 + c * f2 + f] = h_c2[(c * t2 + t) * f2 + f];
                }
            }
        }
        drop(h_c2);

        let inp_w = sf.read_tensor_bf16_u16("model.audio_tower.subsample_conv_projection.input_proj_linear.weight")?;
        let mut x = linear_rows_bf16(&x_flat, &inp_w, None, t2, 1024, 1024)?;
        drop(x_flat);
        drop(inp_w);

        // Discover sorted Conformer layer indices present in this file (full 0..12 or core subset)
        let mut layer_indices: Vec<usize> = sf
            .tensors
            .keys()
            .filter_map(|k| k.strip_prefix("model.audio_tower.layers.")?.split('.').next()?.parse::<usize>().ok())
            .collect();
        layer_indices.sort_unstable();
        layer_indices.dedup();
        if layer_indices.is_empty() {
            return Err(format!("no audio_tower layers found in {}", sf_path.display()));
        }

        let d_mod = 1024usize;
        let d_ff = 4096usize;
        let n_heads = 8usize;
        let head_dim = 128usize;

        for &li in &layer_indices {
            let pfx = format!("model.audio_tower.layers.{li}");

            // 1. Macaron FFN1 (0.5 residual)
            let pre_n1 = sf.read_tensor_f32(&format!("{pfx}.feed_forward1.pre_layer_norm.weight"))?;
            let f1_w1 = sf.read_tensor_bf16_u16(&format!("{pfx}.feed_forward1.ffw_layer_1.linear.weight"))?;
            let f1_w2 = sf.read_tensor_bf16_u16(&format!("{pfx}.feed_forward1.ffw_layer_2.linear.weight"))?;
            let post_n1 = sf.read_tensor_f32(&format!("{pfx}.feed_forward1.post_layer_norm.weight"))?;
            let xn = rms_norm_rows(&x, &pre_n1, t2, d_mod)?;
            let mut h_ff = linear_rows_bf16(&xn, &f1_w1, None, t2, d_ff, d_mod)?;
            for v in &mut h_ff {
                *v = silu(*v);
            }
            let f_out = rms_norm_rows(&linear_rows_bf16(&h_ff, &f1_w2, None, t2, d_mod, d_ff)?, &post_n1, t2, d_mod)?;
            for i in 0..x.len() {
                x[i] += 0.5 * f_out[i];
            }

            // 2. Self-Attention (8 heads x 128)
            let an_pre = sf.read_tensor_f32(&format!("{pfx}.norm_pre_attn.weight"))?;
            let an_post = sf.read_tensor_f32(&format!("{pfx}.norm_post_attn.weight"))?;
            let pds = sf.read_tensor_f32(&format!("{pfx}.self_attn.per_dim_scale"))?;
            let qw = sf.read_tensor_bf16_u16(&format!("{pfx}.self_attn.q_proj.linear.weight"))?;
            let kw = sf.read_tensor_bf16_u16(&format!("{pfx}.self_attn.k_proj.linear.weight"))?;
            let vw = sf.read_tensor_bf16_u16(&format!("{pfx}.self_attn.v_proj.linear.weight"))?;
            let pw = sf.read_tensor_bf16_u16(&format!("{pfx}.self_attn.post.linear.weight"))?;

            let axn = rms_norm_rows(&x, &an_pre, t2, d_mod)?;
            let mut q = linear_rows_bf16(&axn, &qw, None, t2, d_mod, d_mod)?;
            let k = linear_rows_bf16(&axn, &kw, None, t2, d_mod, d_mod)?;
            let v = linear_rows_bf16(&axn, &vw, None, t2, d_mod, d_mod)?;
            let scale_base = 1.0 / ((head_dim as f32).sqrt() * softplus(0.0));
            let pds_scale: Vec<f32> = pds.iter().map(|&s| softplus(s) * scale_base).collect();
            for t in 0..t2 {
                for hd in 0..n_heads {
                    for d0 in 0..head_dim {
                        q[t * d_mod + hd * head_dim + d0] *= pds_scale[d0];
                    }
                }
            }
            let mut ctx = vec![0.0f32; t2 * d_mod];
            let mut scores = vec![0.0f32; t2];
            for hd in 0..n_heads {
                let ho = hd * head_dim;
                for qt in 0..t2 {
                    let qv = &q[qt * d_mod + ho..qt * d_mod + ho + head_dim];
                    let mut mx = f32::NEG_INFINITY;
                    for kt in 0..t2 {
                        let kv = &k[kt * d_mod + ho..kt * d_mod + ho + head_dim];
                        let mut dot = 0.0f32;
                        for d0 in 0..head_dim {
                            dot += qv[d0] * kv[d0];
                        }
                        scores[kt] = dot;
                        if dot > mx {
                            mx = dot;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    let dst = &mut ctx[qt * d_mod + ho..qt * d_mod + ho + head_dim];
                    for kt in 0..t2 {
                        let w_a = scores[kt] * inv;
                        let vv = &v[kt * d_mod + ho..kt * d_mod + ho + head_dim];
                        for d0 in 0..head_dim {
                            dst[d0] += w_a * vv[d0];
                        }
                    }
                }
            }
            let a_out = rms_norm_rows(&linear_rows_bf16(&ctx, &pw, None, t2, d_mod, d_mod)?, &an_post, t2, d_mod)?;
            for i in 0..x.len() {
                x[i] += a_out[i];
            }

            // 3. Lightweight Conformer Conv (lconv1d)
            let cn_pre = sf.read_tensor_f32(&format!("{pfx}.lconv1d.pre_layer_norm.weight"))?;
            let c_start_w = sf.read_tensor_bf16_u16(&format!("{pfx}.lconv1d.linear_start.linear.weight"))?;
            let c_dw = sf.read_tensor_f32(&format!("{pfx}.lconv1d.depthwise_conv1d.weight"))?; // [1024, 1, 5]
            let c_norm = sf.read_tensor_f32(&format!("{pfx}.lconv1d.conv_norm.weight"))?;
            let c_end_w = sf.read_tensor_bf16_u16(&format!("{pfx}.lconv1d.linear_end.linear.weight"))?;

            let cxn = rms_norm_rows(&x, &cn_pre, t2, d_mod)?;
            let started = linear_rows_bf16(&cxn, &c_start_w, None, t2, 2 * d_mod, d_mod)?;
            let mut glu = vec![0.0f32; t2 * d_mod];
            for t in 0..t2 {
                let sr = &started[t * (2 * d_mod)..(t + 1) * (2 * d_mod)];
                let dr = &mut glu[t * d_mod..(t + 1) * d_mod];
                for j in 0..d_mod {
                    dr[j] = sr[j] * sigmoid(sr[d_mod + j]);
                }
            }
            let mut conv_out = vec![0.0f32; t2 * d_mod];
            for t in 0..t2 {
                for kt in 0..5isize {
                    let st = t as isize + kt - 2;
                    if st < 0 || st >= t2 as isize {
                        continue;
                    }
                    let src = &glu[st as usize * d_mod..(st as usize + 1) * d_mod];
                    let dst = &mut conv_out[t * d_mod..(t + 1) * d_mod];
                    for c in 0..d_mod {
                        dst[c] += src[c] * c_dw[c * 5 + kt as usize];
                    }
                }
            }
            let mut conv_normed = rms_norm_rows(&conv_out, &c_norm, t2, d_mod)?;
            for v in &mut conv_normed {
                *v = silu(*v);
            }
            let c_final = linear_rows_bf16(&conv_normed, &c_end_w, None, t2, d_mod, d_mod)?;
            for i in 0..x.len() {
                x[i] += c_final[i];
            }

            // 4. Macaron FFN2 (0.5 residual) + norm_out
            let pre_n2 = sf.read_tensor_f32(&format!("{pfx}.feed_forward2.pre_layer_norm.weight"))?;
            let f2_w1 = sf.read_tensor_bf16_u16(&format!("{pfx}.feed_forward2.ffw_layer_1.linear.weight"))?;
            let f2_w2 = sf.read_tensor_bf16_u16(&format!("{pfx}.feed_forward2.ffw_layer_2.linear.weight"))?;
            let post_n2 = sf.read_tensor_f32(&format!("{pfx}.feed_forward2.post_layer_norm.weight"))?;
            let n_out = sf.read_tensor_f32(&format!("{pfx}.norm_out.weight"))?;

            let xn2 = rms_norm_rows(&x, &pre_n2, t2, d_mod)?;
            let mut h_ff2 = linear_rows_bf16(&xn2, &f2_w1, None, t2, d_ff, d_mod)?;
            for v in &mut h_ff2 {
                *v = silu(*v);
            }
            let f2_out = rms_norm_rows(&linear_rows_bf16(&h_ff2, &f2_w2, None, t2, d_mod, d_ff)?, &post_n2, t2, d_mod)?;
            for i in 0..x.len() {
                x[i] += 0.5 * f2_out[i];
            }
            x = rms_norm_rows(&x, &n_out, t2, d_mod)?;
        }

        // Output projection [1536, 1024] + 31B Token-258881 Bridge [d_31b, 1536]
        let out_w = sf.read_tensor_bf16_u16("model.audio_tower.output_proj.weight")?;
        let out_b = sf.read_tensor_f32("model.audio_tower.output_proj.bias")?;
        let h_1536 = linear_rows_bf16(&x, &out_w, Some(&out_b), t2, 1536, 1024)?;

        let br_w = sf.read_tensor_bf16_u16("bridge_to_31b.e4b_audio1536_to_31b_tok258881.weight")?;
        let br_meta = sf
            .tensors
            .get("bridge_to_31b.e4b_audio1536_to_31b_tok258881.weight")
            .ok_or("missing bridge_to_31b.e4b_audio1536_to_31b_tok258881.weight")?;
        if br_meta.shape != [d_31b, 1536] {
            return Err(format!(
                "bridge shape {:?} != [{d_31b}, 1536]",
                br_meta.shape
            ));
        }
        let soft_31b = linear_rows_bf16(&h_1536, &br_w, None, t2, d_31b, 1536)?;
        let mut sq = 0.0f64;
        for &v in &soft_31b {
            if !v.is_finite() {
                return Err("E4BAudioBridge produced non-finite 31B soft token".into());
            }
            sq += (v as f64) * (v as f64);
        }
        let rms = (sq / soft_31b.len().max(1) as f64).sqrt() as f32;
        let stats = AudioEncodeStats {
            n_samples: samples.len(),
            sample_rate,
            n_mel_frames,
            n_soft_tokens: t2,
            n_layers_run: layer_indices.len(),
            encode_s: t0.elapsed().as_secs_f64(),
            rms,
        };
        Ok((t2, soft_31b, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_wav_pcm16(path: &Path, samples: &[i16], sr: u32, channels: u16) {
        let data_bytes = (samples.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        let byte_rate = sr * channels as u32 * 2;
        let block_align = channels * 2;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sr.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, buf).expect("write wav");
    }

    #[test]
    fn wav_pcm16_roundtrip_and_invalid_header_fails_closed() {
        let p = std::env::temp_dir().join(format!("audio_test_{}.wav", std::process::id()));
        let pcm: Vec<i16> = (0..1600)
            .map(|i| ((2.0 * PI * 440.0 * i as f32 / 16000.0).sin() * 16000.0) as i16)
            .collect();
        write_test_wav_pcm16(&p, &pcm, 16000, 1);
        let (loaded, sr) = load_wav_mono_16k(&p).expect("load valid wav");
        assert_eq!(sr, 16000);
        assert_eq!(loaded.len(), 1600);
        assert!(loaded.iter().any(|&v| v.abs() > 0.4));

        let bad_p = std::env::temp_dir().join(format!("audio_bad_{}.wav", std::process::id()));
        std::fs::write(&bad_p, b"NOT_A_WAV_FILE_00000000000000000000000000000").expect("write bad");
        assert!(load_wav_mono_16k(&bad_p).is_err());

        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&bad_p);
    }

    #[test]
    fn log_mel_128_distinguishes_tone_from_silence() {
        let tone: Vec<f32> = (0..3200)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / 16000.0).sin() * 0.5)
            .collect();
        let silence = vec![0.0f32; 3200];
        let (n_t, m_tone) = compute_log_mel_128(&tone, 16000);
        let (n_s, m_sil) = compute_log_mel_128(&silence, 16000);
        assert_eq!(n_t, n_s);
        assert!(n_t >= 18);
        assert_eq!(m_tone.len(), n_t * 128);
        assert!(m_tone.iter().all(|v| v.is_finite()));
        let mean_tone = m_tone.iter().sum::<f32>() / m_tone.len() as f32;
        let mean_sil = m_sil.iter().sum::<f32>() / m_sil.len() as f32;
        assert!(mean_tone > mean_sil + 2.0, "tone={mean_tone} sil={mean_sil}");
    }

    #[test]
    fn rms_norm_and_conv2d_subsample_shapes_and_values() {
        let inp = vec![0.25f32; 1 * 16 * 128];
        let w = vec![0.1f32; 8 * 1 * 3 * 3];
        let (to, fo, out) = conv2d_k3_s2_p1(&inp, &w, 1, 16, 128, 8);
        assert_eq!((to, fo), (8, 64));
        assert_eq!(out.len(), 8 * 8 * 64);
        assert!(out.iter().all(|v| v.is_finite()));
        let normed = rms_norm_rows(&vec![2.0f32; 4 * 8], &vec![1.0f32; 8], 4, 8).expect("rms norm");
        assert_eq!(normed.len(), 32);
        assert!((normed[0] - 1.0).abs() < 1e-4);
    }
}
