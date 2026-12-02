//! Bifurcated Split-Reality Thought Processing Engine (`split_reality`).
//!
//! Eliminates greedy anchoring bias inside Gemma 4's `<|channel>thought ... <channel|>`
//! reasoning phase without wasting RAM bandwidth on Raspberry Pi 4:
//!   1. **Zero-Overhead Single-Reality Mode (`K=1`)**: High-margin tokens (`m_t >= tau_split`)
//!      proceed at `K=1` with zero extra compute.
//!   2. **Exact Bifurcation Trigger (`K=2`)**: At the first low-margin decision point inside
//!      `<|channel>thought` (`z1 - z2 < tau_split`), forks into two parallel trajectories sharing
//!      the prompt KV prefix and single-read `.t16c` weight bandwidth:
//!        - `Reality::Constructive` (`R+`): grounded primary hypothesis (`tok1`).
//!        - `Reality::Counterfactual` (`R-`): orthogonal runner-up hypothesis (`tok2`) with
//!          strict write-isolation from grounded `VaMirrorArena`.
//!   3. **Cross-Reality Interference & Resonance Collapse (`L29` + `FWHT-64` SimHash)**:
//!      Tracks continuous `cos(h29+, h29-)` and 1-cycle Hamming distance `popcnt(c29+ ^ c29-)`.
//!      - If both realities converge into the same semantic basin (`ResonanceMerge`), collapses
//!        early back to `K=1` with verified high confidence.
//!      - If they diverge, collapses at `<channel|>` (or budget cap) using coherence-penalized
//!        trajectory action (log-prob - entropy penalty + margin bonus - repetition penalty),
//!        allowing `R-` to overturn a hallucinating or looping `R+` branch!
//!   4. **Zero-Contamination Memory Commit**: Only the collapsed winning reality's staged
//!      `VaMirrorArena` records commit to grounded VA-Memory; rejected counterfactual entries
//!      are discarded with 0 bytes faulted.

use crate::va_mirror::{MirrorProjector, VaMirrorArena, VaMirrorCode};

/// Which hemisphere/branch of a Split-Reality thought bifurcation a trajectory belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealityId {
    /// Grounded primary hypothesis (`tok1` at bifurcation).
    Constructive = 0,
    /// Orthogonal / counterfactual critic hypothesis (`tok2` at bifurcation).
    Counterfactual = 1,
}

/// Configuration for adaptive Split-Reality thought bifurcation and collapse.
#[derive(Clone, Copy, Debug)]
pub struct SplitRealityConfig {
    /// Top-1 vs Top-2 logit margin threshold below which `<|channel>thought` forks to `K=2`.
    pub split_margin_thresh: f32,
    /// Minimum normalized top-K entropy required alongside low margin to trigger a split.
    pub split_entropy_min: f32,
    /// `L29` cosine similarity threshold for early Constructive Resonance collapse.
    pub merge_cos_thresh: f32,
    /// Maximum `FWHT-64` 64-bit Hamming distance allowed for early Constructive Resonance collapse.
    pub merge_max_hamming: u32,
    /// Consecutive resonant steps required before collapsing early back to `K=1`.
    pub merge_streak_req: usize,
    /// Maximum parallel split steps before forcing coherence collapse.
    pub max_split_steps: usize,
    /// Entropy penalty weight (`lambda_H`) in trajectory action scoring.
    pub entropy_weight: f32,
    /// Margin bonus weight (`lambda_m`) in trajectory action scoring.
    pub margin_weight: f32,
    /// N-gram repetition penalty weight (`lambda_rep`) against degenerate loops.
    pub repetition_weight: f32,
}

impl Default for SplitRealityConfig {
    fn default() -> Self {
        Self {
            split_margin_thresh: 1.15,
            split_entropy_min: 0.35,
            merge_cos_thresh: 0.94,
            merge_max_hamming: 10,
            merge_streak_req: 2,
            max_split_steps: 48,
            entropy_weight: 0.45,
            margin_weight: 0.12,
            repetition_weight: 1.75,
        }
    }
}

/// Exact single-pass logit statistics for one decoding step.
#[derive(Clone, Copy, Debug)]
pub struct LogitGeometry {
    pub top1_tok: u32,
    pub top2_tok: u32,
    pub top1_logit: f32,
    pub top2_logit: f32,
    pub margin: f32,
    pub top1_logprob: f32,
    pub top2_logprob: f32,
    pub entropy: f32,
}

impl LogitGeometry {
    /// Compute exact top-1, top-2, margin, log-probs, and exact softmax Shannon entropy in O(V).
    /// Fails closed on empty or non-finite logit slices.
    pub fn from_logits(logits: &[f32]) -> Result<Self, String> {
        if logits.len() < 2 {
            return Err(format!("split_reality requires vocab >= 2, got {}", logits.len()));
        }
        let mut best1_v = f32::NEG_INFINITY;
        let mut best1_i = 0usize;
        let mut best2_v = f32::NEG_INFINITY;
        let mut best2_i = 1usize;

        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("non-finite logit at index {i}: {v}"));
            }
            if v > best1_v {
                best2_v = best1_v;
                best2_i = best1_i;
                best1_v = v;
                best1_i = i;
            } else if v > best2_v {
                best2_v = v;
                best2_i = i;
            }
        }

        let mut sum_exp = 0.0f64;
        let mut sum_z_exp = 0.0f64;
        let max_f64 = best1_v as f64;
        for &v in logits {
            let d = (v as f64) - max_f64;
            if d > -40.0 {
                let e = d.exp();
                sum_exp += e;
                sum_z_exp += d * e;
            }
        }
        let lse = max_f64 + sum_exp.ln();
        // Exact Shannon entropy H(p) = ln(Z) - E_p[z - max] = ln(sum_exp) - (sum_z_exp / sum_exp)
        let entropy = (sum_exp.ln() - (sum_z_exp / sum_exp)).max(0.0) as f32;
        let top1_logprob = (best1_v as f64 - lse) as f32;
        let top2_logprob = (best2_v as f64 - lse) as f32;

        Ok(Self {
            top1_tok: best1_i as u32,
            top2_tok: best2_i as u32,
            top1_logit: best1_v,
            top2_logit: best2_v,
            margin: best1_v - best2_v,
            top1_logprob,
            top2_logprob,
            entropy,
        })
    }
}

/// Staged `VaMirrorArena` entry held in ephemeral branch memory until reality collapse.
#[derive(Clone, Copy, Debug)]
pub struct StagedMirrorWrite {
    pub depth_tier: u8,
    pub code: VaMirrorCode,
    pub out_tok: u32,
    pub out_sig24: u32,
}

/// Live state and accumulated trajectory telemetry for one reality branch.
#[derive(Clone, Debug)]
pub struct RealityBranch {
    pub id: RealityId,
    pub tokens: Vec<u32>,
    pub logprob_sum: f64,
    pub entropy_sum: f64,
    pub margin_sum: f64,
    pub finished_thought: bool,
    pub staged_mirror_writes: Vec<StagedMirrorWrite>,
}

impl RealityBranch {
    pub fn new(id: RealityId) -> Self {
        Self {
            id,
            tokens: Vec::new(),
            logprob_sum: 0.0,
            entropy_sum: 0.0,
            margin_sum: 0.0,
            finished_thought: false,
            staged_mirror_writes: Vec::new(),
        }
    }

    pub fn push_step(&mut self, tok: u32, logprob: f32, entropy: f32, margin: f32, is_thought_end: bool) {
        self.tokens.push(tok);
        self.logprob_sum += logprob as f64;
        self.entropy_sum += entropy as f64;
        self.margin_sum += margin.clamp(0.0, 6.0) as f64;
        if is_thought_end {
            self.finished_thought = true;
        }
    }

    pub fn stage_mirror_write(&mut self, depth_tier: u8, code: VaMirrorCode, out_tok: u32, out_sig24: u32) {
        self.staged_mirror_writes.push(StagedMirrorWrite {
            depth_tier,
            code,
            out_tok,
            out_sig24,
        });
    }

    /// Fraction of repeated tokens/bigrams in this branch (0.0 = fully non-repetitive, 1.0 = total loop).
    pub fn repetition_ratio(&self) -> f32 {
        let n = self.tokens.len();
        if n < 3 {
            return 0.0;
        }
        let mut repeat_hits = 0usize;
        for i in 1..n {
            if self.tokens[i] == self.tokens[i - 1] {
                repeat_hits += 1;
            } else if i >= 2 && self.tokens[i] == self.tokens[i - 2] {
                repeat_hits += 1;
            }
        }
        (repeat_hits as f32) / ((n - 1) as f32)
    }

    /// Coherence-penalized trajectory action `S(R_k)`: higher is better.
    pub fn action_score(&self, cfg: &SplitRealityConfig) -> f32 {
        if self.tokens.is_empty() {
            return f32::NEG_INFINITY;
        }
        let inv_n = 1.0 / (self.tokens.len() as f64);
        let mean_lp = self.logprob_sum * inv_n;
        let mean_h = self.entropy_sum * inv_n;
        let mean_m = self.margin_sum * inv_n;
        let rep = self.repetition_ratio() as f64;
        (mean_lp
            - (cfg.entropy_weight as f64) * mean_h
            + (cfg.margin_weight as f64) * mean_m
            - (cfg.repetition_weight as f64) * rep) as f32
    }
}

/// Instantaneous cross-reality interference metrics between `R+` and `R-` at Layer 29.
#[derive(Clone, Copy, Debug)]
pub struct RealityInterference {
    pub l29_cosine: f32,
    pub l29_hamming: u32,
    pub resonant: bool,
}

/// Reason a Split-Reality episode collapsed back to a single winning trajectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollapseReason {
    /// Both realities converged to the same L29 semantic attractor (`cos >= tau`, low Hamming).
    ResonanceMerge,
    /// Both branches reached `<channel|>` (or one finished cleanly with higher action score).
    EndOfThought,
    /// Hit `max_split_steps` budget; collapsed to highest action score.
    BudgetCap,
}

/// Immutable receipt returned when `SplitRealityEngine` collapses `K=2 -> K=1`.
#[derive(Clone, Debug)]
pub struct CollapseDecision {
    pub winner: RealityId,
    pub reason: CollapseReason,
    pub prefix_kv_pos: usize,
    pub winning_tokens: Vec<u32>,
    pub constructive_score: f32,
    pub counterfactual_score: f32,
    pub overturned_primary: bool,
    pub steps_in_split: usize,
    pub committed_mirror_writes: usize,
    pub discarded_mirror_writes: usize,
}

/// Current phase of the Split-Reality state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealityPhase {
    /// Standard `K=1` execution (outside thought or high-confidence thought).
    Single,
    /// Active `K=2` parallel bifurcation (`R+` and `R-` running in batched lockstep).
    Split { fork_kv_pos: usize, steps: usize, resonance_streak: usize },
    /// Collapsed back to `K=1` for final spoken output after `<channel|>`.
    Collapsed,
}

/// Stateful Split-Reality controller orchestrating bifurcation, interference, collapse, and VA-Memory isolation.
pub struct SplitRealityEngine {
    pub cfg: SplitRealityConfig,
    pub phase: RealityPhase,
    pub constructive: RealityBranch,
    pub counterfactual: RealityBranch,
    pub last_interference: Option<RealityInterference>,
    pub last_collapse: Option<CollapseDecision>,
}

impl SplitRealityEngine {
    pub fn new(cfg: SplitRealityConfig) -> Self {
        Self {
            cfg,
            phase: RealityPhase::Single,
            constructive: RealityBranch::new(RealityId::Constructive),
            counterfactual: RealityBranch::new(RealityId::Counterfactual),
            last_interference: None,
            last_collapse: None,
        }
    }

    pub fn reset(&mut self) {
        self.phase = RealityPhase::Single;
        self.constructive = RealityBranch::new(RealityId::Constructive);
        self.counterfactual = RealityBranch::new(RealityId::Counterfactual);
        self.last_interference = None;
        self.last_collapse = None;
    }

    #[inline]
    pub fn is_split(&self) -> bool {
        matches!(self.phase, RealityPhase::Split { .. })
    }

    /// Evaluate a `K=1` step inside `<|channel>thought`.
    /// Returns `Ok(Some((tok_plus, tok_minus)))` if bifurcation triggers at `kv_pos`,
    /// or `Ok(None)` to remain in zero-overhead `K=1` mode with `geom.top1_tok`.
    pub fn maybe_bifurcate(
        &mut self,
        in_thought_channel: bool,
        kv_pos: usize,
        logits: &[f32],
        thought_end_tok: u32,
    ) -> Result<Option<(u32, u32)>, String> {
        let geom = LogitGeometry::from_logits(logits)?;
        if !in_thought_channel || self.phase != RealityPhase::Single {
            return Ok(None);
        }
        if geom.top1_tok == thought_end_tok {
            return Ok(None);
        }
        if geom.margin < self.cfg.split_margin_thresh && geom.entropy >= self.cfg.split_entropy_min {
            self.constructive = RealityBranch::new(RealityId::Constructive);
            self.counterfactual = RealityBranch::new(RealityId::Counterfactual);
            self.constructive.push_step(
                geom.top1_tok,
                geom.top1_logprob,
                geom.entropy,
                geom.margin,
                geom.top1_tok == thought_end_tok,
            );
            self.counterfactual.push_step(
                geom.top2_tok,
                geom.top2_logprob,
                geom.entropy,
                0.0, // runner-up starts with neutral margin until it earns its own trajectory confidence
                geom.top2_tok == thought_end_tok,
            );
            self.phase = RealityPhase::Split {
                fork_kv_pos: kv_pos,
                steps: 1,
                resonance_streak: 0,
            };
            return Ok(Some((geom.top1_tok, geom.top2_tok)));
        }
        Ok(None)
    }

    /// Compute exact Layer-29 semantic cosine and `FWHT-64` SimHash Hamming resonance between `R+` and `R-`.
    pub fn measure_interference(
        &mut self,
        h29_plus: &[f32],
        h29_minus: &[f32],
        projector: &MirrorProjector,
    ) -> Result<RealityInterference, String> {
        if h29_plus.len() != h29_minus.len() || h29_plus.is_empty() {
            return Err(format!(
                "h29 dimension mismatch: {} vs {}",
                h29_plus.len(),
                h29_minus.len()
            ));
        }
        let mut dot = 0.0f64;
        let mut np = 0.0f64;
        let mut nm = 0.0f64;
        for (&a, &b) in h29_plus.iter().zip(h29_minus.iter()) {
            let af = a as f64;
            let bf = b as f64;
            dot += af * bf;
            np += af * af;
            nm += bf * bf;
        }
        let cos = if np > 1e-12 && nm > 1e-12 {
            (dot / (np.sqrt() * nm.sqrt())) as f32
        } else {
            0.0
        };
        let c_plus = projector.encode_state(h29_plus)?;
        let c_minus = projector.encode_state(h29_minus)?;
        let hamming = (c_plus.code64 ^ c_minus.code64).count_ones();
        let resonant = cos >= self.cfg.merge_cos_thresh && hamming <= self.cfg.merge_max_hamming;
        let inf = RealityInterference {
            l29_cosine: cos,
            l29_hamming: hamming,
            resonant,
        };
        self.last_interference = Some(inf);
        Ok(inf)
    }

    /// Advance one batched `K=2` step, check resonance / completion / budget collapse, and
    /// commit ONLY the winning reality's staged VA-Mirror entries into `arena` upon collapse.
    #[allow(clippy::too_many_arguments)]
    pub fn step_split(
        &mut self,
        logits_plus: &[f32],
        logits_minus: &[f32],
        h29_plus: &[f32],
        h29_minus: &[f32],
        projector: &MirrorProjector,
        thought_end_tok: u32,
        arena: Option<&mut VaMirrorArena>,
    ) -> Result<Option<CollapseDecision>, String> {
        let (fork_kv_pos, mut steps, mut streak) = match self.phase {
            RealityPhase::Split {
                fork_kv_pos,
                steps,
                resonance_streak,
            } => (fork_kv_pos, steps, resonance_streak),
            _ => return Err("step_split called while not in RealityPhase::Split".to_string()),
        };

        if !self.constructive.finished_thought {
            let gp = LogitGeometry::from_logits(logits_plus)?;
            self.constructive.push_step(
                gp.top1_tok,
                gp.top1_logprob,
                gp.entropy,
                gp.margin,
                gp.top1_tok == thought_end_tok,
            );
        }
        if !self.counterfactual.finished_thought {
            let gm = LogitGeometry::from_logits(logits_minus)?;
            self.counterfactual.push_step(
                gm.top1_tok,
                gm.top1_logprob,
                gm.entropy,
                gm.margin,
                gm.top1_tok == thought_end_tok,
            );
        }

        let inf = self.measure_interference(h29_plus, h29_minus, projector)?;
        if inf.resonant {
            streak += 1;
        } else {
            streak = 0;
        }
        steps += 1;

        let collapse_reason = if streak >= self.cfg.merge_streak_req {
            Some(CollapseReason::ResonanceMerge)
        } else if self.constructive.finished_thought && self.counterfactual.finished_thought {
            Some(CollapseReason::EndOfThought)
        } else if steps >= self.cfg.max_split_steps {
            Some(CollapseReason::BudgetCap)
        } else {
            None
        };

        if let Some(reason) = collapse_reason {
            let dec = self.collapse_now(reason, fork_kv_pos, steps, arena);
            return Ok(Some(dec));
        }

        self.phase = RealityPhase::Split {
            fork_kv_pos,
            steps,
            resonance_streak: streak,
        };
        Ok(None)
    }

    fn collapse_now(
        &mut self,
        reason: CollapseReason,
        fork_kv_pos: usize,
        steps: usize,
        mut arena: Option<&mut VaMirrorArena>,
    ) -> CollapseDecision {
        let s_plus = self.constructive.action_score(&self.cfg);
        let s_minus = self.counterfactual.action_score(&self.cfg);
        let winner = if s_minus > s_plus {
            RealityId::Counterfactual
        } else {
            RealityId::Constructive
        };

        let (win_branch, lose_branch) = match winner {
            RealityId::Constructive => (&self.constructive, &self.counterfactual),
            RealityId::Counterfactual => (&self.counterfactual, &self.constructive),
        };

        let mut committed = 0usize;
        if let Some(ref mut ar) = arena {
            for w in &win_branch.staged_mirror_writes {
                ar.insert(w.depth_tier, w.code, w.out_tok, w.out_sig24);
                committed += 1;
            }
        }
        let discarded = lose_branch.staged_mirror_writes.len();

        let dec = CollapseDecision {
            winner,
            reason,
            prefix_kv_pos: fork_kv_pos,
            winning_tokens: win_branch.tokens.clone(),
            constructive_score: s_plus,
            counterfactual_score: s_minus,
            overturned_primary: winner == RealityId::Counterfactual,
            steps_in_split: steps,
            committed_mirror_writes: committed,
            discarded_mirror_writes: discarded,
        };
        self.constructive.staged_mirror_writes.clear();
        self.counterfactual.staged_mirror_writes.clear();
        self.phase = RealityPhase::Collapsed;
        self.last_collapse = Some(dec.clone());
        dec
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peaked_logits(vocab: usize, top1: usize, v1: f32, top2: usize, v2: f32) -> Vec<f32> {
        let mut l = vec![-6.0f32; vocab];
        l[top1] = v1;
        l[top2] = v2;
        l
    }

    #[test]
    fn high_margin_thought_stays_single_reality_zero_overhead() {
        let mut eng = SplitRealityEngine::new(SplitRealityConfig::default());
        let l = peaked_logits(64, 7, 8.5, 3, 1.0);
        let split = eng.maybe_bifurcate(true, 12, &l, 63).unwrap();
        assert!(split.is_none());
        assert_eq!(eng.phase, RealityPhase::Single);
    }

    #[test]
    fn low_margin_bifurcates_and_resonance_merges_early() {
        let mut cfg = SplitRealityConfig::default();
        cfg.merge_streak_req = 2;
        let mut eng = SplitRealityEngine::new(cfg);
        let proj = MirrorProjector::new(64);

        // Ambiguous split point (margin = 0.2, high entropy)
        let mut l_amb = vec![0.0f32; 64];
        l_amb[10] = 2.2;
        l_amb[20] = 2.0;
        let forked = eng.maybe_bifurcate(true, 15, &l_amb, 63).unwrap();
        assert_eq!(forked, Some((10, 20)));
        assert!(eng.is_split());

        // Both realities converge to nearly identical L29 semantic attractor
        let h_plus: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin()).collect();
        let h_minus: Vec<f32> = h_plus.iter().enumerate().map(|(i, &v)| v + if i % 16 == 0 { 0.01 } else { 0.0 }).collect();
        let l_conf = peaked_logits(64, 5, 7.0, 6, 1.0);

        let d1 = eng.step_split(&l_conf, &l_conf, &h_plus, &h_minus, &proj, 63, None).unwrap();
        assert!(d1.is_none(), "needs streak=2 before early resonance merge");
        let d2 = eng.step_split(&l_conf, &l_conf, &h_plus, &h_minus, &proj, 63, None).unwrap();
        let dec = d2.expect("should collapse via ResonanceMerge on streak 2");
        assert_eq!(dec.reason, CollapseReason::ResonanceMerge);
        assert_eq!(dec.prefix_kv_pos, 15);
        assert_eq!(eng.phase, RealityPhase::Collapsed);
    }

    #[test]
    fn coherent_counterfactual_overturns_looping_primary_and_isolates_va_mirror() {
        let mut cfg = SplitRealityConfig::default();
        cfg.max_split_steps = 5;
        let mut eng = SplitRealityEngine::new(cfg);
        let proj = MirrorProjector::new(64);
        let mut arena = VaMirrorArena::reserve_default().unwrap();

        let mut l_amb = vec![0.0f32; 64];
        l_amb[11] = 2.1;
        l_amb[22] = 2.0;
        assert_eq!(eng.maybe_bifurcate(true, 9, &l_amb, 63).unwrap(), Some((11, 22)));

        // Divergent L29 states (orthogonal hemispheres -> no early resonance merge)
        let h_plus: Vec<f32> = (0..64).map(|i| if i < 32 { 1.0 } else { 0.0 }).collect();
        let h_minus: Vec<f32> = (0..64).map(|i| if i >= 32 { 1.0 } else { 0.0 }).collect();
        let c_plus = proj.encode_state(&h_plus).unwrap();
        let c_minus = proj.encode_state(&h_minus).unwrap();

        // Stage one mirror write in EACH branch; only the winner may commit!
        eng.constructive.stage_mirror_write(2, c_plus, 11, 0x1111);
        eng.counterfactual.stage_mirror_write(2, c_minus, 22, 0x2222);

        // Primary R+ gets stuck looping token 11 with flat/high entropy; R- produces crisp diverse tokens
        let mut l_loop = vec![1.0f32; 64];
        l_loop[11] = 2.3;
        l_loop[12] = 2.2;
        let crisp_seq = [31usize, 32, 33, 63];

        let mut final_dec = None;
        for &tok_m in &crisp_seq {
            let l_crisp = peaked_logits(64, tok_m, 9.5, 1, 0.0);
            if let Some(dec) = eng
                .step_split(&l_loop, &l_crisp, &h_plus, &h_minus, &proj, 63, Some(&mut arena))
                .unwrap()
            {
                final_dec = Some(dec);
                break;
            }
        }
        let dec = final_dec.expect("must collapse at max_split_steps");
        assert_eq!(dec.winner, RealityId::Counterfactual);
        assert!(dec.overturned_primary);
        assert!(dec.counterfactual_score > dec.constructive_score);
        assert_eq!(dec.committed_mirror_writes, 1);
        assert_eq!(dec.discarded_mirror_writes, 1);

        // Verify zero-contamination VA-Memory hygiene: winner present, loser absent!
        let hit_win = arena.query(2, c_minus, 0);
        assert!(hit_win.is_some(), "winning counterfactual entry must commit to VaMirrorArena");
        assert_eq!(hit_win.unwrap().out_tok, 22);
        let hit_lose = arena.query(2, c_plus, 0);
        assert!(hit_lose.is_none(), "rejected primary branch must NEVER leak into VaMirrorArena");
    }

    #[test]
    fn non_finite_logits_fail_closed() {
        let mut l = vec![0.0f32; 16];
        l[4] = f32::NAN;
        assert!(LogitGeometry::from_logits(&l).is_err());
        l[4] = f32::INFINITY;
        assert!(LogitGeometry::from_logits(&l).is_err());
    }
}
