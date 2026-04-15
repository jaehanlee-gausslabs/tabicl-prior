## Experiment Log — v010 (2026-03-11 11:21 KST)

### Goal
- Replace the rarely-triggered binary hard gate in v009 with a relative, always-active difficulty control based on the recent difficulty distribution.
- Preserve the entropy-referenced difficulty definition (`difficulty = CE - entropy`) while changing the weighting rule from binary gating to continuous percentile-based weighting.
- Ensure checkpoint resume behavior remains consistent by saving and restoring the recent difficulty history used for percentile computation.

### Implementation Changes

#### 1) Difficulty measurement is kept, but interpreted relatively
- Keep the same entropy-referenced difficulty definition per micro-batch:
  - `entropy = H(p_true)`
  - `difficulty = CE - entropy`
- Instead of using the absolute condition `difficulty > 0`, maintain a sliding window of recent difficulty values:
  - `difficulty_history = recent W difficulty values`
- Compute the percentile of the current difficulty against the recent window:
  - `percentile = rank of current difficulty within recent difficulty_history`
- Motivation:
  - In practice, `difficulty > 0` was observed too rarely to serve as an effective gate.
  - As the model improves, the overall difficulty distribution gradually shifts downward.
  - Therefore, difficulty should be evaluated relative to the recent model state rather than against a fixed global threshold.

#### 2) Percentile-based continuous loss weighting
- Remove the binary hard/not-hard gate from v009.
- Convert difficulty percentile into a continuous loss weight:
  - `weight = (1 - percentile) ^ difficulty_gamma`
- Apply the weighted loss:
  - `loss = CE * weight`
- Behavior of `difficulty_gamma`:
  - `difficulty_gamma = 1.0`
    - linear decay
  - `difficulty_gamma > 1.0`
    - milder reduction for most samples, sharper reduction near the top difficulty tail
  - `0 < difficulty_gamma < 1.0`
    - earlier and more aggressive reduction starting from mid-to-high percentiles
- New configurable arguments:
  - `--difficulty_window`
    - number of recent difficulty values used to compute percentile
  - `--difficulty_gamma`
    - curvature parameter for percentile-based weighting
- Backward compatibility:
  - `--hard_loss_weight` is kept only for CLI compatibility and is no longer used by the v010 training logic.

#### 3) Warmup behavior for early training
- If the recent difficulty window is empty, percentile is treated as:
  - `percentile = 0`
- This implies:
  - `weight = 1`
- Rationale:
  - Avoid unstable or meaningless percentile-based down-weighting before enough recent history has been accumulated.

#### 4) Checkpoint persistence for exact resume behavior
- Save the recent difficulty history together with the training checkpoint.
- Restore the same history when resuming from checkpoint.
- This ensures that percentile-based weighting after resume matches uninterrupted training behavior as closely as possible.
- In DDP training:
  - save and restore rank-local recent difficulty history for each rank
  - gather all rank histories before checkpoint save on the master process

#### 5) Logging additions / updates
Added or updated the following metrics in training logs (aggregated via `run_batch()`):
- `entropy`: `H(p_true)`
- `difficulty`: `CE - entropy`
- `percentile`: percentile of current difficulty within the recent difficulty window
- `weight`: continuous loss weight computed from percentile
- `ce_weighted`: actual loss used for backprop after percentile-based weighting
- `ce`: raw CE (kept for comparability with previous versions)

Removed / deprecated as primary signal:
- `hard_frac`
  - v010 no longer relies on a binary hard condition as the main control mechanism

### Code Touch Points (high-level)
- `Trainer.__init__()`
  - initialize difficulty window state and weighting hyperparameters
- `Trainer.run_micro_batch()`
  - compute `entropy` and `difficulty`
  - compute percentile from recent difficulty history
  - compute `weight = (1 - percentile) ^ difficulty_gamma`
  - apply continuous weighted loss
  - append current difficulty to recent history
  - emit new metrics
- `Trainer.run_batch()`
  - aggregate `percentile`, `weight`, and updated loss metrics across micro-batches
  - populate new keys on non-finite early-return
- `Trainer.save_checkpoint()`
  - save recent difficulty history together with model / optimizer / scheduler state
- `Trainer.load_checkpoint()`
  - restore recent difficulty history on resume
- `Trainer.train()`
  - ensure checkpoint save path is compatible with DDP history gathering
- `__main__` (CLI)
  - add `--difficulty_window`
  - add `--difficulty_gamma`
  - keep `--hard_loss_weight` only for backward CLI compatibility

## Experiment Log — v009 (2026-03-05 11:21 KST)

### Goal
- Reduce the negative training impact of “hard but finite” online-generated samples by down-weighting their loss based on an entropy-referenced difficulty signal.

### Implementation Changes

#### 1) Entropy-referenced difficulty measurement (per micro-batch)
- Compute the entropy of the true label distribution in the micro-batch:
  - `entropy = H(p_true)`
- Compute difficulty as:
  - `difficulty = CE - entropy`
- Define hard condition (binary):
  - `is_hard = (difficulty > 0)`

#### 2) Difficulty-gated loss down-weighting (binary gate)
- If `difficulty > 0`, apply strong loss down-weighting:
  - `loss = CE * hard_loss_weight`
- Else keep loss unchanged:
  - `loss = CE`
- New configurable argument:
  - `--hard_loss_weight` (default: `0.1`)
  - Set to `1.0` to disable down-weighting.

#### 3) Logging additions
Added the following metrics to training logs (aggregated via `run_batch()`):
- `entropy`: `H(p_true)`  
- `difficulty`: `CE - entropy`  
- `hard_frac`: fraction of micro-batches where `difficulty > 0`  
- `ce_weighted`: the actual loss used for backprop after down-weighting  
- `ce`: raw CE (kept for comparability with previous versions)

### Code Touch Points (high-level)
- `Trainer.run_micro_batch()`
  - Compute `entropy`, `difficulty`, `is_hard`
  - Apply `hard_loss_weight` when hard
  - Emit new metrics
- `Trainer.run_batch()`
  - Aggregate new metrics across micro-batches
  - Populate new keys on non-finite early-return
- `__main__` (CLI)
  - Add `--hard_loss_weight` argument