# Revision implementation notes

## Source and scope

The 12 Python files in `gears/` were copied without algorithmic edits from the
current `Revision/systema-main/src/gears/` directory on the A100 project server
on 8 December 2026. This is a current source snapshot associated with the
revision workflow, not an independently frozen snapshot from the start of
all historical runs. The portable `scripts/train_pertfuse.py` entry point is
new; it replaces server-specific paths with arguments and explicitly passes
the effective checkpoint configuration.

The original public `models/` and scripts are retained unchanged. Only the new
`scGEARS` entry point should be used for the revision implementation.

## Model and training differences from the earlier demo

- The shared core Transformer forward computation is retained.
- External embedding and output paths are explicit inputs.
- Missing-name embeddings use the current deterministic, local-generator
  fallback implementation, avoiding dependence on Python process hash state.
- The revision loss tracker is active; it records the existing composite loss.
- Full runs use 20 epochs, batch size 32, and 0.75 simulation splits. Older
  demo scripts used different batch/epoch/split settings.

## Effective direction coefficient

The November launcher recorded `0.001` in a variable/provenance field but did
not pass it to `model_initialize`. Its default and all 12 inspected full-model
checkpoint configurations were **0.1**. The portable entry point explicitly
uses **0.1**. This resolves the reporting mismatch without changing the
checkpoint's effective setting.

The direction term uses `sign`; its derivative with respect to predictions is
zero almost everywhere. Its presence in the logged objective does not establish
an effective direction-training gradient.

## Preserved scheduler behavior

The implementation creates OneCycleLR with `max_lr=0.01` and
`steps_per_epoch=len(train_loader)`, but calls `scheduler.step()` once per
epoch. This existing behavior is retained for reproducibility. The `lr=0.001`
argument must not be described as a constant learning rate or a conventional
per-batch OneCycle schedule.

## Evaluation boundaries

The wrapper selects the checkpoint using validation `mse_de`. Its built-in
printed metrics are not a substitute for the later ranked-DEG benchmark
pipeline. Top20/Top100/5000 summaries require the correct ranked gene lists;
cell-distribution metrics require cell-level predictions. Do not report
condition-mean comparisons as distribution scores. The revision convention for
PCC-delta clips each condition's negative value to zero before averaging.

## Validation of this publication update

Local syntax and CLI checks cover the added source and entry point. No complete
GPU retraining is performed as part of uploading this snapshot. The prepared
data, embeddings, and matching checkpoints are required for a numerical rerun.
