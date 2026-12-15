# PertFuse training and evaluation

The [previous snapshot](https://github.com/AI4VirtualCell/PertFuse/tree/432e94e789dd511bbc4920dd15f9fadadb49d877)
preserves the source copied from the A100 environment on 8 December 2026.
The changes below apply to new runs. A matching state dictionary does not
establish equivalent predictions under a different attention mechanism.
Recompute performance, memory use and ablations before attributing historical
numbers to this implementation. The older demo under `models/` is unchanged.

## Check the split first

| `--split-protocol` | Training-gene fraction | Intended use |
| --- | ---: | --- |
| `manuscript` (default) | 0.75 | Methods 4.5 and Note S1 |
| `scperturbench` | 0.80 | [Public GEARS driver](https://github.com/bm2-lab/scPerturBench/blob/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Perturbation_generalization/Genetic/myGears.py#L15-L21) |

The simulation first selects training genes, then reserves validation
conditions within the training pool. The fraction applies to genes before
validation. The fraction for retaining combinations with both genes seen
remains 0.75. Seeds 1, 2 and 3 identify data splits. Keep outputs from
different protocols and seeds in separate directories.

To check a public comparison before allocating a GPU, run these commands
from the source checkout with the prepared dataset and the corresponding
[per-seed CSV](https://github.com/bm2-lab/scPerturBench/tree/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Results/Genetic_perturbation).

```bash
python scripts/train_pertfuse.py \
  --data-dir /path/to/prepared/gears_data \
  --dataset norman_scperturbench_official_hvg5000 \
  --split-protocol scperturbench --split-seed 1 --split-only \
  --output runs/norman_public_check1

python scripts/check_benchmark_split.py \
  --manifest runs/norman_public_check1/split_manifest.json \
  --csv /path/to/all_dataset_genetic_seed1.csv --dataset Norman
```

The training entry point checks partition coverage and replays the simulation
on unique condition labels to detect stale caches. The manifest records
condition membership, per-partition cell counts, SHA-256 digests of sorted
cell ID and condition pairs, and an ordered gene-symbol digest. Pass
`--reference-manifest runs/norman_public_check1/split_manifest.json` when
training on that same split. A mismatch stops training. For cross-method
checks, create a manifest from each method's actual assignments on the same
prepared dataset with `scripts.train_pertfuse.split_manifest(data)`.

The CSV check compares held-out perturbation IDs for all available methods
with Top-100 MSE rows, including Norman combinations. It cannot establish
train/validation assignments, cell identity, gene order or preprocessing.
Using the same seed alone is insufficient. A 0.75 run must be compared to
baselines run on that same 0.75 partition.

## Model and objective

- **Attention (Methods 4.3).** Each of the eight Transformer layers splits
  queries into blocks of up to 256. All queries see all keys and values.
  The single-head gene interaction block uses the same full-context
  computation. During backpropagation, activation checkpointing recomputes
  attention blocks to avoid retaining every softmax matrix. Full attention
  still requires quadratic work. The previous Transformer sliced Q, K and V
  together, restricting attention to a local block.
- **Direction (Note S14).** With `dp = prediction - control` and
  `dt = observation - control`, the penalty is
  `mean(relu(-dp * dt) / (abs(dt) + 1e-8))`. An opposite-sign prediction
  receives a corrective gradient. A zero observed delta contributes zero.
  The earlier hard sign difference had zero prediction gradient. Its logged
  value alone cannot explain an ablation effect. Use `--direction-lambda 0`
  for the ablation and 0.1 for the full model, keeping the split and other
  settings fixed.
- **Reduction.** Apply condition-specific gene masks and average data terms
  equally across perturbations. Cosine similarity uses control-relative
  deltas. Add L1 over trainable parameters once per batch. The focal exponent
  is 2. The optional key-gene term is off by default.

The optimizer uses AdamW and OneCycleLR with maximum LR 0.01 and
`steps_per_epoch=len(train_loader)`. The wrapper retains one scheduler step
per epoch. Validation Top-20 DEG MSE selects the checkpoint.

## Signed PCC-Δ (Methods 4.5 and Note S3)

For each non-control condition, subtract the same control mean from the
predicted and observed mean expression vectors and calculate Pearson's r
across matching genes. Negative values are retained. Constant profiles,
insufficient panels and undefined correlations give NaN. Aggregate over
defined conditions with equal weight and inspect the `_n_defined` counts
alongside `n_conditions`. The previous reporting convention floored negative
correlations at zero, which can change averages and rankings.

`losses/test_pcc_delta.csv` identifies single and combinatorial perturbations.
Use the `single` rows for single-perturbation summaries. The columns
`pearson_delta_de`, `pearson_delta_top100_de` and `pearson_delta` correspond
to the first 20, first 100 and all genes, respectively. DE panels use
`rank_genes_groups_cov_all` in rank order. Raw expression correlations retain
the separate names `pearson` and `pearson_de`.

## Genetic interaction scoring

`model.GI_predict([gene_a, gene_b], GI_genes_file=path)` returns continuous
scores. Pass `protocol="gears"` or `protocol="manuscript"` to include flags.
The upstream [GEARS retrieval code](https://github.com/yhr91/gears_misc/blob/f88211870dfa89c38a2eedbd69ca1abd28a25f3c/paper/fig_utils.py#L727-L757)
and the Fig. 4b criterion use opposite tails of equality of contribution.

| Protocol | Observed Epistasis label | Predicted priority |
| --- | --- | --- |
| `gears` (default for classification and retrieval) | `eq_contr < 0.28` | Lowest first |
| `manuscript` (Fig. 4b convention) | `eq_contr > 0.28` | Highest first |

The boundary itself belongs to neither group. Low values indicate asymmetric
contributions, as highlighted in the Fig. 5 landscape. The other rules are
Synergy `mag > 1.15`, Suppression `mag < 1`, Redundancy `dcor > 0.85` and
Neomorphism `corr_fit < 0.88`. These labels may overlap.

```python
from gears.gi import classify_gi, precision_at_k

# Both mappings use the same unique pair IDs and continuous score dictionaries.
labels = classify_gi(observed[pair_id], protocol="manuscript")
p10_gears = precision_at_k(predicted, observed, k=10, protocol="gears")
p10_fig4_rule = precision_at_k(predicted, observed, k=10, protocol="manuscript")
```

Rank all pairs by prediction, breaking ties in input order, and score hits
using observed values only. Report the shared pair count and protocol with
each result. Switching protocols changes the positive set and requires
recalculation. Neither mode hard-codes a figure's sample counts or scores.

## Tests

With PyTorch and the revision dependencies installed, run
`python -m unittest discover -s tests -v`. The tests use synthetic inputs and
do not require a GPU or benchmark downloads.
