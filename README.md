# PertFuse (formerly scPert)

PertFuse predicts single-cell responses to genetic perturbations by combining
expression with scGPT representations and Hetionet knowledge graph embeddings.
The repository and model are now named **PertFuse**. The former repository
address was `AI4VirtualCell/scPert`.

![PertFuse model architecture](./img/ModelArchitecture.png)

## Current revision code

The current implementation updates the [December source snapshot](https://github.com/AI4VirtualCell/PertFuse/tree/432e94e789dd511bbc4920dd15f9fadadb49d877).
It uses full-context attention, a differentiable direction penalty, and signed
PCC-Δ. These changes affect predictions and scores. Historical checkpoints
and reported benchmark values require separate validation.

PertFuse uses `gears.scgears.scGEARS`,
`gears/scmodel.py`, and `gears/scutils.py`. The internal class/package names are
retained for checkpoint compatibility. `gears.GEARS` is the separate GEARS model.

The older `models/`, `scripts/train.py`, and `scripts/infer.py` remain available
for historical use; they are not the current revision training entry point.
See [the original usage notes](docs/legacy-scPert-README.md).

## Environment

The revision runs used Python 3.10.20, PyTorch 2.0.0 with CUDA 11.7, and
PyTorch Geometric 2.5.1. In a separate environment, install the PyTorch build
appropriate for your system, then run:

```bash
pip install -r requirements-revision.txt
```

Use this source checkout for the revision model. The historical `pip install
scpert` instructions do not establish that the installed package matches this
revision. The original `environment.yml` and `requirements.txt` describe the
older release and are retained unchanged.

## Training

Run from the repository root:

```bash
python scripts/train_pertfuse.py \
  --data-dir /path/to/prepared/gears_data \
  --dataset norman_scperturbench_official_hvg5000 \
  --gene-embeddings /path/to/aligned/gene_embeddings.npy \
  --kge /path/to/gene_2_kge_comgcn_final_common.npz \
  --pert-embeddings /path/to/gene_embeddingss_full_common.npz \
  --go /path/to/go_essential_all.csv \
  --output runs/norman_split1 \
  --split-protocol manuscript --split-seed 1 --device cuda:0
```

Supply prepared data under `<data-dir>/<dataset>/`, including
`perturb_processed.h5ad` and the matching preprocessing/graph/split assets.
The data root must contain `gene2go_all.pkl`, or the loader downloads it from
its configured Dataverse source. Dataset downloads are disabled in this
revision loader. The gene embedding rows must match the processed gene order;
legacy embeddings must not be substituted without checking their alignment.

The four revision datasets are Norman, Adamson, Replogle K562 essential, and
Replogle RPE1 essential. Each needs its own prepared data and aligned gene
embedding file. `--dataset` is the actual prepared directory name, not a
fixed alias.

Default training settings are 20 epochs, batch size 32,
hidden size 64, simulation split with training-gene fraction 0.75, and
learning-rate argument 0.001. Use `--split-seed 1`, `2`, or `3` for the three
split identifiers; these are not three independently varied model RNG seeds.
The script writes `run_config.json`, `split_manifest.json`, loss diagnostics,
signed per-condition `losses/test_pcc_delta.csv`, and
`checkpoint/{config.pkl,model.pt}` to a new output directory.

**Benchmark comparisons.** The manuscript uses 0.75. The public scPerturBench
GEARS driver uses 0.8. Use `--split-protocol scperturbench` for the latter
and check the actual test conditions before comparing methods. For an exact
comparison of prepared splits, pass `--reference-manifest` from the reference
run. See [split checks and evaluation conventions](docs/revision-implementation.md)
for commands, the two Epistasis definitions, and the scope of each check.

## Reproduction notes

Read [revision implementation notes](docs/revision-implementation.md) before
interpreting the training configuration or built-in metric output. This code
update includes no new benchmark results or claims of numerical rerun parity.
Prepared datasets, external representations, and trained checkpoints are
separate assets and are not added by this update.

## Attribution and citation

The data pipeline and supporting components build on
[GEARS](https://github.com/snap-stanford/GEARS); external representations use
[scGPT](https://github.com/bowang-lab/scGPT) and
[Hetionet](https://het.io/). Please cite the relevant upstream work when using
these components. The PertFuse manuscript is under revision.
