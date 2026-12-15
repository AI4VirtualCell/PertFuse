"""Train PertFuse or export and check the simulation split before training."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

SPLIT_FRACTIONS = {"manuscript": 0.75, "scperturbench": 0.8}


def _digest(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


def split_manifest(data):
    """Describe the actual assignments, including splits loaded from a GEARS cache."""
    obs = data.adata.obs
    if not obs.index.is_unique:
        raise ValueError("Cell IDs must be unique to check split membership")
    conditions = {part: sorted(map(str, data.set2conditions[part]))
                  for part in ("train", "val", "test")}
    labels = [label for group in conditions.values() for label in group]
    if (any(not group for group in conditions.values()) or len(labels) != len(set(labels))
            or set(labels) != set(obs["condition"]) or "ctrl" not in conditions["train"]):
        raise ValueError("Expected disjoint train/val/test covering all conditions, with ctrl in train")

    # A cache filename contains the requested seed and fraction, but a copied or
    # stale cache may contain another split. Replay on unique labels, without
    # modifying the dataset or the RNG state used for subsequent sampling.
    import numpy as np
    from gears.data_utils import DataSplitter

    replay = SimpleNamespace(obs=obs[["condition"]].drop_duplicates().copy())
    rng_state = np.random.get_state()
    try:
        DataSplitter(replay, split_type="simulation").split_data(
            seed=data.seed, train_gene_set_size=data.train_gene_set_size)
    finally:
        np.random.set_state(rng_state)
    for part, members in conditions.items():
        expected = replay.obs.loc[replay.obs["split"] == part, "condition"]
        if members != sorted(expected):
            raise ValueError(f"{part} membership disagrees with the requested simulation split")

    cells = {}
    for part, group in conditions.items():
        rows = obs.loc[obs["condition"].isin(group), "condition"]
        pairs = sorted((str(cell), str(label)) for cell, label in rows.items())
        cells[part] = {"count": len(pairs), "sha256": _digest(pairs)}
    genes = list(map(str, data.adata.var["gene_name"]))
    return dict(dataset=data.dataset_name, seed=data.seed,
                train_gene_set_size=data.train_gene_set_size, conditions=conditions,
                cells=cells, gene_count=len(genes), gene_order_sha256=_digest(genes))


def check_reference(manifest, reference):
    """Exact comparison with a reference generated on the same prepared dataset."""
    different = [k for k, v in manifest.items() if reference.get(k) != v]
    if different:
        raise ValueError("Split reference mismatch: " + ", ".join(different))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Prepared GEARS data root")
    parser.add_argument("--dataset", required=True, help="Dataset subdirectory name")
    parser.add_argument("--gene-embeddings", help="Gene-order-aligned .npy")
    parser.add_argument("--kge", help="Hetionet .npz")
    parser.add_argument("--pert-embeddings", help="scGPT perturbation .npz")
    parser.add_argument("--go", help="GO graph CSV")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--split-protocol", choices=SPLIT_FRACTIONS, default="manuscript",
                        help="manuscript uses 0.75, scperturbench uses 0.8")
    parser.add_argument("--split-only", action="store_true", help="Export manifest and exit")
    parser.add_argument("--reference-manifest", help="Fail before training if membership differs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--direction-lambda", type=float, choices=(0.0, 0.1), default=0.1,
                        help="Use 0 for the direction-loss ablation")
    args = parser.parse_args()
    if not args.split_only and not all((args.gene_embeddings, args.kge, args.pert_embeddings, args.go)):
        parser.error("Training requires --gene-embeddings, --kge, --pert-embeddings and --go")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gears import PertData, scGEARS

    fraction = SPLIT_FRACTIONS[args.split_protocol]
    print(f"Simulation protocol {args.split_protocol}, train gene fraction {fraction}, seed {args.split_seed}")
    data = PertData(args.data_dir)
    data.load(data_name=args.dataset)
    data.prepare_split(split="simulation", seed=args.split_seed, train_gene_set_size=fraction)
    manifest = split_manifest(data)
    if args.reference_manifest:
        check_reference(manifest, json.loads(Path(args.reference_manifest).read_text()))

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    config = dict(vars(args), hidden_size=64, train_gene_set_size=fraction,
                  direction_loss="relu_opposite_delta", weight_decay=1e-5,
                  attention="query_only_full_kv", chunk_size=256, pcc_delta="signed",
                  scheduler="OneCycleLR max_lr=0.01, step once per epoch",
                  selection="minimum validation mse_de")
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    if args.split_only:
        return

    data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.batch_size)
    model = scGEARS(data, device=args.device, weight_bias_track=False,
                    proj_name="PertFuse", exp_name=f"{args.dataset}_split{args.split_seed}",
                    embedding_path=args.gene_embeddings, kge_path=args.kge,
                    pert_embedding_path=args.pert_embeddings, go_path=args.go,
                    prediction_output_dir=str(output / "predictions"),
                    loss_log_dir=str(output / "losses"))
    model.model_initialize(hidden_size=64, direction_lambda=args.direction_lambda)
    model.train(epochs=args.epochs, lr=args.lr, weight_decay=1e-5)
    model.save_model(str(output / "checkpoint"))


if __name__ == "__main__":
    main()
