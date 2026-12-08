"""Portable entry point for the PertFuse revision full-model training configuration."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Prepared GEARS data root")
    parser.add_argument("--dataset", required=True, help="Dataset subdirectory name")
    parser.add_argument("--gene-embeddings", required=True, help="Gene-order-aligned .npy")
    parser.add_argument("--kge", required=True, help="Hetionet .npz")
    parser.add_argument("--pert-embeddings", required=True, help="scGPT perturbation .npz")
    parser.add_argument("--go", required=True, help="GO graph CSV")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    # Prefer the source checkout to any separately installed cell-gears package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gears import PertData, scGEARS

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), hidden_size=64, train_gene_set_size=0.75,
                  direction_lambda=0.1, weight_decay=1e-5,
                  scheduler="OneCycleLR max_lr=0.01; step once per epoch",
                  selection="minimum validation mse_de")
    (output / "run_config.json").write_text(json.dumps(config, indent=2))

    data = PertData(args.data_dir)
    data.load(data_name=args.dataset)
    data.prepare_split(split="simulation", seed=args.split_seed,
                       train_gene_set_size=0.75)
    data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.batch_size)
    model = scGEARS(data, device=args.device, weight_bias_track=False,
                    proj_name="PertFuse", exp_name=f"{args.dataset}_split{args.split_seed}",
                    embedding_path=args.gene_embeddings, kge_path=args.kge,
                    pert_embedding_path=args.pert_embeddings, go_path=args.go,
                    prediction_output_dir=str(output / "predictions"),
                    loss_log_dir=str(output / "losses"))
    # 0.1 is the actual value in the November checkpoints, not the stale 0.001 log value.
    model.model_initialize(hidden_size=64, direction_lambda=0.1)
    model.train(epochs=args.epochs, lr=args.lr, weight_decay=1e-5)
    model.save_model(str(output / "checkpoint"))


if __name__ == "__main__":
    main()
