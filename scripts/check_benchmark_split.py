"""Compare held-out perturbation labels with a scPerturBench per-seed CSV.

The public scores cannot establish train/validation membership, cell IDs or HVGs.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def condition(label):
    """Map GEARS singles and unordered pairs to the benchmark label format."""
    if not isinstance(label, str):
        raise ValueError(f"Invalid test condition {label!r}")
    parts = [part.strip() for part in label.split("+")]
    genes = [gene for gene in parts if gene != "ctrl"]
    if not genes or not all(genes) or len(parts) > 2 or genes == ["control"]:
        raise ValueError(f"Invalid test condition {label!r}")
    return "+".join(sorted(genes))


def check_split(manifest, reference, dataset):
    if manifest["train_gene_set_size"] != 0.8:
        raise ValueError("Official scPerturBench comparisons require train_gene_set_size=0.8")
    seed = manifest["seed"]
    labels = manifest["conditions"]["test"]
    if not isinstance(labels, list) or not labels:
        raise ValueError("Expected a non-empty test condition list")
    observed = {condition(label) for label in labels}
    if len(observed) != len(labels):
        raise ValueError("Duplicate test conditions in the manifest")

    methods = defaultdict(set)
    with reference.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if (row["DataSet"] != dataset or row["seed"] != str(seed)
                    or row["metric"] != "mse" or row["DEG"] != "100"):
                continue
            method = row["method"]
            label = condition(row["perturb"])
            if not method or label in methods[method]:
                raise ValueError(f"Missing method or duplicate row for {method!r}, {label!r}")
            methods[method].add(label)
    if "GEARS" not in methods:
        raise ValueError(f"No GEARS Top-100 MSE rows for {dataset}, seed {seed}")

    errors = []
    for method, expected in sorted(methods.items()):
        if observed != expected:
            errors.append(f"{method}: missing from PertFuse {sorted(expected - observed)[:5]}, "
                          f"extra in PertFuse {sorted(observed - expected)[:5]}")
    if errors:
        raise ValueError("Test condition mismatch (up to five examples each)\n" + "\n".join(errors))
    return (f"{manifest['dataset']} vs {dataset}, seed {seed}: {len(observed)} test conditions "
            f"match {len(methods)} methods. Train/validation sets, cells and HVGs were not checked.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="PertFuse split_manifest.json")
    parser.add_argument("--csv", type=Path, required=True, help="all_dataset_genetic_seedN.csv")
    parser.add_argument("--dataset", required=True, help="Exact DataSet value in the CSV")
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(check_split(manifest, args.csv, args.dataset))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
