"""`smauglab_xtiny`: derive an XTinyU-Net configuration for an nnU-Net dataset.

    smauglab_xtiny derive -d 804 -c 3d_fullres     write the candidates into the plans,
                                                   score them, choose one
    smauglab_xtiny select scores.csv -c 3d_fullres choose again from a scores CSV

`derive` adds ``<configuration>_xtiny<c>`` entries to ``$nnUNet_preprocessed/<dataset>/<plans>.json``
(existing configurations are untouched) and writes the scores to
``<out_dir>/<dataset>_<configuration>_xtiny_K<n>_seed<seed>.csv``. Train the chosen one
like any other configuration, e.g. with the SmaugLab trainer:

    nnUNetv2_train 804 3d_fullres_xtiny10 0 -p nnUNetPlans -tr nnUNetTrainerDAExtGPU

`derive` needs the `nnunetv2` extra and a dataset preprocessed for the base configuration;
`select` needs neither.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from smauglab.xtiny.selection import Selection, select, select_from_rows

COLUMNS = ("cfg", "params", "jacobian")


def _num_samples(value: str) -> int | None:
    if value == "all":
        return None
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("--num_samples takes a positive integer or 'all'")
    return number


def report(selection: Selection) -> str:
    """The table the choice was made from, and the choice."""
    lines = [f"{'candidate':<32} {'params':>12} {'S':>12} {'S~':>7} {'d':>7} {'TVpost-TVpre':>13}"]
    for i, config in enumerate(selection.configs):
        step = f"{selection.steps[i]:7.4f}" if i < len(selection.steps) else " " * 7
        split = f"{selection.objective[i]:13.4f}" if i in selection.objective else ""
        mark = "  <-" if i == selection.k else ""
        lines.append(
            f"{config:<32} {selection.params[i]:>12,} {selection.scores[i]:12.5g} {selection.normalized[i]:7.4f} {step} {split}{mark}".rstrip()
        )
    lines.append(f"XTinyU-Net: {selection.chosen} ({selection.params[selection.k]:,} parameters)")
    return "\n".join(lines)


def cmd_derive(args) -> int:
    import torch
    from batchgenerators.utilities.file_and_folder_operations import join, load_json, save_json
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

    from smauglab.xtiny.family import add_candidates
    from smauglab.xtiny.nnunet import CandidateScorer

    if nnUNet_preprocessed is None:
        print("nnUNet_preprocessed is not set", file=sys.stderr)
        return 2
    dataset_name = maybe_convert_to_dataset_name(args.dataset)
    plans_path = join(nnUNet_preprocessed, dataset_name, f"{args.plans}.json")
    plans = load_json(plans_path)
    candidates = add_candidates(plans, args.configuration)
    save_json(plans, plans_path, sort_keys=False)
    print(f"wrote {len(candidates)} candidates into {plans_path}: {', '.join(candidates)}")

    scorer = CandidateScorer(
        dataset_name,
        plans_identifier=args.plans,
        trainer_name=args.trainer,
        num_samples=args.num_samples,
        seed=args.seed,
        device=torch.device(args.device),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k = "all" if args.num_samples is None else args.num_samples
    scores_path = out_dir / f"{dataset_name}_{args.configuration}_xtiny_K{k}_seed{args.seed}.csv"

    scores = []
    with scores_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for config in candidates:
            score = scorer.score(config)
            scores.append(score)
            writer.writerow([score.config, score.params, score.jacobian])
            handle.flush()
            print(f"{score.config}: {score.params:,} parameters, S = {score.jacobian:.6g} over {score.cases} cases")
    print(f"wrote {scores_path}")

    selection = select([s.config for s in scores], [s.params for s in scores], [s.jacobian for s in scores])
    print(report(selection))
    print(f"Train with: nnUNetv2_train {dataset_name} {selection.chosen} 0 -p {args.plans} -tr nnUNetTrainerDAExtGPU")
    return 0


def cmd_select(args) -> int:
    with Path(args.scores).open(newline="") as handle:
        selection = select_from_rows(csv.DictReader(handle), args.configuration)
    print(report(selection))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smauglab_xtiny", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("derive", help="write the candidates into the plans, score them, choose one")
    p.add_argument("-d", "--dataset", required=True, help="dataset id or name")
    p.add_argument("-c", "--configuration", default="2d", help="base configuration to narrow (default: 2d, as in the paper)")
    p.add_argument("-p", "--plans", default="nnUNetPlans")
    p.add_argument("-tr", "--trainer", default="nnUNetTrainer", help="trainer that builds the candidates")
    p.add_argument("--num_samples", type=_num_samples, default=None, help="training cases scored per candidate (default: all)")
    p.add_argument("--seed", type=int, default=369)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("-o", "--out_dir", default=".", help="where the scores CSV goes")
    p.set_defaults(func=cmd_derive)

    p = sub.add_parser("select", help="choose again from a scores CSV (cfg, params, jacobian columns)")
    p.add_argument("scores")
    p.add_argument("-c", "--configuration", default="2d", help="base configuration the candidates were derived from")
    p.set_defaults(func=cmd_select)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
