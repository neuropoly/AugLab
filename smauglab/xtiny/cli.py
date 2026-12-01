"""`smauglab_xtiny`: derive an XTinyU-Net configuration for an nnU-Net dataset.

    smauglab_xtiny derive -d 804 -c 3d_fullres     search the caps and choose one, with the
                                                   settings of an XTinyU-Net config
    smauglab_xtiny select scores.csv -c 3d_fullres choose again from a sweep's scores CSV

`derive` takes its settings from ``--config`` (default: the shipped paper config). It writes
the record a training with that config reads (see `smauglab.xtiny.record`), or reports the
one already there. It also adds the scored candidates, and the chosen one, as
``<configuration>_xtiny<c>`` entries to ``$nnUNet_preprocessed/<dataset>/<plans>.json``
(existing configurations are untouched), and writes the scores to
``<out_dir>/<dataset>__<plans>__<configuration>__<record key>.csv``. A config with
``augmented_draws`` draws from ``--params``, which defaults to the augmentation config a
training would use (``SMAUGLAB_PARAMS_JSON``, else the packaged default). Train the chosen
network either way:

    SMAUGLAB_XTINY_JSON=xtiny.json nnUNetv2_train 804 3d_fullres 0 -p nnUNetPlans -tr nnUNetTrainerDAExtGPU
    nnUNetv2_train 804 3d_fullres_xtiny10 0 -p nnUNetPlans -tr nnUNetTrainerDAExtGPU

`derive` needs the `nnunetv2` extra and a dataset preprocessed for the base configuration;
`select` needs neither.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from smauglab.xtiny.config import paper_config_path
from smauglab.xtiny.selection import PAPER_OFFSET, PAPER_WINDOW, report, select_from_rows

COLUMNS = ("cfg", "params", "jacobian", "jacobian_raw", "jacobian_augmented")


def cmd_derive(args) -> int:
    import torch
    from batchgenerators.utilities.file_and_folder_operations import join, load_json, save_json
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

    from smauglab.config import load_config
    from smauglab.trainers.nnUNetTrainerDAExt import resolve_config_path
    from smauglab.xtiny.config import XTINY_ENV, load_xtiny_config
    from smauglab.xtiny.family import add_candidates
    from smauglab.xtiny.nnunet import derive_or_read
    from smauglab.xtiny.record import record_key

    if nnUNet_preprocessed is None:
        print("nnUNet_preprocessed is not set", file=sys.stderr)
        return 2
    config = load_xtiny_config(args.config)
    augmentation = None
    if config.augmented_draws:
        augmentation = args.params or resolve_config_path()
        print(f"augmented inputs: {config.augmented_draws} draw(s) per case from {augmentation}")
    dataset_name = maybe_convert_to_dataset_name(args.dataset)
    plans_path = join(nnUNet_preprocessed, dataset_name, f"{args.plans}.json")
    plans = load_json(plans_path)
    dataset_json = load_json(join(nnUNet_preprocessed, dataset_name, "dataset.json"))
    record, record_file, derived = derive_or_read(config, plans, args.configuration, dataset_json, torch.device(args.device), augmentation)
    print(f"{'wrote' if derived else 'already derived, reusing'} {record_file}")
    candidates = record["candidates"]
    if not derived:
        print(
            f"{record['search']['kind']}: {len(candidates)} candidates scored, chosen {record['chosen']} (boundary cap {record['boundary_cap']})"
        )

    names = add_candidates(plans, args.configuration, sorted({c["cap"] for c in candidates} | {record["chosen_cap"]}, reverse=True))
    save_json(plans, plans_path, sort_keys=False)
    print(f"wrote {len(names)} candidates into {plans_path}: {', '.join(names)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = load_config(augmentation).payload if augmentation is not None else None
    key = record_key(config, plans, args.configuration, payload)
    scores_path = out_dir / f"{dataset_name}__{args.plans}__{args.configuration}__{key}.csv"
    with scores_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows([c["config"], c["params"], c["jacobian"], c["jacobian_raw"], c["jacobian_augmented"]] for c in candidates)
    print(f"wrote {scores_path}")
    print(
        "Train with:\n"
        f"  {XTINY_ENV}={Path(args.config).resolve()} nnUNetv2_train {dataset_name} {args.configuration} 0 -p {args.plans} -tr nnUNetTrainerDAExtGPU"
    )
    return 0


def cmd_select(args) -> int:
    with Path(args.scores).open(newline="") as handle:
        selection = select_from_rows(csv.DictReader(handle), args.configuration, args.split_window, args.safety_offset)
    print(report(selection))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smauglab_xtiny", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("derive", help="search the caps and choose one, or report the existing choice")
    p.add_argument("-d", "--dataset", required=True, help="dataset id or name")
    p.add_argument("-c", "--configuration", default="2d", help="base configuration to narrow (default: 2d, as in the paper)")
    p.add_argument("-p", "--plans", default="nnUNetPlans")
    p.add_argument("--config", default=str(paper_config_path()), help="XTinyU-Net config (default: the shipped paper config)")
    p.add_argument(
        "--params",
        default=None,
        help="augmentation config the augmented inputs are drawn from, if the XTinyU-Net config asks for any "
        "(default: SMAUGLAB_PARAMS_JSON, else the packaged default, as for training)",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("-o", "--out_dir", default=".", help="where the scores CSV goes")
    p.set_defaults(func=cmd_derive)

    p = sub.add_parser("select", help="choose again from a sweep's scores CSV (cfg, params, jacobian columns)")
    p.add_argument("scores")
    p.add_argument("-c", "--configuration", default="2d", help="base configuration the candidates were derived from")
    p.add_argument("--split_window", type=int, default=PAPER_WINDOW, help=f"minimum steps per window (default: {PAPER_WINDOW}, the paper)")
    p.add_argument("--safety_offset", type=int, default=PAPER_OFFSET, help=f"rungs above the boundary (default: {PAPER_OFFSET}, the paper)")
    p.set_defaults(func=cmd_select)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
