#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Initialise config.yaml from config.example.yaml.

Run interactively (prompts for each field), or pass any/all of the
flags below to skip prompts. Existing config.yaml is preserved unless
--force is given.

Examples:
    python 0_setup_project.py                 # fully interactive
    python 0_setup_project.py -p p7           # only ask for what's missing
    python 0_setup_project.py -p p7 --data-root ./data --non-interactive
"""
import logging
import argparse
import shutil
import sys
from pathlib import Path

import yaml

from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("SetupProject")

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "config.example.yaml"
TARGET = ROOT / "config.yaml"


def _prompt(label: str, default):
    suffix = f" [{default}]" if default not in (None, "") else ""
    raw = input(f"{label}{suffix}: ").strip()
    return raw if raw else default


def _resolve(value, default, interactive: bool, label: str):
    if value is not None:
        return value
    if interactive:
        return _prompt(label, default)
    return default


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate config.yaml from the example template.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("-o", "--output", type=Path, default=TARGET,
                   help=f"Path to write (default: {TARGET.name}).")
    p.add_argument("-t", "--template", type=Path, default=TEMPLATE,
                   help=f"Template to read (default: {TEMPLATE.name}).")
    p.add_argument("-f", "--force", action="store_true",
                   help="Overwrite the output file if it exists.")
    p.add_argument("--non-interactive", action="store_true",
                   help="Do not prompt; use defaults for any missing field.")

    # Subject fields
    p.add_argument("-p", "--patient-id", default=None)
    p.add_argument("--data-root", default=None,
                   help="Directory containing <patient_id>/{cvi42wsx,mesh,...}.")
    p.add_argument("--carp-install-dir", default=None,
                   help="CARPentry install dir (must contain meshtool/meshtool).")

    # Detection knobs
    p.add_argument("--method", choices=("nsd", "fwhm"), default=None)
    p.add_argument("--n-sd", type=float, default=None)
    p.add_argument("--min-scar-size", type=int, default=None)
    p.add_argument("--fallback-method",
                   choices=("average", "nearest", "auto"), default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    interactive = not args.non_interactive

    if not args.template.exists():
        logger.info(f"Template not found: {args.template}", file=sys.stderr)
        return 1

    if args.output.exists() and not args.force:
        logger.info(f"{args.output} already exists. Re-run with --force to overwrite.",
              file=sys.stderr)
        return 1

    # Load template as the default scaffold.
    with args.template.open() as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("detection", {})

    logger.info(f"Setting up {args.output.name} from {args.template.name}.")
    if interactive:
        logger.info("Press Enter to keep the bracketed default.\n")

    cfg["patient_id"] = _resolve(
        args.patient_id, cfg.get("patient_id"), interactive, "patient_id")
    cfg["data_root"] = _resolve(
        args.data_root, cfg.get("data_root"), interactive, "data_root")
    cfg.pop("mesh_root", None)  # legacy field; mesh now collocated under subject_dir
    cfg["carp_install_dir"] = _resolve(
        args.carp_install_dir, cfg.get("carp_install_dir"),
        interactive, "carp_install_dir")

    det = cfg["detection"]
    det["method"] = _resolve(
        args.method, det.get("method", "nsd"), interactive, "detection.method")
    det["n_sd"] = _resolve(
        args.n_sd, det.get("n_sd", 3), interactive, "detection.n_sd")
    det["min_scar_size"] = _resolve(
        args.min_scar_size, det.get("min_scar_size", 5),
        interactive, "detection.min_scar_size")
    det["fallback_method"] = _resolve(
        args.fallback_method, det.get("fallback_method", "nearest"),
        interactive, "detection.fallback_method")

    # Coerce numerics that may have come back as strings from input().
    try:
        det["n_sd"] = float(det["n_sd"])
        det["min_scar_size"] = int(det["min_scar_size"])
    except (TypeError, ValueError) as e:
        logger.info(f"Invalid numeric value in detection params: {e}", file=sys.stderr)
        return 1

    with args.output.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)

    logger.info(f"\nWrote {args.output}.")
    logger.info("Next: drop your data under "
          f"{cfg['data_root']}/{cfg['patient_id']}/ and run "
          "`python 1_extract_cvi42wsx_files.py`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
