#!/usr/bin/env python3
"""Prototype: extract the myocardium submesh from the biv tet mesh (sandbox).

    python sandbox/myo_extract.py -r $ROOT_DIR -p AJR5d03297
    python sandbox/myo_extract.py -r $ROOT_DIR -p AJR5d03297 --list-tags
    python sandbox/myo_extract.py -r $ROOT_DIR -p AJR5d03297 --tags 2,4 --force

Follows sandbox/mesh_biv.py. Reads the mesh that `bivbuilder-anatomy mesh`
wrote (subj.paths.heart_mesh_base) and runs `meshtool extract mesh -tags=...`
to pull out the myocardial elements.

Unlike mesh_biv.py, the meshtool binary is NOT a flag: it comes from config
(`meshtool_dir` / `carp_install_dir`) via the shared
`pipeline.meshtool.build_meshtool_wrapper`. NB meshtool (CARP's mesh utility)
is NOT meshtools3d (the mesher that produced the input) — different binaries.

BAREBONES: the tag question below is unresolved, and nothing downstream
consumes the output yet. See the TODOs.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pycemrg.core.logs import setup_logging

setup_logging()
logger = logging.getLogger("MyoExtract")

from cemrg_bivbuilder.config import load_subject_cli
from cemrg_bivbuilder.pipeline.meshtool import build_meshtool_wrapper
from cemrg_bivbuilder.subject import Subject

# ---------------------------------------------------------------------- #
# TODO(tags) — THE open question. The mesh does NOT carry the label values
# from config/anatomy/labels.yaml (LV_myo_label: 2, RV_myo_label: 103).
# Observed on AJR5d03297, the .elem tags are a compact 1..8:
#
#     tag  1  735885 elem      tag  5   12698
#     tag  2  449009           tag  6    6835
#     tag  3  651787           tag  7    3382
#     tag  4  226664           tag  8    5334
#
# Something between `refine` and `mesh` compacts them — most likely segsmooth
# in the smooth stage (it is handed `-l <tags>` and appears to renumber), which
# is also where the documented Phase-2 relabel TODO lives. If the compaction is
# just "sorted original labels -> 1..N", then
#     1<-1 LV_BP   2<-2 LV_myo   3<-3 RV_BP   4<-103 RV_myo
#     5<-106 Ao_wall   6<-201 MV   7<-202 TV   8<-203 AV   (204 PV absent?)
# which makes the myocardium tags 2 and 4, and matches the volumes (tag 4 is a
# thinner wall than tag 2; 5-8 are valve-sized). THIS IS INFERRED, NOT VERIFIED
# — confirm before trusting it. Fixing the relabel upstream so the mesh carries
# the labels.yaml scheme would delete this whole problem.
# ---------------------------------------------------------------------- #
DEFAULT_MYO_TAGS = (2, 4)

# TODO(scope): LV myo only (tag 2), or LV+RV (2,4)? Depends what this feeds.
# Script 5 tags scar onto an LV_myo mesh, so the scar bridge probably wants LV
# alone; a biv EP model wants both. Left as a flag rather than a decision.


def myo_submesh_base(subj: Subject, name: str) -> Path:
    """<heart_mesh_dir>/<name> — CARP basename, no extension.

    Sandbox-local: unlike the mesh itself, the submesh has no SubjectPaths
    entry yet. It earns one when we know what consumes it.
    """
    return subj.paths.heart_mesh_dir / name


def extract_myo(subj: Subject, tags: tuple[int, ...], name: str,
                normalise: bool = False, force: bool = False) -> Path:
    """Run `meshtool extract mesh -tags=<tags>` on the biv mesh."""
    mesh_base = subj.paths.heart_mesh_base
    # meshtool takes the basename; the .pts is the cheapest existence proxy.
    if not mesh_base.with_suffix(".pts").exists():
        raise FileNotFoundError(
            f"No biv mesh at {mesh_base}.*. Run `bivbuilder-anatomy mesh "
            f"-r <root> -p {subj.patient_id}` first."
        )

    out_base = myo_submesh_base(subj, name)
    # extract_mesh writes .elem/.pts for carp_txt (see MeshtoolWrapper); .lon is
    # NOT in its expected-outputs list, so don't check for one here.
    if out_base.with_suffix(".pts").exists() and not force:
        logger.info("extract skip: %s.pts exists (use --force).", out_base.name)
        return out_base

    logger.info("Source mesh: %s", mesh_base)
    logger.info("Extracting tags %s -> %s", list(tags), out_base.name)

    meshtool = build_meshtool_wrapper(subj, logger)
    meshtool.extract_mesh(
        input_mesh_path=mesh_base,
        output_submesh_path=out_base,
        tags=list(tags),
        ifmt="carp_txt",
        # TODO(normalise): -norm reindexes the submesh nodes. Whether downstream
        # wants that depends on if anything needs to map submesh nodes back to
        # the parent mesh (script 5's ICP does that kind of thing).
        normalise=normalise,
    )
    logger.info("extract done: %s.{elem,pts}", out_base)

    # TODO(vtk): mesh_biv.py follows meshtools3d with a `meshtool convert` to
    # VTK for inspection. Worth doing here too? One line:
    #   meshtool.convert(out_base, out_base, ifmt="carp_txt", ofmt="vtk")
    # Left off until someone actually needs to look at it.

    # TODO(surfaces): script 5 also does `extract_surface` (LV_endo) for the
    # transmural coordinate. If this submesh is meant to replace the LV_myo
    # that script 5 pulls out of the external torso tet, that step belongs here
    # or nearby — that's the master_plan "bridge", not this script.
    return out_base


def scan_tags(subj: Subject) -> dict[int, int]:
    """Count elements per tag in the parent mesh (last column of .elem).

    A full scan of a ~70 MB text file, so it is behind --list-tags rather than
    running every time. Exists purely to answer the TODO(tags) question above.
    """
    elem_path = subj.paths.heart_mesh_base.with_suffix(".elem")
    counts: dict[int, int] = {}
    with elem_path.open() as handle:
        next(handle)  # first line is the element count, not an element
        for line in handle:
            parts = line.split()
            if parts:
                tag = int(parts[-1])
                counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items()))


def _parse_tags(raw: str) -> tuple[int, ...]:
    """'2,4' -> (2, 4)."""
    try:
        return tuple(int(t) for t in raw.split(",") if t.strip())
    except ValueError as exc:
        raise SystemExit(f"--tags expects comma-separated ints, got: {raw!r}") from exc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-r", "--root", default=None,
                   help="Data folder to anchor on (config found inside it).")
    p.add_argument("-c", "--config", default=None, help="Explicit config path.")
    p.add_argument("-p", "--patient-id", required=True, help="Subject id.")
    p.add_argument("--tags", default=",".join(str(t) for t in DEFAULT_MYO_TAGS),
                   help="Comma-separated element tags to extract "
                        "(default: %(default)s — INFERRED, see TODO(tags)).")
    p.add_argument("--name", default=None,
                   help="Submesh basename (default: <id>_myo).")
    p.add_argument("--normalise", action="store_true",
                   help="Pass -norm to meshtool (reindex submesh nodes).")
    p.add_argument("--list-tags", action="store_true",
                   help="Print element counts per tag in the parent mesh and exit.")
    p.add_argument("--force", action="store_true",
                   help="Re-run despite an existing submesh.")
    args = p.parse_args()

    subj = load_subject_cli(config_override=args.config, root=args.root,
                            patient_id=args.patient_id)

    if args.list_tags:
        for tag, count in scan_tags(subj).items():
            logger.info("tag %3d  %9d elements", tag, count)
        return

    extract_myo(
        subj,
        tags=_parse_tags(args.tags),
        name=args.name or f"{subj.patient_id}_myo",
        normalise=args.normalise,
        force=args.force,
    )


if __name__ == "__main__":
    main()
