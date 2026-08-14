#!/usr/bin/env python3
"""Prototype: recover a Slicer-edited refined seg back onto the pipeline's
label scheme (sandbox, one-off recovery).

    python sandbox/restore_refined_labels.py -r $ROOT_DIR -p AJR5d03295
    python sandbox/restore_refined_labels.py -r $ROOT_DIR -p AJR5d03295 --dry-run

Background: manually touching up `seg_anatomy_refined` in 3D Slicer and
exporting from the Segment Editor renumbers every segment to 1..N in table
order — it does not preserve the pipeline's `labels.yaml` integers (e.g.
`RV_myo_label: 103`). Slicer also writes the export as `<name>.nrrd` next to
the original filename (so `X_anatomy_refined.nii.gz` becomes
`X_anatomy_refined.nii.gz.nrrd`) rather than overwriting it in place, and
drops a `<name>.labels.csv` alongside it with each segment's `LabelValue`.

When Slicer imports a labelmap with no colour table, it names each segment
`Segment_<original label value>` — so that CSV's Name column is exactly the
old->new correspondence we need, with no need to hardcode it. This script:

  1. Reads `<seg_anatomy_refined>.nrrd` + `<seg_anatomy_refined>.labels.csv`.
  2. Parses `Segment_<N>` names back into the old label ints.
  3. Relabels the Slicer export onto those ints (geometry is left untouched;
     only checked for a match to catch a resample).
  4. Backs up the current `seg_anatomy_refined` (the last known-good, PRE-edit
     pipeline output) and overwrites it with the corrected one.

Not wired into `pipeline/anatomy.py`: this is a one-off recovery for a manual
edit, not a repeated pipeline step (Rule of Three not met). If a segment was
renamed in Slicer (so it no longer matches `Segment_<N>`), this script cannot
infer its original value and stops with a clear error naming the row.
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

from pycemrg.core.logs import setup_logging

setup_logging()
logger = logging.getLogger("RestoreRefinedLabels")

import numpy as np
import SimpleITK as sitk
from pycemrg_image_analysis.utilities import load_image, save_image

from cemrg_bivbuilder.config import load_subject_cli
from cemrg_bivbuilder.pipeline.labels import build_report
from cemrg_bivbuilder.subject import Subject

SEGMENT_NAME_RE = re.compile(r"^Segment_(\d+)$")


def nrrd_path(subj: Subject) -> Path:
    """The Slicer export: `<seg_anatomy_refined name>.nrrd`."""
    canonical = subj.paths.seg_anatomy_refined
    return canonical.parent / f"{canonical.name}.nrrd"


def labels_csv_path(subj: Subject) -> Path:
    """Slicer's per-segment label table: `<seg_anatomy_refined name>.labels.csv`."""
    canonical = subj.paths.seg_anatomy_refined
    return canonical.parent / f"{canonical.name}.labels.csv"


def parse_slicer_label_map(csv_path: Path) -> dict[int, int]:
    """``{Slicer LabelValue: original label int}`` from a Slicer labels.csv.

    Relies on Slicer's own convention of naming an unnamed/uncoloured segment
    `Segment_<original value>` on import. Raises loudly on any row that
    doesn't match -- a renamed segment can't be recovered automatically.
    """
    mapping: dict[int, int] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            new_value = int(row["LabelValue"])
            name = row["Name"]
            match = SEGMENT_NAME_RE.match(name)
            if not match:
                raise SystemExit(
                    f"Segment '{name}' (LabelValue {new_value}) in {csv_path} "
                    "doesn't follow Slicer's 'Segment_<original value>' "
                    "naming, so its original label can't be recovered "
                    "automatically. Was it renamed in Slicer?"
                )
            mapping[new_value] = int(match.group(1))

    if len(set(mapping.values())) != len(mapping):
        raise SystemExit(f"Non-unique original values in remap: {mapping}")
    return mapping


def restore_refined_labels(subj: Subject, dry_run: bool = False,
                           force: bool = False) -> Path:
    """Relabel the Slicer export back onto the pipeline scheme, in place."""
    out = subj.paths.seg_anatomy_refined
    nrrd = nrrd_path(subj)
    csv_p = labels_csv_path(subj)

    if not nrrd.exists():
        raise FileNotFoundError(f"No Slicer export found: {nrrd}")
    if not csv_p.exists():
        raise FileNotFoundError(f"No Slicer label table found: {csv_p}")

    mapping = parse_slicer_label_map(csv_p)
    logger.info("Recovered remap (Slicer -> original): %s", mapping)

    edited = load_image(nrrd)
    if out.exists():
        original = load_image(out)
        spacing_matches = np.allclose(edited.GetSpacing(), original.GetSpacing(),
                                      atol=1e-3)
        if edited.GetSize() != original.GetSize() or not spacing_matches:
            logger.warning(
                "Geometry differs from the pre-edit output (size %s vs %s, "
                "spacing %s vs %s) -- Slicer may have resampled.",
                edited.GetSize(), original.GetSize(),
                edited.GetSpacing(), original.GetSpacing(),
            )

    array = sitk.GetArrayFromImage(edited)
    present = set(np.unique(array)) - {0}
    unmapped = present - set(mapping)
    if unmapped:
        raise SystemExit(
            f"Labels {sorted(unmapped)} appear in {nrrd.name} but have no "
            f"entry in {csv_p.name}; refusing to guess."
        )

    restored = array.copy()
    for new_value, old_value in mapping.items():
        restored[array == new_value] = old_value

    for value in sorted(mapping.values()):
        count = int((restored == value).sum())
        logger.info("  label %-4d %10d voxels", value, count)

    if dry_run:
        logger.info("--dry-run: not writing anything.")
        return out

    if out.exists():
        base = out.name[:-len(".nii.gz")] if out.name.endswith(".nii.gz") else out.stem
        backup = out.parent / f"{base}_pre_manual_edit.nii.gz"
        if backup.exists() and not force:
            logger.info("Backup already present: %s (not overwriting).",
                        backup.name)
        else:
            out.rename(backup)
            logger.info("Backed up pre-edit output to %s", backup.name)

    restored_img = sitk.GetImageFromArray(restored.astype(np.uint8))
    restored_img.CopyInformation(edited)
    save_image(restored_img, out)
    logger.info("Wrote restored labels: %s", out)

    logger.info(
        "%s",
        build_report(out, subj.paths.anatomy_config_dir / "labels.yaml"),
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-r", "--root", default=None,
                   help="Data folder to anchor on (config found inside it).")
    p.add_argument("-c", "--config", default=None, help="Explicit config path.")
    p.add_argument("-p", "--patient-id", required=True, help="Subject id.")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute and log the remap without writing anything.")
    p.add_argument("--force", action="store_true",
                   help="Overwrite an existing *_pre_manual_edit.nii.gz backup.")
    args = p.parse_args()

    subj = load_subject_cli(config_override=args.config, root=args.root,
                            patient_id=args.patient_id)
    restore_refined_labels(subj, dry_run=args.dry_run, force=args.force)


if __name__ == "__main__":
    main()
