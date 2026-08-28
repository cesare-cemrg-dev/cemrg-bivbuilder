#!/usr/bin/env python3
"""Reverse a NIfTI's voxel content along one axis, keeping the affine unchanged.

    python scripts/utilities/flip_slice_axis.py --input LGE.nii.gz
    python scripts/utilities/flip_slice_axis.py --input LGE.nii.gz --output fixed.nii.gz

Writes ``<input>_flip<axis>.nii.gz`` beside the input unless ``--output`` says
otherwise, and never modifies the input.

    For subjects you have not segmented yet you do not need this script, instead
    set ``flip_lge: true`` (or ``flip_sax``) and let the arm write the flipped
    copy. This is for repairing subjects processed before that flag existed.

AXIS
    Default 2, the through-plane slice axis of every SAX and LGE stack in this
    cohort (in-plane 0.55-1.56 mm against 8-12 mm through-plane). Two subjects
    carry a trailing singleton dimension, shape ``(512, 512, 11, 1)``; axis 2 is
    still the right one, and ``--axis 3`` would reverse a length-1 axis and
    report success having changed nothing.

GEOMETRY
    The affine is left untouched on purpose: this corrects content to match
    geometry, not the reverse. Flipping twice returns the original, so a second
    run is not a repair -- it undoes the first.

BACKFILL
    An LGE volume and its segmentation are one pair and must be flipped
    together. Move the delivered files aside first, so the canonical names keep
    holding the corrected frame and ``flip_lge`` stays ``false`` for subjects
    already on disk:

        for d in <data_root>/*/lge; do
            id=$(basename "$(dirname "$d")")
            for f in "${id}_lge" "${id}_lge_seg"; do
                src="$d/$f.nii.gz"; kept="$d/${f}_asdelivered.nii.gz"
                [ -f "$src" ] && [ ! -f "$kept" ] || continue  # absent, or done
                mv "$src" "$kept"
                python scripts/utilities/flip_slice_axis.py \
                    --input "$kept" --output "$src"
            done
        done

    The ``_asdelivered`` copy is both the provenance record and the guard: its
    presence is what stops a second pass flipping the subject back. The loop
    repairs every subject the glob reaches, segmented or not; narrow it if you
    would rather leave the un-segmented drops alone and set ``flip_lge`` on
    those instead.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from cemrg_bivbuilder.core import flip_content
from cemrg_bivbuilder.io import load_nib_image, save_nib_image

logger = logging.getLogger("flip_slice_axis")


def strip_nii_suffix(name: str) -> tuple[str, str]:
    """Split a NIfTI filename into stem and extension, ``.nii.gz`` included."""
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)], ext
    return name, ""


def default_output(src: Path, axis: int) -> Path:
    """``<stem>_flip<axis><ext>`` beside the input."""
    stem, ext = strip_nii_suffix(src.name)
    return src.with_name(f"{stem}_flip{axis}{ext}")


def flip_file(src: Path, dst: Path, axis: int, force: bool = False) -> Path:
    """Flip one NIfTI. Returns the output path.

    Raises:
        ValueError: If the output would overwrite the input.
        FileExistsError: If the output exists and ``force`` is not set.
        FileNotFoundError: If the input does not exist.
    """
    if not src.exists():
        raise FileNotFoundError(f"{src}: not found.")
    if dst.resolve() == src.resolve():
        raise ValueError(f"{src.name}: refusing to overwrite the input.")
    if dst.exists() and not force:
        raise FileExistsError(f"{dst.name}: exists (use --force to overwrite).")

    img = load_nib_image(src)
    save_nib_image(flip_content(img, axis=axis), dst, force=force)
    logger.info(
        "%s -> %s  (axis %d of %s, dtype %s, affine unchanged)",
        src.name, dst.name, axis, img.shape, img.get_data_dtype(),
    )
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="NIfTI to flip.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: <input>_flip<axis>.nii.gz).",
    )
    parser.add_argument(
        "--axis",
        type=int,
        default=2,
        help="Voxel axis to reverse (default: %(default)s, the slice axis).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite an existing output."
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Only report warnings and errors."
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s] %(message)s",
    )

    dst = args.output or default_output(args.input, args.axis)
    try:
        flip_file(args.input, dst, args.axis, force=args.force)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
