#!/usr/bin/env python3
"""Zero a cardioscar scar field outside the LV myocardium.

    python scripts/utilities/zero_scar_outside_lv.py --input AJR5d03314_myo_scar_lge_masked.vtk
    python scripts/utilities/zero_scar_outside_lv.py --input scar.vtk --output scar_lvfield.vtk

Writes ``<input>_lvfield.vtk`` beside the input unless ``--output`` says
otherwise, and never modifies the input.

NAME
    ``_lvfield``, not the old ``_lvonly``. The mesh is NOT LV-only: every cell
    survives and the output still carries elemTag 1 and 2. Only the scalar
    *fields* are restricted to the LV, which is what the name now says.

WHY
    ``cardioscar apply`` writes its fields on every node of the biventricular
    myocardium model. VentriScar labels the LV only, so every value on the RV
    is extrapolated from nothing. This sets those nodes to zero.

THE RULE
    A node keeps its value if any element that touches it carries the LV tag.
    Everything else goes to zero. The fields are per node and the tag is per
    element, so the tag is spread to nodes first.

WHICH FIELDS
    By default, EVERY float point array on the mesh, discovered at run time.
    The previous hard-coded ``("scar_probability", "scar_uncertainty")`` left
    cardioscar 0.3.0's ``raw_lge`` -- the primary field -- un-zeroed outside the
    LV, and appending one name would only have deferred the same bug to 0.4.0.
    Integer arrays and ``vtkOriginalPointIds`` are skipped: they are identifiers,
    not fields, and zeroing one corrupts it silently. ``--arrays`` narrows the
    set explicitly when that is what you want.

TAGS
    Default ``--lv-tag 1``. The myocardium model has its own project-wide target
    registry (``config/anatomy/model_labels.yaml``: ``LV_myo: 1, RV_myo: 2``),
    so the tag is 1 whichever scheme the parent heart mesh arrived in. Read the
    tags off a mesh with ``--list-tags``.

DELIBERATELY DEPENDENCY-LIGHT
    pyvista, numpy and the standard library only. It runs in the cemrg-bivbuilder,
    imatools-dev and cardioscar environments without a switch.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

logger = logging.getLogger("zero_scar_outside_lv")

# Point arrays that are identifiers rather than fields. extract_cells adds
# vtkOriginalPointIds while the LV mask is built, and it is float-typed on some
# VTK builds, so the dtype check alone would not catch it.
NON_FIELD_ARRAYS = frozenset({"vtkOriginalPointIds", "vtkOriginalCellIds"})
DEFAULT_TAG_ARRAY = "elemTag"


def default_output(src: Path) -> Path:
    """``<stem>_lvfield<ext>`` beside the input."""
    return src.with_name(f"{src.stem}_lvfield{src.suffix}")


def zeroable_arrays(mesh: pv.DataSet) -> list[str]:
    """Every point array that is a scalar field, discovered at run time.

    See "WHICH FIELDS" above for why this is discovered rather than listed.
    """
    out = []
    for name in mesh.point_data.keys():
        if name in NON_FIELD_ARRAYS:
            continue
        if np.asarray(mesh.point_data[name]).dtype.kind != "f":
            logger.debug("skip %s: not a float array.", name)
            continue
        out.append(name)
    return out


def read_tags(mesh: pv.DataSet, tag_array: str) -> np.ndarray:
    """Return the per-element tags.

    Raises:
        KeyError: If the mesh carries no such cell array.
    """
    if tag_array not in mesh.cell_data:
        raise KeyError(
            f"no cell array {tag_array!r}; found {list(mesh.cell_data.keys())}. "
            "meshtool convert writes 'elemTag'; use --tag-array for another name."
        )
    return np.asarray(mesh.cell_data[tag_array])


def lv_point_mask(mesh: pv.DataSet, tags: np.ndarray, lv_tag: int) -> np.ndarray:
    """Boolean over nodes: True where an element with ``lv_tag`` touches the node.

    Raises:
        ValueError: If no element carries ``lv_tag``.
    """
    lv_cells = np.flatnonzero(tags == lv_tag)
    if lv_cells.size == 0:
        raise ValueError(
            f"no element carries tag {lv_tag}; the mesh has "
            f"{sorted(np.unique(tags).tolist())}. Check --lv-tag."
        )

    # extract_cells carries the original node ids through, which is the
    # element -> node spread the rule needs.
    subset = mesh.extract_cells(lv_cells)
    original = np.asarray(subset.point_data["vtkOriginalPointIds"])

    mask = np.zeros(mesh.n_points, dtype=bool)
    mask[original] = True
    return mask


def zero_outside(mesh: pv.DataSet, keep: np.ndarray, arrays: list[str]) -> list[str]:
    """Zero each named point array where ``keep`` is False. Returns those changed."""
    changed = []
    for name in arrays:
        if name not in mesh.point_data:
            logger.warning("skip %s: not a point array on this mesh.", name)
            continue
        values = np.asarray(mesh.point_data[name]).copy()
        before = float(values[~keep].sum())
        values[~keep] = 0.0
        mesh.point_data[name] = values
        logger.info(
            "  %-20s zeroed %d/%d nodes (sum outside LV was %.4g)",
            name, int((~keep).sum()), mesh.n_points, before,
        )
        changed.append(name)
    return changed


def process(src: Path, dst: Path, lv_tag: int, arrays: list[str] | None,
            tag_array: str, force: bool = False) -> Path:
    """Post-process one cardioscar mesh. Returns the output path.

    ``arrays=None`` means "every scalar field on the mesh", which is the
    default and the safe answer; pass a list only to narrow it deliberately.

    Raises:
        ValueError: If the output would overwrite the input, or no array changed.
        FileExistsError: If the output exists and ``force`` is not set.
        FileNotFoundError: If the input does not exist.
    """
    if not src.exists():
        raise FileNotFoundError(f"{src}: not found.")
    if dst.resolve() == src.resolve():
        raise ValueError(f"{src.name}: refusing to overwrite the input.")
    if dst.exists() and not force:
        raise FileExistsError(f"{dst.name}: exists (use --force to overwrite).")

    mesh = pv.read(src)
    tags = read_tags(mesh, tag_array)
    keep = lv_point_mask(mesh, tags, lv_tag)

    logger.info(
        "%s: %d nodes, %d elements, tags %s",
        src.name, mesh.n_points, mesh.n_cells,
        sorted(np.unique(tags).tolist()),
    )
    logger.info("  LV tag %d touches %d/%d nodes (%.1f%%)",
                lv_tag, int(keep.sum()), mesh.n_points,
                100.0 * keep.sum() / mesh.n_points)

    wanted = arrays if arrays is not None else zeroable_arrays(mesh)
    if not wanted:
        raise ValueError(
            f"{src.name}: no scalar field to zero. Found "
            f"{list(mesh.point_data.keys())}."
        )
    logger.info("  zeroing %d field(s): %s", len(wanted), ", ".join(wanted))

    changed = zero_outside(mesh, keep, wanted)
    if not changed:
        raise ValueError(
            f"{src.name}: none of {wanted} is a point array; nothing to do. "
            f"Found {list(mesh.point_data.keys())}."
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    mesh.save(dst)
    logger.info("%s -> %s  (%s)", src.name, dst.name, ", ".join(changed))
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="cardioscar output mesh (VTK).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output path (default: <input>_lvfield.vtk).")
    parser.add_argument("--lv-tag", type=int, default=1,
                        help="Element tag that means LV myocardium "
                             "(default: %(default)s).")
    parser.add_argument("--arrays", nargs="+", default=None,
                        help="Narrow to these point arrays (default: every "
                             "scalar field on the mesh).")
    parser.add_argument("--tag-array", default=DEFAULT_TAG_ARRAY,
                        help="Cell array holding the tags (default: %(default)s).")
    parser.add_argument("--list-tags", action="store_true",
                        help="Print the mesh's tags and arrays, then exit.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing output.")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Only report warnings and errors.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s] %(message)s",
    )

    try:
        if args.list_tags:
            mesh = pv.read(args.input)
            tags = read_tags(mesh, args.tag_array)
            counts = {int(t): int((tags == t).sum())
                      for t in np.unique(tags)}
            logger.info("%s: %d nodes, %d elements",
                        args.input.name, mesh.n_points, mesh.n_cells)
            logger.info("  tags (elements each): %s", counts)
            logger.info("  point arrays: %s", list(mesh.point_data.keys()))
            logger.info("  cell arrays:  %s", list(mesh.cell_data.keys()))
            return 0

        dst = args.output or default_output(args.input)
        process(args.input, dst, args.lv_tag, args.arrays,
                args.tag_array, force=args.force)
    except (OSError, ValueError, KeyError) as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
