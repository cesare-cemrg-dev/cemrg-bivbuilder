#!/usr/bin/env python3
"""Apply a mesh -> world transform to CARP ``.pts`` node files.

    python scripts/utilities/apply_mesh_to_world.py TRANSFORM PTS [PTS ...]

    # one subject, in place in an export folder
    python apply_mesh_to_world.py AJR5d03314_mesh_to_world.txt AJR5d03314_myo.pts

    # a whole cohort
    python apply_mesh_to_world.py TF.txt sub/*/mesh.pts

Writes ``<name>_world.pts`` beside each input and never touches the original.

WHY THIS EXISTS
    A mesh out of meshtools3d has no world frame. segsmooth mirrors two axes and
    stretches the anatomy, and the ``.inr`` format drops the origin, so the raw
    nodes sit ~100 mm from the image in a distorted frame. ``bivbuilder-anatomy
    frame`` composes the inverse into ``<id>_heart_mesh_to_world.txt``.

    Inside a project tree you do not need this script -- use
    ``bivbuilder-anatomy frame -p <id> --emit-world-pts``. This is for meshes
    handed *out* of the tree, where there is no config and no ``Subject`` to
    resolve, only the mesh and its transform sitting in a folder together.

DELIBERATELY DEPENDENCY-LIGHT
    numpy and the standard library only. No ``cemrg_bivbuilder`` import, no
    ``pycemrg`` logging setup, no ``Subject``. That is the point: this file can
    be copied next to an export and still run. It is the one place in the repo
    where not following the ``setup_logging()`` convention is the correct call.

UNITS
    Input nodes are whatever the transform's header says -- micrometres at the
    meshtools3d default ``rescaleFactor=1000``. Output is world LPS millimetres.
    For RAS (nibabel, NIfTI on disk) negate rows 0 and 1 of the matrix.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("apply_mesh_to_world")


def read_transform(path: Path) -> np.ndarray:
    """Load a 4x4 affine, rejecting anything that is not one.

    Raises:
        ValueError: If the file is not a 4x4 with a ``[0, 0, 0, 1]`` bottom row.
    """
    matrix = np.loadtxt(path, ndmin=2)
    if matrix.shape != (4, 4):
        raise ValueError(f"{path.name}: expected a 4x4 transform, got {matrix.shape}.")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError(
            f"{path.name}: bottom row is {matrix[3].tolist()}, expected "
            "[0, 0, 0, 1]. This does not look like an affine."
        )
    return matrix


def read_pts(path: Path) -> np.ndarray:
    """Load a CARP ``.pts``: a node count, then one ``x y z`` per line.

    Raises:
        ValueError: If the header is not an integer, or the body is not Nx3.
    """
    with path.open() as handle:
        header = handle.readline().strip()
        try:
            declared = int(header)
        except ValueError:
            raise ValueError(
                f"{path.name}: first line is {header!r}, expected a node count. "
                "Is this a CARP .pts?"
            ) from None
        points = np.loadtxt(handle, ndmin=2)

    if points.size and points.shape[1] != 3:
        raise ValueError(f"{path.name}: expected 3 columns, got {points.shape[1]}.")
    if len(points) != declared:
        # Not fatal -- the coordinates are still usable -- but it means the file
        # was truncated or hand-edited, and the caller should know.
        logger.warning("%s: header says %d nodes, found %d.",
                       path.name, declared, len(points))
    return points


def write_pts(path: Path, points: np.ndarray) -> None:
    """Write a CARP ``.pts``."""
    with path.open("w") as handle:
        handle.write(f"{len(points)}\n")
        np.savetxt(handle, points, fmt="%.6f")


def apply_transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``world = M[:3,:3] @ p + M[:3,3]`` for every row of ``points``."""
    return (matrix[:3, :3] @ points.T).T + matrix[:3, 3]


def convert(matrix: np.ndarray, src: Path, suffix: str,
            force: bool = False) -> Path | None:
    """Transform one ``.pts``. Returns the output path, or None if skipped."""
    dst = src.with_name(f"{src.stem}{suffix}{src.suffix}")
    if dst == src:
        raise ValueError(f"{src.name}: empty suffix would overwrite the input.")
    if dst.exists() and not force:
        logger.warning("skip %s: %s exists (use --force).", src.name, dst.name)
        return None

    points = read_pts(src)
    world = apply_transform(matrix, points)
    write_pts(dst, world)
    logger.info("%s -> %s  (%d nodes, centroid %s)",
                src.name, dst.name, len(world),
                np.array2string(world.mean(axis=0), precision=1))
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("transform", type=Path,
                        help="4x4 mesh->world matrix, e.g. <id>_mesh_to_world.txt.")
    parser.add_argument("pts", type=Path, nargs="+",
                        help="One or more CARP .pts files to transform.")
    parser.add_argument("--suffix", default="_world",
                        help="Appended to the output stem (default: %(default)s).")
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
        matrix = read_transform(args.transform)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    failures = 0
    for src in args.pts:
        try:
            convert(matrix, src, args.suffix, force=args.force)
        except (OSError, ValueError) as exc:
            logger.error("%s", exc)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
