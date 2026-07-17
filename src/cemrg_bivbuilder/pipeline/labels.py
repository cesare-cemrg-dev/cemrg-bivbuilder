"""Label introspection — "what does the system assume vs what do I have".

The friction with the pycemrg label machinery is that the *assumed* scheme (the
label registries in the anatomy config bundle) and the *actual* labels in a
segmentation live in different places, and mismatches are discovered late (or
silently). This module surfaces both from the terminal so you can make them
match without opening an image viewer.

- ``label_inventory``  — the actual labels + voxel counts in an image.
- ``expected_scheme``  — the name->value scheme a config registry declares.
- ``build_report``     — a side-by-side text report with the mismatch called out.

Pure data + formatting; no CLI concerns. Reused by ``refine`` (when built) as
its pre-run guard.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import nibabel as nib
import yaml


def resolve_label_registry(subj) -> Path | None:
    """Which CardioForm source registry applies to this subject.

    Per-subject override wins over the project default — CardioForm can emit
    different integers per subject (labels missing, or e.g. LV_myo/LV_bp
    swapped), and a shared registry cannot express that. Returns None when
    neither exists.
    """
    if subj.paths.anatomy_labels_subject.exists():
        return subj.paths.anatomy_labels_subject
    if subj.paths.anatomy_labels_project.exists():
        return subj.paths.anatomy_labels_project
    return None


def label_inventory(image_path: Path | str) -> dict[int, int]:
    """Return ``{label_value: voxel_count}`` for an integer-labelled NIfTI.

    Uses ``asanyarray(dataobj)`` to keep the on-disk integer dtype (``get_fdata``
    would cast to float and blur the labels).
    """
    img = nib.load(Path(image_path).expanduser().resolve())
    data = np.asanyarray(img.dataobj)
    values, counts = np.unique(data, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def expected_scheme(yaml_path: Path | str) -> dict[str, int]:
    """Read a label registry YAML into ``{name: value}``.

    Accepts both a ``labels:``-nested mapping and a flat top-level
    ``name: value`` mapping (the two shapes the pycemrg registries use), so it
    works for both ``anatomy_labels.yaml`` and the scaffolded ``labels.yaml``.
    """
    raw = yaml.safe_load(Path(yaml_path).expanduser().read_text()) or {}
    if isinstance(raw.get("labels"), dict):
        raw = raw["labels"]
    return {str(k): int(v) for k, v in raw.items() if isinstance(v, int)}


def build_report(image_path: Path | str,
                 expected_yaml: Path | str | None = None) -> str:
    """Format the actual inventory, the assumed scheme, and their mismatch."""
    image_path = Path(image_path)
    lines: list[str] = []

    if not image_path.exists():
        lines.append(f"image: {image_path}  [MISSING]")
        actual: dict[int, int] = {}
    else:
        actual = label_inventory(image_path)
        lines.append(f"image: {image_path}")
        lines.append("  actual labels (value: voxels):")
        for value, count in sorted(actual.items()):
            lines.append(f"    {value:>4}: {count:,}")

    if expected_yaml is None:
        return "\n".join(lines)

    expected_yaml = Path(expected_yaml)
    lines.append("")
    if not expected_yaml.exists():
        lines.append(f"expected scheme: {expected_yaml}  [MISSING]")
        return "\n".join(lines)

    scheme = expected_scheme(expected_yaml)
    lines.append(f"expected scheme: {expected_yaml}")
    lines.append("  assumed labels (name: value):")
    present = set(actual)
    for name, value in sorted(scheme.items(), key=lambda kv: kv[1]):
        mark = "OK" if value in present else "absent from image"
        lines.append(f"    {value:>4} {name:<20} [{mark}]")

    unmapped = present - set(scheme.values())
    if unmapped:
        lines.append("  in image but not in scheme: "
                     + ", ".join(str(v) for v in sorted(unmapped)))
    return "\n".join(lines)
