"""``bivbuilder-contour`` — the contour arm: extract / detect / to-nifti / register / tag.

Split out of ``bivbuilder-scar`` so the two routes to a scar map stop sharing
one entry point. They are different in kind, not in degree:

- **contour-based** (here) starts from CVI42 workspace contours drawn by a
  human, manufactures a scar mask by thresholding against a reference
  myocardium, and takes threshold knobs (``--n-sd``, ``--fallback-method``).
- **image-based** (``bivbuilder-scar``) starts from the LGE volume itself:
  VentriScar infers the mask, and cardioscar interpolates a continuous field
  onto the mesh. None of the threshold knobs mean anything there.

Every mode here still raises ``not_wired``; the split moved them unchanged.
``tag`` stays mesh-source-agnostic — it accepts both an external ``torso_tet``
and a native image-derived mesh.
"""
from __future__ import annotations

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.cli.options import anchor_options, not_wired


@click.group()
def contour() -> None:
    """CVI42 contour scar route: extract, detect, to-nifti, register, tag."""
    setup_logging()


@contour.command("extract")
@anchor_options
def extract(root, config_path, patient_id, data_root, print_config) -> None:
    """Extract CVI42 workspace contours into per-slice pickles."""
    not_wired("contour:extract", "Phase 2", config_path, root)


@contour.command("detect")
@anchor_options
def detect(root, config_path, patient_id, data_root, print_config) -> None:
    """Detect scar (FWHM / n-SD) with the reference-myo fallback chain."""
    not_wired("contour:detect", "Phase 2", config_path, root)


@contour.command("to-nifti")
@anchor_options
def to_nifti(root, config_path, patient_id, data_root, print_config) -> None:
    """Assemble the ordered PNG stacks into volume/segmentation NIfTIs."""
    not_wired("contour:to-nifti", "Phase 2", config_path, root)


@contour.command("register")
@anchor_options
def register(root, config_path, patient_id, data_root, print_config) -> None:
    """Apex-aware registration of the scar map onto the cine grid."""
    not_wired("contour:register", "Phase 2", config_path, root)


@contour.command("tag")
@anchor_options
def tag(root, config_path, patient_id, data_root, print_config) -> None:
    """Tag scar onto the tet mesh (external torso_tet or native mesh)."""
    not_wired("contour:tag", "Phase 2", config_path, root)


if __name__ == "__main__":
    contour()
