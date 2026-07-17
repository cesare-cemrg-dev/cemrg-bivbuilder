"""``bivbuilder-scar`` — scar arm: extract / detect / to-nifti / register / tag.

Phase 0 ships the group skeleton; handlers are wired in Phase 2 (lift of the
legacy scripts 1-5 into ``pipeline.scar``). ``tag`` stays mesh-source-agnostic:
it accepts both an external ``torso_tet`` and a native image-derived mesh.
"""
from __future__ import annotations

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.cli.options import anchor_options, not_wired


@click.group()
def scar() -> None:
    """LGE scar: extract, detect, to-nifti, register, tag."""
    setup_logging()


@scar.command("extract")
@anchor_options
def extract(root, config_path, patient_id, data_root, print_config) -> None:
    """Extract CVI42 workspace contours into per-slice pickles."""
    not_wired("scar:extract", "Phase 2", config_path, root)


@scar.command("detect")
@anchor_options
def detect(root, config_path, patient_id, data_root, print_config) -> None:
    """Detect scar (FWHM / n-SD) with the reference-myo fallback chain."""
    not_wired("scar:detect", "Phase 2", config_path, root)


@scar.command("to-nifti")
@anchor_options
def to_nifti(root, config_path, patient_id, data_root, print_config) -> None:
    """Assemble the ordered PNG stacks into volume/segmentation NIfTIs."""
    not_wired("scar:to-nifti", "Phase 2", config_path, root)


@scar.command("register")
@anchor_options
def register(root, config_path, patient_id, data_root, print_config) -> None:
    """Apex-aware registration of the scar map onto the cine grid."""
    not_wired("scar:register", "Phase 2", config_path, root)


@scar.command("tag")
@anchor_options
def tag(root, config_path, patient_id, data_root, print_config) -> None:
    """Tag scar onto the tet mesh (external torso_tet or native mesh)."""
    not_wired("scar:tag", "Phase 2", config_path, root)


if __name__ == "__main__":
    scar()
