"""``bivbuilder-scar`` — scar arm: segment / extract / detect / to-nifti / register / tag.

Phase 0 ships the group skeleton; handlers are wired in Phase 2 (lift of the
legacy scripts 1-5 into ``pipeline.scar``). ``tag`` stays mesh-source-agnostic:
it accepts both an external ``torso_tet`` and a native image-derived mesh.

``segment`` (VentriScar) is wired and is a **separate entry point**, not a
variant of ``detect``: ``detect`` manufactures a scar mask from CVI42 contours
and takes threshold knobs (``--n-sd``, ``--fallback-method``) that mean nothing
to a neural network. The two routes converge downstream at ``register``.
"""
from __future__ import annotations

from pathlib import Path

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.cli.options import anchor_options, not_wired, resolve_subject
from cemrg_bivbuilder.config import lge_params_from_cli


@click.group()
def scar() -> None:
    """LGE scar: segment, extract, detect, to-nifti, register, tag."""
    setup_logging()


@scar.command("segment")
@anchor_options
@click.option("--force", is_flag=True,
              help="Re-run even if the scar segmentation exists.")
@click.option("--model-version", default=None,
              help="Weights version from lge_models.yaml (default: the "
                   "manifest's own default).")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None,
              help="Where to unpack the nnU-Net weights (~1 GB) "
                   "(overrides config lge.cache_dir; default ~/.cache/ventri_scar).")
def segment(root, config_path, patient_id, data_root, print_config,
            force, model_version, cache_dir) -> None:
    """VentriScar scar segmentation from the LGE volume in <subject>/lge/."""
    from cemrg_bivbuilder.pipeline import lge as lge_pipeline

    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = lge_params_from_cli(subj.config_file,
                                 model_version=model_version,
                                 cache_dir=cache_dir)
    lge_pipeline.segment(subj, params, force=force)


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
