"""``bivbuilder-anatomy`` — anatomy arm: segment / refine / mesh.

  segment  Phase 1 — CardioForm Docker -> whole-heart seg (incl. flip_sax).
  refine   DEFERRED — hand-coded later; current script 6 Stage B stands in.
  mesh     Phase D  — native biv tet mesh.
"""
from __future__ import annotations

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.cli.options import anchor_options, resolve_subject, not_wired
from cemrg_bivbuilder.config import anatomy_params_from_cli
from cemrg_bivbuilder.pipeline import anatomy as anatomy_pipeline


@click.group()
def anatomy() -> None:
    """Image-derived anatomy: segment, refine, mesh."""
    setup_logging()


@anatomy.command("segment")
@anchor_options
@click.option("--force", is_flag=True,
              help="Re-run even if the whole-heart segmentation exists.")
@click.option("--device", type=click.Choice(["cpu", "cuda", "auto"]), default=None,
              help="CardioForm device (overrides config).")
@click.option("--gpu", is_flag=True,
              help="Use the GPU CardioForm image (adds --gpus=all).")
def segment(root, config_path, patient_id, data_root, print_config,
            force, device, gpu) -> None:
    """CardioForm whole-heart segmentation from the three CINE views."""
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = anatomy_params_from_cli(subj.config_file, device=device, use_gpu=gpu)
    anatomy_pipeline.segment(subj, params, force=force)


@anatomy.command("refine")
@anchor_options
def refine(root, config_path, patient_id, data_root, print_config) -> None:
    """Refine the whole-heart seg into a mesh-ready biventricular label map."""
    not_wired("anatomy:refine", "a later hand-coded pass (DEFERRED)",
              config_path, root)


@anatomy.command("mesh")
@anchor_options
def mesh(root, config_path, patient_id, data_root, print_config) -> None:
    """Build a native biventricular tet mesh from the refined seg."""
    not_wired("anatomy:mesh", "Phase D", config_path, root)


if __name__ == "__main__":
    anatomy()
