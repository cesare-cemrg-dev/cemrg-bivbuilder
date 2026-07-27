"""``bivbuilder-anatomy`` — anatomy arm: segment / refine / smooth / mesh.

  segment  CardioForm Docker -> whole-heart seg (incl. flip_sax).
  refine   biventricular_basic -> mesh-ready biv label map.
  smooth   resample + segsmooth the refined seg (optional, recommended).
  mesh     Phase D  — native biv tet mesh.
"""
from __future__ import annotations

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.cli.options import anchor_options, resolve_subject, not_wired
from cemrg_bivbuilder.config import anatomy_params_from_cli, smooth_params_from_cli
from cemrg_bivbuilder.pipeline import anatomy as anatomy_pipeline


@click.group()
def anatomy() -> None:
    """Image-derived anatomy: segment, refine, smooth, mesh."""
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
@click.option("--recipe", default="biventricular_basic", show_default=True,
              help="pycemrg-image-analysis recipe to run.")
@click.option("--force", is_flag=True,
              help="Re-run even if the refined segmentation exists.")
def refine(root, config_path, patient_id, data_root, print_config,
           recipe, force) -> None:
    """Refine the whole-heart seg into a mesh-ready biventricular label map."""
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = anatomy_params_from_cli(subj.config_file)
    anatomy_pipeline.refine(subj, params, recipe_name=recipe, force=force)


@anatomy.command("smooth")
@anchor_options
@click.option("--resample-spacing", type=float, default=None,
              help="Isotropic spacing (mm) after resampling the refined seg "
                   "(overrides config smooth.resample_spacing).")
@click.option("--smooth-resolution", type=float, default=None,
              help="Isotropic resolution (mm) for segsmooth -r "
                   "(overrides config smooth.smooth_resolution).")
@click.option("--force", is_flag=True,
              help="Re-run even if the smooth output exists.")
@click.option("--dry-run", is_flag=True,
              help="Resample and print the segsmooth command without running it.")
def smooth(root, config_path, patient_id, data_root, print_config,
           resample_spacing, smooth_resolution, force, dry_run) -> None:
    """Resample + segsmooth the refined seg into the mesh-ready smooth output."""
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = smooth_params_from_cli(subj.config_file,
                                    resample_spacing=resample_spacing,
                                    smooth_resolution=smooth_resolution)
    anatomy_pipeline.smooth(subj, params, force=force, dry_run=dry_run)


@anatomy.command("mesh")
@anchor_options
def mesh(root, config_path, patient_id, data_root, print_config) -> None:
    """Build a native biventricular tet mesh from the refined seg."""
    not_wired("anatomy:mesh", "Phase D", config_path, root)


if __name__ == "__main__":
    anatomy()
