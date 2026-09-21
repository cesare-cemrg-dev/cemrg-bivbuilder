"""``bivbuilder-anatomy`` — anatomy arm: segment / refine / smooth / mesh / world.

  segment  CardioForm Docker -> whole-heart seg (incl. flip_sax).
  refine   biventricular_basic -> mesh-ready biv label map.
  smooth   resample + segsmooth the refined seg (optional, recommended).
  mesh     .inr -> meshtools3d native biv tet mesh -> VTK via meshtool.
  frame    recover + verify the mesh -> world transform (segsmooth drops it).
  model    biv tet mesh -> myo + valve model (extract, simplify, relabel).
  world    apply the transform -> <mesh>_world.{pts,elem,vtk} for cardioscar.
"""
from __future__ import annotations

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.cli.options import anchor_options, resolve_subject
from cemrg_bivbuilder.config import (
    anatomy_params_from_cli,
    load_mesh_params,
    model_params_from_cli,
    parse_par_overrides,
    smooth_params_from_cli,
)
from cemrg_bivbuilder.pipeline import anatomy as anatomy_pipeline


@click.group()
def anatomy() -> None:
    """Image-derived anatomy: segment, refine, smooth, mesh, frame, model, world."""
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
@click.option("--stage", type=click.Choice(["all", "convert", "mesh"]),
              default="all", show_default=True,
              help="Run a subset: convert (.inr) or mesh (meshtools3d).")
@click.option("--name", "output_name", default=None,
              help="Mesh basename (default: <id>_heart_mesh).")
@click.option("--set", "overrides", multiple=True, metavar="SECTION.KEY=VAL",
              help="Override a meshtools3d .par value, e.g. "
                   "--set meshing.cell_size=0.6. Repeatable; unknown "
                   "section/key raises.")
@click.option("--force", is_flag=True,
              help="Re-run even if the mesh outputs exist.")
def mesh(root, config_path, patient_id, data_root, print_config,
         stage, output_name, overrides, force) -> None:
    """Build a native biventricular tet mesh (meshtools3d) from the seg.

    Meshes the smooth segmentation when present, else the refined one.
    """
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = load_mesh_params(subj.config_file)
    try:
        par_overrides = parse_par_overrides(overrides)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--set") from exc
    anatomy_pipeline.mesh(subj, params, overrides=par_overrides,
                          output_name=output_name, stage=stage, force=force)


@anatomy.command("frame")
@anchor_options
@click.option("--emit-world-pts", is_flag=True,
              help="Deprecated: use `bivbuilder-anatomy world`. Delegates to "
                   "it, so it now also writes the .elem and the .vtk.")
@click.option("--no-check", "check", flag_value=False, default=True,
              help="Write the transform without verifying it against the "
                   "refined segmentation.")
@click.option("--force", is_flag=True,
              help="Re-capture the frame from the NRRD headers, ignoring any "
                   "existing sidecar.")
def frame(root, config_path, patient_id, data_root, print_config,
          emit_world_pts, check, force) -> None:
    """Write the mesh -> world transform, and verify it.

    segsmooth mirrors and stretches the segmentation and drops its rotation;
    the INR format then drops the origin. Neither is fixed in place. This
    composes the inverse from the geometry captured either side of segsmooth,
    and checks it by counting how many mesh nodes land inside the refined
    segmentation.

    Backfills subjects meshed before the capture existed -- the NRRD headers
    still hold what is needed, so no re-run of smooth or mesh is required.
    """
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    anatomy_pipeline.frame(subj, force=force, check=check,
                           emit_world_pts=emit_world_pts)


@anatomy.command("world")
@anchor_options
@click.option("--no-check", "check", flag_value=False, default=True,
              help="Write the world meshes without verifying them against "
                   "the refined segmentation.")
@click.option("--force", is_flag=True,
              help="Rebuild even if the world .vtk exists.")
def world(root, config_path, patient_id, data_root, print_config,
          check, force) -> None:
    """Carry the meshes into world coordinates (run this after `model`).

    The tet mesh and the myocardium model leave meshtools3d pinned to the .inr
    array corner in micrometres. This applies the transform `frame` composed,
    writing <mesh>_world.{pts,elem,vtk} for both.

    Not optional: `bivbuilder-scar` reads the world-space myocardium VTK and
    fails without it.
    """
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    anatomy_pipeline.world(subj, force=force, check=check)


@anatomy.command("model")
@anchor_options
@click.option("--name", "output_name", default=None,
              help="Model mesh basename (default: <id>_myo).")
@click.option("--no-simplify", is_flag=True,
              help="Skip simplify_tag_topology (overrides config "
                   "model.simplify).")
@click.option("--list-tags", is_flag=True,
              help="Moved: use `bivbuilder labels mesh -p <id>`.")
@click.option("--init-subject-labels", is_flag=True,
              help="Moved: use `bivbuilder labels mesh-override -p <id>`.")
@click.option("--force", is_flag=True,
              help="Re-run even if the model mesh exists.")
def model(root, config_path, patient_id, data_root, print_config,
          output_name, no_simplify, list_tags, init_subject_labels,
          force) -> None:
    """Post-process the biv tet mesh into a myocardium + valve-plane model.

    Extracts the `MODEL` group by tag, simplifies the tag topology and relabels
    onto the project-wide target scheme. Reads two element-tag registries:
    mesh_labels.yaml (what the tags mean now — per-subject override wins) and
    model_labels.yaml (what they should be).

    `MODEL` is myocardium plus the valve planes. The valves are there for the
    surface extraction downstream, which defines the ventricular base as the
    myocardium/valve interface and silently produces nothing without them. A
    registry with no `MODEL` group falls back to `MYOCARDIUM` and warns.
    """
    # The two moved flags are kept as signposts, not aliases: they used to be
    # this mode's own switches in the sandbox script, and a bare "no such
    # option" would not say where the behaviour went.
    if list_tags:
        raise click.UsageError(
            f"--list-tags moved to the labels group: "
            f"`bivbuilder labels mesh -p {patient_id}`."
        )
    if init_subject_labels:
        raise click.UsageError(
            f"--init-subject-labels moved to the labels group: "
            f"`bivbuilder labels mesh-override --compacted -p {patient_id}`."
        )
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = model_params_from_cli(subj.config_file,
                                   simplify=False if no_simplify else None)
    anatomy_pipeline.model(subj, params, output_name=output_name, force=force)


if __name__ == "__main__":
    anatomy()
