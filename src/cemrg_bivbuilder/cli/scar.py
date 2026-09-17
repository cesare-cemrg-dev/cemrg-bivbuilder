"""``bivbuilder-scar`` — the image-based scar arm.

One LGE volume in, a continuous scar field on the biventricular myocardium
model out. Seven modes, in run order:

    segment   VentriScar: LGE volume -> scar label NIfTI
    align     measure the mesh-to-LGE offset; translate only if that helps
    mask      flip + mask the LGE and its segmentation to myocardium and scar
    prepare   sample the masked image onto the mesh (cardioscar prepare)
    train     fit one model per arm (cardioscar train)
    apply     write the field onto the mesh (cardioscar apply)
    zero      zero every field outside the LV myocardium

``align`` is optional and ``mask`` does not depend on it, so either may run
first. Everything from ``prepare`` on is a chain.

The contour route — ``extract``, ``detect``, ``to-nifti``, ``register``,
``tag`` — lives on ``bivbuilder-contour``. It is a different starting point
(contours drawn by a human, thresholded) rather than a variant of this one.

Heavy imports stay inside the handlers: ``--help`` must not pay for pyvista.
"""
from __future__ import annotations

from pathlib import Path

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.cli.options import anchor_options, resolve_subject
from cemrg_bivbuilder.config import cardioscar_params_from_cli, lge_params_from_cli


@click.group()
def scar() -> None:
    """Image-based scar: segment, align, mask, prepare, train, apply, zero."""
    setup_logging()


# --------------------------------------------------------------------- #
# Shared options for the cardioscar modes                                #
# --------------------------------------------------------------------- #
def arm_option(func):
    """``--arm`` for the four per-arm modes.

    ``both`` is the default because the two arms are read against each other:
    the ``seg`` arm is the cross-check on an ``lge`` arm that looks wrong.
    """
    return click.option(
        "--arm", type=click.Choice(["lge", "seg", "both"]), default="both",
        show_default=True,
        help="Which training arm to run: the masked LGE intensity, the masked "
             "segmentation, or both.",
    )(func)


def force_option(help_text: str):
    def decorate(func):
        return click.option("--force", is_flag=True, help=help_text)(func)
    return decorate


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


@scar.command("align")
@anchor_options
@force_option("Re-measure even if the align sidecar exists.")
@click.option("--lv-tag", type=int, default=None,
              help="Element tag meaning LV myocardium (default: config "
                   "cardioscar.lv_tag, normally 1).")
def align(root, config_path, patient_id, data_root, print_config,
          force, lv_tag) -> None:
    """Measure the mesh-to-LGE offset; translate the mesh only if that helps.

    Measures containment, tries the LV-centroid translation, measures again,
    and keeps the translated mesh only when containment actually improved. The
    LGE is never resampled — the mesh moves to meet it.

    A translated mesh is therefore NOT always written. Its absence means the
    translation did not help this subject, which is a result. Both numbers land
    in <subject>/scar/<id>_scar_align.json either way.
    """
    from cemrg_bivbuilder.pipeline import cardioscar as cs

    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = cardioscar_params_from_cli(subj.config_file, lv_tag=lv_tag)
    cs.align(subj, params, force=force)


@scar.command("mask")
@anchor_options
@force_option("Re-mask even if the masked images exist.")
@click.option("--include-bloodpool/--no-include-bloodpool", default=None,
              help="Keep the LV blood pool (label 1) in the mask. Default on. "
                   "Excluding it makes a poor alignment more visible, which is "
                   "a diagnostic rather than the normal path.")
def mask(root, config_path, patient_id, data_root, print_config,
         force, include_bloodpool) -> None:
    """Flip (when flip_lge) and mask the LGE + segmentation to myo and scar.

    Runs in-process. Does NOT shell into imatools-dev — the `mask-inverse`
    sub-command that route needs exists only on that one environment, and
    picking the wrong one is the most documented failure in this pipeline.

    After this, 0.0 in the masked image means "outside the mask", which is what
    makes `prepare --exclude-zero-intensity` correct. Do not run `prepare`
    against an unmasked image.
    """
    from cemrg_bivbuilder.pipeline import cardioscar as cs

    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = cardioscar_params_from_cli(subj.config_file,
                                        include_bloodpool=include_bloodpool)
    cs.mask(subj, params, force=force)


@scar.command("prepare")
@anchor_options
@arm_option
@force_option("Re-prepare an arm even if its .npz exists.")
def prepare(root, config_path, patient_id, data_root, print_config,
            arm, force) -> None:
    """Sample the masked image onto the mesh: one training .npz per arm.

    Reports the retained node count, and warns when it is too low to be a real
    sample. Nodes outside the image volume are dropped silently upstream, so a
    wrong frame or a missed flip still writes a plausible .npz — expect roughly
    half the model's nodes, and treat a few hundred as a failure upstream.
    """
    from cemrg_bivbuilder.pipeline import cardioscar as cs

    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = cardioscar_params_from_cli(subj.config_file)
    cs.prepare(subj, params, arm=arm, force=force)


@scar.command("train")
@anchor_options
@arm_option
@force_option("Re-train an arm even if its .pth exists.")
@click.option("--cpu", "use_cpu", is_flag=True,
              help="Force CPU. Use when the GPU runs out of memory; there is "
                   "no flag for the reverse, since a config asking for CPU "
                   "asked for a reason.")
def train(root, config_path, patient_id, data_root, print_config,
          arm, force, use_cpu) -> None:
    """Fit one model per arm. Minutes per arm, not seconds.

    The guard is per arm: deleting one arm's .pth and re-running rebuilds that
    arm and leaves the other alone.
    """
    from cemrg_bivbuilder.pipeline import cardioscar as cs

    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = cardioscar_params_from_cli(subj.config_file, use_cpu=use_cpu)
    cs.train(subj, params, arm=arm, force=force)


@scar.command("apply")
@anchor_options
@arm_option
@force_option("Re-apply an arm even if its .vtk exists.")
@click.option("--mc-samples", type=int, default=None,
              help="MC dropout samples for the uncertainty estimate "
                   "(default: config cardioscar.mc_samples, normally 10).")
@click.option("--cpu", "use_cpu", is_flag=True, help="Force CPU.")
def apply(root, config_path, patient_id, data_root, print_config,
          arm, force, mc_samples, use_cpu) -> None:
    """Write each arm's trained field onto the mesh.

    Reports which fields landed. `raw_lge` — the interpolated LGE signal, and
    the primary field — appears only for a checkpoint that carries a persisted
    intensity range. A 0.2.0-trained checkpoint does not, and re-running this
    mode alone will not add one: `prepare` and `train` both have to be re-run.
    """
    from cemrg_bivbuilder.pipeline import cardioscar as cs

    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = cardioscar_params_from_cli(subj.config_file,
                                        mc_samples=mc_samples, use_cpu=use_cpu)
    cs.apply(subj, params, arm=arm, force=force)


@scar.command("zero")
@anchor_options
@arm_option
@force_option("Re-write an arm's _lvfield mesh even if it exists.")
@click.option("--lv-tag", type=int, default=None,
              help="Element tag meaning LV myocardium (default: config "
                   "cardioscar.lv_tag, normally 1).")
def zero(root, config_path, patient_id, data_root, print_config,
         arm, force, lv_tag) -> None:
    """Zero every scalar field outside the LV myocardium.

    The model writes its fields across the whole biventricular mesh, but
    VentriScar labels the LV only, so every value on the RV was extrapolated
    from nothing.

    Every float point array is zeroed, discovered at run time — not a fixed
    list, which is how `raw_lge` was previously left un-zeroed. The cells are
    kept, so the RV reads as zero rather than as absent; that is what the
    `_lvfield` suffix records.
    """
    from cemrg_bivbuilder.pipeline import cardioscar as cs

    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    params = cardioscar_params_from_cli(subj.config_file, lv_tag=lv_tag)
    cs.zero(subj, params, arm=arm, force=force)


if __name__ == "__main__":
    scar()
