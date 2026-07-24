#!/usr/bin/env python3
"""Prototype: refined segmentation -> .inr -> meshtools3d tet mesh (sandbox).

    python sandbox/mesh_biv.py -r $ROOT_DIR -p AJR5d03297 -b /path/to/meshtools3d
    python sandbox/mesh_biv.py -r $ROOT_DIR -p AJR5d03297 -b /path/to/meshtools3d \
        --set meshing.facet_size=0.6 --set meshing.cell_size=0.6 --force

Follows sandbox/refine_biv.py. Two stages, each idempotent on its output:

  1. convert  <anatomy>/<id>_anatomy_refined.nii.gz -> <anatomy>/<id>_anatomy_refined.inr
  2. mesh     -> <anatomy>/heart_mesh/   (meshtools3d, CARP + VTK by default)

The meshtools3d binary is REQUIRED as an argument (-b); ModelManager is never
consulted. NB meshtools3d (in-house mesher) is NOT meshtool (CARP's utility that
script 5 uses) — different binaries, unrelated resolution.

Paths are hardcoded to the sandbox layout on purpose: `Subject` has no contract
for the .inr or the native mesh yet (master_plan §7 Phase D). Once these
artefacts are facts rather than guesses, they earn `SubjectPaths` entries.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import SimpleITK as sitk

from pycemrg.core.logs import setup_logging
from pycemrg.system import CommandRunner

setup_logging()
logger = logging.getLogger("MeshBiv")

from pycemrg_image_analysis.utilities import convert_image_to_inr, load_image
from pycemrg_meshing import MeshingJob, MeshingParameters, MeshtoolsRunner
from pycemrg_model_creation import MeshtoolWrapper

from cemrg_bivbuilder.config import load_subject_cli
from cemrg_bivbuilder.subject import Subject

_MESH_DIRNAME = "heart_mesh"


# --------------------------------------------------------------------- #
# Paths (sandbox-local; not yet in the Subject contract)                 #
# --------------------------------------------------------------------- #
def mesh_source(subj: Subject) -> Path:
    """The segmentation to mesh: prefer the segsmooth output, else the refined.

    sandbox/smooth_refined.py writes seg_anatomy_smooth as a distinct file; when
    it's present it supersedes the coarse refined seg. Smoothing stays optional.
    """
    smooth = subj.paths.seg_anatomy_smooth
    return smooth if smooth.exists() else subj.paths.seg_anatomy_refined


def inr_path(subj: Subject) -> Path:
    """<anatomy>/<mesh-source-stem>.inr — beside the segmentation being meshed."""
    name = mesh_source(subj).name
    stem = name[: -len(".nii.gz")] if name.endswith(".nii.gz") else Path(name).stem
    return subj.paths.anatomy_dir / f"{stem}.inr"


def mesh_dir(subj: Subject) -> Path:
    """<anatomy>/heart_mesh/ — meshtools3d output dir."""
    return subj.paths.anatomy_dir / _MESH_DIRNAME


# --------------------------------------------------------------------- #
# Stage 1 — .inr conversion                                              #
# --------------------------------------------------------------------- #
def to_inr(subj: Subject, force: bool = False) -> Path:
    """Convert the refined segmentation to .inr for meshtools3d."""
    src = mesh_source(subj)
    dst = inr_path(subj)
    if dst.exists() and not force:
        logger.info("convert skip: %s exists (use --force).", dst.name)
        return dst
    if not src.exists():
        raise FileNotFoundError(
            f"No segmentation to mesh: {src}. Run sandbox/refine_biv.py "
            f"(and optionally sandbox/smooth_refined.py) first."
        )

    image = load_image(src)
    array = sitk.GetArrayFromImage(image)
    logger.info("Source: %s", src.name)
    logger.info("  dtype=%s  spacing=%s  size=%s  labels=%s",
                array.dtype, image.GetSpacing(), image.GetSize(),
                sorted({int(v) for v in set(array.flatten()[::max(1, array.size // 10000)])}))
    # INR headers carry no origin: the image origin is NOT written, so the mesh
    # comes out in a space translated by exactly this vector. It matters the
    # moment you fuse the mesh back with anything in image space (e.g. scar).
    logger.info("  origin=%s  <-- dropped by the INR format", image.GetOrigin())

    dst.parent.mkdir(parents=True, exist_ok=True)
    convert_image_to_inr(image, dst)  # takes the sitk.Image, not a path
    logger.info("convert done: %s", dst)
    return dst


# --------------------------------------------------------------------- #
# Stage 2 — meshtools3d                                                  #
# --------------------------------------------------------------------- #
def build_mesh(subj: Subject, binary: Path, meshtool_b: Path, output_name: str,
               overrides: dict[str, dict[str, str]] | None = None,
               force: bool = False) -> Path:
    """Run meshtools3d on the .inr, writing into <anatomy>/heart_mesh/."""
    seg_inr = inr_path(subj)
    if not seg_inr.exists():
        raise FileNotFoundError(f"No .inr to mesh: {seg_inr}. Run the convert stage.")

    out_dir = mesh_dir(subj)
    out_dir.mkdir(parents=True, exist_ok=True)
    parfile = out_dir / f"{output_name}.par"

    job = MeshingJob.create(
        segmentation_path=seg_inr,   # already .inr, so no converter needed
        output_dir=out_dir,          # absolute -> [output] outdir
        output_name=output_name,     # -> [output] name (basename, no extension)
        parfile_path=parfile,
    )
    params = job.to_parameters(overrides=overrides)
    expected = job.expected_outputs(params)

    if expected and all(p.exists() for p in expected) and not force:
        logger.info("mesh skip: outputs exist in %s (use --force).", out_dir)
        return out_dir

    params.save(parfile)
    logger.info("Wrote parfile: %s", parfile)
    for section in ("segmentation", "meshing", "output"):
        for key, value in params.create_dict().get(section, {}).items():
            logger.info("  [%s] %s = %s", section, key, value)

    runner = MeshtoolsRunner(binary_path=binary, logger=logger)
    logger.info("meshtools3d: %s", runner.resolve_binary())
    # run() takes the JOB (it reads job.parfile_path itself, which is why the
    # params.save above must happen first) and returns a MeshingResult.
    result = runner.run(job)
    logger.info("meshtools3d finished; outdir=%s", result.outdir)

    # Is this necessary given that pycemrg.CommandRunner already captures which outputs are produced?
    # for item in result.outputs:
    #     logger.info("  [%s] %s (%d bytes)",
    #                 "OK" if item.size else "EMPTY", item.path, item.size)
    # empty = [o for o in result.outputs if not o.size]
    # if empty:
    #     logger.warning("%d output(s) are empty. NB the result only enumerates "
    #                    "CARP/VTK/MEDIT ASCII — binary variants and the Laplace "
    #                    "potential are not tracked.", len(empty))
    
    meshtool_runner = MeshtoolWrapper(CommandRunner(logger=logger), meshtool_install_dir=meshtool_b)
    meshtool_runner.convert(
        input_mesh_path= result.outdir / output_name, 
        output_mesh_path= result.outdir / output_name, 
        ifmt='carp_txt', 
        ofmt='vtk')
    
    return out_dir


# --------------------------------------------------------------------- #
# main                                                                   #
# --------------------------------------------------------------------- #
def _parse_overrides(items: list[str]) -> dict[str, dict[str, str]]:
    """--set section.key=value -> {section: {key: value}} (schema-checked later)."""
    out: dict[str, dict[str, str]] = {}
    for item in items or []:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise SystemExit(f"--set expects section.key=value, got: {item!r}")
        path, value = item.split("=", 1)
        section, key = path.split(".", 1)
        out.setdefault(section, {})[key] = value
    return out

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-r", "--root", default=None,
                   help="Data folder to anchor on (config found inside it).")
    p.add_argument("-c", "--config", default=None, help="Explicit config path.")
    p.add_argument("-p", "--patient-id", required=True, help="Subject id.")
    p.add_argument("-m3d", "--m3d-binary", required=True, type=Path,
                   help="Path to the meshtools3d binary (no ModelManager lookup).")
    p.add_argument("--name", default=None,
                   help="Mesh basename (default: <id>_heart_mesh).")
    p.add_argument("--set", dest="overrides", action="append", metavar="SECTION.KEY=VAL",
                   help="Override a .par value, e.g. --set meshing.cell_size=0.6. "
                        "Repeatable. Unknown section/key raises KeyError.")
    p.add_argument("--stage", choices=["all", "convert", "mesh"], default="all",
                   help="Run a subset (default: all).")
    p.add_argument("-meshtool", "--meshtool-binary", required=True, type=Path, 
                   help="Binary for meshtool (installed in system)")
    p.add_argument("--force", action="store_true", help="Re-run despite existing outputs.")
    args = p.parse_args()

    binary = args.m3d_binary.expanduser().resolve()
    meshtool_bin = args.meshtool_binary.expanduser().resolve()
    
    subj = load_subject_cli(config_override=args.config, root=args.root,
                            patient_id=args.patient_id)
    output_name = args.name or f"{subj.patient_id}_heart_mesh"
    overrides = _parse_overrides(args.overrides)

    if args.stage in ("all", "convert"):
        to_inr(subj, force=args.force)
    if args.stage in ("all", "mesh"):
        build_mesh(subj, binary=binary, meshtool_b=meshtool_bin,
                   output_name=output_name,
                   overrides=overrides, force=args.force)


if __name__ == "__main__":
    main()
