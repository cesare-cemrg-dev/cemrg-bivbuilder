#!/usr/bin/env python3
"""Prototype: post-process the biv tet mesh into a myocardium model (sandbox).

    python sandbox/refine_myo.py -r $ROOT_DIR -p AJR5d032a4
    python sandbox/refine_myo.py -r $ROOT_DIR -p AJR5d03297 --init-subject-labels
    python sandbox/refine_myo.py -r $ROOT_DIR -p AJR5d03297 --list-tags
    python sandbox/refine_myo.py -r $ROOT_DIR -p AJR5d032a4 --no-simplify --force

Drives `pycemrg_model_creation`'s RefinementLogic.run_myocardium_postprocessing
over the mesh that `bivbuilder-anatomy mesh` wrote (subj.paths.heart_mesh_base):
extract the myocardial elements by tag, simplify the tag topology, relabel onto
a project-wide target scheme, convert to VTK. Follows the library's
`docs/refinement_tutorial.md` (copy at .claude/mesh_refinement_tutorial.md).

Supersedes sandbox/myo_extract.py, which does the bare `meshtool extract mesh`
and nothing else. That file is left frozen for reference.

NB meshtool (CARP's mesh utility, used here) is NOT meshtools3d (the mesher
that produced the input). Different binaries, different config keys.
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from pycemrg.core.logs import setup_logging

setup_logging()
logger = logging.getLogger("RefineMyo")

from pycemrg.data import LabelManager, LabelMapper
from pycemrg_model_creation.logic import RefinementLogic, RefinementPathBuilder
from pycemrg_model_creation.meshpaths import CarpMesh
from pycemrg_model_creation.tools import MeshtoolWrapper

from cemrg_bivbuilder.config import load_subject_cli
from cemrg_bivbuilder.subject import Subject

# ---------------------------------------------------------------------- #
# Element tags are NOT stable across subjects. Half this cohort carries the
# native labels.yaml scheme (1:2:3:103:201:202:203:204), half comes out
# compacted to 1..8 because segsmooth renumbers the sorted label set
# positionally. Verified against the .elem tag sets and element counts:
#
#     pos  native  structure       AJR5d03297   AJR5d032a4
#       1       1  LV_BP              735,885      335,541
#       2       2  LV_myo             449,009      517,123
#       3       3  RV_BP              651,787      372,128
#       4     103  RV_myo             226,664      140,730
#       5     201  MV                  12,698       13,991
#       6     202  TV                   6,835       17,249
#       7     203  AV                   3,382          769
#       8     204  PV                   5,334        7,371
#
# so the answer is not a constant in this file -- it is a per-subject label
# registry the user owns. Project default is native; a subject whose mesh
# disagrees gets an override (--init-subject-labels writes the compacted one).
# Ao_wall (106) reaches neither scheme.
# ---------------------------------------------------------------------- #
MESH_LABELS_NAME = "mesh_labels.yaml"      # source registry: tags as they are
MODEL_LABELS_NAME = "model_labels.yaml"    # target registry: tags as we want them
MYOCARDIUM_GROUP = "MYOCARDIUM"

# Written by --init-subject-labels. Kept inline rather than as a third config
# file: it is one of two known schemes, and shipping it as a template invites
# someone to edit the template instead of the subject copy.
COMPACTED_LABELS = """\
# Per-subject source label registry -- COMPACTED scheme.
#
# This subject's mesh came out renumbered 1..8 (segsmooth compacts the sorted
# label set positionally) rather than carrying the native values. Written by
# `refine_myo.py --init-subject-labels`; edit if the tag scan disagrees.
#
# Overrides <config_dir>/anatomy/mesh_labels.yaml for this subject only.

labels:
  LV_BP: 1
  LV_myo: 2
  RV_BP: 3
  RV_myo: 4
  MV: 5
  TV: 6
  AV: 7
  PV: 8

groups:
  MYOCARDIUM: [LV_myo, RV_myo]
"""


def model_dir(subj: Subject) -> Path:
    """<anatomy_dir>/model/ — the refinement output root.

    Sandbox-local: no SubjectPaths entry yet, matching what mesh_biv.py did
    pre-promotion. It earns a contract entry when the CLI absorbs this.

    RefinementPathBuilder hangs `refined/` and `tmp/` off this, so it is a root
    to hand the builder, not a directory the mesh lands in directly.
    """
    return subj.paths.anatomy_dir / "model"


def subject_labels_path(subj: Subject) -> Path:
    """<subject_dir>/mesh_labels.yaml — the per-subject source override.

    Mirrors the anatomy_labels_project/anatomy_labels_subject precedent in
    SubjectPaths: project default in the config dir, override beside the data.
    """
    return subj.paths.subject_dir / MESH_LABELS_NAME


def resolve_source_registry(subj: Subject) -> Path:
    """Which source registry applies — subject override beats project default.

    Same precedence as pipeline.labels.resolve_label_registry, and for the same
    reason: the mesh's tag scheme varies per subject and a shared file cannot
    express that.
    """
    subject_override = subject_labels_path(subj)
    if subject_override.exists():
        logger.info("Source labels (subject override): %s", subject_override)
        return subject_override

    project_default = subj.paths.anatomy_config_dir / MESH_LABELS_NAME
    if not project_default.exists():
        raise FileNotFoundError(
            f"No source label registry. Expected a per-subject override at "
            f"{subject_override}, or a project default at {project_default}. "
            f"Copy config/mesh_labels.example.yaml to the latter."
        )
    logger.info("Source labels (project default): %s", project_default)
    return project_default


def resolve_target_registry(subj: Subject) -> Path:
    """<config_dir>/anatomy/model_labels.yaml — project-wide by construction."""
    target = subj.paths.anatomy_config_dir / MODEL_LABELS_NAME
    if not target.exists():
        raise FileNotFoundError(
            f"No target label registry at {target}. Copy "
            f"config/model_labels.example.yaml there."
        )
    logger.info("Target labels: %s", target)
    return target


def scan_tags(subj: Subject) -> dict[int, int]:
    """Count elements per tag in the parent mesh (last column of .elem).

    A full scan of a ~70 MB text file, but it is the only way to know which
    scheme this subject's mesh is in, so the guard below pays for it every run.
    """
    elem_path = subj.paths.heart_mesh_base.with_suffix(".elem")
    counts: dict[int, int] = {}
    with elem_path.open() as handle:
        next(handle)  # first line is the element count, not an element
        for line in handle:
            parts = line.split()
            if parts:
                tag = int(parts[-1])
                counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items()))


def guard_tags_present(subj: Subject, myocardium_tags: list[int],
                       source_registry: Path) -> None:
    """Fail loudly when the registry claims tags the mesh does not have.

    Without this the run "succeeds": meshtool extracts nothing for a missing
    tag, and you get an empty-ish myocardium several minutes later. The whole
    dual-scheme problem is only survivable because this check is cheap to act
    on -- the message names the fix.
    """
    present = set(scan_tags(subj))
    missing = [tag for tag in myocardium_tags if tag not in present]
    if not missing:
        return

    raise SystemExit(
        f"{source_registry.name} says {MYOCARDIUM_GROUP} is {myocardium_tags}, "
        f"but the mesh has no tag {missing}.\n"
        f"  mesh tags: {sorted(present)}\n"
        f"  mesh:      {subj.paths.heart_mesh_base}.elem\n"
        f"  registry:  {source_registry}\n"
        f"If those tags look compacted to 1..N, run with "
        f"--init-subject-labels to write the compacted registry for this "
        f"subject, then re-run."
    )


def build_meshtool(subj: Subject) -> MeshtoolWrapper:
    """A MeshtoolWrapper that can also reach the simplify standalone.

    Deliberately NOT pipeline.meshtool.build_meshtool_wrapper: that one omits
    meshtool_install_dir on purpose, and without it simplification degrades to
    a warning and carries on unsimplified (tutorial §4, "fails quietly by
    design"). Sandbox-local so the package keeps its current behaviour.

    Caveat on the directory: meshtool_dir is the dir holding the *binary*, and
    the standalone lives at <install>/standalones/. Those are the same
    directory for a source build, but a bundled release puts the binary in
    <install>/bin -- one level down -- and simplification would go quiet again.
    Hence the availability check at the call site rather than trust here.
    """
    if subj.meshtool_dir is None:
        raise SystemExit(
            "This script needs 'meshtool_dir' in config.yaml (it must also be "
            "the install root, so <meshtool_dir>/standalones/ resolves). "
            "carp_install_dir is not enough -- the simplify standalone is not "
            "on PATH."
        )
    install_dir = Path(subj.meshtool_dir)
    logger.info("meshtool install dir: %s", install_dir)
    return MeshtoolWrapper.from_system_path(
        logger=logger, meshtool_install_dir=install_dir,
    )


def refine_myo(subj: Subject, basename: str, simplify: bool = True,
               force: bool = False) -> Path:
    """Extract, simplify and relabel the myocardium. Returns the output stem."""
    mesh_base = subj.paths.heart_mesh_base
    # meshtool takes the basename; the .pts is the cheapest existence proxy.
    if not mesh_base.with_suffix(".pts").exists():
        raise SystemExit(
            f"No biv mesh at {mesh_base}.*. Run `bivbuilder-anatomy mesh "
            f"-r <root> -p {subj.patient_id}` first."
        )

    source_registry = resolve_source_registry(subj)
    target_registry = resolve_target_registry(subj)
    source = LabelManager(source_registry)
    target = LabelManager(target_registry)

    myocardium_tags = source.get_values_from_names([MYOCARDIUM_GROUP])
    tag_mapping = LabelMapper(
        source=source, target=target
    ).get_source_to_target_mapping()

    logger.info("%s tags to extract: %s", MYOCARDIUM_GROUP, myocardium_tags)
    logger.info("Tag remap (source -> target): %s", tag_mapping)
    if not tag_mapping:
        # Not fatal: means source and target already agree. Worth saying,
        # because the usual cause is a name mismatch between the two files,
        # which LabelMapper ignores silently (tutorial §1).
        logger.warning(
            "Empty tag mapping -- no label name has a differing value in both "
            "registries. Tags will pass through unchanged. Check the names in "
            "%s match %s.", source_registry.name, target_registry.name,
        )

    guard_tags_present(subj, myocardium_tags, source_registry)

    # Building the contract touches no disk (tutorial §4), so this is safe to
    # do before the idempotency check.
    builder = RefinementPathBuilder(output_dir=model_dir(subj))
    paths = builder.build_postprocessing_paths(
        input_mesh_base=CarpMesh(mesh_base),
        refined_mesh_basename=basename,
    )

    if paths.output_mesh_base.pts.exists() and not force:
        logger.info("refine skip: %s exists (use --force).",
                    paths.output_mesh_base.pts.name)
        return Path(str(paths.output_mesh_base))

    meshtool = build_meshtool(subj)
    if simplify and not meshtool.is_simplify_topology_available:
        # The library would warn and carry on unsimplified. Refuse instead:
        # a silently-unsimplified mesh is indistinguishable from a simplified
        # one on disk, and the difference matters downstream.
        raise SystemExit(
            f"Topology simplification requested but "
            f"{subj.meshtool_dir}/standalones/simplify_tag_topology is not "
            f"available. Point meshtool_dir at the install root, or pass "
            f"--no-simplify to accept an unsimplified mesh."
        )

    logger.info("Source mesh: %s", mesh_base)
    logger.info("Output root: %s", model_dir(subj))
    RefinementLogic(meshtool_wrapper=meshtool).run_myocardium_postprocessing(
        paths=paths,
        myocardium_tags=myocardium_tags,
        tag_mapping=tag_mapping,
        simplify=simplify,
    )

    logger.info("refine done: %s.{pts,elem,lon,vtk}", paths.output_mesh_base)
    logger.info("intermediate kept at: %s", paths.tmp_dir)
    return Path(str(paths.output_mesh_base))


def init_subject_labels(subj: Subject, force: bool = False) -> Path:
    """Write the compacted source registry as this subject's override."""
    destination = subject_labels_path(subj)
    if destination.exists() and not force:
        raise SystemExit(
            f"{destination} already exists. Edit it, or pass --force to "
            f"overwrite it with the compacted default."
        )
    if destination.exists():
        backup = destination.with_name(destination.name + ".bak")
        shutil.copy2(destination, backup)
        logger.warning("Existing registry backed up to %s", backup.name)

    destination.write_text(COMPACTED_LABELS)
    logger.info("Wrote compacted source registry: %s", destination)
    logger.info("Check it against `--list-tags` before running the refinement.")
    return destination


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-r", "--root", default=None,
                   help="Data folder to anchor on (config found inside it).")
    p.add_argument("-c", "--config", default=None, help="Explicit config path.")
    p.add_argument("-p", "--patient-id", required=True, help="Subject id.")
    p.add_argument("--basename", default=None,
                   help="Output mesh basename (default: <id>_myo).")
    p.add_argument("--no-simplify", action="store_true",
                   help="Skip the simplify_tag_topology step.")
    p.add_argument("--list-tags", action="store_true",
                   help="Print element counts per tag in the parent mesh and exit.")
    p.add_argument("--init-subject-labels", action="store_true",
                   help="Write the compacted source registry to "
                        "<subject_dir>/mesh_labels.yaml and exit.")
    p.add_argument("--force", action="store_true",
                   help="Re-run despite existing output (also overwrites an "
                        "existing subject registry, keeping a .bak).")
    args = p.parse_args()

    subj = load_subject_cli(config_override=args.config, root=args.root,
                            patient_id=args.patient_id)

    if args.list_tags:
        for tag, count in scan_tags(subj).items():
            logger.info("tag %3d  %9d elements", tag, count)
        return

    if args.init_subject_labels:
        init_subject_labels(subj, force=args.force)
        return

    refine_myo(
        subj,
        basename=args.basename or f"{subj.patient_id}_myo",
        simplify=not args.no_simplify,
        force=args.force,
    )


if __name__ == "__main__":
    main()
