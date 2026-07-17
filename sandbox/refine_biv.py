#!/usr/bin/env python3
"""Prototype: biventricular refinement (Stage B) — sandbox version.

Runs pycemrg-image-analysis' `biventricular_basic` recipe over a CardioForm
whole-heart segmentation to produce a mesh-ready biventricular label map.

    python sandbox/refine_biv.py -r $ROOT_DIR -p AJR5d03297 [--force] [--recipe NAME]

Prototype of the future `bivbuilder-anatomy refine`. It already uses the real
contracts (`load_subject_cli`, `resolve_label_registry`, `AnatomyParams`) and is
shaped as `refine(subj, params, ...)` + a thin __main__, so promoting it means
moving the function into `pipeline/anatomy.py` and hanging a click command off
it. See .claude/plan_refine_biventricular.md.

Differences from scripts/6_segment_anatomy.py Stage B (all deliberate):
  1. steps run in RECIPE ORDER, not grouped create-then-valve;
  2. ring/push/unknown step types are a LOUD ERROR (they were silently dropped);
  3. the kept-label set is DERIVED from what the steps actually produced,
     instead of a hardcoded biv list that silently deletes anything else;
  4. the CardioForm source registry honours the PER-SUBJECT override;
  5. the source->target remap is logged, and unmatched names are warned about.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from pycemrg.core.logs import setup_logging

setup_logging()
logger = logging.getLogger("RefineBiv")

from pycemrg.data.labels import LabelManager, LabelMapper
from pycemrg_image_analysis.scaffolding import ImageAnalysisScaffolder
from pycemrg_image_analysis.recipes import get_recipe
from pycemrg_image_analysis.logic import (
    ApplicationStep,
    MyocardiumLogic,
    MyocardiumPathBuilder,
    MyocardiumSemanticRole,
    ValveCreationContract,
    ValveLogic,
    ValveRule,
    ValveSemanticRole,
)
from pycemrg_image_analysis.utilities import (
    MaskOperationMode,
    keep_labels_by_name,
    load_image,
    relabel_image,
    save_image,
)
from pycemrg_image_analysis.utilities.label_tools import check_required_labels

from cemrg_bivbuilder.config import load_anatomy_params, load_subject_cli
from cemrg_bivbuilder.pipeline.labels import expected_scheme, resolve_label_registry
from cemrg_bivbuilder.subject import AnatomyParams, Subject

_TARGET_LABELS_FILE = "labels.yaml"
_PARAMETERS_FILE = "parameters.json"

# CardioForm structures that survive into the mesh-ready output. NOT derivable
# from the recipe: it's a project decision about which *input* anatomy to keep
# (LA/RA/Ao/PA are inputs to valve creation but are dropped from the result).
# Everything else kept is derived from what the steps actually produced.
_STRUCTURAL_KEEP = ["LV_BP_label", "LV_myo_label", "RV_BP_label"]


# --------------------------------------------------------------------- #
# Helpers                                                                #
# --------------------------------------------------------------------- #
def _label_values(image: sitk.Image) -> set[int]:
    """Distinct label values present in an image."""
    return {int(v) for v in np.unique(sitk.GetArrayFromImage(image))}


def ensure_bundle(cfg_dir: Path, recipe) -> None:
    """Scaffold labels.yaml / parameters.json / semantic_maps/ if absent.

    Sandbox convenience. At promotion this moves into `config init` so that no
    run silently generates config underneath you.
    """
    cfg_dir.mkdir(parents=True, exist_ok=True)
    if (cfg_dir / _TARGET_LABELS_FILE).exists():
        logger.info("Config bundle present: %s", cfg_dir)
        return
    logger.info("Scaffolding config bundle into %s", cfg_dir)
    ImageAnalysisScaffolder().scaffold_components(
        output_dir=cfg_dir,
        component_names=recipe.required_schematics,
        overwrite=False,
    )


def _load_semantic_map(cfg_dir: Path, component_name: str, role_enum) -> dict:
    """Load a component's semantic map JSON, keyed by the given role enum."""
    map_path = cfg_dir / "semantic_maps" / f"{component_name}.json"
    if not map_path.exists():
        raise FileNotFoundError(f"Semantic map not found: {map_path}")
    with map_path.open() as f:
        raw = json.load(f)
    return {role_enum[k]: v for k, v in raw.items()}


def _build_valve_contract(component_name, current_image, builder, semantic_map):
    """Assemble a ValveCreationContract from a parsed valve semantic map."""
    application_steps = [
        ApplicationStep(
            mode=MaskOperationMode[step["MODE"]],
            rule_label_names=step["RULE_LABEL_NAMES"],
        )
        for step in semantic_map[ValveSemanticRole.APPLICATION_STEPS]
    ]
    rule = ValveRule(
        structure_a_name=semantic_map[ValveSemanticRole.STRUCTURE_A_NAME],
        structure_b_name=semantic_map[ValveSemanticRole.STRUCTURE_B_NAME],
        target_valve_name=semantic_map[ValveSemanticRole.TARGET_VALVE_NAME],
        intersection_thickness_parameter_name=semantic_map[
            ValveSemanticRole.INTERSECTION_THICKNESS_PARAMETER_NAME
        ],
        application_steps=application_steps,
    )
    base = builder.build_valve_contract(output_name=f"seg_{component_name}")
    return ValveCreationContract(
        input_image=current_image,
        rule=rule,
        label_manager=base.label_manager,
        parameters=base.parameters,
        output_path=base.output_path,
    )


def handle_label4(subj: Subject, merge: bool) -> None:
    """Resolve CardioForm label 4 (MYO septum) before remapping."""
    action = "merging into RV blood pool" if merge else "dropping to background"
    logger.info("Label 4 (MYO septum): %s.", action)
    image = load_image(subj.paths.seg_whole_heart)
    image = relabel_image(image, {4: 3} if merge else {4: 0})
    save_image(image, subj.paths.seg_whole_heart_label4_handled)


def _log_remap(registry_path: Path, target_path: Path, mapping: dict) -> None:
    """Log the remap and warn on names that exist on only one side.

    LabelMapper matches BY NAME; a name with no counterpart simply never appears
    in the mapping, so its voxels are left un-remapped. That silence is what
    makes a swapped/missing CardioForm label hard to spot.
    """
    logger.info("CardioForm -> refinement remap (source:target): %s", mapping)
    source_names = set(expected_scheme(registry_path))
    target_names = set(expected_scheme(target_path))
    if not source_names or not target_names:
        logger.warning("Could not read label names for the remap check "
                       "(source=%d, target=%d names).",
                       len(source_names), len(target_names))
        return
    unmatched = sorted(source_names - target_names)
    if unmatched:
        logger.warning(
            "Source labels with NO target of the same name (NOT remapped): %s",
            unmatched,
        )
    missing = sorted(target_names - source_names)
    if missing:
        logger.info("Target labels absent from the source registry "
                    "(expected for step outputs): %s", missing)


def _resolve_registry(subj: Subject) -> Path:
    """Per-subject registry wins over the project default; error if neither."""
    registry_path = resolve_label_registry(subj)
    if registry_path is None:
        raise FileNotFoundError(
            "No CardioForm label registry found. Looked for:\n"
            f"  {subj.paths.anatomy_labels_subject}  (subject override)\n"
            f"  {subj.paths.anatomy_labels_project}  (project default)\n"
            "Run `bivbuilder config init --root <root>` to seed the default."
        )
    scope = ("subject override"
             if registry_path == subj.paths.anatomy_labels_subject
             else "project default")
    logger.info("Source label registry: %s  [%s]", registry_path, scope)
    return registry_path


# --------------------------------------------------------------------- #
# Step dispatch                                                          #
# --------------------------------------------------------------------- #
def _run_create(step, working, cfg_dir, target_labels, parameters, myo_logic):
    smap = _load_semantic_map(cfg_dir, step.component_name, MyocardiumSemanticRole)
    source_name = smap[MyocardiumSemanticRole.SOURCE_BLOOD_POOL_NAME]
    ok, missing = check_required_labels(working, {target_labels.get_value(source_name)})
    if not ok:
        logger.warning("  Skipping '%s': missing label(s) %s",
                       step.component_name, missing)
        return working
    logger.info("  create: %s", step.component_name)
    return myo_logic.create_from_semantic_map(
        input_image=working,
        label_manager=target_labels,
        parameters=parameters,
        semantic_map=smap,
    )


def _run_valve(step, working, cfg_dir, target_labels, builder, valve_logic):
    smap = _load_semantic_map(cfg_dir, step.component_name, ValveSemanticRole)
    required = {
        target_labels.get_value(smap[ValveSemanticRole.STRUCTURE_A_NAME]),
        target_labels.get_value(smap[ValveSemanticRole.STRUCTURE_B_NAME]),
    }
    ok, missing = check_required_labels(working, required)
    if not ok:
        logger.warning("  Skipping '%s': missing label(s) %s",
                       step.component_name, missing)
        return working
    logger.info("  valve: %s", step.component_name)
    builder.update_input_image(working)
    contract = _build_valve_contract(step.component_name, working, builder, smap)
    return valve_logic.create_from_rule(contract)


# --------------------------------------------------------------------- #
# refine                                                                 #
# --------------------------------------------------------------------- #
def refine(subj: Subject, params: AnatomyParams,
           recipe_name: str = "biventricular_basic",
           force: bool = False) -> Path:
    """Refine a CardioForm whole-heart seg into a mesh-ready biv label map."""
    out = subj.paths.seg_anatomy_refined
    if out.exists() and not force:
        logger.info("refine skip: %s exists (use --force to re-run).", out.name)
        return out
    if not subj.paths.seg_whole_heart.exists():
        raise FileNotFoundError(
            f"CardioForm segmentation not found: {subj.paths.seg_whole_heart}. "
            "Run `bivbuilder-anatomy segment` first."
        )

    recipe = get_recipe(recipe_name)  # raises KeyError on an unknown name
    logger.info("Recipe: %s (%d steps)", recipe.name, len(recipe.steps))

    cfg_dir = subj.paths.anatomy_config_dir
    ensure_bundle(cfg_dir, recipe)
    registry_path = _resolve_registry(subj)

    handle_label4(subj, merge=params.merge_label4)

    source_labels = LabelManager(config_path=registry_path)
    target_labels = LabelManager(config_path=cfg_dir / _TARGET_LABELS_FILE)
    with (cfg_dir / _PARAMETERS_FILE).open() as f:
        parameters = json.load(f)

    mapping = LabelMapper(
        source=source_labels, target=target_labels
    ).get_source_to_target_mapping()
    _log_remap(registry_path, cfg_dir / _TARGET_LABELS_FILE, mapping)

    working = relabel_image(
        load_image(subj.paths.seg_whole_heart_label4_handled), mapping
    )

    # Wall growing uses physical-space distance maps: wrong spacing silently
    # yields wrong wall thicknesses, so make the spacing visible.
    logger.info("Image spacing (mm): %s | size: %s",
                working.GetSpacing(), working.GetSize())

    before = _label_values(working)
    logger.info("Labels after remap: %s", sorted(before))

    labels_out_dir = subj.paths.anatomy_dir / "labels"
    labels_out_dir.mkdir(parents=True, exist_ok=True)
    builder = MyocardiumPathBuilder(
        output_dir=labels_out_dir,
        label_manager=target_labels,
        parameters=parameters,
        input_image=working,
    )
    myo_logic = MyocardiumLogic()
    valve_logic = ValveLogic()

    # Ordered dispatch: recipe order, not grouped by type.
    for step in recipe.steps:
        if step.step_type == "create":
            working = _run_create(step, working, cfg_dir, target_labels,
                                  parameters, myo_logic)
        elif step.step_type == "valve":
            working = _run_valve(step, working, cfg_dir, target_labels,
                                 builder, valve_logic)
        elif step.step_type in ("ring", "push"):
            # Deliberately not wired: neither is in biventricular_basic, and
            # push takes explicit label ints (no semantic map) with no test
            # data. Loud beats the old silent drop.
            raise NotImplementedError(
                f"Step type '{step.step_type}' (component '{step.component_name}') "
                f"is not wired yet — recipe '{recipe.name}' needs it. Only "
                f"'create' and 'valve' are supported."
            )
        else:
            raise ValueError(
                f"Unknown step type '{step.step_type}' in recipe '{recipe.name}'."
            )

    # Derive the kept set: structural inputs we keep + whatever the steps made.
    produced = _label_values(working) - before
    produced_names = []
    for value in sorted(produced):
        try:
            produced_names.append(target_labels.get_name(value))
        except Exception:  # noqa: BLE001 - unnamed label shouldn't kill the run
            logger.warning("Produced label %d has no name in %s; keeping it "
                           "is not possible by name.", value, _TARGET_LABELS_FILE)
    logger.info("Steps produced: %s", produced_names or "(no new labels)")

    keep_names = list(dict.fromkeys(_STRUCTURAL_KEEP + produced_names))
    logger.info("Keeping: %s", keep_names)

    required = {target_labels.get_value(n) for n in keep_names}
    ok, missing = check_required_labels(working, required)
    if ok:
        logger.info("Final label validation passed.")
    else:
        logger.warning("Refined segmentation incomplete; missing: %s. "
                       "Saving partial.", missing)

    working = keep_labels_by_name(
        image=working, label_names=keep_names, label_manager=target_labels
    )
    save_image(working, out)
    logger.info("refine done: %s", out)
    return out


# --------------------------------------------------------------------- #
# main                                                                   #
# --------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-r", "--root", default=None,
                   help="Data folder to anchor on (config found inside it).")
    p.add_argument("-c", "--config", default=None, help="Explicit config path.")
    p.add_argument("-p", "--patient-id", required=True, help="Subject id.")
    p.add_argument("--recipe", default="biventricular_basic",
                   help="pycemrg-image-analysis recipe (default: %(default)s).")
    p.add_argument("--force", action="store_true",
                   help="Re-run even if the refined output exists.")
    args = p.parse_args()

    subj = load_subject_cli(config_override=args.config, root=args.root,
                            patient_id=args.patient_id)
    params = load_anatomy_params(config_path=subj.config_file)
    refine(subj, params, recipe_name=args.recipe, force=args.force)


if __name__ == "__main__":
    main()
