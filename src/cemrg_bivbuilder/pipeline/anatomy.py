"""Anatomy arm orchestration (the process handlers behind ``bivbuilder-anatomy``).

- ``segment`` — CardioForm ``full_pipeline`` in Docker on the three CINE views,
  writing ``subj.paths.seg_whole_heart``.
- ``refine`` — Stage B: ``biventricular_basic`` over the whole-heart seg into a
  mesh-ready biventricular label map (``seg_anatomy_refined``).
- ``smooth`` — resample + segsmooth the refined seg into ``seg_anatomy_smooth``
  (optional, but recommended in practice; the mesh step prefers it).
- ``mesh`` — segmentation -> ``.inr`` -> meshtools3d tet mesh, then a
  ``meshtool convert`` to VTK.
- ``frame`` — recover the world frame that segsmooth and the INR format drop,
  writing the mesh -> world transform and verifying it against the refined seg.
- ``world`` — apply that transform to the meshes, producing the world-space
  ``.pts``/``.elem``/``.vtk`` the cardioscar arm consumes.
- ``model`` — the biv tet mesh post-processed into a myocardium + valve-plane
  model: extract by element tag, simplify the tag topology, relabel onto a
  project-wide target scheme. The valves are in the extracted set because the
  surface extraction downstream defines the ventricular base as the
  myocardium/valve interface.

Scientific logic stays in CardioForm / ``pycemrg-image-analysis`` / segtools;
this module is I/O, command construction, path wiring, sequencing. The heavy
``pycemrg-image-analysis``/segtools imports are kept **local to ``refine`` /
``smooth``** so ``segment`` keeps importing (and running) even if the
image-analysis extras are unavailable.
"""
from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pycemrg.system import CommandRunner

from cemrg_bivbuilder.pipeline.docker import docker_user_args

from cemrg_bivbuilder.subject import (
    AnatomyParams,
    MeshParams,
    ModelParams,
    SmoothParams,
    Subject,
    create_workspace,
)
from cemrg_bivbuilder.io import load_nib_image, save_nib_image
from cemrg_bivbuilder.core import flip_content
from cemrg_bivbuilder.pipeline.labels import expected_scheme, resolve_label_registry

logger = logging.getLogger("anatomy")

# CardioForm structures that survive into the mesh-ready refined output. NOT
# derivable from the recipe: a project decision about which *input* anatomy to
# keep (LA/RA/Ao/PA feed valve creation but are dropped from the result).
# Everything else kept is derived from what the steps actually produced.
_STRUCTURAL_KEEP = ["LV_BP_label", "LV_myo_label", "RV_BP_label"]
_TARGET_LABELS_FILE = "labels.yaml"
_PARAMETERS_FILE = "parameters.json"


def flipped_sax_path(subj: Subject) -> Path:
    """Derived path for the axis-flipped SAX (leaves the user's input intact)."""
    name = subj.paths.cine_sax.name
    if name.endswith(".nii.gz"):
        stem = name[: -len(".nii.gz")]
        return subj.paths.anatomy_dir / f"{stem}_flipped.nii.gz"
    return subj.paths.anatomy_dir / f"{subj.paths.cine_sax.stem}_flipped.nii.gz"


def _resolve_sax_input(subj: Subject) -> Path:
    """Return the SAX path to feed CardioForm.

    When ``flip_sax`` is set, write an axis-2-flipped *copy* to a derived path
    and feed that. This is idempotent (regenerated each call) and non-destructive
    — unlike the legacy in-place flip, which double-flipped under ``--force``.
    """
    if not subj.flip_sax:
        return subj.paths.cine_sax
    flipped_path = flipped_sax_path(subj)
    logger.info("flip_sax set: writing axis-flipped SAX to %s", flipped_path.name)
    flipped = flip_content(load_nib_image(subj.paths.cine_sax), axis=2)
    save_nib_image(flipped, flipped_path, force=True)
    return flipped_path


def segment(subj: Subject, params: AnatomyParams, force: bool = False,
            runner: CommandRunner | None = None) -> Path:
    """Run CardioForm ``full_pipeline`` in Docker, writing ``seg_whole_heart``.

    Idempotent on its output (skips if present unless ``force``). Returns the
    output path.
    """
    create_workspace(subj)  # ensures anatomy_dir exists
    out = subj.paths.seg_whole_heart
    if out.exists() and not force:
        logger.info("segment skip: %s exists (use --force to re-run).", out.name)
        return out

    sax_input = _resolve_sax_input(subj)
    inputs = {
        "-sax": sax_input,
        "-ch2": subj.paths.cine_lax2,
        "-ch4": subj.paths.cine_lax4,
    }
    missing = [str(p) for p in inputs.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing CINE input(s) for CardioForm; drop them into "
            f"{subj.paths.anatomy_dir}/:\n  " + "\n  ".join(missing)
        )

    cache_dir = Path.home() / ".cache" / "cardio_form"
    cache_dir.mkdir(parents=True, exist_ok=True)

    subject_root = subj.paths.subject_dir

    def container_path(p: Path) -> str:
        return f"/data/{p.relative_to(subject_root)}"

    cmd = [
        "docker", "run", "--rm",
        *docker_user_args(),
        "-v", f"{subject_root}:/data",
        "-v", f"{cache_dir}:/.cache/cardio_form",
    ]
    if params.use_gpu:
        cmd.append("--gpus=all")
    cmd.append(params.docker_image)
    cmd += ["full_pipeline"]
    for flag, path in inputs.items():
        cmd += [flag, container_path(path)]
    cmd += [
        "--output-dir", container_path(subj.paths.anatomy_dir),
        "--output-prefix", subj.patient_id,
        "--device", params.device,
    ]

    logger.info("segment: CardioForm full_pipeline (device=%s, gpu=%s)",
                params.device, params.use_gpu)
    (runner or CommandRunner(logger=logger)).run(cmd, expected_outputs=[out])
    logger.info("segment done: %s", out.name)
    return out


# --------------------------------------------------------------------- #
# refine (Stage B) — biventricular_basic over the whole-heart seg        #
# --------------------------------------------------------------------- #
def _label_values(image) -> set[int]:
    """Distinct label values present in a sitk image."""
    import numpy as np
    import SimpleITK as sitk

    return {int(v) for v in np.unique(sitk.GetArrayFromImage(image))}


def _ensure_bundle(cfg_dir: Path, recipe) -> None:
    """Scaffold labels.yaml / parameters.json / semantic_maps/ if absent."""
    from pycemrg_image_analysis.scaffolding import ImageAnalysisScaffolder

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
    from pycemrg_image_analysis.logic import (
        ApplicationStep,
        ValveCreationContract,
        ValveRule,
        ValveSemanticRole,
    )
    from pycemrg_image_analysis.utilities import MaskOperationMode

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


def _handle_label4(subj: Subject, merge: bool) -> None:
    """Resolve CardioForm label 4 (MYO septum) before remapping."""
    from pycemrg_image_analysis.utilities import load_image, relabel_image, save_image

    action = "merging into RV blood pool" if merge else "dropping to background"
    logger.info("Label 4 (MYO septum): %s.", action)
    image = load_image(subj.paths.seg_whole_heart)
    image = relabel_image(image, {4: 3} if merge else {4: 0})
    save_image(image, subj.paths.seg_whole_heart_label4_handled)


def _log_remap(registry_path: Path, target_path: Path, mapping: dict) -> None:
    """Log the remap and warn on names that exist on only one side.

    LabelMapper matches BY NAME; a name with no counterpart never appears in the
    mapping, so its voxels are left un-remapped. That silence is what makes a
    swapped/missing CardioForm label hard to spot.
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


def _run_create(step, working, cfg_dir, target_labels, parameters, myo_logic):
    """Dispatch a recipe 'create' step (myocardium wall growing)."""
    from pycemrg_image_analysis.logic import MyocardiumSemanticRole
    from pycemrg_image_analysis.utilities.label_tools import check_required_labels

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
    """Dispatch a recipe 'valve' step."""
    from pycemrg_image_analysis.logic import ValveSemanticRole
    from pycemrg_image_analysis.utilities.label_tools import check_required_labels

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


def refine(subj: Subject, params: AnatomyParams,
           recipe_name: str = "biventricular_basic",
           force: bool = False) -> Path:
    """Refine a CardioForm whole-heart seg into a mesh-ready biv label map.

    Idempotent on its output. Steps run in recipe order; unknown/unwired step
    types are a loud error (they were silently dropped in the legacy script 6).
    """
    from pycemrg.data.labels import LabelManager, LabelMapper
    from pycemrg_image_analysis.logic import (
        MyocardiumLogic,
        MyocardiumPathBuilder,
        ValveLogic,
    )
    from pycemrg_image_analysis.recipes import get_recipe
    from pycemrg_image_analysis.utilities import (
        keep_labels_by_name,
        load_image,
        relabel_image,
        save_image,
    )
    from pycemrg_image_analysis.utilities.label_tools import check_required_labels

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
    _ensure_bundle(cfg_dir, recipe)
    registry_path = _resolve_registry(subj)

    _handle_label4(subj, merge=params.merge_label4)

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
# smooth — resample + segsmooth the refined seg                          #
# --------------------------------------------------------------------- #
@dataclass
class SmoothSegmentationParameters:
    """segsmooth argv-building knobs (isotropic values expanded to tokens)."""

    resolution: float = 0.15
    fuzz: float = 3.0
    padding: int = 0

    def _parameter_tokens(self, param, size_vector) -> list[str]:
        """Expand a scalar or length-``size_vector`` value into argv tokens.

        Returns one string per value so each becomes a separate argv element
        (segsmooth runs shell-free: ``-r RES RES RES`` needs three tokens).
        """
        if isinstance(param, (float, int)):
            parameter = [param] * size_vector
        elif len(param) == size_vector:
            parameter = param
        else:
            raise ValueError(
                f"Parameter must be a single value or a list of {size_vector}: {param!r}"
            )
        return [str(p) for p in parameter]

    def parse_resolution(self) -> list[str]:
        return self._parameter_tokens(self.resolution, 3)

    def parse_fuzz(self) -> list[str]:
        return self._parameter_tokens(self.fuzz, 1)

    def parse_padding(self) -> list[str]:
        return self._parameter_tokens(self.padding, 3)


@dataclass
class SmoothSegmentationJob:
    in_image: Path
    out_image: Path
    tags: list[int]
    params: SmoothSegmentationParameters

    def tags_to_tokens(self) -> list[str]:
        return [str(tag) for tag in self.tags]


class SegtoolsEnvironmentError(RuntimeError):
    pass


class SegtoolsRunner:
    """Runs a segtools binary (segsmooth) inside its own sourced venv env."""

    def __init__(self, runner: CommandRunner, env_path,
                 logger: logging.Logger | None = None):
        self.runner = runner
        self.env_path = Path(env_path).expanduser().resolve()
        self.logger = logger or logging.getLogger(__name__)

        if not self.env_path.exists():
            raise FileNotFoundError(
                f"segtools config file not found: {self.env_path}\n"
                f"This file should be generated during segtools installation.\n"
                f"Expected location: <segtools_installation_dir>/.venv/bin/activate"
            )

        self.logger.info("SegtoolsRunner initialized with config: %s", self.env_path)
        self._segtools_env: dict[str, str] | None = None

    def _load_environment(self) -> dict[str, str]:
        self.logger.debug("Loading segtools environment")
        env_cmd = f'source "{self.env_path}" && env'
        try:
            result = subprocess.run(
                env_cmd, shell=True, executable="/bin/bash",
                capture_output=True, text=True, check=True,
            )
        except subprocess.CalledProcessError as e:
            raise SegtoolsEnvironmentError(
                f"Could not load segtools environment from {self.env_path}.\n"
                f"Stderr: {e.stderr}"
            ) from e

        env_segtools: dict[str, str] = {}
        for line in result.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                env_segtools[key] = value

        missing_vars = [v for v in ("PATH", "VIRTUAL_ENV") if v not in env_segtools]
        if missing_vars:
            self.logger.error(
                "segtools environment is missing required variables: %s", missing_vars
            )
            raise SegtoolsEnvironmentError(
                f"segtools environment incomplete. Missing variables: {missing_vars}\n"
                f"The environment folder/file may be corrupted or incomplete."
            )
        self.logger.info(
            "segtools environment loaded successfully with %d variables",
            len(env_segtools),
        )
        return env_segtools

    @property
    def segtools_env(self) -> dict[str, str]:
        if self._segtools_env is None:
            self._segtools_env = self._load_environment()
        return self._segtools_env

    def _build_command(self, job: SmoothSegmentationJob) -> list[str]:
        return [
            "segsmooth",
            "-l", *job.tags_to_tokens(),
            "--fuzz-factor", *job.params.parse_fuzz(),
            "-r", *job.params.parse_resolution(),
            "--padding", *job.params.parse_padding(),
            "--voxel-units",
            job.in_image,
            job.out_image,
        ]

    def dry_run(self, job: SmoothSegmentationJob) -> None:
        self.runner.dry_run(cmd=self._build_command(job))

    def segsmooth(self, job: SmoothSegmentationJob) -> str:
        return self.runner.run(
            cmd=self._build_command(job),
            expected_outputs=[job.out_image],
            env=self.segtools_env,
        )


def smooth(subj: Subject, params: SmoothParams,
           force: bool = False, dry_run: bool = False) -> Path:
    """Resample + segsmooth the refined seg into ``seg_anatomy_smooth``.

    Reads ``seg_anatomy_refined`` (never mutates it) and writes a distinct NRRD.
    Idempotent on its output. Requires ``subj.segtools_dir``.
    """
    from pycemrg_image_analysis.utilities import (
        PyCemrgInterp,
        get_labels_plain,
        keep_largest_structure,
        load_image,
        resample_to_isotropic,
        save_image,
    )

    in_image_path = subj.paths.seg_anatomy_refined
    resampled_path = subj.paths.seg_anatomy_resampled
    out = subj.paths.seg_anatomy_smooth

    if not in_image_path.exists():
        raise FileNotFoundError(
            f"Refined segmentation not found: {in_image_path}. "
            "Run `bivbuilder-anatomy refine` first."
        )
    if out.exists() and not force:
        logger.info("smooth skip: %s exists (use --force).", out.name)
        return out
    if subj.segtools_dir is None:
        raise ValueError(
            "segtools_dir is not configured. Set `segtools_dir` in config.yaml "
            "(dir holding .venv/bin/activate) — `anatomy smooth` needs it."
        )

    aux_in = resample_to_isotropic(
        image=load_image(in_image_path),
        target_spacing=params.resample_spacing,
        interpolator=PyCemrgInterp.nearest,
    )
    logger.info("Resampled %s -> %s (%.3f mm isotropic).",
                in_image_path.name, resampled_path.name, params.resample_spacing)
    save_image(keep_largest_structure(aux_in), resampled_path)

    job = SmoothSegmentationJob(
        in_image=resampled_path,
        out_image=out,
        tags=get_labels_plain(image=aux_in, remove_bck_label=True, background_label=0),
        params=SmoothSegmentationParameters(
            resolution=params.smooth_resolution,
            fuzz=params.fuzz,
            padding=params.padding,
        ),
    )

    runner = SegtoolsRunner(
        runner=CommandRunner(logger=logger),
        env_path=Path(subj.segtools_dir) / ".venv/bin/activate",
        logger=logger,
    )

    if dry_run:
        runner.dry_run(job=job)
        return out

    runner.segsmooth(job=job)
    logger.info("smooth done: %s", out)
    # segsmooth has just dropped the rotation and mangled the spacing. Capture
    # what was true either side of it, while both NRRDs are still on disk.
    write_frame_sidecar(subj, capture_frame(subj))
    return out


# --------------------------------------------------------------------- #
# mesh — refined/smooth seg -> .inr -> meshtools3d tet mesh              #
# --------------------------------------------------------------------- #
def mesh_source(subj: Subject) -> Path:
    """The segmentation to mesh: prefer the smooth output, else the refined.

    ``smooth`` writes ``seg_anatomy_smooth`` as a distinct file; when it is
    present it supersedes the coarse refined seg. Smoothing stays optional,
    so this is a runtime check rather than a contract decision — which is why
    it lives here and not on ``SubjectPaths``.
    """
    smooth_seg = subj.paths.seg_anatomy_smooth
    return smooth_seg if smooth_seg.exists() else subj.paths.seg_anatomy_refined


def inr_path(subj: Subject) -> Path:
    """The ``.inr`` matching whichever segmentation ``mesh_source`` picked."""
    if mesh_source(subj) == subj.paths.seg_anatomy_smooth:
        return subj.paths.seg_anatomy_smooth_inr
    return subj.paths.seg_anatomy_refined_inr


def to_inr(subj: Subject, force: bool = False) -> Path:
    """Convert the segmentation to ``.inr`` — meshtools3d's only input format."""
    import SimpleITK as sitk

    from pycemrg_image_analysis.utilities import convert_image_to_inr, load_image

    src = mesh_source(subj)
    dst = inr_path(subj)
    if dst.exists() and not force:
        logger.info("convert skip: %s exists (use --force).", dst.name)
        return dst
    if not src.exists():
        raise FileNotFoundError(
            f"No segmentation to mesh: {src}. Run `bivbuilder-anatomy refine` "
            f"(and optionally `bivbuilder-anatomy smooth`) first."
        )

    image = load_image(src)
    array = sitk.GetArrayFromImage(image)
    logger.info("Source: %s", src.name)
    logger.info("  dtype=%s  spacing=%s  size=%s  labels=%s",
                array.dtype, image.GetSpacing(), image.GetSize(),
                sorted({int(v) for v in
                        set(array.flatten()[::max(1, array.size // 10000)])}))
    # INR headers carry no origin: the image origin is NOT written, so the mesh
    # comes out in a space translated by exactly this vector. It matters the
    # moment you fuse the mesh back with anything in image space (e.g. scar).
    logger.info("  origin=%s  <-- dropped by the INR format", image.GetOrigin())

    dst.parent.mkdir(parents=True, exist_ok=True)
    convert_image_to_inr(image, dst)  # takes the sitk.Image, not a path
    logger.info("convert done: %s", dst)
    return dst


M3D_TOPOLOGY_DEFAULTS: dict[str, str] = {
    "topology_tags": "2,103,201,202,203,204",
    "fix_pinches": "1",
    "expected_surfaces": "3",
    "expected_genus": "0",
}

# meshtools3d exit code when the mesh is written but fails the topology check.
M3D_EXIT_TOPOLOGY = 2


def _mesh_overrides(params: MeshParams,
                    overrides: dict[str, dict[str, str]] | None) -> dict:
    """Merge the promoted MeshParams knobs with the user's ``--set`` values.

    ``--set`` wins, so ``--set output.out_vtk=1`` still re-enables what the
    config default turned off.
    """
    merged: dict[str, dict[str, str]] = {
        "output": {"out_vtk": "1" if params.out_vtk else "0"},
        # meshtools3d >= 2.1.0 topology repair and check (recommended set,
        # tested on 48 Stanford hearts). A failed check exits with code 2;
        # see build_mesh. Older builds do not know these keys.
        "meshing": dict(M3D_TOPOLOGY_DEFAULTS),
    }
    for section, kvs in (overrides or {}).items():
        merged.setdefault(section, {}).update(kvs)
    return merged


def build_mesh(subj: Subject, params: MeshParams,
               overrides: dict[str, dict[str, str]] | None = None,
               output_name: str | None = None,
               force: bool = False) -> Path:
    """Run meshtools3d on the ``.inr``, then convert the CARP mesh to VTK.

    Returns the output directory. Idempotent on the mesh outputs.
    """
    from pycemrg_meshing import MeshingJob, MeshtoolsRunner

    from cemrg_bivbuilder.pipeline.meshtool import build_meshtool_wrapper

    seg_inr = inr_path(subj)
    if not seg_inr.exists():
        raise FileNotFoundError(
            f"No .inr to mesh: {seg_inr}. Run `bivbuilder-anatomy mesh "
            f"--stage convert` first."
        )

    out_dir = subj.paths.heart_mesh_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name = output_name or subj.paths.heart_mesh_base.name
    parfile = (out_dir / f"{name}.par" if output_name
               else subj.paths.heart_mesh_parfile)
    mesh_base = out_dir / name
    vtk_out = mesh_base.with_suffix(".vtk")

    job = MeshingJob.create(
        segmentation_path=seg_inr,   # already .inr, so no converter needed
        output_dir=out_dir,          # absolute -> [output] outdir
        output_name=name,            # -> [output] name (basename, no extension)
        parfile_path=parfile,
    )
    mesh_params = job.to_parameters(overrides=_mesh_overrides(params, overrides))
    expected = job.expected_outputs(mesh_params)

    if expected and all(p.exists() for p in expected) and vtk_out.exists() \
            and not force:
        logger.info("mesh skip: outputs exist in %s (use --force).", out_dir)
        return out_dir

    mesh_params.save(parfile)
    logger.info("Wrote parfile: %s", parfile)
    for section in ("segmentation", "meshing", "output"):
        for key, value in mesh_params.create_dict().get(section, {}).items():
            logger.info("  [%s] %s = %s", section, key, value)

    # meshtools3d — the in-house volumetric mesher. NOT meshtool (below).
    runner = MeshtoolsRunner(binary_path=subj.meshtools3d_bin, logger=logger)
    logger.info("meshtools3d: %s", runner.resolve_binary())
    # run() takes the JOB (it reads job.parfile_path itself, which is why the
    # params.save above must happen first) and returns a MeshingResult.
    from pycemrg.system import CommandExecutionError

    flag = out_dir / f"{name}.TOPOLOGY_CHECK_FAILED.txt"
    flag.unlink(missing_ok=True)
    try:
        result = runner.run(job)
    except CommandExecutionError as err:
        # Exit 2: meshtools3d wrote the mesh but its topology check failed
        # (e.g. surface pinch vertices with the void on both sides). Keep the
        # mesh, warn, and leave a flag file so batch scripts can list it.
        # Any other non-zero exit is a real error.
        if err.returncode != M3D_EXIT_TOPOLOGY or not all(
                p.exists() for p in expected):
            raise
        lines = [ln for ln in (err.stderr or "").splitlines()
                 if "TOPOLOGY CHECK FAILED" in ln] or ["exit code 2"]
        flag.write_text("\n".join(lines) + "\n")
        for ln in lines:
            logger.warning("meshtools3d: %s", ln)
        logger.warning("Mesh kept, but check it (flag: %s).", flag)
        from types import SimpleNamespace
        result = SimpleNamespace(outdir=out_dir)
    logger.info("meshtools3d finished; outdir=%s", result.outdir)

    # meshtool — CARP's mesh utility, a different program with a different
    # install. It produces the VTK, because meshtools3d's own out_vtk writer is
    # unreliable (hence MeshParams.out_vtk defaulting to off).
    meshtool = build_meshtool_wrapper(subj, logger)
    meshtool.convert(
        input_mesh_path=result.outdir / name,
        output_mesh_path=result.outdir / name,
        ifmt="carp_txt",
        ofmt="vtk",
    )
    logger.info("mesh done: %s", out_dir)
    return out_dir


def mesh(subj: Subject, params: MeshParams,
         overrides: dict[str, dict[str, str]] | None = None,
         output_name: str | None = None,
         stage: str = "all",
         force: bool = False) -> Path:
    """Run the mesh substages: ``convert`` (.inr), then ``mesh`` (meshtools3d).

    Returns the ``.inr`` for ``stage="convert"``, else the mesh output dir.
    """
    out: Path = inr_path(subj)
    if stage in ("all", "convert"):
        out = to_inr(subj, force=force)
    if stage in ("all", "mesh"):
        out = build_mesh(subj, params, overrides=overrides,
                         output_name=output_name, force=force)
        # meshtools3d pins the mesh to the .inr array corner, so until this is
        # composed the mesh has no relation to the image it came from. Warn
        # rather than raise: the mesh itself is fine, and `frame` can be re-run.
        if output_name is None:
            frame(subj, check=True, strict=False)
        else:
            logger.info("Custom mesh name %r: run `bivbuilder-anatomy frame` "
                        "separately to write the mesh->world transform.",
                        output_name)
    return out


# --------------------------------------------------------------------- #
# frame — recover the world frame segsmooth and the INR format discard   #
# --------------------------------------------------------------------- #
# segtools is third-party and is NOT modified here. It reads NRRD spacing as the
# diagonal of `space directions` whenever the header has no `spacings` key --
# which is always, because SimpleITK writes the matrix form. For an oblique
# acquisition that diagonal is `spacing * cos(theta)`, carrying a sign, so the
# smoothed volume comes out mirrored on every axis whose entry is negative,
# anisotropically stretched, and stripped of its rotation. `convert_image_to_inr`
# then drops the origin, and meshtools3d rescales to micrometres.
#
# The composition is linear, so it inverts exactly. `smooth` captures the
# geometry either side of segsmooth; this stage composes the inverse and checks
# it against the reference segmentation.
FRAME_SCHEMA = "bivbuilder.anatomy.frame/1"

# The heart mesh covers the same anatomy as the reference segmentation, so both
# containment and centroid mean something. Measured over the first cohort
# (n=18): 93.8-96.5% of nodes contained, worst centroid delta 1.71 mm, against
# <= 11.1% contained with no correction at all. These thresholds sit outside
# that spread, so they catch a broken frame rather than an unusual subject.
MIN_FOREGROUND_HIT = 0.90
MAX_CENTROID_DELTA_MM = 3.0

# The myocardium model is an extracted, tag-simplified SUBSET of that anatomy --
# a hollow shell, proportionally far more surface than volume, so boundary
# rounding costs it about five points (measured 86.3-92.8% over the same
# cohort). Its centroid is legitimately offset from the whole segmentation's,
# by up to 5.8 mm, so that comparison carries no signal and is not made. This
# floor only catches a grossly wrong frame; the heart mesh is the real check.
MIN_MODEL_FOREGROUND_HIT = 0.80


@dataclass(frozen=True)
class FrameCheck:
    """What the recovered transform does to one mesh.

    ``centroid_delta_mm`` is ``None`` where the mesh covers only part of the
    reference, which makes the comparison meaningless rather than merely noisy.
    """

    mesh: str
    role: str                  # "heart" (whole anatomy) | "model" (subset)
    nodes: int
    hit_before: float          # fraction of nodes inside the reference seg
    hit_after: float
    centroid_delta_mm: float | None
    bbox_delta_mm: tuple[float, float, float]
    min_hit: float

    def passed(self) -> bool:
        if self.hit_after < self.min_hit:
            return False
        if self.centroid_delta_mm is None:
            return True
        return self.centroid_delta_mm <= MAX_CENTROID_DELTA_MM


def _nrrd_header(path: Path) -> dict:
    import nrrd
    return nrrd.read_header(str(path))


def capture_frame(subj: Subject) -> "SmoothFrame":
    """Read the geometry either side of segsmooth off disk.

    Both files are needed and neither is sufficient: the resampled input is the
    only record of the rotation segsmooth drops, and the smooth output is the
    only record of where segsmooth put its origin.
    """
    import numpy as np
    from pycemrg_image_analysis.utilities import SmoothFrame

    src, out = subj.paths.seg_anatomy_resampled, subj.paths.seg_anatomy_smooth
    for path, what in ((src, "resampled segsmooth input"),
                       (out, "segsmooth output")):
        if not path.exists():
            raise FileNotFoundError(
                f"Cannot capture the anatomy frame: {what} missing at {path}. "
                "Re-run `bivbuilder-anatomy smooth --force`."
            )

    head_in, head_out = _nrrd_header(src), _nrrd_header(out)
    if "space directions" not in head_in:
        raise ValueError(
            f"{src.name} carries no 'space directions', so the rotation "
            "segsmooth dropped cannot be recovered from it."
        )
    if "spacings" not in head_out:
        raise ValueError(
            f"{out.name} carries no 'spacings', so the smooth grid size is "
            "unknown. Re-run `bivbuilder-anatomy smooth --force`."
        )

    directions = np.asarray(head_in["space directions"], dtype=float)
    origin = np.asarray(head_in.get("space origin", (0.0, 0.0, 0.0)), dtype=float)
    if "axis mins" in head_out:
        smooth_origin = np.asarray(head_out["axis mins"], dtype=float)
    else:
        # segtools writes `axis mins` only when given a padding, which
        # SmoothParams always supplies. Without one it keeps the input origin.
        logger.warning("%s has no 'axis mins'; assuming segsmooth kept the "
                       "input origin.", out.name)
        smooth_origin = origin

    return SmoothFrame(
        resampled_direction_rows=tuple(
            tuple(float(v) for v in row) for row in directions),
        resampled_origin=tuple(float(v) for v in origin),
        resampled_spacing=tuple(
            float(v) for v in np.linalg.norm(directions, axis=1)),
        resampled_size=tuple(int(v) for v in head_in["sizes"]),
        smooth_origin=tuple(float(v) for v in smooth_origin),
        smooth_spacing=tuple(float(v) for v in head_out["spacings"]),
        smooth_size=tuple(int(v) for v in head_out["sizes"]),
    )


def write_frame_sidecar(subj: Subject, frame_data: "SmoothFrame") -> Path:
    """Persist the captured geometry beside the segmentation.

    After this, recovery no longer depends on the resampled NRRD surviving.
    """
    from dataclasses import asdict

    from pycemrg_image_analysis.utilities import believed_spacing

    believed = believed_spacing(frame_data)
    payload = {
        "schema": FRAME_SCHEMA,
        "patient_id": subj.patient_id,
        "frame": asdict(frame_data),
        "segsmooth_believed_spacing": [float(v) for v in believed],
        "note": (
            "segtools reads diag(space directions) as spacing when the NRRD "
            "header has no 'spacings' key (segtools/image/extraio.py:140-142). "
            "For an oblique acquisition that diagonal is spacing*cos(theta) "
            "with a sign, so the smooth output is mirrored on the negative "
            "axes and anisotropically stretched. This file records what was "
            "true before that happened."
        ),
    }
    path = subj.paths.anatomy_frame_sidecar
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("Captured anatomy frame: %s", path.name)
    logger.info("  segsmooth believed spacing=%s (true %s)",
                [round(float(v), 4) for v in believed],
                [round(v, 4) for v in frame_data.resampled_spacing])
    return path


def read_frame_sidecar(subj: Subject) -> "SmoothFrame":
    """Load a previously captured frame."""
    from pycemrg_image_analysis.utilities import SmoothFrame

    path = subj.paths.anatomy_frame_sidecar
    payload = json.loads(path.read_text())
    schema = payload.get("schema")
    if schema != FRAME_SCHEMA:
        raise ValueError(
            f"{path.name} has schema {schema!r}, expected {FRAME_SCHEMA!r}. "
            "Delete it and re-run `bivbuilder-anatomy frame --force`."
        )
    raw = payload["frame"]
    return SmoothFrame(
        resampled_direction_rows=tuple(
            tuple(float(v) for v in row)
            for row in raw["resampled_direction_rows"]),
        resampled_origin=tuple(float(v) for v in raw["resampled_origin"]),
        resampled_spacing=tuple(float(v) for v in raw["resampled_spacing"]),
        resampled_size=tuple(int(v) for v in raw["resampled_size"]),
        smooth_origin=tuple(float(v) for v in raw["smooth_origin"]),
        smooth_spacing=tuple(float(v) for v in raw["smooth_spacing"]),
        smooth_size=tuple(int(v) for v in raw["smooth_size"]),
    )


def load_frame(subj: Subject, force: bool = False) -> "SmoothFrame":
    """The captured frame, capturing and persisting it first if needed.

    This is the backfill path for subjects meshed before the capture existed:
    the two NRRD headers still hold everything required.
    """
    if subj.paths.anatomy_frame_sidecar.exists() and not force:
        return read_frame_sidecar(subj)
    frame_data = capture_frame(subj)
    write_frame_sidecar(subj, frame_data)
    return frame_data


def rescale_factor(parfile: Path) -> float:
    """``[meshing] rescaleFactor`` from a meshtools3d parfile.

    Read rather than assumed: it decides whether mesh points are micrometres or
    millimetres, and getting it wrong scales the mesh by 1000.
    """
    import configparser

    from pycemrg_image_analysis.utilities import DEFAULT_RESCALE_FACTOR

    if not parfile.exists():
        logger.warning("No parfile at %s; assuming rescaleFactor=%s.",
                       parfile, DEFAULT_RESCALE_FACTOR)
        return DEFAULT_RESCALE_FACTOR
    parser = configparser.ConfigParser()
    parser.read(parfile)
    try:
        # ConfigParser lowercases keys, so the .par's "rescaleFactor" arrives
        # here as "rescalefactor".
        return float(parser["meshing"]["rescalefactor"])
    except (KeyError, ValueError):
        logger.warning("%s has no readable [meshing] rescaleFactor; assuming "
                       "%s.", parfile.name, DEFAULT_RESCALE_FACTOR)
        return DEFAULT_RESCALE_FACTOR


def mesh_world_affine(subj: Subject, force: bool = False) -> "np.ndarray":
    """The 4x4 taking this subject's mesh nodes to world LPS millimetres.

    Which arithmetic applies depends on what was meshed. A mesh built from the
    smooth output carries segsmooth's distortion; one built straight from the
    refined segmentation carries only the INR format's origin loss.
    """
    import SimpleITK as sitk

    from pycemrg_image_analysis.utilities import (
        image_mesh_to_world_affine,
        load_image,
        mesh_to_world_affine,
    )

    factor = rescale_factor(subj.paths.heart_mesh_parfile)
    source = mesh_source(subj)
    if source == subj.paths.seg_anatomy_smooth:
        return mesh_to_world_affine(load_frame(subj, force=force), factor)

    logger.info("Mesh source is %s (no segsmooth), so only the INR origin loss "
                "applies.", source.name)
    image: sitk.Image = load_image(source)
    import numpy as np
    return image_mesh_to_world_affine(
        direction_columns=np.asarray(image.GetDirection(), float).reshape(3, 3),
        origin=image.GetOrigin(),
        rescale_factor=factor,
    )


def write_mesh_to_world(subj: Subject, affine: "np.ndarray",
                        path: Path | None = None) -> Path:
    """Write the 4x4 as text, with the convention stated in the header."""
    import numpy as np

    out = path or subj.paths.mesh_to_world
    out.parent.mkdir(parents=True, exist_ok=True)
    factor = rescale_factor(subj.paths.heart_mesh_parfile)
    units = "micrometres" if factor == 1000.0 else f"mesh units (rescale {factor:g})"
    header = "\n".join(
        "# " + line for line in (
            "mesh -> world affine, 4x4, row-major.",
            f"Input : {subj.paths.heart_mesh_base.name}.pts node coordinates, {units}.",
            "Output: world LPS millimetres — the frame of "
            f"{subj.paths.seg_anatomy_refined.name} as SimpleITK reads it.",
            "        For RAS (nibabel, NIfTI on disk) negate rows 0 and 1.",
            "Apply : world = A[:3,:3] @ p + A[:3,3]",
            "Recovers the rotation, mirroring and anisotropic stretch dropped by",
            "segsmooth, plus the origin dropped by the INR format.",
            "Written by `bivbuilder-anatomy frame`. Do not hand-edit.",
        )
    )
    np.savetxt(out, np.asarray(affine, dtype=float), fmt="%.12g",
               header=header, comments="")
    logger.info("Wrote mesh->world transform: %s", out)
    return out


def _index_affine(image: "sitk.Image") -> "np.ndarray":
    """Voxel (x, y, z) -> world LPS mm, from a SimpleITK image."""
    import numpy as np

    affine = np.eye(4)
    affine[:3, :3] = (np.asarray(image.GetDirection(), float).reshape(3, 3)
                      @ np.diag(np.asarray(image.GetSpacing(), float)))
    affine[:3, 3] = np.asarray(image.GetOrigin(), float)
    return affine


def _foreground_hit_rate(points: "np.ndarray", image: "sitk.Image") -> float:
    """Fraction of world-space points landing on a labelled voxel."""
    import numpy as np
    import SimpleITK as sitk

    from pycemrg_image_analysis.utilities import apply_affine

    array = sitk.GetArrayFromImage(image)          # (z, y, x)
    size = np.asarray(image.GetSize())             # (x, y, z)
    index = np.rint(
        apply_affine(np.linalg.inv(_index_affine(image)), points)).astype(int)
    inside = np.all((index >= 0) & (index < size), axis=1)
    hits = np.zeros(len(index), dtype=bool)
    chosen = index[inside]
    hits[inside] = array[chosen[:, 2], chosen[:, 1], chosen[:, 0]] > 0
    return float(hits.mean()) if len(hits) else 0.0


def _foreground_world(image: "sitk.Image") -> "np.ndarray":
    """World coordinates of every labelled voxel."""
    import numpy as np
    import SimpleITK as sitk

    from pycemrg_image_analysis.utilities import apply_affine

    voxels = np.argwhere(sitk.GetArrayFromImage(image) > 0)   # (z, y, x)
    return apply_affine(_index_affine(image), voxels[:, ::-1].astype(float))


def check_mesh_frame(pts_path: Path, affine: "np.ndarray",
                     reference: "sitk.Image", factor: float,
                     role: str = "heart") -> FrameCheck:
    """Measure the transform by where the mesh nodes land.

    The reference is the refined segmentation: the last artefact in the arm that
    still carries a trustworthy world frame.

    ``role`` says how much of that reference the mesh is expected to cover, which
    decides the containment floor and whether a centroid comparison is made.
    """
    import numpy as np

    from pycemrg_image_analysis.utilities import apply_affine
    from pycemrg_model_creation.utilities.mesh import read_pts

    points = read_pts(pts_path)
    world = apply_affine(affine, points)
    # Dividing by the rescale factor is what the mesh gets today with no frame
    # correction at all -- the baseline the fix has to beat.
    before = _foreground_hit_rate(points / factor, reference)
    after = _foreground_hit_rate(world, reference)

    seg_world = _foreground_world(reference)
    bbox = np.abs(np.concatenate([
        world.min(0) - seg_world.min(0), world.max(0) - seg_world.max(0),
    ]).reshape(2, 3)).max(0)
    # A hollow shell still spans the full bounding box, so bbox stays meaningful
    # for both roles; the centroid does not.
    #
    # A large bbox delta alongside good containment is not a frame error:
    # `smooth` runs keep_largest_structure, so a reference carrying a
    # disconnected island (one subject of the first cohort had a 9646-voxel
    # second component, 16 mm past the mesh) legitimately extends beyond it.
    return FrameCheck(
        mesh=pts_path.name,
        role=role,
        nodes=len(points),
        hit_before=before,
        hit_after=after,
        centroid_delta_mm=(
            float(np.linalg.norm(world.mean(0) - seg_world.mean(0)))
            if role == "heart" else None),
        bbox_delta_mm=tuple(float(v) for v in bbox),
        min_hit=(MIN_FOREGROUND_HIT if role == "heart"
                 else MIN_MODEL_FOREGROUND_HIT),
    )


def frame(subj: Subject, force: bool = False, check: bool = True,
          emit_world_pts: bool = False, strict: bool = True) -> Path:
    """Compose, write and verify the mesh -> world transform.

    Also backfills subjects meshed before the capture existed: the two NRRD
    headers still hold everything the recovery needs, so no re-run of ``smooth``
    or ``mesh`` is required.

    ``strict=False`` logs a failed verification instead of raising, so a mesh
    build is not undone by a frame it cannot fix. The dedicated ``frame``
    command keeps ``strict=True`` and is the authoritative check.

    Returns the path of the written transform.
    """
    from pycemrg_image_analysis.utilities import load_image, lps_to_ras

    import numpy as np

    affine = mesh_world_affine(subj, force=force)
    out = write_mesh_to_world(subj, affine)
    logger.info("  mesh->world LPS:")
    for row in np.asarray(affine):
        logger.info("    %s", "  ".join(f"{v: .6g}" for v in row))
    logger.info("  (RAS row 0/1 signs flipped: %s)",
                "  ".join(f"{v: .6g}" for v in lps_to_ras(affine)[0]))

    if emit_world_pts:
        # Kept so the runbook's old incantation still works. The emission is
        # `world`'s job now, which is why this delegates rather than duplicates.
        logger.warning("--emit-world-pts is deprecated; run "
                       "`bivbuilder-anatomy world -p %s` instead.",
                       subj.patient_id)
        world(subj, force=force, check=False)

    if not check:
        return out

    reference_path = subj.paths.seg_anatomy_refined
    if not reference_path.exists():
        logger.warning("No refined segmentation at %s; skipping verification.",
                       reference_path)
        return out
    reference = load_image(reference_path)
    factor = rescale_factor(subj.paths.heart_mesh_parfile)

    # `model` preserves node coordinates verbatim, so the myocardium mesh sits
    # in exactly the same frame and takes the same transform -- it is checked
    # for reassurance, under looser criteria, not because it could differ.
    candidates = [(subj.paths.heart_mesh_base.with_suffix(".pts"), "heart"),
                  (subj.paths.myo_mesh_base.with_suffix(".pts"), "model")]
    failures: list[FrameCheck] = []
    checked = 0
    for pts_path, role in candidates:
        if not pts_path.exists():
            continue
        checked += 1
        result = check_mesh_frame(pts_path, affine, reference, factor, role=role)
        centroid = ("n/a (subset of the reference)"
                    if result.centroid_delta_mm is None
                    else f"{result.centroid_delta_mm:.2f} mm")
        logger.info("%s [%s]: %d nodes, in-segmentation %.1f%% -> %.1f%%, "
                    "centroid delta %s, bbox delta %s mm",
                    result.mesh, result.role, result.nodes,
                    100 * result.hit_before, 100 * result.hit_after,
                    centroid, [round(v, 2) for v in result.bbox_delta_mm])
        if not result.passed():
            failures.append(result)

    if check and checked == 0:
        logger.warning("No mesh found to verify; wrote the transform unchecked.")
    if failures:
        detail = "; ".join(
            f"{f.mesh} [{f.role}]: {100 * f.hit_after:.1f}% in segmentation "
            f"(needs {100 * f.min_hit:.0f}%)"
            + ("" if f.centroid_delta_mm is None
               else f", centroid delta {f.centroid_delta_mm:.2f} mm "
                    f"(needs <= {MAX_CENTROID_DELTA_MM:g} mm)")
            for f in failures)
        message = (
            f"Recovered frame failed verification for {subj.patient_id} "
            f"({detail}). The mesh and the captured frame may not belong to "
            "the same run — re-run `smooth` and `mesh`."
        )
        if strict:
            raise ValueError(message)
        logger.error("%s", message)
    return out


# --------------------------------------------------------------------- #
# world — mesh nodes carried into world LPS mm, as CARP text and VTK     #
# --------------------------------------------------------------------- #
def _world_failure_message(subj: Subject, failures: list[FrameCheck]) -> str:
    """The same complaint `frame` makes, for the meshes `world` emitted."""
    detail = "; ".join(
        f"{f.mesh} [{f.role}]: {100 * f.hit_after:.1f}% in segmentation "
        f"(needs {100 * f.min_hit:.0f}%)"
        + ("" if f.centroid_delta_mm is None
           else f", centroid delta {f.centroid_delta_mm:.2f} mm "
                f"(needs <= {MAX_CENTROID_DELTA_MM:g} mm)")
        for f in failures)
    return (
        f"World-space meshes failed verification for {subj.patient_id} "
        f"({detail}). They were still written, but do not feed them to "
        "`bivbuilder-scar` — re-run `smooth` and `mesh` first."
    )


def world(subj: Subject, force: bool = False, check: bool = True) -> list[Path]:
    """Carry the meshes into world LPS millimetres and convert them to VTK.

    The meshes leave `mesh`/`model` pinned to the ``.inr`` array corner in
    micrometres, which is no coordinate system at all. `frame` composes the
    affine that fixes that; this applies it, and hands the result to meshtool
    as VTK, because that is what the cardioscar arm reads
    (``pipeline.cardioscar.resolve_scar_mesh``).

    Both meshes are carried: the myocardium model because cardioscar consumes
    it, the heart mesh because it is what you open against the segmentation to
    see the frame is right.

    The ``.lon`` is deliberately **not** copied across. Fibre vectors are
    tangent directions, so they would need ``normalise(A[:3,:3] @ v)`` applied;
    A carries rotation *and* an anisotropic stretch, so a verbatim copy would
    leave the fibres in the pre-rotation frame while the nodes have moved.
    Today's ``.lon`` is a placeholder, so nothing is lost by omitting it.

    Returns the world-space ``.vtk`` paths that exist when it finishes.
    """
    import shutil

    from pycemrg_image_analysis.utilities import apply_affine, load_image
    from pycemrg_model_creation.utilities.mesh import read_pts, write_pts

    from cemrg_bivbuilder.pipeline.meshtool import build_meshtool_wrapper

    affine = mesh_world_affine(subj)

    # `model` preserves node coordinates verbatim, so both meshes sit in the
    # same frame and take the same affine.
    candidates = [
        (subj.paths.heart_mesh_base, subj.paths.heart_mesh_world_base, "heart"),
        (subj.paths.myo_mesh_base, subj.paths.myo_mesh_world_base, "model"),
    ]

    present: list[tuple[Path, Path, str]] = []
    pending: list[Path] = []     # world bases still needing a meshtool convert
    for src, dst, role in candidates:
        src_pts = src.with_suffix(".pts")
        if not src_pts.exists():
            logger.info("No %s mesh at %s; skipping.", role, src_pts.name)
            continue
        src_elem = src.with_suffix(".elem")
        if not src_elem.exists():
            logger.warning("%s has no %s; skipping the %s mesh.",
                           src_pts.name, src_elem.name, role)
            continue
        present.append((src, dst, role))

        if dst.with_suffix(".vtk").exists() and not force:
            logger.info("world skip [%s]: %s exists (use --force to rebuild).",
                        role, dst.with_suffix(".vtk").name)
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        write_pts(apply_affine(affine, read_pts(src_pts)), dst.with_suffix(".pts"))
        logger.info("Wrote world-space nodes [%s]: %s",
                    role, dst.with_suffix(".pts").name)
        # Connectivity is frame-independent, so the elements come across as-is.
        shutil.copyfile(src_elem, dst.with_suffix(".elem"))
        if src.with_suffix(".lon").exists():
            logger.info("  %s not carried: fibre vectors need the affine "
                        "applied, not a copy.", src.with_suffix(".lon").name)
        pending.append(dst)

    if not present:
        logger.warning("No mesh to carry into world space. Run "
                       "`bivbuilder-anatomy mesh` (and `model`) first.")
        return []

    if pending:
        try:
            meshtool = build_meshtool_wrapper(subj, logger)
        except (ValueError, FileNotFoundError) as exc:
            logger.warning(
                "No meshtool available, so the CARP text meshes were written "
                "but not converted: %s", exc)
            for base in pending:
                logger.warning(
                    "  meshtool convert -imsh=%s -omsh=%s "
                    "-ifmt=carp_txt -ofmt=vtk", base, base)
        else:
            for base in pending:
                # Extension-less base paths: the wrapper derives its expected
                # output with with_suffix, which REPLACES a suffix, so passing
                # <name>.pts here would look for <name>.vtk beside a mesh
                # meshtool wrote as <name>.pts.vtk.
                meshtool.convert(input_mesh_path=base, output_mesh_path=base,
                                 ifmt="carp_txt", ofmt="vtk")

    if check:
        reference_path = subj.paths.seg_anatomy_refined
        if not reference_path.exists():
            logger.warning("No refined segmentation at %s; skipping "
                           "verification.", reference_path)
        else:
            reference = load_image(reference_path)
            factor = rescale_factor(subj.paths.heart_mesh_parfile)
            failures: list[FrameCheck] = []
            for src, _dst, role in present:
                result = check_mesh_frame(src.with_suffix(".pts"), affine,
                                          reference, factor, role=role)
                centroid = ("n/a (subset of the reference)"
                            if result.centroid_delta_mm is None
                            else f"{result.centroid_delta_mm:.2f} mm")
                logger.info("%s [%s]: %d nodes, in-segmentation %.1f%% -> "
                            "%.1f%%, centroid delta %s, bbox delta %s mm",
                            result.mesh, result.role, result.nodes,
                            100 * result.hit_before, 100 * result.hit_after,
                            centroid, [round(v, 2) for v in result.bbox_delta_mm])
                if not result.passed():
                    failures.append(result)
            if failures:
                raise ValueError(_world_failure_message(subj, failures))

    out = [dst.with_suffix(".vtk") for _src, dst, _role in present
           if dst.with_suffix(".vtk").exists()]
    for path in out:
        logger.info("world done: %s", path)
    return out


# --------------------------------------------------------------------- #
# model — biv tet mesh -> myocardium-only model                          #
# --------------------------------------------------------------------- #
# Element tags are NOT stable across subjects. Half a cohort carries the native
# scheme that `refine`'s labels.yaml fed in (1:2:3:103:201:202:203:204); half
# comes out compacted to 1..8, because segsmooth renumbers the sorted label set
# positionally. So the mapping from tag to structure is not a constant in this
# module -- it is a per-subject registry the user owns, resolved below.
_MYOCARDIUM_GROUP = "MYOCARDIUM"

# What `model` extracts: the myocardium AND the valve planes. The valves are in
# the set because the downstream surface extraction defines the ventricular base
# as the myocardium/valve interface -- a mesh with no valve elements yields no
# base surface and nothing raises. `_MYOCARDIUM_GROUP` stays the fallback for
# registries written before this group existed.
_MODEL_GROUP = "MODEL"


def scan_mesh_tags(subj: Subject) -> dict[int, int]:
    """Count elements per tag in the biv mesh (last column of ``.elem``).

    A full scan of a large text file, but it is the only way to know which tag
    scheme this subject's mesh is in, and knowing that is what stops a run
    silently producing an empty myocardium.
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


def resolve_mesh_registry(subj: Subject) -> Path | None:
    """Which *source* tag registry applies — subject override beats project.

    Same precedence, and the same reason, as ``labels.resolve_label_registry``:
    the scheme varies per subject and a shared file cannot express that.
    Returns None when neither exists, so callers that only report (``labels
    mesh``) can say so instead of raising.
    """
    if subj.paths.mesh_labels_subject.exists():
        return subj.paths.mesh_labels_subject
    if subj.paths.mesh_labels_project.exists():
        return subj.paths.mesh_labels_project
    return None


def require_mesh_registry(subj: Subject) -> Path:
    """``resolve_mesh_registry`` for callers that cannot proceed without one."""
    found = resolve_mesh_registry(subj)
    if found is None:
        raise FileNotFoundError(
            f"No source tag registry. Expected a per-subject override at "
            f"{subj.paths.mesh_labels_subject}, or a project default at "
            f"{subj.paths.mesh_labels_project}. Run `bivbuilder config init` "
            f"to seed the project default."
        )
    scope = ("subject override"
             if found == subj.paths.mesh_labels_subject else "project default")
    logger.info("Source tag registry (%s): %s", scope, found)
    return found


def require_model_registry(subj: Subject) -> Path:
    """The *target* registry: project-wide by construction.

    No per-subject scope here on purpose — the whole point of the target scheme
    is that every subject lands on the same tags whichever scheme its mesh
    arrived in.
    """
    target = subj.paths.model_labels_project
    if not target.exists():
        raise FileNotFoundError(
            f"No target tag registry at {target}. Run `bivbuilder config init` "
            f"to seed it from the shipped template."
        )
    logger.info("Target tag registry: %s", target)
    return target


def _guard_tags_present(subj: Subject, extract_tags: list[int],
                        source_registry: Path, group: str) -> None:
    """Fail loudly when the registry claims tags the mesh does not have.

    Without this the run "succeeds": meshtool extracts nothing for a missing
    tag, and an empty-ish myocardium appears several minutes later. The whole
    dual-scheme problem is survivable only because this check names the fix.
    """
    present = set(scan_mesh_tags(subj))
    missing = [tag for tag in extract_tags if tag not in present]
    if not missing:
        return
    raise ValueError(
        f"{source_registry.name} says {group} is {extract_tags}, "
        f"but the mesh has no tag {missing}.\n"
        f"  mesh tags: {sorted(present)}\n"
        f"  mesh:      {subj.paths.heart_mesh_base}.elem\n"
        f"  registry:  {source_registry}\n"
        f"If those tags look compacted to 1..N, write the compacted registry "
        f"for this subject with `bivbuilder labels mesh-override --compacted "
        f"-p {subj.patient_id}`, then re-run."
    )


def _resolve_extract_group(source, source_registry: Path) -> tuple[str, list[int]]:
    """Which group `model` extracts, and its tags in the source scheme.

    ``MODEL`` (myocardium + valve planes) when the registry has it, else
    ``MYOCARDIUM`` (myocardium alone). The fallback is not cosmetic: every
    per-subject override already written by `bivbuilder labels mesh-override`
    predates `MODEL`, and refusing those would break subjects that ran fine.
    """
    try:
        return _MODEL_GROUP, source.get_values_from_names([_MODEL_GROUP])
    except KeyError:
        logger.warning(
            "%s has no `%s` group; falling back to `%s`. The model will carry "
            "no valve planes, so the surface extraction downstream will find "
            "no ventricular base -- and will not say so. Add `%s: [LV_myo, "
            "RV_myo, MV, TV, AV, PV]` to that file's `groups:`.",
            source_registry.name, _MODEL_GROUP, _MYOCARDIUM_GROUP, _MODEL_GROUP,
        )
        return _MYOCARDIUM_GROUP, source.get_values_from_names([_MYOCARDIUM_GROUP])


def model(subj: Subject, params: ModelParams,
          output_name: str | None = None,
          force: bool = False) -> Path:
    """Post-process the biv mesh into a myo + valve model. Returns its basename.

    Extract the elements of the ``MODEL`` group by tag, optionally simplify the
    tag topology, relabel onto the target scheme, convert to VTK — all of it
    ``RefinementLogic``'s work; this function resolves the registries, guards
    the tags, and wires the paths. Idempotent on the output mesh.
    """
    from pycemrg.data import LabelManager, LabelMapper
    from pycemrg_model_creation.logic import (
        RefinementLogic,
        RefinementPathBuilder,
    )
    from pycemrg_model_creation.meshpaths import CarpMesh

    from cemrg_bivbuilder.pipeline.meshtool import (
        build_meshtool_wrapper,
        standalones_root,
    )

    mesh_base = subj.paths.heart_mesh_base
    # meshtool takes the basename; the .pts is the cheapest existence proxy.
    if not mesh_base.with_suffix(".pts").exists():
        raise FileNotFoundError(
            f"No biv mesh at {mesh_base}.*. Run `bivbuilder-anatomy mesh -p "
            f"{subj.patient_id}` first."
        )

    source_registry = require_mesh_registry(subj)
    target_registry = require_model_registry(subj)
    source = LabelManager(source_registry)
    target = LabelManager(target_registry)

    group, extract_tags = _resolve_extract_group(source, source_registry)
    tag_mapping = LabelMapper(
        source=source, target=target
    ).get_source_to_target_mapping()

    logger.info("%s tags to extract: %s", group, extract_tags)
    logger.info("Tag remap (source -> target): %s", tag_mapping)
    if not tag_mapping:
        # Not fatal: it means source and target already agree. Worth saying,
        # because the usual cause is a name mismatch between the two files,
        # which LabelMapper ignores silently.
        logger.warning(
            "Empty tag mapping -- no label name has a differing value in both "
            "registries. Tags will pass through unchanged. Check the names in "
            "%s match %s.", source_registry.name, target_registry.name,
        )

    _guard_tags_present(subj, extract_tags, source_registry, group)

    # Building the contract touches no disk, so it is safe before the
    # idempotency check. RefinementPathBuilder hangs `refined/` and `tmp/` off
    # the root it is given, which is why model_dir is a root, not the output.
    builder = RefinementPathBuilder(output_dir=subj.paths.model_dir)
    paths = builder.build_postprocessing_paths(
        input_mesh_base=CarpMesh(mesh_base),
        refined_mesh_basename=output_name or subj.paths.myo_mesh_base.name,
    )

    if paths.output_mesh_base.pts.exists() and not force:
        logger.info("model skip: %s exists (use --force).",
                    paths.output_mesh_base.pts.name)
        return Path(str(paths.output_mesh_base))

    meshtool = build_meshtool_wrapper(subj, logger, need_standalones=True)
    if params.simplify and not meshtool.is_simplify_topology_available:
        # The library would warn and carry on unsimplified. Refuse instead: a
        # silently-unsimplified mesh is indistinguishable from a simplified one
        # on disk, and the difference matters downstream.
        raise FileNotFoundError(
            f"Topology simplification requested but "
            f"{standalones_root(subj)}/standalones/simplify_tag_topology is "
            f"not available. Point meshtool_dir at the meshtool install root, "
            f"or set `model.simplify: false` (or pass --no-simplify) to accept "
            f"an unsimplified mesh."
        )

    logger.info("Source mesh: %s", mesh_base)
    logger.info("Output root: %s", subj.paths.model_dir)
    logger.info("Simplify tag topology: %s", params.simplify)
    RefinementLogic(meshtool_wrapper=meshtool).run_myocardium_postprocessing(
        paths=paths,
        myocardium_tags=extract_tags,
        tag_mapping=tag_mapping,
        simplify=params.simplify,
    )

    logger.info("model done: %s.{pts,elem,lon,vtk}", paths.output_mesh_base)
    logger.info("intermediate kept at: %s", paths.tmp_dir)
    return Path(str(paths.output_mesh_base))
