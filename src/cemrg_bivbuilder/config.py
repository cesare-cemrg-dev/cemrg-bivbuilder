"""Thin config loader. Reads YAML, returns Subject + DetectionParams.

Override config path with --config (or SCAR_CONFIG env var).
Override patient_id with --patient-id.
"""
import argparse
import logging
import os
from pathlib import Path

import yaml

from cemrg_bivbuilder import registry
from cemrg_bivbuilder.subject import (
    AnatomyParams,
    DetectionParams,
    CardioscarParams,
    LgeParams,
    MeshParams,
    ModelParams,
    SmoothParams,
    Subject,
)

logger = logging.getLogger(__name__)

# Per-subject override file, at the top of <data_root>/<patient_id>/.
SUBJECT_FILE = "subject.yaml"


def read_subject_overlay(subject_dir: Path) -> dict:
    """Read ``<subject_dir>/subject.yaml`` (empty dict when absent)."""
    path = Path(subject_dir) / SUBJECT_FILE
    if not path.exists():
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _find_repo_root() -> Path:
    """Walk up from this module to the dir containing pyproject.toml.

    config.py now lives inside the installed package, so the old
    ``Path(__file__).parent / "config.yaml"`` would resolve inside src/.
    Anchor the fallback on the project root instead. Only the SCAR_CONFIG
    fallback uses this — ``--config`` is required, so it rarely fires.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


DEFAULT_CONFIG = _find_repo_root() / "config.yaml"


def repo_template(name: str) -> Path | None:
    """Path to a template shipped under ``<repo>/config/``, or None if absent.

    Only resolves for an editable install (the norm here); a wheel install has
    no repo root, so callers must handle None.
    """
    path = _find_repo_root() / "config" / name
    return path if path.exists() else None

_SUBJECT_LAYOUT_KEYS = (
    # subject-data dirnames
    "cvi42wsx_dirname",
    "dicom_dirname",
    "pickle_dirname",
    "output_dirname",
    "config_dirname",
    # mesh-side layout
    "mesh_subdir",
    "torso_mesh_name",
    "lv_myo_name",
    # anatomy-side layout (script 6)
    "anatomy_dirname",
    "anatomy_config_dirname",
    "cine_sax_name",
    "cine_lax2_name",
    "cine_lax4_name",
    "anatomy_labels_name",
    # LGE-side layout (scar segment)
    "lge_dirname",
    "lge_config_dirname",
    "lge_volume_template",
    "lge_seg_template",
    "lge_models_name",
    # cardioscar-side layout (scar align/mask/prepare/train/apply/zero)
    "scar_dirname",
    # filename templates
    "cine_stack_template",
    "volume_nifti_name",
    "segmentation_nifti_name",
    "scar_registered_name",
    "registration_viz_name",
)
# Fields that need shape/value validation, not just blind copy.
_SUBJECT_VALIDATED_KEYS = ("reorder_stack",)


def _validate_reorder_stack(raw) -> tuple[int, ...]:
    """1-based, non-empty, unique, positive ints. Raises ValueError otherwise."""
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            f"reorder_stack must be a non-empty list of positive ints, got: {raw!r}"
        )
    if not all(isinstance(x, int) and x > 0 for x in raw):
        raise ValueError(
            f"reorder_stack entries must be positive ints (1-based), got: {raw!r}"
        )
    if len(set(raw)) != len(raw):
        raise ValueError(f"reorder_stack has duplicate entries: {raw!r}")
    return tuple(raw)


def _config_path(override: Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    return Path(os.environ.get("SCAR_CONFIG", DEFAULT_CONFIG))


def _read(config_path: Path | None = None) -> dict:
    path = _config_path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config not found: {path}. Run `python scripts/0_setup_project.py` "
            f"or copy config.example.yaml to config.yaml."
        )
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _resolve_data_root(cfg: dict, config_dir: Path,
                       override: Path | str | None = None) -> Path:
    """Resolve ``data_root`` to an absolute path, with this precedence:

    1. ``override`` (the ``--data-root`` CLI flag). Relative values resolve
       against the *current working directory*.
    2. ``data_root`` from the config. Absolute values are used as-is;
       relative values resolve against the *config file's directory*, so a
       config and its data can move together as a self-contained bundle.

    Config *location* never constrains data *location*: pass an absolute
    ``data_root`` (or ``--data-root``) to point a config anywhere at data
    anywhere. ``~`` is expanded in every case.
    """
    if override is not None:
        return Path(override).expanduser().resolve()
    raw = cfg.get("data_root")
    if raw is None:
        raise ValueError(
            "data_root not set in config and no --data-root override given."
        )
    # pathlib drops the left operand when the right is absolute, so an
    # absolute (or ~-expanded) data_root passes through unchanged.
    return (config_dir / Path(raw).expanduser()).resolve()


# Runner-config keys that name a *directory*. The value is what each one is
# expected to contain, used only to make the "you gave me a file" error
# actionable -- these are all installs of external tooling, so pointing at the
# binary instead of its directory is the easy mistake to make.
_RUNNER_DIR_KEYS: dict[str, str] = {
    "meshtool_dir": "the meshtool binary",
    "carp_install_dir": "a CARPentry install (config.sh)",
    "segtools_dir": "a segtools install (.venv/bin/activate)",
    "m3d_dir": "the meshtools3d binary",
    "cardioscar_dir": "the cardioscar binary (a conda env's bin/)",
}


def _resolve_runner_dir(key: str, raw) -> Path:
    """Expand/resolve a runner-config directory, rejecting a file outright.

    Every one of these keys names a directory that *contains* something. Giving
    the contained file instead silently composes a path one level too deep
    (``<binary>/<binary>``), which surfaces much later as a confusing "does not
    exist" from whichever runner. A file here is unambiguously wrong, so say so
    now and name the fix.

    A path that does not exist yet is deliberately *allowed*: the config is
    shared across every mode, and a stale tool path must not break the modes
    that never touch that tool.
    """
    path = Path(raw).expanduser().resolve()
    if path.is_file():
        raise ValueError(
            f"Config key '{key}' points at a file, but it must be the "
            f"directory holding {_RUNNER_DIR_KEYS[key]}:\n"
            f"    {key}: {path}\n"
            f"Did you mean its parent?\n"
            f"    {key}: {path.parent}"
        )
    return path


def load_subject(patient_id: str | None = None,
                 config_path: Path | None = None,
                 data_root_override: Path | str | None = None,
                 require_exists: bool = True) -> Subject:
    cfg = _read(config_path)
    pid = patient_id or cfg.get("patient_id")
    if not pid:
        raise ValueError("patient_id not set in config and none passed in.")

    config_file = _config_path(config_path).resolve()
    data_root = _resolve_data_root(cfg, config_file.parent, data_root_override)

    # Runner config is optional here; script 5 fails loudly if neither is set.
    # carp_install_dir overrides meshtool_dir when both are present.
    runner_cfg = {}
    for key in _RUNNER_DIR_KEYS:
        if cfg.get(key):
            runner_cfg[key] = _resolve_runner_dir(key, cfg[key])

    overrides = {k: cfg[k] for k in _SUBJECT_LAYOUT_KEYS if k in cfg}

    # Per-subject overlay: <data_root>/<patient_id>/subject.yaml holds the few
    # knobs that genuinely vary per subject (a shared config cannot say "this
    # one is flipped"). It wins over the shared config for this subject.
    overlay = read_subject_overlay(data_root / pid)
    merged = {**cfg, **overlay}
    for key in registry.subject_scoped_paths():
        if merged.get(key) is not None:
            overrides[key] = merged[key]
    if "reorder_stack" in overrides:
        overrides["reorder_stack"] = _validate_reorder_stack(overrides["reorder_stack"])
    for key in ("flip_sax", "flip_lge"):
        if key in overrides:
            overrides[key] = bool(overrides[key])

    subject = Subject(
        patient_id=pid,
        data_root=data_root,
        config_file=config_file,
        **runner_cfg,
        **overrides,
    )

    # Surface the resolved roots and fail early/clearly if the subject dir is
    # missing, rather than letting a mis-anchored data_root fail many layers
    # deep inside a script (e.g. "contours dir not found").
    subject_dir = subject.paths.subject_dir
    logger.info("Resolved data_root=%s", data_root)
    logger.info("Resolved subject_dir=%s", subject_dir)
    # `config init` builds a Subject in order to *create* this tree, so it opts
    # out of the existence check; every run path keeps it.
    if require_exists and not subject_dir.exists():
        raise FileNotFoundError(
            f"Subject directory does not exist: {subject_dir}\n"
            f"  data_root  = {data_root}\n"
            f"  patient_id = {pid}\n"
            f"  config     = {config_file}\n"
            "A relative 'data_root' resolves against the config file's "
            "directory; use an absolute path or pass --data-root to override."
        )
    return subject


def load_detection_params(config_path: Path | None = None) -> DetectionParams:
    det = _read(config_path).get("detection", {}) or {}
    return DetectionParams(
        method=det.get("method", "nsd"),
        n_sd=float(det.get("n_sd", 3.0)),
        min_scar_size=int(det.get("min_scar_size", 5)),
        fallback_method=det.get("fallback_method", "nearest"),
    )


def load_anatomy_params(config_path: Path | None = None) -> AnatomyParams:
    """Read the optional ``anatomy:`` block. Defaults match AnatomyParams."""
    ana = _read(config_path).get("anatomy", {}) or {}
    return AnatomyParams(
        docker_image=ana.get("docker_image", "cemrg/cardio-form:0.3.0"),
        device=ana.get("device", "cpu"),
        use_gpu=bool(ana.get("use_gpu", False)),
        merge_label4=bool(ana.get("merge_label4", True)),
    )


def load_smooth_params(config_path: Path | None = None) -> SmoothParams:
    """Read the optional ``smooth:`` block. Defaults match SmoothParams."""
    sm = _read(config_path).get("smooth", {}) or {}
    return SmoothParams(
        resample_spacing=float(sm.get("resample_spacing", 0.5)),
        smooth_resolution=float(sm.get("smooth_resolution", 0.25)),
        fuzz=float(sm.get("fuzz", 3.0)),
        padding=int(sm.get("padding", 0)),
    )


def load_lge_params(config_path: Path | None = None) -> LgeParams:
    """Read the optional ``lge:`` block. Defaults match LgeParams."""
    lge = _read(config_path).get("lge", {}) or {}
    cache_dir = lge.get("cache_dir")
    return LgeParams(
        docker_image=lge.get("docker_image", "cemrg/ventriscar:latest"),
        model_key=lge.get("model_key", "scar_segmenter"),
        model_version=lge.get("model_version", "default"),
        cache_dir=Path(cache_dir).expanduser() if cache_dir else None,
    )


def load_cardioscar_params(config_path: Path | None = None) -> CardioscarParams:
    """Read the optional ``cardioscar:`` block. Defaults match CardioscarParams.

    ``mask_labels`` is spelled in config as the label list itself rather than as
    ``include_bloodpool``, because the list is what actually reaches the mask
    and a cohort with a different labelling scheme needs to say so. The CLI
    flag is the convenience over the common case.
    """
    cs = _read(config_path).get("cardioscar", {}) or {}
    base = CardioscarParams()

    def _opt_int(key: str) -> int | None:
        value = cs.get(key)
        return int(value) if value is not None else None

    labels = cs.get("mask_labels")
    arms = cs.get("arms")
    return CardioscarParams(
        docker_image=cs.get("docker_image", base.docker_image),
        arms=tuple(arms) if arms else base.arms,
        mask_labels=tuple(int(v) for v in labels) if labels else base.mask_labels,
        slice_axis=cs.get("slice_axis", base.slice_axis),
        exclude_zero_intensity=bool(
            cs.get("exclude_zero_intensity", base.exclude_zero_intensity)
        ),
        min_retained_nodes=int(
            cs.get("min_retained_nodes", base.min_retained_nodes)
        ),
        min_retained_fraction=float(
            cs.get("min_retained_fraction", base.min_retained_fraction)
        ),
        max_epochs=_opt_int("max_epochs"),
        batch_size=_opt_int("batch_size"),
        hidden_size=_opt_int("hidden_size"),
        hidden_layers=_opt_int("hidden_layers"),
        mc_samples=int(cs.get("mc_samples", base.mc_samples)),
        use_cpu=bool(cs.get("use_cpu", base.use_cpu)),
        lv_tag=int(cs.get("lv_tag", base.lv_tag)),
        min_align_gain=float(cs.get("min_align_gain", base.min_align_gain)),
    )


def cardioscar_params_from_cli(config_path: Path | str,
                               include_bloodpool: bool | None = None,
                               mc_samples: int | None = None,
                               use_cpu: bool = False,
                               lv_tag: int | None = None) -> CardioscarParams:
    """Build CardioscarParams from the config block + this run's click flags.

    ``include_bloodpool`` is a *view* of ``mask_labels``: True means label 1 is
    in the list, False means it is not. Passing ``None`` (the flag was not
    given) leaves whatever the config says alone, so a cohort with a custom
    label list is not silently overwritten by a default.

    ``use_cpu`` is one-way on purpose: ``--cpu`` can force CPU, but there is no
    flag that forces GPU over a config that asked for CPU. A config sets CPU
    because the GPU could not do the job.
    """
    base = load_cardioscar_params(config_path=config_path)

    labels = base.mask_labels
    if include_bloodpool is True and 1 not in labels:
        labels = tuple(sorted({1, *labels}))
    elif include_bloodpool is False:
        labels = tuple(v for v in labels if v != 1)

    return CardioscarParams(
        docker_image=base.docker_image,
        arms=base.arms,
        mask_labels=labels,
        slice_axis=base.slice_axis,
        exclude_zero_intensity=base.exclude_zero_intensity,
        min_retained_nodes=base.min_retained_nodes,
        min_retained_fraction=base.min_retained_fraction,
        max_epochs=base.max_epochs,
        batch_size=base.batch_size,
        hidden_size=base.hidden_size,
        hidden_layers=base.hidden_layers,
        mc_samples=mc_samples if mc_samples is not None else base.mc_samples,
        use_cpu=base.use_cpu or use_cpu,
        lv_tag=lv_tag if lv_tag is not None else base.lv_tag,
        min_align_gain=base.min_align_gain,
    )


def load_mesh_params(config_path: Path | None = None) -> MeshParams:
    """Read the optional ``mesh:`` block. Defaults match MeshParams."""
    me = _read(config_path).get("mesh", {}) or {}
    return MeshParams(out_vtk=bool(me.get("out_vtk", False)))


def load_model_params(config_path: Path | None = None) -> ModelParams:
    """Read the optional ``model:`` block. Defaults match ModelParams."""
    mo = _read(config_path).get("model", {}) or {}
    return ModelParams(simplify=bool(mo.get("simplify", True)))


# --------------------------------------------------------------------- #
# Folder-anchor config discovery (CLI)                                   #
# --------------------------------------------------------------------- #
# The data *folder* is the anchor, not a config path. The CLI finds the config
# inside the folder (or CWD) rather than making the user point at it.
# Precedence: --config (override) > <root>/config.yaml > $BIVBUILDER_DATA >
# ./config.yaml > $SCAR_CONFIG > repo DEFAULT_CONFIG.
def _config_candidates(root: Path | str | None) -> list[Path]:
    cands: list[Path] = []
    if root is not None:
        cands.append(Path(root).expanduser() / "config.yaml")
    env_data = os.environ.get("BIVBUILDER_DATA")
    if env_data:
        cands.append(Path(env_data).expanduser() / "config.yaml")
    cands.append(Path.cwd() / "config.yaml")
    env_scar = os.environ.get("SCAR_CONFIG")
    if env_scar:
        cands.append(Path(env_scar).expanduser())
    cands.append(DEFAULT_CONFIG)
    # De-dup, preserve order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for cand in cands:
        resolved = cand.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(cand)
    return unique


def discover_config_path(config_override: Path | str | None = None,
                         root: Path | str | None = None) -> Path | None:
    """Locate a config: explicit --config wins, else first existing candidate."""
    if config_override is not None:
        return Path(config_override).expanduser()
    for cand in _config_candidates(root):
        if cand.exists():
            return cand
    return None


def resolve_config_path(config_override: Path | str | None = None,
                        root: Path | str | None = None) -> Path:
    """Discover a config or raise a clear 'here's where I looked' error."""
    found = discover_config_path(config_override, root)
    if found is not None and found.exists():
        return found
    if config_override is not None:
        raise FileNotFoundError(
            f"Config not found at --config path: {Path(config_override).expanduser()}"
        )
    searched = "\n  ".join(str(c) for c in _config_candidates(root))
    raise FileNotFoundError(
        "No config.yaml found. Looked in:\n  " + searched + "\n"
        "Create one with `bivbuilder config init --root <FOLDER>`, or pass "
        "--config PATH."
    )


def load_subject_cli(config_override: Path | str | None = None,
                     root: Path | str | None = None,
                     patient_id: str | None = None,
                     data_root_override: Path | str | None = None) -> Subject:
    """Folder-anchor entry: discover the config, then build the Subject."""
    path = resolve_config_path(config_override, root)
    return load_subject(patient_id=patient_id, config_path=path,
                        data_root_override=data_root_override)


# --------------------------------------------------------------------- #
# Config read/write/get/set (terminal config management)                 #
# --------------------------------------------------------------------- #
def read_config(config_path: Path | str) -> dict:
    """Load a config YAML into a dict (empty dict for an empty file)."""
    with Path(config_path).expanduser().open() as f:
        return yaml.safe_load(f) or {}


def write_config(config_path: Path | str, cfg: dict) -> None:
    """Write a config dict back to YAML (block style, insertion order)."""
    path = Path(config_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def get_config_value(cfg: dict, dotted_key: str):
    """Read a nested value by dotted path (``anatomy.device``). Raises KeyError."""
    node = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted_key)
        node = node[part]
    return node


def set_config_value(cfg: dict, dotted_key: str, value) -> None:
    """Set a nested value by dotted path, creating intermediate dicts.

    A string ``value`` is parsed as a YAML scalar (so ``true``/``3``/``null``
    land as bool/int/None), matching how the config would be hand-edited.
    """
    if isinstance(value, str):
        value = yaml.safe_load(value)
    parts = dotted_key.split(".")
    node = cfg
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def build_arg_parser(description: str = "") -> argparse.ArgumentParser:
    """Base parser shared by every pipeline script.

    Add script-specific args by calling `parser.add_argument(...)` on the
    return value before `parse_args()`.
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "-c", "--config",
        type=Path,
        default=None,
        required=True,
        help="Path to config YAML (default: ./config.yaml or $SCAR_CONFIG).",
    )
    p.add_argument(
        "-p", "--patient-id",
        type=str,
        default=None,
        help="Override the patient_id field in the config.",
    )
    p.add_argument(
        "-d", "--data-root",
        type=Path,
        default=None,
        help="Override data_root from the config (highest precedence). "
             "Relative paths resolve against the current working directory; "
             "use this to drive subjects from a single master config.",
    )
    return p


def subject_from_args(args: argparse.Namespace) -> Subject:
    return load_subject(
        patient_id=args.patient_id,
        config_path=args.config,
        data_root_override=getattr(args, "data_root", None),
    )


def anatomy_params_from_args(args: argparse.Namespace) -> AnatomyParams:
    """Honour --device/--gpu/--no-merge-label4 overrides over the config block."""
    base = load_anatomy_params(config_path=args.config)
    device = getattr(args, "device", None) or base.device
    use_gpu = base.use_gpu or bool(getattr(args, "gpu", False))
    if use_gpu and device == "cpu":
        device = "cuda"
    merge_label4 = base.merge_label4
    if getattr(args, "no_merge_label4", False):
        merge_label4 = False
    return AnatomyParams(
        docker_image=base.docker_image,
        device=device,
        use_gpu=use_gpu,
        merge_label4=merge_label4,
    )


def anatomy_params_from_cli(config_path: Path | str,
                            device: str | None = None,
                            use_gpu: bool = False) -> AnatomyParams:
    """Build AnatomyParams from the config block + click --device/--gpu flags."""
    base = load_anatomy_params(config_path=config_path)
    dev = device or base.device
    gpu = base.use_gpu or use_gpu
    if gpu and dev == "cpu":
        dev = "cuda"
    return AnatomyParams(
        docker_image=base.docker_image,
        device=dev,
        use_gpu=gpu,
        merge_label4=base.merge_label4,
    )


def lge_params_from_cli(config_path: Path | str,
                        model_version: str | None = None,
                        cache_dir: Path | str | None = None) -> LgeParams:
    """Build LgeParams from the config block + click --model-version/--cache-dir."""
    base = load_lge_params(config_path=config_path)
    return LgeParams(
        docker_image=base.docker_image,
        model_key=base.model_key,
        model_version=model_version or base.model_version,
        cache_dir=Path(cache_dir).expanduser() if cache_dir else base.cache_dir,
    )


def smooth_params_from_cli(config_path: Path | str,
                           resample_spacing: float | None = None,
                           smooth_resolution: float | None = None) -> SmoothParams:
    """Build SmoothParams from the config block + click spacing overrides.

    Only the two spacing levers are overridable at the CLI; ``fuzz``/``padding``
    stay config-only.
    """
    base = load_smooth_params(config_path=config_path)
    return SmoothParams(
        resample_spacing=(resample_spacing if resample_spacing is not None
                          else base.resample_spacing),
        smooth_resolution=(smooth_resolution if smooth_resolution is not None
                           else base.smooth_resolution),
        fuzz=base.fuzz,
        padding=base.padding,
    )


def model_params_from_cli(config_path: Path | str,
                          simplify: bool | None = None) -> ModelParams:
    """Build ModelParams from the config block + the click ``--no-simplify``.

    ``simplify=None`` means "the flag was not given", so the config value
    stands; ``anatomy model`` passes ``False`` only when the user asked for it.
    """
    base = load_model_params(config_path=config_path)
    return ModelParams(
        simplify=simplify if simplify is not None else base.simplify,
    )


def parse_par_overrides(items) -> dict[str, dict[str, str]]:
    """``--set section.key=value`` -> ``{section: {key: value}}``.

    Values stay strings; the ``.par`` schema is string-valued and
    ``MeshingParameters.set`` validates the section/key (unknown ones raise).
    """
    out: dict[str, dict[str, str]] = {}
    for item in items or []:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"--set expects section.key=value, got: {item!r}")
        path, value = item.split("=", 1)
        section, key = path.split(".", 1)
        out.setdefault(section, {})[key] = value
    return out


def detection_params_from_args(args: argparse.Namespace) -> DetectionParams:
    """Honour any --method/--n-sd/--min-scar-size/--fallback-method overrides."""
    base = load_detection_params(config_path=args.config)
    return DetectionParams(
        method=getattr(args, "method", None) or base.method,
        n_sd=args.n_sd if getattr(args, "n_sd", None) is not None else base.n_sd,
        min_scar_size=(args.min_scar_size
                       if getattr(args, "min_scar_size", None) is not None
                       else base.min_scar_size),
        fallback_method=(getattr(args, "fallback_method", None)
                         or base.fallback_method),
    )
