"""Thin config loader. Reads YAML, returns Subject + DetectionParams.

Override config path with --config (or SCAR_CONFIG env var).
Override patient_id with --patient-id.
"""
import argparse
import logging
import os
from pathlib import Path

import yaml

from cemrg_bivbuilder.subject import AnatomyParams, DetectionParams, Subject

logger = logging.getLogger(__name__)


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


def load_subject(patient_id: str | None = None,
                 config_path: Path | None = None,
                 data_root_override: Path | str | None = None) -> Subject:
    cfg = _read(config_path)
    pid = patient_id or cfg.get("patient_id")
    if not pid:
        raise ValueError("patient_id not set in config and none passed in.")

    config_file = _config_path(config_path).resolve()
    data_root = _resolve_data_root(cfg, config_file.parent, data_root_override)

    # Runner config is optional here; script 5 fails loudly if neither is set.
    # carp_install_dir overrides meshtool_dir when both are present.
    runner_cfg = {}
    if cfg.get("meshtool_dir"):
        runner_cfg["meshtool_dir"] = Path(cfg["meshtool_dir"]).expanduser().resolve()
    if cfg.get("carp_install_dir"):
        runner_cfg["carp_install_dir"] = (
            Path(cfg["carp_install_dir"]).expanduser().resolve()
        )

    overrides = {k: cfg[k] for k in _SUBJECT_LAYOUT_KEYS if k in cfg}
    if "reorder_stack" in cfg and cfg["reorder_stack"] is not None:
        overrides["reorder_stack"] = _validate_reorder_stack(cfg["reorder_stack"])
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
    if not subject_dir.exists():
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
