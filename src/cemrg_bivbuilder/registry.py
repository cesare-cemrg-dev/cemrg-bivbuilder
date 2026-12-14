"""Declarative per-mode config-key registry.

Single source of truth for *which config keys each pipeline mode reads*. The
CLI's ``config init`` / ``config validate`` / ``status`` commands all read from
here, so adding a mode is a matter of adding its keys to ``MODE_KEYS`` — no
monolithic template to edit, no drift between "what init writes" and "what a
mode requires".

A ``ConfigKey`` names a dotted path into the YAML (``detection.n_sd`` ->
``{detection: {n_sd: ...}}``), its default, a short help string (rendered as an
inline comment by ``config init``), and whether it is required to run.
``config init`` writes **every** key — the file doubles as the reference for
what exists — grouped under ``# --- <arm> ---`` headers so you can see at a
glance which arm a key serves. Keep help text to a few words.

This is orchestration metadata, not science: it says nothing about *how* a mode
runs, only what it needs to be told. Keep it in lockstep with ``Subject`` /
``DetectionParams`` / ``AnatomyParams`` field names.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class ConfigKey:
    """One config knob a mode reads.

    ``path`` is dotted (``group.key`` nests one level; a bare ``key`` is
    top-level). ``required`` keys are flagged by ``validate`` when absent or
    null. A ``None`` default that is *not* required renders as a commented-out
    optional line in ``config init`` output.
    """

    path: str
    default: Any
    help: str
    required: bool = False
    # "project" -> the shared config.yaml at data_root.
    # "subject" -> <data_root>/<patient_id>/subject.yaml, for the few knobs that
    #              genuinely vary per subject and so cannot live in a shared file.
    scope: str = "project"


# --------------------------------------------------------------------- #
# Key groups                                                             #
# --------------------------------------------------------------------- #
# Shared by every mode: identity + where the data lives.
COMMON_KEYS: list[ConfigKey] = [
    ConfigKey(
        "patient_id", None,
        "default subject; -p selects one per run",
        required=False,  # runtime -p may supply it; the resolver enforces it
    ),
    ConfigKey(
        "data_root", ".",
        "parent of subject folders; relative = this file's dir",
        required=True,
    ),
]

# --- anatomy arm --------------------------------------------------------
_ANATOMY_SEGMENT: list[ConfigKey] = [
    ConfigKey("flip_sax", False, "SAX upside-down; flip axis 2", scope="subject"),
    ConfigKey("cine_sax_name", "CINE_image_SAX.nii.gz", "SAX CINE in <subject>/anatomy/"),
    ConfigKey("cine_lax2_name", "CINE_image_CH2.nii.gz", "CH2 CINE filename"),
    ConfigKey("cine_lax4_name", "CINE_image_CH4.nii.gz", "CH4 CINE filename"),
    ConfigKey("anatomy.docker_image", "cemrg/cardio-form:0.3.0", "CardioForm image"),
    ConfigKey("anatomy.device", "cpu", "cpu | cuda | auto"),
    ConfigKey("anatomy.use_gpu", False, "adds --gpus=all"),
    ConfigKey("anatomy.merge_label4", True, "merge label 4 into RV BP (else drop)"),
]
# refine reuses AnatomyParams (merge_label4) declared under segment above.
_ANATOMY_REFINE: list[ConfigKey] = [
    ConfigKey("anatomy_config_dirname", "anatomy", "refinement config subdir under config/"),
]
# smooth: resample + segsmooth of the refined seg. Spacing levers are also CLI
# flags; fuzz/padding are config-only. segtools_dir is the install location.
_ANATOMY_SMOOTH: list[ConfigKey] = [
    ConfigKey("segtools_dir", None, "dir holding segtools .venv/bin/activate"),
    ConfigKey("smooth.resample_spacing", 0.5, "isotropic mm after resample"),
    ConfigKey("smooth.smooth_resolution", 0.25, "segsmooth -r (isotropic mm)"),
    ConfigKey("smooth.fuzz", 3.0, "segsmooth --fuzz-factor"),
    ConfigKey("smooth.padding", 0, "segsmooth --padding (0 = none)"),
]
# mesh: meshtools3d tet mesh + a meshtool convert to VTK. TWO different
# programs: m3d_dir locates meshtools3d, meshtool_dir/carp_install_dir locate
# meshtool (declared under the scar arm, read by both).
_ANATOMY_MESH: list[ConfigKey] = [
    ConfigKey("m3d_dir", None, "dir holding the meshtools3d binary (not the binary)"),
    ConfigKey("meshtool_dir", None, "dir holding the meshtool binary"),
    ConfigKey("carp_install_dir", None, "CARPentry install; overrides meshtool_dir"),
    ConfigKey("heart_mesh_dirname", "heart_mesh", "mesh subdir under <subject>/anatomy/"),
    ConfigKey("mesh.out_vtk", False, "meshtools3d [output] out_vtk (meshtool makes the VTK)"),
]

# frame: recover the world frame segsmooth and the INR format drop. No knobs of
# its own -- it reads geometry off files that smooth and mesh already wrote, so
# it only needs the dirnames that locate them.
_ANATOMY_FRAME: list[ConfigKey] = [
    ConfigKey("heart_mesh_dirname", "heart_mesh", "mesh subdir under <subject>/anatomy/"),
    ConfigKey("model_dirname", "model", "model subdir under <subject>/anatomy/"),
]

# model: biv tet mesh -> myocardium-only model (extract by tag, simplify,
# relabel). Uses meshtool, NOT meshtools3d -- and it needs the *install root*,
# because `simplify_tag_topology` lives at <install>/standalones/ and is not on
# PATH. The two element-tag registries it reads (mesh_labels.yaml /
# model_labels.yaml) are files, not config keys, so only their names appear
# here.
_ANATOMY_MODEL: list[ConfigKey] = [
    ConfigKey("model_dirname", "model", "model subdir under <subject>/anatomy/"),
    ConfigKey("model.simplify", True, "run simplify_tag_topology"),
    ConfigKey("mesh_labels_name", "mesh_labels.yaml", "source tag registry filename"),
    ConfigKey("model_labels_name", "model_labels.yaml", "target tag registry filename"),
    ConfigKey("meshtool_dir", None, "dir holding the meshtool binary"),
    ConfigKey("carp_install_dir", None, "CARPentry install; overrides meshtool_dir"),
]

# --- scar arm (image-based) + contour arm (CVI42) -----------------------
# segment: VentriScar (nnU-Net) in Docker. Separate entry point from `detect`,
# which manufactures a mask from CVI42 contours -- none of the detection.*
# threshold knobs apply here. The image tag is deliberately unpinned: it is a
# golden image, and the model is versioned through lge_models.yaml instead.
_SCAR_SEGMENT: list[ConfigKey] = [
    ConfigKey("flip_lge", False, "LGE upside-down; flip axis 2", scope="subject"),
    ConfigKey("lge_dirname", "lge", "LGE subdir under <subject>/ (drop zone)"),
    ConfigKey("lge_config_dirname", "lge", "LGE config subdir under config/"),
    ConfigKey("lge.docker_image", "cemrg/ventriscar:latest", "VentriScar image"),
    ConfigKey("lge.model_key", "scar_segmenter", "top-level key in lge_models.yaml"),
    ConfigKey("lge.model_version", "default", "weights version; 'default' follows the manifest"),
    ConfigKey("lge.cache_dir", None, "weights cache (default ~/.cache/ventri_scar)"),
]
# The cardioscar modes. `cardioscar_dir` selects LOCAL execution and is the
# preferred backend where it exists; leaving it unset falls back to
# `cardioscar.docker_image`. It sits beside meshtool_dir / m3d_dir / segtools_dir
# because it is the same kind of thing: an install of external tooling, named by
# its directory.
_SCAR_ALIGN: list[ConfigKey] = [
    ConfigKey("flip_lge", False, "LGE upside-down; flip axis 2", scope="subject"),
    ConfigKey("scar_dirname", "scar", "cardioscar subdir under <subject>/"),
    ConfigKey("cardioscar.lv_tag", 1, "element tag meaning LV myocardium"),
    ConfigKey("cardioscar.min_align_gain", 1.0,
              "containment points a translation must win to be kept"),
    ConfigKey("cardioscar.max_align_through_plane_mm", 10.0,
              "largest align shift along the LGE slice normal (mm); 0 = off"),
]
_SCAR_MASK: list[ConfigKey] = [
    ConfigKey("flip_lge", False, "LGE upside-down; flip axis 2", scope="subject"),
    ConfigKey("cardioscar.mask_labels", [1, 2, 3, 4],
              "seg labels the mask keeps (1 = LV blood pool)"),
]
_SCAR_PREPARE: list[ConfigKey] = [
    ConfigKey("scar_dirname", "scar", "cardioscar subdir under <subject>/"),
    ConfigKey("cardioscar_dir", None, "dir holding the cardioscar binary; unset = Docker"),
    ConfigKey("cardioscar.docker_image", "cemrg/cardioscar:0.3.0", "fallback image (pin by digest)"),
    ConfigKey("cardioscar.slice_axis", "z", "x | y | z"),
    ConfigKey("cardioscar.exclude_zero_intensity", True, "0.0 means outside the mask"),
    ConfigKey("cardioscar.min_retained_fraction", 0.15,
              "warn below this share of mesh nodes (expect ~0.5)"),
    ConfigKey("cardioscar.min_retained_nodes", 5000,
              "absolute fallback when the node total is unknown"),
]
_SCAR_TRAIN: list[ConfigKey] = [
    ConfigKey("cardioscar_dir", None, "dir holding the cardioscar binary; unset = Docker"),
    ConfigKey("cardioscar.docker_image", "cemrg/cardioscar:0.3.0", "fallback image (pin by digest)"),
    ConfigKey("cardioscar.max_epochs", None, "unset = cardioscar's own default"),
    ConfigKey("cardioscar.batch_size", None, "unset = cardioscar's own default"),
    ConfigKey("cardioscar.hidden_size", None, "neurons per hidden layer"),
    ConfigKey("cardioscar.hidden_layers", None, "number of hidden layers"),
    ConfigKey("cardioscar.use_cpu", False, "force CPU for train and apply"),
    ConfigKey("cardioscar.deterministic", False,
              "repeatable GPU runs (local cardioscar with --deterministic only)"),
]
_SCAR_APPLY: list[ConfigKey] = [
    ConfigKey("cardioscar_dir", None, "dir holding the cardioscar binary; unset = Docker"),
    ConfigKey("cardioscar.docker_image", "cemrg/cardioscar:0.3.0", "fallback image (pin by digest)"),
    ConfigKey("cardioscar.mc_samples", 10, "MC dropout samples for uncertainty"),
    ConfigKey("cardioscar.use_cpu", False, "force CPU for train and apply"),
    ConfigKey("cardioscar.deterministic", False,
              "repeatable GPU runs (local cardioscar with --deterministic only)"),
]
_SCAR_ZERO: list[ConfigKey] = [
    ConfigKey("cardioscar.lv_tag", 1, "element tag meaning LV myocardium"),
]

_CONTOUR_DETECT: list[ConfigKey] = [
    ConfigKey("detection.method", "nsd", "nsd | fwhm"),
    ConfigKey("detection.n_sd", 3.0, "SDs above reference-myo mean"),
    ConfigKey("detection.min_scar_size", 5, "min scar size (voxels)"),
    ConfigKey("detection.fallback_method", "nearest", "average | nearest | auto"),
]
_CONTOUR_TO_NIFTI: list[ConfigKey] = [
    ConfigKey("reorder_stack", None, "1-based PNG slice order, apex->base",
              scope="subject"),
]
_CONTOUR_TAG: list[ConfigKey] = [
    ConfigKey("mesh_subdir", "mesh", "mesh subdir under <subject>/"),
    ConfigKey("torso_mesh_name", "torso_tet", "external CARP tet basename"),
    ConfigKey("lv_myo_name", "LV_myo", "LV myo mesh basename"),
    ConfigKey("meshtool_dir", None, "dir holding the meshtool binary"),
    ConfigKey("carp_install_dir", None, "CARPentry install; overrides meshtool_dir"),
]


# --------------------------------------------------------------------- #
# The registry                                                          #
# --------------------------------------------------------------------- #
# (arm, mode) -> keys that mode reads *beyond* COMMON_KEYS. Empty list means the
# mode needs nothing past the common identity/data-root keys.
MODE_KEYS: dict[tuple[str, str], list[ConfigKey]] = {
    ("anatomy", "segment"): _ANATOMY_SEGMENT,
    ("anatomy", "refine"): _ANATOMY_REFINE,
    ("anatomy", "smooth"): _ANATOMY_SMOOTH,
    ("anatomy", "mesh"): _ANATOMY_MESH,
    ("anatomy", "frame"): _ANATOMY_FRAME,
    ("anatomy", "model"): _ANATOMY_MODEL,
    # scar arm: image-based, in run order. `segment` infers the mask from the
    # LGE; the cardioscar modes interpolate it onto the mesh.
    ("scar", "segment"): _SCAR_SEGMENT,
    ("scar", "align"): _SCAR_ALIGN,
    ("scar", "mask"): _SCAR_MASK,
    ("scar", "prepare"): _SCAR_PREPARE,
    ("scar", "train"): _SCAR_TRAIN,
    ("scar", "apply"): _SCAR_APPLY,
    ("scar", "zero"): _SCAR_ZERO,
    # contour arm: CVI42 contours, thresholded. A different starting point, not
    # a variant of `segment` -- the threshold knobs mean nothing on that route.
    ("contour", "extract"): [],
    ("contour", "detect"): _CONTOUR_DETECT,
    ("contour", "to-nifti"): _CONTOUR_TO_NIFTI,
    ("contour", "register"): [],
    ("contour", "tag"): _CONTOUR_TAG,
}


def arms() -> list[str]:
    """Distinct arm names, in registration order."""
    seen: list[str] = []
    for arm, _ in MODE_KEYS:
        if arm not in seen:
            seen.append(arm)
    return seen


def modes(arm: str) -> list[str]:
    """Modes registered for ``arm``, in registration order."""
    return [m for (a, m) in MODE_KEYS if a == arm]


def keys_for(arm: str, mode: str) -> list[ConfigKey]:
    """COMMON_KEYS + the mode's own keys. Raises KeyError on an unknown mode."""
    if (arm, mode) not in MODE_KEYS:
        raise KeyError(f"unknown mode: {arm}:{mode}")
    return COMMON_KEYS + MODE_KEYS[(arm, mode)]


def all_keys() -> list[ConfigKey]:
    """Every distinct key across all modes (COMMON first), de-duped by path."""
    out: list[ConfigKey] = []
    seen: set[str] = set()
    for key in COMMON_KEYS:
        if key.path not in seen:
            out.append(key)
            seen.add(key.path)
    for _, keys in MODE_KEYS.items():
        for key in keys:
            if key.path not in seen:
                out.append(key)
                seen.add(key.path)
    return out


def missing_required(cfg: dict, arm: str, mode: str) -> list[ConfigKey]:
    """Required keys for ``arm:mode`` that are absent or null in ``cfg``."""
    from cemrg_bivbuilder.config import get_config_value  # local: avoid cycle

    missing: list[ConfigKey] = []
    for key in keys_for(arm, mode):
        if not key.required:
            continue
        try:
            value = get_config_value(cfg, key.path)
        except KeyError:
            value = None
        if value is None or value == "":
            missing.append(key)
    return missing


def project_scoped_keys() -> list[ConfigKey]:
    """Keys belonging in the shared ``config.yaml`` at data_root."""
    return [k for k in all_keys() if k.scope == "project"]


def subject_scoped_keys() -> list[ConfigKey]:
    """Keys belonging in ``<data_root>/<patient_id>/subject.yaml``."""
    return [k for k in all_keys() if k.scope == "subject"]


def subject_scoped_paths() -> tuple[str, ...]:
    """Dotted paths of the per-subject keys (used by the config loader)."""
    return tuple(k.path for k in subject_scoped_keys())


def arms_for(path: str) -> tuple[str, ...]:
    """Which arms read this key ( empty => shared by every mode )."""
    found: list[str] = []
    for (arm, _mode), keys in MODE_KEYS.items():
        if any(k.path == path for k in keys) and arm not in found:
            found.append(arm)
    return tuple(found)


def _section_of(path: str) -> str:
    """Section header a key belongs under in the rendered config."""
    found = arms_for(path)
    if not found:
        return "shared"
    return " + ".join(found)


# --------------------------------------------------------------------- #
# config init rendering                                                  #
# --------------------------------------------------------------------- #
_HEADER = (
    "# cemrg-bivbuilder config. Generated by `bivbuilder config init`.\n"
    "# Shared by every subject under data_root; pick one per run with -p.\n"
    "# All keys are listed (optionals commented out) grouped by arm.\n"
    "# Edit here, or from the terminal: `bivbuilder config set KEY VALUE`.\n"
)


def _scalar(value: Any) -> str:
    """Render a Python scalar as a YAML value (best-effort, minimal quoting)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_scalar(v) for v in value) + "]"
    text = str(value)
    # Quote when a plain scalar could be misread (colon-space, leading specials).
    if text == "" or ": " in text or text[0] in "#&*!|>%@`\"'[]{}," or text.strip() != text:
        return '"' + text.replace('"', '\\"') + '"'
    return text


def _render_line(key: ConfigKey, name: str, depth: int) -> str:
    indent = "  " * depth
    if key.default is None and not key.required:
        # Optional-with-no-default: show it exists, commented out.
        return f"{indent}# {name}:   # {key.help}"
    value = _scalar(key.default)
    body = f"{indent}{name}: {value}".rstrip()
    return f"{body}   # {key.help}"


def _ordered_sections(sections: dict[str, list[ConfigKey]]) -> list[str]:
    preferred = ["shared", *arms()]
    names = [n for n in preferred if n in sections]
    names += [n for n in sections if n not in names]
    return names


def render_config_yaml(keys: Iterable[ConfigKey] | None = None) -> str:
    """Render the shared ``config.yaml`` scaffold (project-scoped keys only).

    Top-level scalars are emitted first (grouped under ``# --- <arm> ---``),
    then each one-level group (``detection:``, ``anatomy:``) with its children
    contiguous — so the output is always valid YAML regardless of registration
    order. Per-subject keys are excluded; they live in ``subject.yaml``.
    """
    keys = list(keys) if keys is not None else project_scoped_keys()
    scalars = [k for k in keys if "." not in k.path]
    nested = [k for k in keys if "." in k.path]

    lines = [_HEADER]

    sections: dict[str, list[ConfigKey]] = {}
    for key in scalars:
        sections.setdefault(_section_of(key.path), []).append(key)
    for name in _ordered_sections(sections):
        lines.append("")
        lines.append(f"# --- {name} ---")
        for key in sections[name]:
            lines.append(_render_line(key, key.path, depth=0))

    groups: dict[str, list[ConfigKey]] = {}
    for key in nested:
        groups.setdefault(key.path.split(".", 1)[0], []).append(key)
    for prefix, group_keys in groups.items():
        lines.append("")
        lines.append(f"# --- {_section_of(group_keys[0].path)} ---")
        lines.append(f"{prefix}:")
        for key in group_keys:
            child = key.path.split(".", 1)[1]
            lines.append(_render_line(key, child, depth=1))
    return "\n".join(lines) + "\n"


_SUBJECT_HEADER = (
    "# Per-subject overrides. Only knobs that genuinely vary between subjects\n"
    "# live here; everything else is in the shared config.yaml at data_root.\n"
    "# These win over the shared config for this subject.\n"
)


def render_subject_yaml(keys: Iterable[ConfigKey] | None = None) -> str:
    """Render the per-subject ``subject.yaml`` scaffold (subject-scoped keys)."""
    keys = list(keys) if keys is not None else subject_scoped_keys()
    lines = [_SUBJECT_HEADER]
    for key in keys:
        # Subject-scoped keys are top-level scalars by design; a nested one
        # would need the grouping logic above, so fail loudly rather than
        # silently emit invalid YAML.
        if "." in key.path:
            raise ValueError(
                f"subject-scoped key must be top-level, got: {key.path}"
            )
        lines.append(_render_line(key, key.path, depth=0))
    return "\n".join(lines) + "\n"
