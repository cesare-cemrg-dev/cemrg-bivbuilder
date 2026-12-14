"""Cardioscar arm orchestration (the handlers behind ``bivbuilder-scar``).

Six modes, in run order:

- ``align``   — measure the mesh-to-LGE offset, try an LV-centroid translation,
                keep it only if containment improved.
- ``mask``    — flip (when ``flip_lge``) and mask the LGE + segmentation down to
                myocardium and scar. Replaces the ``imatools-dev`` detour.
- ``prepare`` — ``cardioscar prepare``, per arm.
- ``train``   — ``cardioscar train``, per arm.
- ``apply``   — ``cardioscar apply``, per arm.
- ``zero``    — zero every scalar field outside the LV myocardium.

Two backends. LOCAL runs the binaries in ``subj.cardioscar_dir`` with an
explicitly injected environment; DOCKER runs ``params.docker_image`` with the
subject folder bound in. Local is preferred where it is configured: it reaches
a GPU the CPU-only image cannot, and needs no path translation. The choice is
one ``if`` in :func:`_backend`, not a class hierarchy — cardioscar-as-a-local-
binary is not a third Docker engine, so the deferred ``DockerRunner`` base
class stays deferred.

Every mode guards PER ARM. The runbook's stages 10 and 11 guarded on the
``seg`` arm's output while their loop bodies wrote both, so a cohort run
printed ``skip`` and silently left one arm untrained. That bug is the reason
this module exists; see :func:`_arms_to_run`.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pycemrg.system import CommandRunner

from cemrg_bivbuilder.pipeline.docker import docker_user_args

from cemrg_bivbuilder.subject import (
    SCAR_ARMS,
    CardioscarParams,
    Subject,
    create_workspace,
    nii_stem,
)

logger = logging.getLogger("cardioscar")

# Where the subject folder is bound inside the container. One bind for the
# whole subject: cardioscar reads the mesh from anatomy/ and writes to scar/,
# so splitting it into narrower mounts would need three binds and three path
# translations to buy nothing.
_CONTAINER_SUBJECT = "/subject"

# VentriScar's label scheme on the LGE segmentation. 1 LV blood pool,
# 2 LV myocardium, 3 + 4 scar tiers, no RV label at all -- which is why the
# mask exists: LGE intensity over the RV carries no scar information, and the
# myocardium model is biventricular.
LGE_SEG_SCAR_LABELS: tuple[int, ...] = (3, 4)
LGE_SEG_MYO_LABEL = 2


# --------------------------------------------------------------------- #
# Per-arm artefact paths                                                 #
# --------------------------------------------------------------------- #
# Functions rather than SubjectPaths fields: two arms x four artefacts would be
# eight frozen fields whose names encode the arm, and every caller would then
# pick between them by string-building a field name. The filenames themselves
# are the ones the cohort already carries on disk.
def _check_arm(arm: str) -> str:
    if arm not in SCAR_ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {list(SCAR_ARMS)}")
    return arm


def training_npz(subj: Subject, arm: str) -> Path:
    """``<scar_dir>/training_<arm>_masked.npz`` — ``prepare``'s output."""
    return subj.paths.scar_dir / f"training_{_check_arm(arm)}_masked.npz"


def model_weights(subj: Subject, arm: str) -> Path:
    """``<scar_dir>/model_weights_<arm>_masked.pth`` — ``train``'s output."""
    return subj.paths.scar_dir / f"model_weights_{_check_arm(arm)}_masked.pth"


def scar_mesh(subj: Subject, arm: str) -> Path:
    """``<scar_dir>/<id>_myo_scar_<arm>_masked.vtk`` — ``apply``'s output."""
    return (subj.paths.scar_dir
            / f"{subj.patient_id}_myo_scar_{_check_arm(arm)}_masked.vtk")


def scar_mesh_lvfield(subj: Subject, arm: str) -> Path:
    """``zero``'s output: the same mesh with every field LV-restricted.

    Named ``_lvfield``, not ``_lvonly``. The mesh is unchanged — all cells and
    both element tags survive — and only the scalar FIELDS are zeroed outside
    the LV. ``_lvonly`` said the opposite and cost a reader an afternoon.
    """
    src = scar_mesh(subj, arm)
    return src.with_name(f"{src.stem}_lvfield{src.suffix}")


def source_image(subj: Subject, arm: str) -> Path:
    """The masked image ``prepare`` trains that arm on."""
    return (subj.paths.lge_masked if _check_arm(arm) == "lge"
            else subj.paths.lge_seg_masked)


# --------------------------------------------------------------------- #
# Flip (stage 4) — shared by align and mask                              #
# --------------------------------------------------------------------- #
def flipped_path(src: Path) -> Path:
    """``<stem>_flipped<ext>`` beside ``src``, NIfTI double-extension aware."""
    return src.with_name(f"{nii_stem(src)}_flipped.nii.gz")


def resolve_lge_pair(subj: Subject) -> tuple[Path, Path]:
    """The (volume, segmentation) pair to work from, flipped when asked.

    Regenerated on each call rather than cached, so a re-run cannot double-flip
    — the same guarantee ``pipeline.lge._resolve_lge_input`` gives ``segment``.

    KNOWN HOLE. This flips BOTH files under ``flip_lge``, which is right when
    VentriScar ran on the as-delivered volume (the Stanford cohort: the flag
    was unset for ``scar segment``, and both files arrive unflipped). It is
    WRONG for a subject where ``segment`` itself ran with ``flip_lge`` set,
    because that segmentation is already in the flipped frame — see
    ``pipeline.lge.segment``'s docstring. Nothing on disk records which regime
    a given segmentation came from. A double flip shows up as near-zero
    containment in ``align``, so it fails visibly rather than silently.
    """
    volume, seg = subj.paths.lge_volume, subj.paths.lge_scar_seg
    for path, role in ((volume, "LGE volume"), (seg, "LGE segmentation")):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {role}: {path}\n"
                + ("Drop the LGE into "
                   f"{subj.paths.lge_dir}/ as {path.name}."
                   if role == "LGE volume" else
                   f"Run `bivbuilder-scar segment -p {subj.patient_id}` first.")
            )
    if not subj.flip_lge:
        return volume, seg

    from cemrg_bivbuilder.core import flip_content
    from cemrg_bivbuilder.io import load_nib_image, save_nib_image

    out: list[Path] = []
    for path in (volume, seg):
        target = flipped_path(path)
        logger.info("flip_lge set: writing axis-2-flipped %s", target.name)
        save_nib_image(flip_content(load_nib_image(path), axis=2), target,
                       force=True)
        out.append(target)
    return out[0], out[1]


# --------------------------------------------------------------------- #
# Mesh resolution                                                        #
# --------------------------------------------------------------------- #
def resolve_scar_mesh(subj: Subject) -> Path:
    """The world-space myocardium mesh cardioscar consumes (VTK).

    Prefers ``align``'s output when it exists, because a translated mesh is
    only ever written when the translation measurably improved containment.
    Falls back to the plain world mesh from ``anatomy world``.
    """
    aligned = subj.paths.myo_mesh_aligned_base.with_suffix(".vtk")
    if aligned.exists():
        logger.info("Using the aligned mesh: %s", aligned.name)
        return aligned
    world = subj.paths.myo_mesh_world_base.with_suffix(".vtk")
    if not world.exists():
        raise FileNotFoundError(
            f"No world-space myocardium mesh: {world}\n"
            f"Build it with:\n"
            f"  bivbuilder-anatomy world -p {subj.patient_id}"
        )
    logger.info("Using the world mesh: %s", world.name)
    return world


# --------------------------------------------------------------------- #
# Backend                                                                #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class Backend:
    """How to turn a cardioscar sub-command into an argv, and paths into args.

    ``translate`` maps a host path to whatever the backend will see. Local mode
    is the identity; Docker rewrites the subject folder to its mount point. Every
    path handed to cardioscar goes through it, so a mode never has to know which
    backend it is running under.
    """

    name: str
    argv_prefix: tuple[str, ...]
    env: dict[str, str] | None
    subject_dir: Path

    def translate(self, path: Path) -> str:
        if self.name == "local":
            return str(path)
        rel = Path(path).resolve().relative_to(self.subject_dir.resolve())
        return f"{_CONTAINER_SUBJECT}/{rel}"

    def command(self, sub: str, *args: str) -> list[str]:
        return [*self.argv_prefix, sub, *args]


def _deterministic_flag(params: CardioscarParams, backend: Backend) -> list[str]:
    """``--deterministic`` when asked for; refuses the Docker image.

    The 0.3.0 image has no such flag and would stop on an unknown option, so
    say why here instead.
    """
    if not params.deterministic:
        return []
    if backend.name != "local":
        raise RuntimeError(
            "cardioscar.deterministic needs a local cardioscar with the "
            "--deterministic flag; set cardioscar_dir to its env's bin/ "
            f"(the {params.docker_image} image has no such flag)."
        )
    return ["--deterministic"]


def _backend(subj: Subject, params: CardioscarParams) -> Backend:
    """Local when ``cardioscar_dir`` is configured, else Docker."""
    if subj.cardioscar_dir is not None:
        binary = subj.cardioscar_bin
        if not binary.exists():
            raise FileNotFoundError(
                f"cardioscar_dir is set but holds no cardioscar binary:\n"
                f"    {binary}\n"
                f"Point cardioscar_dir at the directory containing it (a conda "
                f"env's bin/), or unset it to run {params.docker_image}."
            )
        # Explicit environment, never the ambient one: the arm must behave the
        # same from a shell with the cardioscar env active and from one without.
        # PATH carries the env's bin so the binary finds its siblings; HOME is
        # needed by torch for its cache.
        env = {
            "PATH": f"{subj.cardioscar_dir}:/usr/bin:/bin",
            "HOME": os.environ.get("HOME", str(Path.home())),
        }
        return Backend(name="local", argv_prefix=(str(binary),), env=env,
                       subject_dir=subj.paths.subject_dir)

    prefix = (
        "docker", "run", "--rm",
        *docker_user_args(),
        "-v", f"{subj.paths.subject_dir}:{_CONTAINER_SUBJECT}",
        params.docker_image,
    )
    return Backend(name="docker", argv_prefix=prefix, env=None,
                   subject_dir=subj.paths.subject_dir)


def backend_provenance(subj: Subject, params: CardioscarParams) -> dict:
    """What produced these outputs, for the run sidecar.

    ``cardioscar --version`` is NOT recorded. It reads a hard-coded ``0.2.0``
    literal (``src/cardioscar/cli.py:43``) that was never bumped past 0.2.0,
    while the package metadata says 0.3.0 — so the string says nothing about
    which code ran, and no caller here may gate on it. The checkout's commit,
    or the image tag, is the honest answer.
    """
    if subj.cardioscar_dir is None:
        # Pin this by digest (``image@sha256:...``) in any config whose runs
        # have to be reproducible; a tag can be moved under you.
        return {"backend": "docker", "image": params.docker_image}
    return {
        "backend": "local",
        "cardioscar_dir": str(subj.cardioscar_dir),
        "commit": _local_commit(subj),
    }


def _local_commit(subj: Subject) -> str | None:
    """HEAD of the checkout behind the local install, or None if not derivable.

    Best-effort by design: an editable install points back at a git checkout
    and a wheel install does not, and a missing commit must not fail a run that
    is otherwise fine. It is provenance, not a precondition.
    """
    import subprocess

    python = subj.cardioscar_dir / "python"
    if not python.exists():
        return None
    try:
        source = subprocess.run(
            [str(python), "-c",
             "import cardioscar, os; print(os.path.dirname(cardioscar.__file__))"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()
        head = subprocess.run(
            ["git", "-C", source, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        logger.debug("Could not derive a cardioscar commit for provenance.")
        return None
    return head or None


def _record_run(subj: Subject, params: CardioscarParams, mode: str,
                arms: list[str], **extra) -> None:
    """Append this mode's provenance to the run sidecar, keeping earlier modes.

    One file per subject rather than one per mode: the question it answers is
    "what produced what is in scar/ right now", and that is a single answer.
    """
    path = subj.paths.scar_run_sidecar
    history: dict = {}
    if path.exists():
        try:
            history = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            logger.warning("Run sidecar %s is unreadable; starting a new one.",
                           path.name)
    history[mode] = {
        "ran": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": arms,
        **backend_provenance(subj, params),
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=4, sort_keys=True))


# --------------------------------------------------------------------- #
# Per-arm skip guard                                                     #
# --------------------------------------------------------------------- #
def _arms_to_run(subj: Subject, params: CardioscarParams, arm: str | None,
                 output_of, force: bool) -> list[str]:
    """Which arms still need work, checked ONE AT A TIME against its own output.

    This is the fix for the runbook's stages 10 and 11: they tested the ``seg``
    arm's file and then ran both arms, so an ``lge`` arm that had failed was
    never retried and the cohort was quietly one model short for a day. A guard
    that does not check the thing it is about to write is not a guard.
    """
    wanted = list(params.arms) if arm in (None, "both") else [_check_arm(arm)]
    todo: list[str] = []
    for one in wanted:
        out = output_of(subj, one)
        if out.exists() and not force:
            logger.info("skip [%s]: %s exists (use --force to re-run).",
                        one, out.name)
            continue
        todo.append(one)
    return todo


def _write_sidecar(path: Path, payload: dict) -> Path:
    """Write a sidecar with a timestamp, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **payload}
    path.write_text(json.dumps(body, indent=4))
    logger.info("Wrote %s", path.name)
    return path


# --------------------------------------------------------------------- #
# Geometry helpers (align)                                               #
# --------------------------------------------------------------------- #
def _index_transform(image):
    """``(origin, M, M_inv, size_xyz)`` for one SimpleITK image.

    ``M`` maps a continuous index (x, y, z) to a physical point. Doing this
    with matrices rather than per-point ``TransformPhysicalPointToIndex`` calls
    turns a 66k-iteration Python loop into one matmul, and rounds the same way
    SimpleITK does.
    """
    import numpy as np

    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    matrix = direction @ np.diag(spacing)
    return origin, matrix, np.linalg.inv(matrix), tuple(image.GetSize())


def containment(image, array, points, labels: tuple[int, ...]) -> float:
    """Share of ``points`` (world mm) landing on a voxel whose value is in ``labels``.

    Points outside the image volume count as misses, which is the honest
    reading: a node with no label to land on is a node the training data will
    not carry.
    """
    import numpy as np

    origin, _, inverse, size = _index_transform(image)
    idx = np.rint((inverse @ (np.asarray(points, dtype=float) - origin).T).T)
    idx = idx.astype(int)
    inside = np.ones(len(idx), dtype=bool)
    for axis in range(3):
        inside &= (idx[:, axis] >= 0) & (idx[:, axis] < size[axis])
    if not inside.any():
        return 0.0
    # The array is indexed (z, y, x); the transform works in (x, y, z).
    sampled = array[idx[inside, 2], idx[inside, 1], idx[inside, 0]]
    hits = np.isin(sampled, np.asarray(labels))
    return float(hits.sum()) / float(len(idx))


def label_centroid(image, array, label: int):
    """World-mm centroid of every voxel carrying ``label``, or None if absent."""
    import numpy as np

    voxels = np.argwhere(array == label)
    if voxels.size == 0:
        return None
    origin, matrix, _, _ = _index_transform(image)
    # argwhere gives (z, y, x); the transform wants (x, y, z).
    idx_xyz = voxels[:, ::-1].astype(float)
    return (origin + (matrix @ idx_xyz.T).T).mean(axis=0)


def _lv_points(mesh, lv_tag: int):
    """World-mm coordinates of every node touched by an LV-tagged element."""
    import numpy as np

    if "elemTag" not in mesh.cell_data:
        raise KeyError(
            f"mesh carries no 'elemTag' cell array; found "
            f"{list(mesh.cell_data.keys())}. `meshtool convert` writes elemTag."
        )
    tags = np.asarray(mesh.cell_data["elemTag"])
    lv_cells = np.flatnonzero(tags == lv_tag)
    if lv_cells.size == 0:
        raise ValueError(
            f"no element carries LV tag {lv_tag}; the mesh has "
            f"{sorted(np.unique(tags).tolist())}. Check cardioscar.lv_tag."
        )
    return np.asarray(mesh.extract_cells(lv_cells).points)


# --------------------------------------------------------------------- #
# align                                                                  #
# --------------------------------------------------------------------- #
def cap_through_plane(offset, direction, cap_mm: float):
    """Limit the part of ``offset`` along the LGE slice normal to ``cap_mm``.

    The LV centroid of a short LGE stack (5 to 6 thick slices) is not the
    centroid of the whole mesh LV, so the through-plane part of the centroid
    offset can be an artefact: Stanford 2026-12-14, 0331f/03337/03300 moved
    24 to 43 mm through-plane (median of all cases 3.8 mm) and the scar maps
    changed a lot. The in-plane part is kept as it is. ``cap_mm`` <= 0 turns
    the cap off. Returns (offset, through-plane mm before the cap, capped).
    """
    import numpy as np

    offset = np.asarray(offset, dtype=float)
    normal = np.asarray(direction, dtype=float).reshape(3, 3)[:, 2]
    normal = normal / np.linalg.norm(normal)
    through = float(offset @ normal)
    if cap_mm <= 0 or abs(through) <= cap_mm:
        return offset, abs(through), False
    return offset - (through - np.sign(through) * cap_mm) * normal, abs(through), True


def align(subj: Subject, params: CardioscarParams, force: bool = False) -> Path:
    """Measure the mesh-to-LGE offset, then translate only if that helps.

    Measure, translate by the LV-centroid offset, measure again, and keep the
    result ONLY when containment improved by at least ``min_align_gain``.

    A cohort-wide LV-centroid translation was measured and rejected: it lifts
    the median containment from 51.3% to 61.4% but improves only 12 of 18
    subjects and *worsens* 5, worst -12.5 points. The mesh LV spans the whole
    ventricle while the segmentation labels a dozen thick slices, so the two
    centroids are not equivalent landmarks. Deciding per subject on re-measured
    containment keeps the 12 and drops the 5 with no cohort-level judgement.

    The LGE is never resampled — the mesh moves to meet it. Returns the sidecar
    path; the translated mesh is written only when it was kept, so its absence
    is a result rather than a failure.
    """
    import numpy as np
    import pyvista as pv
    import SimpleITK as sitk

    create_workspace(subj)
    sidecar = subj.paths.scar_align_sidecar
    if sidecar.exists() and not force:
        logger.info("align skip: %s exists (use --force to re-measure).",
                    sidecar.name)
        return sidecar

    _volume, seg_path = resolve_lge_pair(subj)
    mesh_path = subj.paths.myo_mesh_world_base.with_suffix(".vtk")
    if not mesh_path.exists():
        raise FileNotFoundError(
            f"No world-space myocardium mesh to align: {mesh_path}\n"
            f"Run `bivbuilder-anatomy world -p {subj.patient_id}` first."
        )

    image = sitk.ReadImage(str(seg_path))
    # GetArrayFromImage, not GetArrayViewFromImage: the view segfaults once the
    # image it borrows from is collected.
    array = sitk.GetArrayFromImage(image)
    mesh = pv.read(mesh_path)
    points = _lv_points(mesh, params.lv_tag)

    labels = (LGE_SEG_MYO_LABEL, *LGE_SEG_SCAR_LABELS)
    before = containment(image, array, points, labels)
    seg_centroid = label_centroid(image, array, LGE_SEG_MYO_LABEL)

    logger.info("%s: %d LV nodes, containment %.1f%% before alignment",
                mesh_path.name, len(points), 100 * before)

    result: dict = {
        "patient_id": subj.patient_id,
        "mesh": mesh_path.name,
        "segmentation": seg_path.name,
        "flip_lge": bool(subj.flip_lge),
        "lv_tag": params.lv_tag,
        "lv_nodes": int(len(points)),
        "containment_before": round(before, 4),
        "labels_counted": list(labels),
    }

    if seg_centroid is None:
        logger.warning(
            "No LV myocardium (label %d) in %s — nothing to align against. "
            "Recorded the measurement and left the mesh alone.",
            LGE_SEG_MYO_LABEL, seg_path.name)
        result.update(translated=False, reason="no LV_MYO label in segmentation")
        return _write_sidecar(sidecar, result)

    offset = np.asarray(seg_centroid) - points.mean(axis=0)
    distance = float(np.linalg.norm(offset))
    logger.info("  LV centroid offset %.1f mm  %s",
                distance, np.round(offset, 2).tolist())
    offset, through, capped = cap_through_plane(
        offset, image.GetDirection(), params.max_align_through_plane_mm)
    if capped:
        logger.info("  through-plane part %.1f mm capped to %.1f mm",
                    through, params.max_align_through_plane_mm)
        distance = float(np.linalg.norm(offset))

    moved = points + offset
    after = containment(image, array, moved, labels)
    gain = 100 * (after - before)
    logger.info("  after translation: %.1f%% (%+.1f points)",
                100 * after, gain)

    result.update(
        offset_mm=[round(float(v), 4) for v in offset],
        offset_norm_mm=round(distance, 4),
        containment_after=round(after, 4),
        containment_gain_points=round(gain, 4),
        min_align_gain=params.min_align_gain,
        through_plane_mm=round(through, 4),
        max_align_through_plane_mm=params.max_align_through_plane_mm,
        through_plane_capped=capped,
    )

    if gain < params.min_align_gain:
        logger.info(
            "  REVERTED: %+.1f points is below the %.1f-point threshold; "
            "keeping the untranslated mesh.", gain, params.min_align_gain)
        result.update(translated=False,
                      reason=f"gain {gain:+.2f} < {params.min_align_gain}")
        return _write_sidecar(sidecar, result)

    aligned_mesh = mesh.copy()
    aligned_mesh.points = np.asarray(aligned_mesh.points) + offset
    out = subj.paths.myo_mesh_aligned_base.with_suffix(".vtk")
    out.parent.mkdir(parents=True, exist_ok=True)
    aligned_mesh.save(out)
    logger.info("  KEPT: wrote %s", out.name)
    # VTK only. cardioscar reads VTK, and a CARP-side .pts/.elem pair for the
    # translated mesh has no consumer yet -- writing one would be a file nobody
    # reads, which is how a stale mesh gets trusted later.
    result.update(translated=True, aligned_mesh=out.name)
    return _write_sidecar(sidecar, result)


# --------------------------------------------------------------------- #
# mask                                                                   #
# --------------------------------------------------------------------- #
def mask(subj: Subject, params: CardioscarParams, force: bool = False) -> Path:
    """Flip (when asked) and mask the LGE + segmentation to myocardium and scar.

    Replaces the runbook's stage 7, which shelled into ``imatools-dev`` for
    ``mask-inverse`` — the single most documented failure mode in the project,
    because the ``imatools`` environment has no such sub-command and fails only
    once you are three stages in. The rule is small enough to own:

        keep = segmentation is in ``mask_labels``
        out  = image where keep, 0 elsewhere

    which is ``imatools.core.image.simple_mask_inverse`` (``masked[mask == 0] =
    0``, then ``CopyInformation``) over a mask built by ``extract-label``.

    After this, ``0.0`` means "outside the mask", which is what makes
    ``prepare --exclude-zero-intensity`` correct. The two cannot be separated.
    """
    import numpy as np
    import SimpleITK as sitk
    from pycemrg_image_analysis.utilities.masks import keep_labels

    create_workspace(subj)
    outputs = (subj.paths.lge_myomask, subj.paths.lge_masked,
               subj.paths.lge_seg_masked)
    sidecar = subj.paths.scar_mask_sidecar

    # Re-run when the sidecar disagrees with this run's inputs. The masked
    # files do not say in their names whether they are flipped or which labels
    # built them, so a skip on existence alone would happily hand `prepare` a
    # file from the other regime.
    stale = _mask_is_stale(subj, params, sidecar)
    if all(path.exists() for path in outputs) and not force and not stale:
        logger.info("mask skip: %s exists (use --force to re-run).",
                    subj.paths.lge_masked.name)
        return subj.paths.lge_masked
    if stale and not force:
        logger.info("mask: re-running — %s", stale)

    volume_path, seg_path = resolve_lge_pair(subj)
    volume = sitk.ReadImage(str(volume_path))
    seg = sitk.ReadImage(str(seg_path))

    volume_array = sitk.GetArrayFromImage(volume)
    seg_array = sitk.GetArrayFromImage(seg)
    if volume_array.shape != seg_array.shape:
        raise ValueError(
            f"LGE volume and segmentation disagree on shape:\n"
            f"    {volume_path.name}: {volume_array.shape}\n"
            f"    {seg_path.name}: {seg_array.shape}\n"
            "They must share a grid; the mask is built from one and applied "
            "to both."
        )
    # The two affines agree to ~7e-5 mm across the cohort -- float32 header
    # noise from the nnU-Net write, not a real difference -- so the tolerance
    # is deliberately loose. A genuine mismatch is millimetres, not microns.
    if not np.allclose(volume.GetDirection(), seg.GetDirection(), atol=1e-3) \
            or not np.allclose(volume.GetOrigin(), seg.GetOrigin(), atol=1e-3):
        logger.warning(
            "LGE volume and segmentation have different geometry beyond header "
            "noise (origin/direction differ by more than 1e-3). Masking anyway; "
            "check them against each other before trusting the result.")

    present = sorted(int(v) for v in np.unique(seg_array) if v != 0)
    wanted = [int(v) for v in params.mask_labels]
    missing = [v for v in wanted if v not in present]
    logger.info("%s: labels present %s; keeping %s",
                seg_path.name, present, wanted)
    if missing:
        logger.info("  (labels %s are absent in this subject)", missing)
    if not any(v in present for v in wanted):
        raise ValueError(
            f"{seg_path.name} carries none of the labels to keep {wanted} "
            f"(it has {present}). The mask would be empty."
        )

    keep = keep_labels(seg_array.copy(), wanted) > 0
    kept = int(keep.sum())
    logger.info("  mask covers %d/%d voxels (%.2f%%)",
                kept, keep.size, 100 * kept / keep.size)

    _save_like(np.where(keep, 1, 0).astype(seg_array.dtype), seg,
               subj.paths.lge_myomask)
    _save_like(np.where(keep, volume_array, 0).astype(volume_array.dtype),
               volume, subj.paths.lge_masked)
    _save_like(np.where(keep, seg_array, 0).astype(seg_array.dtype), seg,
               subj.paths.lge_seg_masked)

    scar_voxels = int(np.isin(seg_array, np.asarray(LGE_SEG_SCAR_LABELS)).sum())
    if scar_voxels == 0:
        logger.warning(
            "NO SCAR: %s carries no voxel with label %s. Both arms will train "
            "toward an all-zero field. Keep the subject as a negative control, "
            "but do not read its output as a scar measurement.",
            seg_path.name, list(LGE_SEG_SCAR_LABELS))

    _write_sidecar(sidecar, {
        "patient_id": subj.patient_id,
        "flip_lge": bool(subj.flip_lge),
        "source_volume": volume_path.name,
        "source_segmentation": seg_path.name,
        "mask_labels": wanted,
        "labels_present": present,
        "mask_voxels": kept,
        "scar_voxels": scar_voxels,
    })
    return subj.paths.lge_masked


def _save_like(array, reference, path: Path) -> Path:
    """Write ``array`` as an image carrying ``reference``'s geometry."""
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
    logger.info("  wrote %s", path.name)
    return path


def _mask_is_stale(subj: Subject, params: CardioscarParams,
                   sidecar: Path) -> str:
    """Why the existing mask does not match this run, or "" if it does."""
    if not sidecar.exists():
        return ""
    try:
        recorded = json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError):
        return "the mask sidecar is unreadable"
    if bool(recorded.get("flip_lge")) != bool(subj.flip_lge):
        return (f"it was built with flip_lge={recorded.get('flip_lge')}, "
                f"this run has flip_lge={subj.flip_lge}")
    if list(recorded.get("mask_labels", [])) != [int(v) for v in params.mask_labels]:
        return (f"it kept labels {recorded.get('mask_labels')}, "
                f"this run wants {list(params.mask_labels)}")
    return ""


# --------------------------------------------------------------------- #
# prepare                                                                #
# --------------------------------------------------------------------- #
def prepare(subj: Subject, params: CardioscarParams, arm: str | None = None,
            force: bool = False,
            runner: CommandRunner | None = None) -> list[Path]:
    """Sample the masked image onto the mesh, one ``.npz`` per arm.

    ``--slice-thickness-padding`` is deliberately NOT exposed: it is a no-op
    upstream (``utilities/io.py:174``), and a knob that does nothing is worse
    than no knob.

    Nodes outside the image volume are dropped SILENTLY by cardioscar, so a
    wrong frame or a missed flip still produces a plausible ``.npz``. Every
    successful arm therefore reports its retained-node count, and warns when
    the count is too low to be a real sample. It warns rather than raising:
    a low count is sometimes correct (a small field of view), and a mode that
    refuses to write cannot be inspected.
    """
    create_workspace(subj)
    todo = _arms_to_run(subj, params, arm, training_npz, force)
    if not todo:
        return []

    mesh = resolve_scar_mesh(subj)
    backend = _backend(subj, params)
    runner = runner or CommandRunner(logger=logger)
    written: list[Path] = []

    for one in todo:
        image = source_image(subj, one)
        if not image.exists():
            raise FileNotFoundError(
                f"No masked image for the '{one}' arm: {image}\n"
                f"Run `bivbuilder-scar mask -p {subj.patient_id}` first — its "
                f"output is what makes --exclude-zero-intensity correct."
            )
        out = training_npz(subj, one)
        args = [
            "--mesh-vtk", backend.translate(mesh),
            "--image", backend.translate(image),
            "--slice-axis", params.slice_axis,
            "--output", backend.translate(out),
        ]
        if params.exclude_zero_intensity:
            # Correct only AFTER `mask`: there 0.0 means "outside the mask".
            # On a raw LGE it would throw away genuine dark myocardium.
            args.append("--exclude-zero-intensity")

        logger.info("prepare [%s]: %s -> %s", one, image.name, out.name)
        runner.run(backend.command("prepare", *args), expected_outputs=[out],
                   env=backend.env)
        _report_retained_nodes(out, mesh, params, arm=one,
                               patient_id=subj.patient_id)
        written.append(out)
    _record_run(subj, params, "prepare", todo, mesh=mesh.name,
                slice_axis=params.slice_axis,
                exclude_zero_intensity=params.exclude_zero_intensity)
    return written


def _report_retained_nodes(npz_path: Path, mesh_path: Path,
                           params: CardioscarParams, arm: str,
                           patient_id: str) -> int:
    """Log how much of the mesh survived sampling; warn when it is too little.

    Roughly half the model's nodes is normal — 34,156 of 66,490 (51.4%) on the
    dev subject — because the segmentation labels a dozen thick slices while
    the mesh spans the whole ventricle. A few hundred means the frame or the
    flip went wrong upstream.
    """
    import numpy as np

    try:
        with np.load(npz_path) as data:
            retained = int(data["coordinates"].shape[0])
    except (OSError, ValueError, EOFError, KeyError) as exc:
        # The run itself succeeded and the file is on disk; refusing to return
        # here would turn a reporting problem into a pipeline failure, and the
        # user would lose the .npz they need in order to diagnose it.
        logger.warning(
            "Could not count retained nodes in %s (%s). The file exists but "
            "does not read as a cardioscar .npz — inspect it before running "
            "`train` on it.", npz_path.name, exc)
        return -1

    total = None
    try:
        import pyvista as pv
        total = int(pv.read(mesh_path).n_points)
    except Exception:  # pragma: no cover - reporting must not fail the run
        logger.debug("Could not read %s for a node total.", mesh_path.name)

    fraction = retained / total if total else None
    share = f" of {total} ({100 * fraction:.1f}%)" if fraction is not None else ""
    logger.info("  retained %d nodes%s", retained, share)

    if fraction is not None:
        low = fraction < params.min_retained_fraction
        threshold = f"{100 * params.min_retained_fraction:.0f}% of the mesh"
    else:
        low = retained < params.min_retained_nodes
        threshold = f"{params.min_retained_nodes} nodes"

    if low:
        logger.warning(
            "LOW NODE COUNT [%s]: %d retained nodes%s is below %s. The mesh and "
            "the image may not be in the same frame — check `flip_lge`, and "
            "check `bivbuilder-scar align -p %s` reported sane containment. "
            "Inspect the slices with `cardioscar-utils image-to-slices` in "
            "ParaView before trusting this .npz.",
            arm, retained, share, threshold, patient_id)
    return retained


# --------------------------------------------------------------------- #
# train                                                                  #
# --------------------------------------------------------------------- #
def train(subj: Subject, params: CardioscarParams, arm: str | None = None,
          force: bool = False,
          runner: CommandRunner | None = None) -> list[Path]:
    """Train one model per arm. The long mode: minutes per arm, not seconds."""
    create_workspace(subj)
    todo = _arms_to_run(subj, params, arm, model_weights, force)
    if not todo:
        return []

    backend = _backend(subj, params)
    runner = runner or CommandRunner(logger=logger)
    written: list[Path] = []

    for one in todo:
        data = training_npz(subj, one)
        if not data.exists():
            raise FileNotFoundError(
                f"No training data for the '{one}' arm: {data}\n"
                f"Run `bivbuilder-scar prepare -p {subj.patient_id}` first."
            )
        out = model_weights(subj, one)
        args = [
            "--training-data", backend.translate(data),
            "--output", backend.translate(out),
        ]
        args += _optional_flags(params, {
            "--max-epochs": params.max_epochs,
            "--batch-size": params.batch_size,
            "--hidden-size": params.hidden_size,
            "--hidden-layers": params.hidden_layers,
        })
        if params.use_cpu:
            args.append("--cpu")
        args += _deterministic_flag(params, backend)

        logger.info("train [%s]: %s -> %s (minutes)", one, data.name, out.name)
        runner.run(backend.command("train", *args), expected_outputs=[out],
                   env=backend.env)
        written.append(out)
    _record_run(subj, params, "train", todo, use_cpu=params.use_cpu,
                deterministic=params.deterministic)
    return written


def _optional_flags(params: CardioscarParams, pairs: dict) -> list[str]:
    """Flags for the knobs that were actually set.

    An unset knob is omitted rather than passed as a default, so cardioscar's
    own defaults stay authoritative and this arm does not silently pin them.
    """
    args: list[str] = []
    for flag, value in pairs.items():
        if value is not None:
            args += [flag, str(value)]
    return args


# --------------------------------------------------------------------- #
# apply                                                                  #
# --------------------------------------------------------------------- #
def apply(subj: Subject, params: CardioscarParams, arm: str | None = None,
          force: bool = False,
          runner: CommandRunner | None = None) -> list[Path]:
    """Write each arm's trained field onto the mesh.

    ``--threshold`` is not exposed. The continuous field is what gets looked at
    first; a binary field hides the uncertainty that is the point of the MC
    dropout sampling.

    Under cardioscar 0.3.0 the primary output is ``raw_lge`` — the interpolated
    LGE signal in raw intensity units — alongside ``scar_probability`` and
    ``scar_uncertainty``. ``raw_lge`` appears ONLY when the checkpoint carries a
    persisted intensity range, which means it was trained from image input by
    0.3.0 or later. Checkpoints from 0.2.0 do not carry one, so re-running
    ``apply`` on an old ``.pth`` cannot produce it: both ``prepare`` and
    ``train`` have to be re-run.
    """
    create_workspace(subj)
    todo = _arms_to_run(subj, params, arm, scar_mesh, force)
    if not todo:
        return []

    mesh = resolve_scar_mesh(subj)
    backend = _backend(subj, params)
    runner = runner or CommandRunner(logger=logger)
    written: list[Path] = []

    for one in todo:
        weights = model_weights(subj, one)
        if not weights.exists():
            raise FileNotFoundError(
                f"No trained model for the '{one}' arm: {weights}\n"
                f"Run `bivbuilder-scar train -p {subj.patient_id}` first."
            )
        out = scar_mesh(subj, one)
        args = [
            "--model", backend.translate(weights),
            # The same mesh prepare sampled. A different one would be scored by
            # a model that never saw its coordinate range.
            "--mesh", backend.translate(mesh),
            "--mc-samples", str(params.mc_samples),
            "--output", backend.translate(out),
        ]
        if params.use_cpu:
            args.append("--cpu")
        args += _deterministic_flag(params, backend)

        logger.info("apply [%s]: %s -> %s", one, weights.name, out.name)
        runner.run(backend.command("apply", *args), expected_outputs=[out],
                   env=backend.env)
        _report_fields(out, arm=one)
        written.append(out)
    _record_run(subj, params, "apply", todo, mesh=mesh.name,
                mc_samples=params.mc_samples, use_cpu=params.use_cpu,
                deterministic=params.deterministic)
    return written


def _report_fields(mesh_path: Path, arm: str) -> None:
    """Say which fields landed and what range they cover.

    Cheap, and it is how you notice that ``raw_lge`` is missing (a legacy
    checkpoint) before building a figure on ``scar_probability`` by accident.
    """
    import numpy as np
    import pyvista as pv

    try:
        mesh = pv.read(mesh_path)
    except Exception:  # pragma: no cover - reporting must not fail the run
        logger.debug("Could not read %s to report its fields.", mesh_path.name)
        return

    names = list(mesh.point_data.keys())
    logger.info("  fields on %s: %s", mesh_path.name, names)
    for name in names:
        values = np.asarray(mesh.point_data[name])
        if values.dtype.kind != "f":
            continue
        logger.info("    %-20s min %.4g  mean %.4g  max %.4g",
                    name, values.min(), values.mean(), values.max())
    if "raw_lge" not in names:
        logger.warning(
            "NO raw_lge [%s]: this checkpoint carries no persisted intensity "
            "range, so it is a legacy (0.2.0-trained) model. raw_lge is the "
            "primary field — re-run `prepare` AND `train` under 0.3.0 to get "
            "it. Re-running `apply` alone will not.", arm)


# --------------------------------------------------------------------- #
# zero                                                                   #
# --------------------------------------------------------------------- #
# Point arrays that are identifiers, not fields. `extract_cells` adds
# vtkOriginalPointIds while the LV mask is being built, and zeroing an index
# array corrupts it silently. Non-float arrays are skipped for the same reason;
# this list catches the float-typed exceptions.
_NON_FIELD_ARRAYS = frozenset({"vtkOriginalPointIds", "vtkOriginalCellIds"})


def zeroable_arrays(mesh) -> list[str]:
    """Every point array on ``mesh`` that is a scalar FIELD, discovered at runtime.

    Deliberately not a hard-coded list. The previous
    ``("scar_probability", "scar_uncertainty")`` silently left 0.3.0's
    ``raw_lge`` — the primary field — un-zeroed outside the LV, and a 0.4.0
    field would have recreated the bug. Discovery plus an exclusion for
    identifier arrays cannot go stale the same way.
    """
    import numpy as np

    out: list[str] = []
    for name in mesh.point_data.keys():
        if name in _NON_FIELD_ARRAYS:
            continue
        values = np.asarray(mesh.point_data[name])
        if values.dtype.kind != "f":
            # Ids and labels are integers; zeroing one is never what was meant.
            logger.debug("skip %s: %s is not a float field.", name, values.dtype)
            continue
        out.append(name)
    return out


def zero(subj: Subject, params: CardioscarParams, arm: str | None = None,
         force: bool = False) -> list[Path]:
    """Zero every scalar field outside the LV myocardium, one file per arm.

    THE RULE: a node keeps its value if any element touching it carries the LV
    tag; everything else goes to zero. The fields are per node and the tag is
    per element, so the tag is spread to nodes first.

    WHY: ``apply`` writes its fields on every node of a BIVENTRICULAR model,
    but VentriScar labels the LV only, so every value on the RV was
    extrapolated from nothing.

    The cells are NOT deleted — the output still carries both element tags, and
    the RV reads as zero rather than as absent. That is what the ``_lvfield``
    name records.
    """
    import numpy as np
    import pyvista as pv

    todo = _arms_to_run(subj, params, arm, scar_mesh_lvfield, force)
    written: list[Path] = []

    for one in todo:
        src = scar_mesh(subj, one)
        if not src.exists():
            raise FileNotFoundError(
                f"No scar mesh for the '{one}' arm: {src}\n"
                f"Run `bivbuilder-scar apply -p {subj.patient_id}` first."
            )
        dst = scar_mesh_lvfield(subj, one)
        mesh = pv.read(src)
        keep = _lv_node_mask(mesh, params.lv_tag)

        logger.info("zero [%s]: %s — %d nodes, %d elements", one, src.name,
                    mesh.n_points, mesh.n_cells)
        logger.info("  LV tag %d touches %d/%d nodes (%.1f%%)",
                    params.lv_tag, int(keep.sum()), mesh.n_points,
                    100.0 * keep.sum() / mesh.n_points)

        names = zeroable_arrays(mesh)
        if not names:
            raise ValueError(
                f"{src.name}: no float point array to zero. Found "
                f"{list(mesh.point_data.keys())}."
            )
        for name in names:
            values = np.asarray(mesh.point_data[name]).copy()
            outside = float(values[~keep].sum())
            values[~keep] = 0.0
            mesh.point_data[name] = values
            logger.info("    %-20s zeroed %d nodes (sum outside LV was %.4g)",
                        name, int((~keep).sum()), outside)

        dst.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(dst)
        logger.info("  wrote %s  (%s)", dst.name, ", ".join(names))
        written.append(dst)
    return written


def _lv_node_mask(mesh, lv_tag: int):
    """Boolean over nodes: True where an element carrying ``lv_tag`` touches it."""
    import numpy as np

    if "elemTag" not in mesh.cell_data:
        raise KeyError(
            f"no cell array 'elemTag'; found {list(mesh.cell_data.keys())}. "
            "`meshtool convert` writes elemTag."
        )
    tags = np.asarray(mesh.cell_data["elemTag"])
    lv_cells = np.flatnonzero(tags == lv_tag)
    if lv_cells.size == 0:
        raise ValueError(
            f"no element carries tag {lv_tag}; the mesh has "
            f"{sorted(np.unique(tags).tolist())}. Check cardioscar.lv_tag."
        )
    # extract_cells carries the original node ids through, which IS the
    # element -> node spread the rule needs.
    original = np.asarray(
        mesh.extract_cells(lv_cells).point_data["vtkOriginalPointIds"]
    )
    keep = np.zeros(mesh.n_points, dtype=bool)
    keep[original] = True
    return keep
