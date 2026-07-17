"""Anatomy arm orchestration (the process handlers behind ``bivbuilder-anatomy``).

Phase 1 ships ``segment`` — CardioForm ``full_pipeline`` in Docker on the three
CINE views, writing ``subj.paths.seg_whole_heart``. Scientific logic stays in
CardioForm; this is I/O, Docker command construction, path wiring, sequencing.

``refine`` (Stage B) is deferred (hand-coded later); ``mesh`` is Phase D.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from pycemrg.system import CommandRunner

from cemrg_bivbuilder.subject import AnatomyParams, Subject, create_workspace
from cemrg_bivbuilder.io import load_nib_image, save_nib_image
from cemrg_bivbuilder.core import flip_content

logger = logging.getLogger("anatomy")


def _flipped_sax_path(subj: Subject) -> Path:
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
    flipped_path = _flipped_sax_path(subj)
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
        "--user", f"{os.getuid()}:{os.getgid()}",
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
