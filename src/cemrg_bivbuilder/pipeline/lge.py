"""LGE arm orchestration (the process handler behind ``bivbuilder-scar segment``).

- ``segment`` — VentriScar (nnU-Net) in Docker on one LGE volume, writing
  ``subj.paths.lge_scar_seg``.

The scientific work happens inside ``cemrg/ventriscar``; this module is path
wiring, weight resolution and command construction. It is a *function*, not a
``DockerRunner`` class hierarchy: CardioForm (``pipeline.anatomy.segment``) is
the first Docker engine and this is the second, so the shared base class has not
earned itself yet.

VentriScar is a third entry point to the scar arm, not a replacement for
``detect``: ``detect`` manufactures a scar mask from CVI42 contours, this infers
one from the image. They converge downstream at ``register``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from pycemrg.assets import AssetManager
from pycemrg.system import CommandRunner

from cemrg_bivbuilder.subject import LgeParams, Subject, create_workspace

logger = logging.getLogger("lge")

# Mount points inside the container. Fixed by the image's entrypoint contract
# (`predict_scar.py --input-file/--output-file/--model-folder`), which resolves
# every path *inside* the container -- hence the base-name conversion below.
_CONTAINER_INPUT = "/input"
_CONTAINER_OUTPUT = "/output"
_CONTAINER_MODELS = "/models"

_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "ventri_scar"


def resolve_cache_dir(params: LgeParams) -> Path:
    """Where the asset manager unpacks the nnU-Net weights (~1 GB).

    ``LgeParams.cache_dir`` is ``None`` by default because a frozen dataclass
    must not bake in a ``Path.home()`` lookup at import time.
    """
    return params.cache_dir or _DEFAULT_CACHE_DIR


def resolve_model_dir(subj: Subject, params: LgeParams) -> Path:
    """Fetch (or find) the nnU-Net results folder to mount at ``/models``.

    Cheap and safe to repeat: the asset manager returns immediately when the
    unpacked target is already present, so only the first call touches the
    network.
    """
    manifest = subj.paths.lge_models_manifest
    if not manifest.exists():
        raise FileNotFoundError(
            f"LGE model manifest not found: {manifest}\n"
            "Run `bivbuilder config init` to seed it from "
            "config/lge_models.example.yaml."
        )

    cache_dir = resolve_cache_dir(params)
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Resolving VentriScar weights (%s@%s) via %s",
                params.model_key, params.model_version, manifest.name)
    model_dir = AssetManager(
        manifest_path=manifest, cache_dir=cache_dir
    ).get_asset_path(params.model_key, params.model_version)
    logger.info("VentriScar weights ready: %s", model_dir)
    return model_dir


def segment(subj: Subject, params: LgeParams, force: bool = False,
            runner: CommandRunner | None = None) -> Path:
    """Run VentriScar on ``lge_volume``, writing ``lge_scar_seg``.

    Idempotent on its output (skips if present unless ``force``). Returns the
    output path.
    """
    # Must run before the docker call: Docker creates a missing bind-mount
    # source itself, as a directory owned by root, which then blocks every
    # later write to the subject folder.
    create_workspace(subj)  # ensures lge_dir exists
    out = subj.paths.lge_scar_seg
    if out.exists() and not force:
        logger.info("segment skip: %s exists (use --force to re-run).", out.name)
        return out

    lge_input = subj.paths.lge_volume
    if not lge_input.exists():
        raise FileNotFoundError(
            "Missing LGE volume for VentriScar; drop it into "
            f"{subj.paths.lge_dir}/ as {lge_input.name}:\n  {lge_input}"
        )

    model_dir = resolve_model_dir(subj, params)

    # One bind for both mount points: our layout keeps the volume and its
    # segmentation in the same directory, so /input and /output are the same
    # host path. (ProjectScar splits them across two phase folders and needs
    # two binds.) The mount stays narrow either way -- the container sees the
    # lge/ folder and the weights, never the anatomy or mesh outputs.
    cmd = [
        "docker", "run", "--rm",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{subj.paths.lge_dir}:{_CONTAINER_INPUT}",
        "-v", f"{subj.paths.lge_dir}:{_CONTAINER_OUTPUT}",
        "-v", f"{model_dir}:{_CONTAINER_MODELS}",
        params.docker_image,
        # Base names, not host paths: the entrypoint resolves these inside the
        # container. Passing a host absolute path here is the classic failure.
        "--input-file", f"{_CONTAINER_INPUT}/{lge_input.name}",
        "--output-file", f"{_CONTAINER_OUTPUT}/{out.name}",
        "--model-folder", _CONTAINER_MODELS,
    ]

    # No GPU flags: the image is CPU-only. Expect several minutes per subject.
    logger.info("segment: VentriScar on %s (CPU; this takes minutes)",
                lge_input.name)
    (runner or CommandRunner(logger=logger)).run(cmd, expected_outputs=[out])
    logger.info("segment done: %s", out.name)
    return out
