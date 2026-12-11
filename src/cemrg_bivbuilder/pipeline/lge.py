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
from pathlib import Path

from pycemrg.assets import AssetManager
from pycemrg.system import CommandRunner

from cemrg_bivbuilder.pipeline.docker import docker_user_args

from cemrg_bivbuilder.core import flip_content
from cemrg_bivbuilder.io import load_nib_image, save_nib_image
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


def flipped_lge_path(subj: Subject) -> Path:
    """Derived path for the axis-flipped LGE (leaves the user's drop intact)."""
    name = subj.paths.lge_volume.name
    if name.endswith(".nii.gz"):
        stem = name[: -len(".nii.gz")]
        return subj.paths.lge_dir / f"{stem}_flipped.nii.gz"
    return subj.paths.lge_dir / f"{subj.paths.lge_volume.stem}_flipped.nii.gz"


def _resolve_lge_input(subj: Subject) -> Path:
    """Return the LGE path to feed VentriScar.

    When ``flip_lge`` is set, write an axis-2-flipped *copy* to a derived path
    and feed that. Axis 2 is the slice axis on every subject seen so far
    (in-plane 0.55-1.56 mm against 8-12 mm through-plane). Regenerated each
    call, so a ``--force`` re-run cannot double-flip.
    """
    if not subj.flip_lge:
        return subj.paths.lge_volume
    flipped_path = flipped_lge_path(subj)
    logger.info("flip_lge set: writing axis-flipped LGE to %s", flipped_path.name)
    flipped = flip_content(load_nib_image(subj.paths.lge_volume), axis=2)
    save_nib_image(flipped, flipped_path, force=True)
    return flipped_path


def segment(subj: Subject, params: LgeParams, force: bool = False,
            runner: CommandRunner | None = None) -> Path:
    """Run VentriScar on ``lge_volume``, writing ``lge_scar_seg``.

    Idempotent on its output (skips if present unless ``force``). Returns the
    output path.

    Under ``flip_lge`` the segmentation comes out in the flipped frame, so it
    no longer matches the user-dropped ``lge_volume``; anything pairing the two
    (``register``) must read the flipped copy instead.
    """
    # Must run before the docker call: Docker creates a missing bind-mount
    # source itself, as a directory owned by root, which then blocks every
    # later write to the subject folder.
    create_workspace(subj)  # ensures lge_dir exists
    out = subj.paths.lge_scar_seg
    if out.exists() and not force:
        logger.info("segment skip: %s exists (use --force to re-run).", out.name)
        return out

    # The existence check stays on the user-dropped volume: that is what must
    # be present, whether or not a flipped copy is what gets fed in.
    if not subj.paths.lge_volume.exists():
        raise FileNotFoundError(
            "Missing LGE volume for VentriScar; drop it into "
            f"{subj.paths.lge_dir}/ as {subj.paths.lge_volume.name}:"
            f"\n  {subj.paths.lge_volume}"
        )
    lge_input = _resolve_lge_input(subj)

    model_dir = resolve_model_dir(subj, params)

    # One bind for both mount points: our layout keeps the volume and its
    # segmentation in the same directory, so /input and /output are the same
    # host path. (ProjectScar splits them across two phase folders and needs
    # two binds.) The mount stays narrow either way -- the container sees the
    # lge/ folder and the weights, never the anatomy or mesh outputs.
    cmd = [
        "docker", "run", "--rm",
        *docker_user_args(),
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
