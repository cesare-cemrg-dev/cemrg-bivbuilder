"""Meshtool runner construction from the subject's runner config.

``meshtool`` is CARP's mesh utility. It is **not** ``meshtools3d``, the
in-house volumetric mesher that ``pipeline.anatomy.mesh`` drives — different
binaries, different installs, different config keys (``meshtool_dir`` /
``carp_install_dir`` here; ``m3d_dir`` there). Both arms need meshtool, so its
construction lives here rather than in either arm.

Orchestration only: reads runner config off the ``Subject``, composes the
environment, hands back a configured ``MeshtoolWrapper``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from pycemrg.system import CarpRunner, CommandRunner
from pycemrg_model_creation.tools import MeshtoolWrapper

from cemrg_bivbuilder.subject import Subject


def build_meshtool_wrapper(subj: Subject,
                           logger: logging.Logger | None = None) -> MeshtoolWrapper:
    """Construct a MeshtoolWrapper from the subject's runner config.

    The user-facing question is "do I have a local meshtool, or not": a local
    ``meshtool_dir`` is the default source, and ``carp_install_dir`` (CARPentry)
    overrides it when set. Precedence:

    1. ``carp_install_dir`` set -> source ``config.sh`` via ``CarpRunner`` so
       the CARPentry environment (PATH, LD_LIBRARY_PATH -> libngbase.so, ...)
       is provided. Use this for a CARP-*bundled* meshtool, which needs that
       environment to resolve its shared libraries.
    2. ``meshtool_dir`` set -> use a plain ``CommandRunner``. ``MeshtoolWrapper``
       invokes a bare ``meshtool``, so we prepend ``meshtool_dir`` to ``PATH``
       for this process. This suits a standalone meshtool whose libraries
       already resolve.
    3. neither -> fail loudly.

    Note ``MeshtoolWrapper``'s ``meshtool_install_dir`` argument is deliberately
    not passed: it only locates ``<install>/standalones/simplify_tag_topology``
    and has no bearing on how ``meshtool`` itself is found (the wrapper always
    invokes a bare ``meshtool``, which is why PATH is what matters). Pass it if
    and when a caller needs the standalone.
    """
    logger = logger or logging.getLogger(__name__)

    if subj.carp_install_dir is not None:
        config_sh = Path(subj.carp_install_dir) / "config.sh"
        if not config_sh.exists():
            raise FileNotFoundError(
                f"carp_install_dir is set but {config_sh} was not found. "
                f"Point carp_install_dir at a CARPentry install (it must "
                f"contain config.sh), or use meshtool_dir instead."
            )
        logger.info("Using CARPentry meshtool; sourcing environment from %s", config_sh)
        carp = CarpRunner(
            runner=CommandRunner(logger=logger),
            carp_config_path=config_sh,
            logger=logger,
        )
        return MeshtoolWrapper.from_carp_runner(carp)

    if subj.meshtool_dir is not None:
        meshtool_bin = subj.meshtool_bin  # <meshtool_dir>/meshtool
        if not meshtool_bin.is_file():
            raise FileNotFoundError(
                f"meshtool_dir is set but no meshtool binary at {meshtool_bin}."
            )
        # MeshtoolWrapper calls a bare 'meshtool'; put meshtool_dir on PATH so
        # it resolves to this binary for the rest of the process.
        logger.info("Using local meshtool at %s", meshtool_bin)
        os.environ["PATH"] = (
            f"{subj.meshtool_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        )
        return MeshtoolWrapper(CommandRunner(logger=logger))

    raise ValueError(
        "No meshtool available: set 'meshtool_dir' (a local meshtool install) "
        "or 'carp_install_dir' (a CARPentry install, which overrides it) in "
        "config.yaml."
    )
