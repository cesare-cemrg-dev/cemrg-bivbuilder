"""Shared helpers for the Docker-backed steps (CardioForm, VentriScar, CardioScar)."""
from __future__ import annotations

import functools
import logging
import os
import subprocess

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def docker_is_rootless() -> bool:
    """True when the Docker daemon runs in rootless mode.

    Rootless Docker maps the container's root to the calling user, and it
    can only map user IDs inside the /etc/subuid range (often 65536 IDs).
    A large host UID (e.g. a domain account) passed with --user is outside
    that range and the container fails to start ("chown /dev/stdout:
    invalid argument").
    """
    try:
        out = subprocess.run(
            ["docker", "info", "--format", "{{json .SecurityOptions}}"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "rootless" in out


def docker_user_args() -> list[str]:
    """`--user UID:GID` so outputs belong to the caller; none under rootless
    Docker, where container root already writes files as the caller."""
    if docker_is_rootless():
        logger.info("rootless Docker: running the container without --user")
        return []
    return ["--user", f"{os.getuid()}:{os.getgid()}"]
