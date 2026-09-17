"""Shared fixtures: a subject tree on disk and a CommandRunner that launches nothing.

The point of these tests is the ORCHESTRATION — which arms run, what argv each
one builds, which guard fires — not cardioscar's science. Nothing here starts a
process or needs a GPU, so the whole suite runs on a laptop with no data.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from cemrg_bivbuilder.subject import Subject, create_workspace


class FakeRunner:
    """Captures argv instead of running it, and fakes the expected outputs.

    ``CommandRunner.run`` raises when an expected output is missing, so a stub
    that captured argv and did nothing else would fail every mode on its own
    post-run check. Touching the outputs is what lets a mode be tested at all.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.envs: list[dict | None] = []

    def run(self, cmd, expected_outputs=None, cwd=None, ignore_errors=None,
            env=None, dry_run=False) -> str:
        self.calls.append([str(part) for part in cmd])
        self.envs.append(env)
        for path in expected_outputs or []:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).touch()
        return ""

    def flag(self, call: int, name: str) -> str:
        """The value following ``name`` in call ``call``."""
        argv = self.calls[call]
        return argv[argv.index(name) + 1]


@pytest.fixture
def runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def subject(tmp_path: Path) -> Subject:
    """A scaffolded subject with a config file, under a temp data_root."""
    data_root = tmp_path / "data"
    config_file = data_root / "config.yaml"
    data_root.mkdir(parents=True, exist_ok=True)
    config_file.write_text("data_root: .\n")

    subj = Subject(patient_id="TEST001", data_root=data_root,
                   config_file=config_file)
    create_workspace(subj)
    return subj


@pytest.fixture
def local_subject(tmp_path: Path, subject: Subject) -> Subject:
    """The same subject with a local cardioscar install that exists on disk."""
    import dataclasses

    bin_dir = tmp_path / "cardioscar_env" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "cardioscar").write_text("#!/bin/sh\n")
    (bin_dir / "cardioscar").chmod(0o755)
    return dataclasses.replace(subject, cardioscar_dir=bin_dir)


@pytest.fixture
def world_mesh(subject: Subject) -> Path:
    """A two-tet mesh with elemTag {1, 2}, written where the arm looks for it."""
    import numpy as np
    import pyvista as pv

    points = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ])
    cells = np.hstack([[4, 0, 1, 2, 3], [4, 1, 2, 3, 4]])
    grid = pv.UnstructuredGrid(cells, np.array([pv.CellType.TETRA] * 2), points)
    grid.cell_data["elemTag"] = np.array([1, 2])

    out = subject.paths.myo_mesh_world_base.with_suffix(".vtk")
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    return out
