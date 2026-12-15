"""The cardioscar arm's orchestration: argv, guards, backends, field zeroing."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cemrg_bivbuilder.pipeline import cardioscar as cs
from cemrg_bivbuilder.subject import CardioscarParams


@pytest.fixture
def params() -> CardioscarParams:
    return CardioscarParams()


def _masked_images(subject):
    """Touch the two masked images `prepare` insists on."""
    for path in (subject.paths.lge_masked, subject.paths.lge_seg_masked):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


# --------------------------------------------------------------------- #
# Per-arm paths                                                          #
# --------------------------------------------------------------------- #
def test_per_arm_paths_match_the_cohort_on_disk(subject):
    """The names the Stanford cohort already carries; only _lvfield is new."""
    assert cs.training_npz(subject, "lge").name == "training_lge_masked.npz"
    assert cs.model_weights(subject, "seg").name == "model_weights_seg_masked.pth"
    assert cs.scar_mesh(subject, "lge").name == "TEST001_myo_scar_lge_masked.vtk"
    assert (cs.scar_mesh_lvfield(subject, "seg").name
            == "TEST001_myo_scar_seg_masked_lvfield.vtk")


def test_unknown_arm_is_rejected(subject):
    with pytest.raises(ValueError, match="unknown arm"):
        cs.training_npz(subject, "both")


# --------------------------------------------------------------------- #
# The guard bug this arm exists to prevent                               #
# --------------------------------------------------------------------- #
def test_train_guard_is_per_arm(subject, params, runner):
    """Delete one arm's weights and only that arm rebuilds.

    The runbook's stage 10 guarded on the seg arm and then trained both, so a
    missing lge model was never noticed. This is that bug, pinned.
    """
    for arm in ("lge", "seg"):
        cs.training_npz(subject, arm).touch()
        cs.model_weights(subject, arm).touch()
    cs.model_weights(subject, "lge").unlink()

    cs.train(subject, params, arm="both", runner=runner)

    assert len(runner.calls) == 1, "only the missing arm should be retrained"
    assert runner.flag(0, "--output").endswith("model_weights_lge_masked.pth")


def test_train_skips_everything_when_both_arms_exist(subject, params, runner):
    for arm in ("lge", "seg"):
        cs.training_npz(subject, arm).touch()
        cs.model_weights(subject, arm).touch()

    assert cs.train(subject, params, arm="both", runner=runner) == []
    assert runner.calls == []


def test_force_overrides_the_guard(subject, params, runner):
    for arm in ("lge", "seg"):
        cs.training_npz(subject, arm).touch()
        cs.model_weights(subject, arm).touch()

    cs.train(subject, params, arm="both", force=True, runner=runner)
    assert len(runner.calls) == 2


def test_single_arm_selection(subject, params, runner):
    for arm in ("lge", "seg"):
        cs.training_npz(subject, arm).touch()

    cs.train(subject, params, arm="seg", runner=runner)
    assert len(runner.calls) == 1
    assert runner.flag(0, "--output").endswith("model_weights_seg_masked.pth")


# --------------------------------------------------------------------- #
# argv                                                                   #
# --------------------------------------------------------------------- #
def test_prepare_argv(local_subject, params, runner, world_mesh):
    _masked_images(local_subject)
    cs.prepare(local_subject, params, arm="lge", runner=runner)

    argv = runner.calls[0]
    assert argv[0].endswith("/cardioscar")
    assert argv[1] == "prepare"
    assert runner.flag(0, "--mesh-vtk") == str(world_mesh)
    assert runner.flag(0, "--image").endswith("TEST001_lge_masked.nii.gz")
    assert runner.flag(0, "--slice-axis") == "z"
    assert "--exclude-zero-intensity" in argv
    # A documented no-op upstream; exposing it would be a knob that lies.
    assert "--slice-thickness-padding" not in argv


def test_prepare_seg_arm_reads_the_masked_segmentation(local_subject, params,
                                                       runner, world_mesh):
    _masked_images(local_subject)
    cs.prepare(local_subject, params, arm="seg", runner=runner)
    assert runner.flag(0, "--image").endswith("TEST001_lge_seg_masked.nii.gz")


def test_apply_argv(local_subject, params, runner, world_mesh):
    for arm in ("lge", "seg"):
        cs.model_weights(local_subject, arm).touch()

    cs.apply(local_subject, params, arm="lge", runner=runner)
    argv = runner.calls[0]
    assert argv[1] == "apply"
    assert runner.flag(0, "--mc-samples") == "10"
    assert runner.flag(0, "--mesh") == str(world_mesh)
    # The continuous field is what gets read first.
    assert "--threshold" not in argv


def test_cpu_flag_reaches_train_and_apply(local_subject, runner, world_mesh):
    params = CardioscarParams(use_cpu=True)
    cs.training_npz(local_subject, "lge").touch()
    cs.train(local_subject, params, arm="lge", runner=runner)
    assert "--cpu" in runner.calls[0]


def test_unset_knobs_are_not_passed(local_subject, params, runner):
    """cardioscar's own defaults stay authoritative when we have no opinion."""
    cs.training_npz(local_subject, "lge").touch()
    cs.train(local_subject, params, arm="lge", runner=runner)
    argv = runner.calls[0]
    for flag in ("--max-epochs", "--batch-size", "--hidden-size",
                 "--hidden-layers"):
        assert flag not in argv


def test_set_knobs_are_passed(local_subject, runner):
    params = CardioscarParams(max_epochs=7, batch_size=128)
    cs.training_npz(local_subject, "lge").touch()
    cs.train(local_subject, params, arm="lge", runner=runner)
    assert runner.flag(0, "--max-epochs") == "7"
    assert runner.flag(0, "--batch-size") == "128"


# --------------------------------------------------------------------- #
# Backends                                                               #
# --------------------------------------------------------------------- #
def test_local_backend_injects_an_explicit_environment(local_subject, params,
                                                       runner):
    cs.training_npz(local_subject, "lge").touch()
    cs.train(local_subject, params, arm="lge", runner=runner)

    env = runner.envs[0]
    assert env is not None, "local mode must not inherit the ambient environment"
    assert str(local_subject.cardioscar_dir) in env["PATH"]


def test_docker_backend_translates_paths_into_the_container(subject, params,
                                                            runner):
    cs.training_npz(subject, "lge").touch()
    cs.train(subject, params, arm="lge", runner=runner)

    argv = runner.calls[0]
    assert argv[:3] == ["docker", "run", "--rm"]
    assert params.docker_image in argv
    # No host paths past the mount: they would not resolve inside.
    assert runner.flag(0, "--training-data").startswith("/subject/")
    assert runner.flag(0, "--output").startswith("/subject/")
    assert runner.envs[0] is None


def test_local_backend_without_a_binary_says_so(subject, params, runner,
                                                tmp_path):
    import dataclasses

    empty = tmp_path / "empty"
    empty.mkdir()
    subj = dataclasses.replace(subject, cardioscar_dir=empty)
    cs.training_npz(subj, "lge").touch()

    with pytest.raises(FileNotFoundError, match="no cardioscar binary"):
        cs.train(subj, params, arm="lge", runner=runner)


# --------------------------------------------------------------------- #
# Chain preconditions                                                    #
# --------------------------------------------------------------------- #
def test_prepare_without_a_mask_names_the_mask_mode(local_subject, params,
                                                    runner, world_mesh):
    with pytest.raises(FileNotFoundError, match="bivbuilder-scar mask"):
        cs.prepare(local_subject, params, arm="lge", runner=runner)


def test_train_without_training_data_names_prepare(local_subject, params,
                                                   runner):
    with pytest.raises(FileNotFoundError, match="bivbuilder-scar prepare"):
        cs.train(local_subject, params, arm="lge", runner=runner)


def test_apply_without_weights_names_train(local_subject, params, runner,
                                           world_mesh):
    with pytest.raises(FileNotFoundError, match="bivbuilder-scar train"):
        cs.apply(local_subject, params, arm="lge", runner=runner)


def test_missing_world_mesh_names_the_frame_command(local_subject, params,
                                                    runner):
    _masked_images(local_subject)
    with pytest.raises(FileNotFoundError, match="bivbuilder-anatomy world"):
        cs.prepare(local_subject, params, arm="lge", runner=runner)


def test_aligned_mesh_wins_over_the_world_mesh(local_subject, world_mesh):
    aligned = local_subject.paths.myo_mesh_aligned_base.with_suffix(".vtk")
    aligned.write_bytes(world_mesh.read_bytes())
    assert cs.resolve_scar_mesh(local_subject) == aligned


# --------------------------------------------------------------------- #
# Provenance                                                             #
# --------------------------------------------------------------------- #
def test_run_sidecar_records_the_backend(subject, params, runner):
    cs.training_npz(subject, "lge").touch()
    cs.train(subject, params, arm="lge", runner=runner)

    recorded = json.loads(subject.paths.scar_run_sidecar.read_text())
    assert recorded["train"]["backend"] == "docker"
    assert recorded["train"]["image"] == params.docker_image
    assert recorded["train"]["arms"] == ["lge"]


def test_run_sidecar_keeps_earlier_modes(local_subject, params, runner,
                                         world_mesh):
    _masked_images(local_subject)
    cs.prepare(local_subject, params, arm="lge", runner=runner)
    cs.model_weights(local_subject, "lge").unlink(missing_ok=True)
    cs.train(local_subject, params, arm="lge", runner=runner)

    recorded = json.loads(local_subject.paths.scar_run_sidecar.read_text())
    assert set(recorded) == {"prepare", "train"}


def test_cap_through_plane_keeps_in_plane_part():
    import numpy as np
    from cemrg_bivbuilder.pipeline.cardioscar import cap_through_plane
    # slice normal along z (identity direction)
    eye = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    off, th, capped = cap_through_plane([3.0, 4.0, -40.0], eye, 10.0)
    assert capped and th == 40.0
    np.testing.assert_allclose(off, [3.0, 4.0, -10.0])
    off, th, capped = cap_through_plane([3.0, 4.0, 5.0], eye, 10.0)
    assert not capped
    np.testing.assert_allclose(off, [3.0, 4.0, 5.0])
    off, _, capped = cap_through_plane([0.0, 0.0, 40.0], eye, 0.0)  # 0 = off
    assert not capped and off[2] == 40.0
