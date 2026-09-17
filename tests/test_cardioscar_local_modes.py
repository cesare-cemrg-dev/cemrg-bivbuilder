"""mask, align and zero: the three modes that run in-process, on real arrays.

These build tiny synthetic images and meshes rather than mocking, because what
is being tested IS the numerics — which voxels survive the mask, which nodes
count as contained, which arrays get zeroed.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import pyvista as pv
import SimpleITK as sitk

from cemrg_bivbuilder.pipeline import cardioscar as cs
from cemrg_bivbuilder.subject import CardioscarParams


@pytest.fixture
def params() -> CardioscarParams:
    return CardioscarParams()


def _write_image(array, path, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
    return path


@pytest.fixture
def lge_pair(subject):
    """A 6x6x6 LGE with a 1/2/3-labelled segmentation sharing its grid."""
    volume = np.arange(6 * 6 * 6, dtype=np.int16).reshape(6, 6, 6) + 1
    seg = np.zeros((6, 6, 6), dtype=np.uint8)
    seg[1:3, 1:3, 1:3] = 1      # LV blood pool
    seg[3:5, 1:3, 1:3] = 2      # LV myocardium
    seg[3, 3, 3] = 3            # scar
    _write_image(volume, subject.paths.lge_volume)
    _write_image(seg, subject.paths.lge_scar_seg)
    return volume, seg


# --------------------------------------------------------------------- #
# mask                                                                   #
# --------------------------------------------------------------------- #
def test_mask_keeps_only_the_wanted_labels(subject, params, lge_pair):
    volume, seg = lge_pair
    cs.mask(subject, params)

    masked = sitk.GetArrayFromImage(sitk.ReadImage(str(subject.paths.lge_masked)))
    keep = np.isin(seg, [1, 2, 3, 4])
    assert np.array_equal(masked[keep], volume[keep]), "inside the mask is untouched"
    assert not masked[~keep].any(), "outside the mask is zero"


def test_mask_preserves_geometry(subject, params, lge_pair):
    """simple_mask_inverse's CopyInformation, reproduced: geometry must survive."""
    _write_image(np.zeros((6, 6, 6), dtype=np.int16), subject.paths.lge_volume,
                 spacing=(0.8, 0.8, 9.0), origin=(3.0, -4.0, 17.0))
    seg = np.zeros((6, 6, 6), dtype=np.uint8)
    seg[2:4, 2:4, 2:4] = 2
    _write_image(seg, subject.paths.lge_scar_seg,
                 spacing=(0.8, 0.8, 9.0), origin=(3.0, -4.0, 17.0))

    cs.mask(subject, params, force=True)
    out = sitk.ReadImage(str(subject.paths.lge_masked))
    assert out.GetSpacing() == pytest.approx((0.8, 0.8, 9.0))
    assert out.GetOrigin() == pytest.approx((3.0, -4.0, 17.0))


def test_no_bloodpool_drops_label_one(subject, lge_pair):
    volume, seg = lge_pair
    cs.mask(subject, CardioscarParams(mask_labels=(2, 3, 4)))

    masked = sitk.GetArrayFromImage(sitk.ReadImage(str(subject.paths.lge_masked)))
    assert not masked[seg == 1].any(), "blood pool must be excluded"
    assert masked[seg == 2].any(), "myocardium must survive"


def test_mask_rejects_a_grid_mismatch(subject, params, lge_pair):
    _write_image(np.zeros((4, 4, 4), dtype=np.uint8), subject.paths.lge_scar_seg)
    with pytest.raises(ValueError, match="disagree on shape"):
        cs.mask(subject, params, force=True)


def test_mask_rejects_an_empty_mask(subject, params, lge_pair):
    _write_image(np.zeros((6, 6, 6), dtype=np.uint8), subject.paths.lge_scar_seg)
    with pytest.raises(ValueError, match="none of the labels"):
        cs.mask(subject, params, force=True)


def test_mask_reruns_when_the_flip_flag_changed(subject, params, lge_pair):
    """The masked filenames do not say whether they are flipped; the sidecar does.

    A skip on existence alone would hand `prepare` a file from the other frame.
    """
    cs.mask(subject, params)
    first = subject.paths.lge_masked.read_bytes()

    flipped = dataclasses.replace(subject, flip_lge=True)
    cs.mask(flipped, params)
    assert subject.paths.lge_masked.read_bytes() != first

    recorded = json.loads(subject.paths.scar_mask_sidecar.read_text())
    assert recorded["flip_lge"] is True
    assert recorded["source_volume"].endswith("_flipped.nii.gz")


def test_mask_reruns_when_the_labels_changed(subject, params, lge_pair):
    cs.mask(subject, params)
    cs.mask(subject, CardioscarParams(mask_labels=(2, 3, 4)))
    recorded = json.loads(subject.paths.scar_mask_sidecar.read_text())
    assert recorded["mask_labels"] == [2, 3, 4]


def test_mask_skips_when_nothing_changed(subject, params, lge_pair):
    cs.mask(subject, params)
    stamp = subject.paths.lge_masked.stat().st_mtime_ns
    cs.mask(subject, params)
    assert subject.paths.lge_masked.stat().st_mtime_ns == stamp


def test_mask_warns_when_there_is_no_scar(subject, params, lge_pair, caplog):
    """AJR5d032e2's case: a real subject with zero scar voxels."""
    seg = np.zeros((6, 6, 6), dtype=np.uint8)
    seg[2:4, 2:4, 2:4] = 2
    _write_image(seg, subject.paths.lge_scar_seg)

    with caplog.at_level("WARNING"):
        cs.mask(subject, params, force=True)
    assert "NO SCAR" in caplog.text
    assert json.loads(subject.paths.scar_mask_sidecar.read_text())["scar_voxels"] == 0


def test_flip_is_not_applied_twice(subject, params, lge_pair):
    """Regenerated each call, so a re-run cannot double-flip."""
    flipped = dataclasses.replace(subject, flip_lge=True)
    cs.mask(flipped, params, force=True)
    once = subject.paths.lge_masked.read_bytes()
    cs.mask(flipped, params, force=True)
    assert subject.paths.lge_masked.read_bytes() == once


# --------------------------------------------------------------------- #
# align                                                                  #
# --------------------------------------------------------------------- #
def _mesh_at(points, tags=(1,)):
    """A single-tet mesh whose nodes sit where the test wants them."""
    cells = np.hstack([[4, 0, 1, 2, 3]])
    grid = pv.UnstructuredGrid(cells, np.array([pv.CellType.TETRA]),
                               np.asarray(points, dtype=float))
    grid.cell_data["elemTag"] = np.array(tags)
    return grid


def test_containment_counts_points_outside_as_misses(subject):
    array = np.zeros((6, 6, 6), dtype=np.uint8)
    array[2, 2, 2] = 2
    image = sitk.GetImageFromArray(array)
    inside = np.array([[2.0, 2.0, 2.0]])
    outside = np.array([[99.0, 99.0, 99.0]])

    assert cs.containment(image, array, inside, (2,)) == 1.0
    assert cs.containment(image, array, outside, (2,)) == 0.0
    both = np.vstack([inside, outside])
    assert cs.containment(image, array, both, (2,)) == 0.5


def test_align_reverts_when_the_translation_does_not_help(subject, params,
                                                          lge_pair, caplog):
    """The 5-of-18 case: a translation that makes a good subject worse."""
    seg = np.zeros((6, 6, 6), dtype=np.uint8)
    seg[1:5, 1:5, 1:5] = 2
    _write_image(seg, subject.paths.lge_scar_seg)
    # Already sitting inside the label: any shift can only hurt.
    mesh = _mesh_at([[2, 2, 2], [3, 2, 2], [2, 3, 2], [2, 2, 3]])
    out = subject.paths.myo_mesh_world_base.with_suffix(".vtk")
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.save(out)

    with caplog.at_level("INFO"):
        cs.align(subject, params)

    recorded = json.loads(subject.paths.scar_align_sidecar.read_text())
    assert recorded["translated"] is False
    assert recorded["containment_before"] == 1.0
    assert not subject.paths.myo_mesh_aligned_base.with_suffix(".vtk").exists()


def test_align_keeps_a_translation_that_helps(subject, params, lge_pair):
    """The 12-of-18 case: a mesh sitting off the label is pulled onto it."""
    seg = np.zeros((20, 20, 20), dtype=np.uint8)
    seg[2:6, 2:6, 2:6] = 2
    _write_image(seg, subject.paths.lge_scar_seg)
    # Far from the labelled block; the centroid offset lands it on top.
    mesh = _mesh_at([[15, 15, 15], [16, 15, 15], [15, 16, 15], [15, 15, 16]])
    out = subject.paths.myo_mesh_world_base.with_suffix(".vtk")
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.save(out)

    cs.align(subject, params)
    recorded = json.loads(subject.paths.scar_align_sidecar.read_text())
    assert recorded["translated"] is True
    assert recorded["containment_after"] > recorded["containment_before"]
    assert subject.paths.myo_mesh_aligned_base.with_suffix(".vtk").exists()


def test_align_records_the_measurement_with_no_lv_label(subject, params,
                                                        lge_pair, world_mesh):
    seg = np.zeros((6, 6, 6), dtype=np.uint8)
    seg[2, 2, 2] = 1  # blood pool only, no label 2
    _write_image(seg, subject.paths.lge_scar_seg)

    cs.align(subject, params)
    recorded = json.loads(subject.paths.scar_align_sidecar.read_text())
    assert recorded["translated"] is False
    assert "no LV_MYO" in recorded["reason"]


def test_align_never_touches_the_lge(subject, params, lge_pair, world_mesh):
    """The mesh moves to meet the image; the image is never resampled."""
    before = subject.paths.lge_volume.read_bytes()
    cs.align(subject, params)
    assert subject.paths.lge_volume.read_bytes() == before


# --------------------------------------------------------------------- #
# zero                                                                   #
# --------------------------------------------------------------------- #
@pytest.fixture
def applied_mesh(subject):
    """A two-tet mesh carrying the three fields cardioscar 0.3.0 writes."""
    points = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [5.0, 5.0, 5.0], [6.0, 5.0, 5.0],
    ])
    cells = np.hstack([[4, 0, 1, 2, 3], [4, 2, 3, 4, 5]])
    grid = pv.UnstructuredGrid(cells, np.array([pv.CellType.TETRA] * 2), points)
    grid.cell_data["elemTag"] = np.array([1, 2])
    for name in ("raw_lge", "scar_probability", "scar_uncertainty"):
        grid.point_data[name] = np.full(6, 0.75)
    # An identifier array, not a field: zeroing it would corrupt it silently.
    grid.point_data["vtkOriginalPointIds"] = np.arange(6, dtype=np.int64)

    out = cs.scar_mesh(subject, "lge")
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    return out


def test_zero_covers_every_scalar_field_including_raw_lge(subject, params,
                                                          applied_mesh):
    """The bug this fixes: a hard-coded list left raw_lge un-zeroed on the RV."""
    cs.zero(subject, params, arm="lge")
    result = pv.read(cs.scar_mesh_lvfield(subject, "lge"))

    lv_nodes = {0, 1, 2, 3}
    for name in ("raw_lge", "scar_probability", "scar_uncertainty"):
        values = np.asarray(result.point_data[name])
        assert values[sorted(lv_nodes)].all(), f"{name} kept inside the LV"
        assert not values[4:].any(), f"{name} must be zero outside the LV"


def test_zero_leaves_identifier_arrays_alone(subject, params, applied_mesh):
    cs.zero(subject, params, arm="lge")
    result = pv.read(cs.scar_mesh_lvfield(subject, "lge"))
    ids = np.asarray(result.point_data["vtkOriginalPointIds"])
    assert np.array_equal(ids, np.arange(6))


def test_zero_keeps_every_cell(subject, params, applied_mesh):
    """_lvfield, not _lvonly: the RV reads as zero, not as absent."""
    source = pv.read(applied_mesh)
    cs.zero(subject, params, arm="lge")
    result = pv.read(cs.scar_mesh_lvfield(subject, "lge"))

    assert result.n_cells == source.n_cells
    assert set(np.asarray(result.cell_data["elemTag"]).tolist()) == {1, 2}


def test_zeroable_arrays_discovers_a_new_field(subject, applied_mesh):
    """A 0.4.0 field is covered without anyone editing a list."""
    mesh = pv.read(applied_mesh)
    mesh.point_data["some_future_field"] = np.ones(mesh.n_points)
    assert "some_future_field" in cs.zeroable_arrays(mesh)
    assert "vtkOriginalPointIds" not in cs.zeroable_arrays(mesh)


def test_zero_rejects_a_missing_lv_tag(subject, applied_mesh):
    with pytest.raises(ValueError, match="no element carries tag 7"):
        cs.zero(subject, CardioscarParams(lv_tag=7), arm="lge")
