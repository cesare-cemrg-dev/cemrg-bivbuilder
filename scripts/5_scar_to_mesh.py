#!/usr/bin/env python3
# -*-coding:utf-8 -*-

'''
Add registered scar to mesh
    1.  Extract point cloud from LGE myo segmentation (in MRI space)
    2.  Pre-align LGE myo and mesh point cloud based on centroids
    3.  Isotropic resampling of LGE masks to fill inter-slice gaps (same as Slicer)
    4.  Marching cubes on LGE myo/scar masks to get clean 3D surfaces
    5.  Transmural coordinate machinery
          - extract_endo_epi_surfaces : endo/epi point clouds from mesh boundary
                                        using face-normal dot products (no CARP license)
          - compute_transmural_coords : tm = d_endo/(d_endo+d_epi) for any point set
          - lge_endo_epi_shells       : endo/epi shells from LGE mask (erosion/dilation)
    6.  ICP: standard endo-surface registration for lateral (circumferential +
          longitudinal) alignment only. Transmural depth is NOT corrected here.
    7.  Validate by mapping back to original segmentation (Dice + Hausdorff)
    8.  Assign scar tags to mesh elements with transmural re-tagging:
          a. Endocardial Projection establishes lateral footprint independent of 3D shape.
          b. Local Transmural Filtering queries the nearest 3D LGE voxel neighborhood to set depth.

APPROACH SUMMARY
----------------
The core problem: LGE and mesh myocardium have different wall thicknesses.
The fix decouples two independent error sources using parameterised mapping:
  LATERAL alignment  ->  Endocardial surface projection (ignores D-shape vs Circular)
  TRANSMURAL depth   ->  Local k-NN volumetric tm window with boundary snapping
'''

## Imports
import os
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.neighbors import NearestNeighbors

from pycemrg_model_creation.tools import MeshtoolWrapper
from pycemrg.system import CommandRunner, CarpRunner
from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("ScarToMesh")

from cemrg_bivbuilder.config import build_arg_parser, subject_from_args
from cemrg_bivbuilder.constants import MYO_LABEL, SCAR_LABEL, SCAR_TAG

__author__  = 'Shambhavi Malik'
__date__    = '2026/04/01'
__version__ = '1.5'
__email__   = 's.malik23@imperial.ac.uk'

#-------#
# Setup #
#-------#
# Module-level execution is a known gotcha for this script: top-level
# code runs the whole pipeline on import. parse_known_args keeps things
# tolerable for ad-hoc imports while still honouring CLI flags when run
# as __main__.
_parser = build_arg_parser("Tag scar onto mesh elements via transmural-weighted ICP.")
_args, _ = _parser.parse_known_args()
_subj = subject_from_args(_args)

patient_id       = _subj.patient_id
scar_seg_path    = str(_subj.paths.output_scar_nifti)
mesh_path        = str(_subj.paths.output_mesh_dir)
mesh_dir         = _subj.paths.output_mesh_dir


def build_meshtool_wrapper(subj, logger) -> MeshtoolWrapper:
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
    """
    if subj.carp_install_dir is not None:
        config_sh = Path(subj.carp_install_dir) / "config.sh"
        if not config_sh.exists():
            raise FileNotFoundError(
                f"carp_install_dir is set but {config_sh} was not found. "
                f"Point carp_install_dir at a CARPentry install (it must "
                f"contain config.sh), or use meshtool_dir instead."
            )
        logger.info(f"Using CARPentry meshtool; sourcing environment from {config_sh}")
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
        logger.info(f"Using local meshtool at {meshtool_bin}")
        os.environ["PATH"] = (
            f"{subj.meshtool_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        )
        return MeshtoolWrapper(CommandRunner(logger=logger))

    raise ValueError(
        "No meshtool available: set 'meshtool_dir' (a local meshtool install) "
        "or 'carp_install_dir' (a CARPentry install, which overrides it) in "
        "config.yaml."
    )


mesh = build_meshtool_wrapper(_subj, logger)

meshname = 'LV_myo'

# Extract LV_myo (torso tag 23) as a carp_txt submesh.
try:
    mesh.extract_mesh(
        input_mesh_path=mesh_dir / 'torso_tet',
        output_submesh_path=mesh_dir / meshname,
        tags=[23],
        ifmt='carp_txt',
    )
except Exception as e:
    logger.error(f'Error during mesh extraction: {e}')
    exit(1)


# clinical 5SD
clinician_scar_mass   = 59.84
clinician_scar_burden = 26.13

# ICP transmural weight: 1 unit of tm difference is penalised as TM_WEIGHT mm.
TM_WEIGHT = 10.0

# Margin added to the LOCAL LGE scar tm window on each side during re-tagging.
# 0.05 gives a +/- 5% transmural buffer.
TM_MARGIN = 0.0

# Tolerance for lateral spread. 2.0 fills circumferential patchy gaps.
LATERAL_TOLERANCE = 1.0

msh_pts     = np.loadtxt(f'{mesh_path}/{meshname}.pts',   skiprows=1)
msh_elems   = np.loadtxt(f'{mesh_path}/{meshname}.elem',  skiprows=1, dtype=str)
eidx        = np.fromfile(f'{mesh_path}/{meshname}.eidx', dtype=np.int64)
torso_elems = np.loadtxt(f'{mesh_path}/torso_tet.elem',   skiprows=1, dtype=str)

SUBSAMPLE_N = 10000   # Max points used for ICP (speed vs accuracy)
visualise   = False

# Convert from um to mm
msh_pts /= 1000.0
msh_pts_full = msh_pts.copy()
if len(msh_pts) > SUBSAMPLE_N:
    rng     = np.random.default_rng(42)
    msh_pts = msh_pts[rng.choice(len(msh_pts), SUBSAMPLE_N, replace=False)]

#----------------------------#
# 1. LGE mask to point cloud #
#----------------------------#
def mask_to_pointcloud(nii_path, label=1, subsample_n=None, seed=42):
    '''Extract physical-space point cloud from a binary/label mask'''
    img     = sitk.ReadImage(nii_path)
    arr     = sitk.GetArrayFromImage(img)
    indices = np.argwhere(arr == label)
    if len(indices) == 0:
        raise ValueError(f"No voxels with label={label} found in {nii_path}")
    pts = np.array([
        img.TransformIndexToPhysicalPoint([int(i[2]), int(i[1]), int(i[0])])
        for i in indices
    ])
    if subsample_n and len(pts) > subsample_n:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), subsample_n, replace=False)]
    return pts

mri_myo_pts = mask_to_pointcloud(scar_seg_path, label=MYO_LABEL, subsample_n=SUBSAMPLE_N)

def visualize_point_clouds(n_pc, pc_list=[], labels=[]):
    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')
    for i in range(n_pc):
        ax.scatter(pc_list[i][:, 0], pc_list[i][:, 1], pc_list[i][:, 2],
                   s=1, label=labels[i], alpha=0.5)
    ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)'); ax.set_zlabel('Z (mm)')
    ax.legend()
    plt.title('Point Cloud Visualization')
    plt.show()

if visualise:
    visualize_point_clouds(2, pc_list=[mri_myo_pts, msh_pts],
                           labels=['LGE Myo', 'Mesh'])

#-------------------------#
# 3. Isotropic Resampling #
#-------------------------#
def resample_to_isotropic(sitk_image, target_spacing=1.2,
                           interpolator=sitk.sitkNearestNeighbor):
    '''Resample a segmentation mask to isotropic voxel spacing'''
    original_spacing = sitk_image.GetSpacing()
    original_size    = sitk_image.GetSize()
    new_spacing = [target_spacing] * 3
    new_size    = [
        int(round(original_size[i] * original_spacing[i] / new_spacing[i]))
        for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(sitk_image.GetDirection())
    resampler.SetOutputOrigin(sitk_image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(interpolator)
    return resampler.Execute(sitk_image)

#----------------------------------------------------#
# 4. Marching cubes                                  #
#----------------------------------------------------#
def get_union_mask(nii_path, label_myo, label_scar):
    '''Combine myo and scar labels into a single binary mask'''
    img = sitk.ReadImage(nii_path)
    arr = sitk.GetArrayFromImage(img)
    union_arr = np.zeros_like(arr, dtype=np.uint8)
    union_arr[(arr == label_myo) | (arr == label_scar)] = 1
    union_img = sitk.GetImageFromArray(union_arr)
    union_img.CopyInformation(img)
    return union_img

def binary_mask_from_file(nii_path, label):
    '''Read a label mask from file and return a binary sitk image'''
    img    = sitk.ReadImage(nii_path)
    binary = sitk.BinaryThreshold(img, label, label, 1, 0)
    return binary

from skimage.measure import marching_cubes
def marching_cubes_surface(sitk_binary, smooth_iterations=150,
                            target_spacing=1.2, keep_largest=True):
    '''Convert a SimpleITK binary mask to a vtkPolyData surface'''
    binary = resample_to_isotropic(sitk_binary, target_spacing=target_spacing)

    closing_filter = sitk.BinaryMorphologicalClosingImageFilter()
    closing_filter.SetKernelRadius(1)
    closing_filter.SetKernelType(sitk.sitkBall)
    binary = closing_filter.Execute(binary)

    if keep_largest:
        cc     = sitk.ConnectedComponentImageFilter().Execute(binary)
        cc     = sitk.RelabelComponentImageFilter().Execute(cc)
        binary = sitk.BinaryThreshold(cc, 1, 1, 1, 0)

    arr = sitk.GetArrayFromImage(binary)
    verts_zyx, faces, _, _ = marching_cubes(arr, level=0.5)

    verts_phys = np.array([
        binary.TransformIndexToPhysicalPoint([int(v[2]), int(v[1]), int(v[0])])
        for v in verts_zyx
    ])

    vtk_pts_obj = vtk.vtkPoints()
    vtk_pts_obj.SetData(numpy_to_vtk(verts_phys.astype(np.float64), deep=True))
    vtk_cells = vtk.vtkCellArray()
    for face in faces:
        vtk_cells.InsertNextCell(3)
        for idx in face:
            vtk_cells.InsertCellPoint(int(idx))
    pd_out = vtk.vtkPolyData()
    pd_out.SetPoints(vtk_pts_obj)
    pd_out.SetPolys(vtk_cells)

    smoother = vtk.vtkSmoothPolyDataFilter()
    smoother.SetInputData(pd_out)
    smoother.SetNumberOfIterations(smooth_iterations)
    smoother.SetRelaxationFactor(0.2)
    smoother.BoundarySmoothingOn()
    smoother.Update()

    logger.info(f'  Surface points:    {smoother.GetOutput().GetNumberOfPoints()}')
    logger.info(f'  Surface triangles: {smoother.GetOutput().GetNumberOfCells()}')
    return smoother.GetOutput()

logger.info('\nBuilding myo+scar union mask...')
union_mask = get_union_mask(scar_seg_path, label_myo=MYO_LABEL, label_scar=SCAR_LABEL)

logger.info('Building LGE myo+scar union surface (marching cubes)...')
mri_union_surface = marching_cubes_surface(union_mask, keep_largest=True)

logger.info('Building LGE scar surface (marching cubes)...')
scar_mask_sitk   = binary_mask_from_file(scar_seg_path, label=SCAR_LABEL)
mri_scar_surface = marching_cubes_surface(scar_mask_sitk, keep_largest=False)

def apply_translation_to_surface(surface, translation):
    '''Translate all points of a vtkPolyData by a 3-vector'''
    pts = vtk_to_numpy(surface.GetPoints().GetData())
    shifted = vtk.vtkPoints()
    shifted.SetData(numpy_to_vtk((pts + translation).astype(np.float64), deep=True))
    out = vtk.vtkPolyData()
    out.DeepCopy(surface)
    out.SetPoints(shifted)
    return out

union_surf_pts_raw = vtk_to_numpy(mri_union_surface.GetPoints().GetData())
translation        = msh_pts.mean(axis=0) - union_surf_pts_raw.mean(axis=0)

logger.info(f'\nCentroid pre-alignment:')
logger.info(f'  LGE union surface centroid: {union_surf_pts_raw.mean(axis=0).round(2)}')
logger.info(f'  Mesh centroid:              {msh_pts.mean(axis=0).round(2)}')
logger.info(f'  Translation applied:        {translation.round(2)}')

mri_union_surface = apply_translation_to_surface(mri_union_surface, translation)
mri_scar_surface  = apply_translation_to_surface(mri_scar_surface,  translation)

if visualise:
    aligned_union_pts = vtk_to_numpy(mri_union_surface.GetPoints().GetData())
    visualize_point_clouds(2, pc_list=[aligned_union_pts, msh_pts],
                           labels=['Pre-aligned LGE Union Surface', 'Mesh'])

#------------------------------------------------------#
# 5. Transmural coordinate machinery                   #
#------------------------------------------------------#

def extract_endo_epi_surfaces(pts, elems):
    '''Extract endo and epi point clouds from a tetrahedral mesh using face normals.'''
    NORMAL_DOT_THRESHOLD = 0.1

    vtk_pts_obj = vtk.vtkPoints()
    vtk_pts_obj.SetData(numpy_to_vtk(pts.astype(np.float64), deep=True))
    ug = vtk.vtkUnstructuredGrid()
    ug.SetPoints(vtk_pts_obj)
    for row in elems:
        node_ids = row[1:-1].astype(int)
        tet = vtk.vtkTetra()
        for i, nid in enumerate(node_ids):
            tet.GetPointIds().SetId(i, nid)
        ug.InsertNextCell(tet.GetCellType(), tet.GetPointIds())

    surface_filter = vtk.vtkDataSetSurfaceFilter()
    surface_filter.SetInputData(ug)
    surface_filter.Update()

    normals_filter = vtk.vtkPolyDataNormals()
    normals_filter.SetInputData(surface_filter.GetOutput())
    normals_filter.ComputeCellNormalsOn()
    normals_filter.ComputePointNormalsOff()
    normals_filter.ConsistencyOn()
    normals_filter.AutoOrientNormalsOn()
    normals_filter.Update()
    surface_with_normals = normals_filter.GetOutput()

    cell_normals  = vtk_to_numpy(surface_with_normals.GetCellData().GetArray('Normals'))
    surf_pts_arr  = vtk_to_numpy(surface_with_normals.GetPoints().GetData())
    mesh_centroid = pts.mean(axis=0)

    n_cells = surface_with_normals.GetNumberOfCells()
    face_centroids = np.zeros((n_cells, 3))
    for i in range(n_cells):
        cell     = surface_with_normals.GetCell(i)
        cell_pts = [cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
        face_centroids[i] = surf_pts_arr[cell_pts].mean(axis=0)

    radial = face_centroids - mesh_centroid
    dots   = np.einsum('ij,ij->i', cell_normals, radial)

    endo_face_mask = dots < -NORMAL_DOT_THRESHOLD
    epi_face_mask  = dots >  NORMAL_DOT_THRESHOLD
    logger.info(f'  Endo faces: {endo_face_mask.sum()},  Epi faces: {epi_face_mask.sum()}')

    def faces_to_pts(surface, face_mask):
        node_set = set()
        for i in np.where(face_mask)[0]:
            cell = surface.GetCell(i)
            for j in range(cell.GetNumberOfPoints()):
                node_set.add(cell.GetPointId(j))
        return surf_pts_arr[np.array(sorted(node_set))]

    endo_pts = faces_to_pts(surface_with_normals, endo_face_mask)
    epi_pts  = faces_to_pts(surface_with_normals, epi_face_mask)
    logger.info(f'  Endo surface: {len(endo_pts)} points')
    logger.info(f'  Epi  surface: {len(epi_pts)} points')
    return endo_pts, epi_pts


def compute_transmural_coords(pts, endo_pts, epi_pts):
    '''Compute normalised transmural coordinate for a set of points.'''
    d_endo = NearestNeighbors(n_neighbors=1).fit(endo_pts).kneighbors(pts)[0].flatten()
    d_epi  = NearestNeighbors(n_neighbors=1).fit(epi_pts).kneighbors(pts)[0].flatten()
    return d_endo / (d_endo + d_epi + 1e-9)


def lge_shells_from_surface(union_surface, erosion_label_img, myo_label, scar_label):
    '''Extract LGE endo/epi point clouds from the marching-cubes union surface'''
    NORMAL_DOT_THRESHOLD = 0.1

    normals_filter = vtk.vtkPolyDataNormals()
    normals_filter.SetInputData(union_surface)
    normals_filter.ComputeCellNormalsOn()
    normals_filter.ComputePointNormalsOff()
    normals_filter.ConsistencyOn()
    normals_filter.AutoOrientNormalsOn()
    normals_filter.Update()
    surf_wn = normals_filter.GetOutput()

    cell_normals  = vtk_to_numpy(surf_wn.GetCellData().GetArray('Normals'))
    surf_pts_arr  = vtk_to_numpy(surf_wn.GetPoints().GetData())
    centroid      = surf_pts_arr.mean(axis=0)

    n_cells = surf_wn.GetNumberOfCells()
    face_centroids = np.zeros((n_cells, 3))
    for i in range(n_cells):
        cell     = surf_wn.GetCell(i)
        cell_pts = [cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
        face_centroids[i] = surf_pts_arr[cell_pts].mean(axis=0)

    radial = face_centroids - centroid
    dots   = np.einsum('ij,ij->i', cell_normals, radial)

    endo_face_mask = dots < -NORMAL_DOT_THRESHOLD
    epi_face_mask  = dots >  NORMAL_DOT_THRESHOLD

    def faces_to_pts(surface, face_mask):
        node_set = set()
        for i in np.where(face_mask)[0]:
            cell = surface.GetCell(i)
            for j in range(cell.GetNumberOfPoints()):
                node_set.add(cell.GetPointId(j))
        return surf_pts_arr[np.array(sorted(node_set))]

    endo_pts = faces_to_pts(surf_wn, endo_face_mask)
    epi_pts  = faces_to_pts(surf_wn, epi_face_mask)
    logger.info(f'  LGE endo shell: {len(endo_pts)} pts,  epi shell: {len(epi_pts)} pts')
    return endo_pts, epi_pts


# --- Compute mesh endo/epi and tm BEFORE ICP ---
logger.info('\nExtracting mesh endo/epi surfaces for tm-weighted ICP...')
mesh_endo_pts, mesh_epi_pts = extract_endo_epi_surfaces(msh_pts_full, msh_elems)

logger.info('Computing normalised transmural coordinates for mesh nodes...')
tm_nodes = compute_transmural_coords(msh_pts_full, mesh_endo_pts, mesh_epi_pts)

# Per-element tm = mean of node tms
elem_tm = np.array([
    tm_nodes[row[1:-1].astype(int)].mean()
    for row in msh_elems
])
logger.info(f'  Mesh element tm range: [{elem_tm.min():.3f}, {elem_tm.max():.3f}]')

logger.info('Extracting LGE endo/epi shells...')
lge_endo_shell_pts, lge_epi_shell_pts = lge_shells_from_surface(
    mri_union_surface, None, MYO_LABEL, SCAR_LABEL
)

img  = sitk.ReadImage(scar_seg_path)
arr  = sitk.GetArrayFromImage(img)
scar_indices = np.argwhere(arr == SCAR_LABEL)
if len(scar_indices) == 0:
    raise ValueError('No scar voxels found check SCAR_LABEL')
scar_vox_pts = np.array([
    img.TransformIndexToPhysicalPoint([int(i[2]), int(i[1]), int(i[0])])
    for i in scar_indices
])
scar_vox_pts_aligned = scar_vox_pts + translation

scar_tm_lge = compute_transmural_coords(
    scar_vox_pts_aligned, lge_endo_shell_pts, lge_epi_shell_pts
)
logger.info(f'  LGE scar tm: mean={scar_tm_lge.mean():.3f}, std={scar_tm_lge.std():.3f}')


#-----------------------------------------------------#
# 6. ICP Registration (tm-weighted)                   #
#-----------------------------------------------------#
def get_endocardial_surface(sitk_binary, erosion_radius=2):
    eroded = sitk.BinaryErode(sitk_binary, [erosion_radius]*3, sitk.sitkBall)
    inner_shell_arr = sitk.GetArrayFromImage(sitk_binary) - sitk.GetArrayFromImage(eroded)
    inner_shell = sitk.GetImageFromArray(inner_shell_arr.astype(np.uint8))
    inner_shell.CopyInformation(sitk_binary)
    return inner_shell

def extract_endocardial_points(mesh_wrapper, mesh_dir, meshname, surf_name):
    mesh_wrapper.extract_surface(
        input_mesh_path=mesh_dir / meshname,
        output_surface_path=mesh_dir / surf_name,
        ofmt='carp_txt',
        op_tag_base='21:23',
    )
    return np.loadtxt(f'{mesh_dir}/{surf_name}.surfmesh.pts', skiprows=1) / 1000.0

def icp_registration_tm_weighted(source_pts, target_pts,
                                   source_tm, target_tm,
                                   tm_weight=5.0,
                                   max_iterations=150, tolerance=1e-4):
    target_4d = np.hstack([target_pts, tm_weight * target_tm[:, None]])
    source_h  = np.hstack([source_pts, np.ones((len(source_pts), 1))])
    T = np.eye(4)

    for i in range(max_iterations):
        transformed_3d = (T @ source_h.T).T[:, :3]
        transformed_4d = np.hstack([transformed_3d, tm_weight * source_tm[:, None]])

        nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_4d)
        _, indices = nbrs.kneighbors(transformed_4d)
        closest_3d = target_pts[indices.flatten()]

        c_s = transformed_3d.mean(axis=0)
        c_t = closest_3d.mean(axis=0)
        H   = (transformed_3d - c_s).T @ (closest_3d - c_t)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[2, :] *= -1
            R = Vt.T @ U.T
        t = c_t - R @ c_s

        T_iter = np.eye(4)
        T_iter[:3, :3] = R
        T_iter[:3, 3]  = t
        T = T_iter @ T

        mean_dist = np.linalg.norm(transformed_3d - closest_3d, axis=1).mean()
        logger.info(f'ICP Iteration {i+1}: mean 3D distance = {mean_dist:.4f} mm')
        if mean_dist < tolerance:
            logger.info('ICP converged.')
            break

    return T, (T @ source_h.T).T[:, :3]

msh_endo_pts = extract_endocardial_points(mesh, mesh_dir, 'torso_tet', 'LV_endo')

union_mask_binary = sitk.BinaryThreshold(union_mask, 1, 1, 1, 0)
lge_endo_mask     = get_endocardial_surface(union_mask_binary, erosion_radius=2)
lge_endo_surface  = marching_cubes_surface(lge_endo_mask, keep_largest=True)
lge_endo_surface  = apply_translation_to_surface(lge_endo_surface, translation)
lge_endo_pts      = vtk_to_numpy(lge_endo_surface.GetPoints().GetData())

lge_endo_shell_pts_aligned = lge_endo_shell_pts + translation
lge_epi_shell_pts_aligned  = lge_epi_shell_pts  + translation
lge_endo_tm = compute_transmural_coords(
    lge_endo_pts, lge_endo_shell_pts_aligned, lge_epi_shell_pts_aligned
)

msh_endo_tm = compute_transmural_coords(msh_endo_pts, mesh_endo_pts, mesh_epi_pts)

logger.info(f'\nPerforming tm-weighted endo-surface ICP (tm_weight={TM_WEIGHT})...')
T_icp, _ = icp_registration_tm_weighted(
    source_pts=lge_endo_pts, target_pts=msh_endo_pts,
    source_tm=lge_endo_tm,   target_tm=msh_endo_tm,
    tm_weight=TM_WEIGHT
)

T_pre      = np.eye(4)
T_pre[:3, 3] = translation          
T_icp_full = T_icp @ T_pre          

def apply_transform_to_surface(surface, T):
    transform = vtk.vtkTransform()
    transform.SetMatrix(T.flatten())
    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputData(surface)
    tf.SetTransform(transform)
    tf.Update()
    return tf.GetOutput()

mri_union_aligned = apply_transform_to_surface(mri_union_surface, T_icp)
mri_scar_aligned  = apply_transform_to_surface(mri_scar_surface,  T_icp)

if visualise:
    aligned_scar_pts = vtk_to_numpy(mri_scar_aligned.GetPoints().GetData())
    visualize_point_clouds(2, pc_list=[aligned_scar_pts, msh_pts],
                           labels=['Aligned LGE Scar', 'Mesh'])

#---------------#
# 7. Validation #
#---------------#
def apply_inverse_transform_to_surface(surface, T):
    '''Apply the inverse of a 4x4 transform T to a vtkPolyData surface'''
    transform = vtk.vtkTransform()
    transform.SetMatrix(np.linalg.inv(T).flatten())
    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputData(surface)
    tf.SetTransform(transform)
    tf.Update()
    return tf.GetOutput()

def surface_to_binary_mask(surface, reference_image):
    mask = sitk.Image(reference_image.GetSize(), sitk.sitkUInt8)
    mask.SetSpacing(reference_image.GetSpacing())
    mask.SetOrigin(reference_image.GetOrigin())
    mask.SetDirection(reference_image.GetDirection())
    surf_pts = vtk_to_numpy(surface.GetPoints().GetData())
    for pt in surf_pts:
        idx = reference_image.TransformPhysicalPointToIndex(pt)
        if all(0 <= idx[i] < reference_image.GetSize()[i] for i in range(3)):
            mask[idx] = 1
    return sitk.BinaryFillhole(mask)

def dice_coefficient(mask1, mask2):
    arr1 = sitk.GetArrayFromImage(mask1).astype(bool)
    arr2 = sitk.GetArrayFromImage(mask2).astype(bool)
    intersection = np.logical_and(arr1, arr2).sum()
    s1, s2 = arr1.sum(), arr2.sum()
    if s1 + s2 == 0:
        return 1.0
    return 2.0 * intersection / (s1 + s2)

def hausdorff_distance(mask1, mask2):
    arr1    = sitk.GetArrayFromImage(mask1).astype(bool)
    arr2    = sitk.GetArrayFromImage(mask2).astype(bool)
    spacing = np.array(mask1.GetSpacing())[::-1]
    pts1    = np.argwhere(arr1) * spacing
    pts2    = np.argwhere(arr2) * spacing
    if len(pts1) == 0 or len(pts2) == 0:
        return np.inf, np.inf
    d12, _ = NearestNeighbors(n_neighbors=1).fit(pts2).kneighbors(pts1)
    d21, _ = NearestNeighbors(n_neighbors=1).fit(pts1).kneighbors(pts2)
    hd_95  = np.percentile(np.concatenate([d12, d21]), 95)
    hd_max = max(d12.max(), d21.max())
    return hd_95, hd_max

# Use T_icp_full inverse: maps mesh space -> original LGE physical space,
# where TransformPhysicalPointToIndex will find valid voxel indices.
mri_scar_mapped_back = apply_inverse_transform_to_surface(mri_scar_aligned, T_icp_full)
original_scar_mask   = binary_mask_from_file(scar_seg_path, label=SCAR_LABEL)
mapped_scar_mask     = surface_to_binary_mask(mri_scar_mapped_back, original_scar_mask)

dice          = dice_coefficient(original_scar_mask, mapped_scar_mask)
hd_95, hd_max = hausdorff_distance(original_scar_mask, mapped_scar_mask)
logger.info(f'\nValidation Results:')
logger.info(f'  Dice Coefficient: {dice:.4f}')
logger.info(f'  Hausdorff HD-95:  {hd_95:.2f} mm')
logger.info(f'  Hausdorff HD-max: {hd_max:.2f} mm')

def visualize_mask_slices(mask1, mask2, slice_axis=0, zoom_to_roi=True,
                           roi_margin=10, dice=None, hd_95=None, hd_max=None):
    arr1 = sitk.GetArrayFromImage(mask1)
    arr2 = sitk.GetArrayFromImage(mask2)
    num_slices = arr1.shape[slice_axis]

    if zoom_to_roi:
        combined = (arr1 > 0) | (arr2 > 0)
        coords   = np.argwhere(combined)
        if len(coords) > 0:
            mn, mx = coords.min(axis=0), coords.max(axis=0)
            roi_slices = [
                slice(max(0, mn[i] - roi_margin),
                      min(combined.shape[i], mx[i] + roi_margin + 1))
                for i in range(3)
            ]
        else:
            roi_slices = [slice(None)] * 3
    else:
        roi_slices = [slice(None)] * 3

    cols = 5
    rows = int(np.ceil(num_slices / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(20, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i in range(num_slices):
        ax = axes[i]
        if slice_axis == 0:
            s1 = arr1[i, roi_slices[1], roi_slices[2]]
            s2 = arr2[i, roi_slices[1], roi_slices[2]]
        elif slice_axis == 1:
            s1 = arr1[roi_slices[0], i, roi_slices[2]]
            s2 = arr2[roi_slices[0], i, roi_slices[2]]
        else:
            s1 = arr1[roi_slices[0], roi_slices[1], i]
            s2 = arr2[roi_slices[0], roi_slices[1], i]
        ax.imshow(s1, cmap='gray', alpha=0.5)
        ax.contour(s1, levels=[0.5], colors='crimson',    linewidths=1.5)
        ax.contour(s2, levels=[0.5], colors='mediumblue', linewidths=2)
        ax.axis('off')

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([0], [0], color='crimson',    lw=2, label='Original Scar Mask'),
        Line2D([0], [0], color='mediumblue', lw=2, label='Mapped-back Scar Mask'),
    ], loc='upper right', fontsize=12)

    metrics_parts = []
    if dice    is not None: metrics_parts.append(f'Dice: {dice:.4f}')
    if hd_95   is not None: metrics_parts.append(f'HD-95: {hd_95:.2f} mm')
    if hd_max  is not None: metrics_parts.append(f'HD-max: {hd_max:.2f} mm')
    plt.suptitle('Scar Mask Contours Overlay', fontsize=14, y=0.98)
    if metrics_parts:
        fig.text(0.5, 0.94, ' | '.join(metrics_parts), ha='center', fontsize=12,
                 bbox=dict(boxstyle='round', facecolor='floralwhite', alpha=0.8))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(f'{mesh_path}/scar_mask_validation.png', dpi=300)
    plt.show()

visualize_mask_slices(original_scar_mask, mapped_scar_mask,
                      slice_axis=0, zoom_to_roi=True, roi_margin=10,
                      dice=dice, hd_95=hd_95, hd_max=hd_max)

#---------------------------------------------------------#
# 8. Assign scar tags to mesh elements                    #
#---------------------------------------------------------#
def save_surface_as_vtk(surface, filename):
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(filename)
    writer.SetInputData(surface)
    writer.Write()

save_surface_as_vtk(mri_scar_aligned, f'{mesh_path}/scar_aligned.vtk')

def get_elem_centroids(pts, elems):
    centroids = []
    for row in elems:
        node_ids = row[1:-1].astype(int)
        centroids.append(pts[node_ids].mean(axis=0))
    return np.array(centroids)

elem_centroids = get_elem_centroids(msh_pts_full, msh_elems)

def remove_small_scar_components(elems, elem_centroids, scar_mask,
                                  min_elems=2, radius=2.0):
    from scipy.sparse.csgraph import connected_components as sp_cc
    
    scar_indices   = np.where(scar_mask)[0]
    if len(scar_indices) == 0:
        return scar_mask
        
    scar_centroids = elem_centroids[scar_indices]
    logger.info(f'  Finding connected components among {len(scar_indices)} scar elements...')

    nbrs = NearestNeighbors(radius=radius, algorithm='ball_tree').fit(scar_centroids)
    adj  = nbrs.radius_neighbors_graph(scar_centroids, mode='connectivity')
    n_components, labels = sp_cc(adj, directed=False)

    component_sizes = np.bincount(labels)
    keep_mask = np.isin(labels, np.where(component_sizes >= min_elems)[0])
    cleaned   = np.zeros(len(elems), dtype=bool)
    cleaned[scar_indices[keep_mask]] = True

    removed = scar_mask.sum() - cleaned.sum()
    logger.info(f'  Removed {removed} spurious elements')
    return cleaned


# --- Stage a: Parameterised Lateral Tagging (Endocardial Projection) ---
logger.info('\nStage a: Establishing lateral footprint via Endocardial Projection...')

endo_tree = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(msh_endo_pts)

aligned_scar_pts = vtk_to_numpy(mri_scar_aligned.GetPoints().GetData())
_, scar_endo_idx = endo_tree.kneighbors(aligned_scar_pts)
scar_footprint_pts = msh_endo_pts[scar_endo_idx.flatten()]

_, elem_endo_idx = endo_tree.kneighbors(elem_centroids)
elem_footprint_pts = msh_endo_pts[elem_endo_idx.flatten()]

footprint_tree = NearestNeighbors(n_neighbors=1).fit(scar_footprint_pts)
lateral_dists, _ = footprint_tree.kneighbors(elem_footprint_pts)

in_scar_lateral = (lateral_dists.flatten() < LATERAL_TOLERANCE)

logger.info(f'  Total elements: {len(msh_elems)}')
logger.info(f'  Elements in lateral footprint: {in_scar_lateral.sum()} ({in_scar_lateral.sum()/len(msh_elems)*100:.1f}%)')


# --- Stage b: Local Neighborhood Transmural Re-tagging (k-NN Volume) ---
logger.info('\nStage b: Local k-NN volumetric depth filtering with boundary anchoring...')

def filter_by_transmural_depth_local(elem_centroids, elem_tm, in_scar_lateral, 
                                     scar_pts, scar_tm, tm_margin=0.05, k=20):
    """
    Evaluates transmural depth locally using a volumetric neighborhood.
    Queries the 20 nearest LGE voxels to calculate a dynamic local thickness
    window, closing gaps caused by single-voxel aliasing.
    """
    in_scar_final = np.zeros_like(in_scar_lateral, dtype=bool)

    # 1. Filter down to candidates that already passed the lateral projection test
    candidate_idx = np.where(in_scar_lateral)[0]
    if len(candidate_idx) == 0:
        return in_scar_final

    candidate_centroids = elem_centroids[candidate_idx]
    candidate_tm = elem_tm[candidate_idx]

    # 2. Build KD-Tree of the 3D LGE scar points
    scar_tree = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(scar_pts)

    # 3. Find the k nearest LGE scar voxels for each candidate element
    # nearest_scar_indices shape: (N_candidates, k)
    _, nearest_scar_indices = scar_tree.kneighbors(candidate_centroids)

    # 4. Retrieve the exact tm of those specific LGE scar voxels
    # local_scar_tms shape: (N_candidates, k)
    local_scar_tms = scar_tm[nearest_scar_indices]

    # Calculate percentiles along the k-neighbors axis to find local thickness bounds
    p10_tms = np.percentile(local_scar_tms, 10, axis=1)
    p90_tms = np.percentile(local_scar_tms, 90, axis=1)

    # 5. Define Local Anchor Thresholds
    SUBENDO_THRESHOLD = 0.15
    SUBEPI_THRESHOLD  = 0.85

    # Calculate base bounds using the local percentiles
    tm_lo = np.maximum(0.0, p10_tms - tm_margin)
    tm_hi = np.minimum(1.0, p90_tms + tm_margin)

    # 6. Apply dynamic anchoring locally
    snap_endo_mask = p10_tms < SUBENDO_THRESHOLD
    snap_epi_mask  = p90_tms > SUBEPI_THRESHOLD

    tm_lo[snap_endo_mask] = 0.0
    tm_hi[snap_epi_mask]  = 1.0

    # 7. Final filtering step: Does the element fit inside its local volumetric window?
    passed_tm_check = (candidate_tm >= tm_lo) & (candidate_tm <= tm_hi)

    # Tag the successful elements
    in_scar_final[candidate_idx[passed_tm_check]] = True

    logger.info(f'  Candidate elements (passed lateral check): {len(candidate_idx)}')
    logger.info(f'  Endocardial snaps triggered:               {snap_endo_mask.sum()}')
    logger.info(f'  Epicardial snaps triggered:                {snap_epi_mask.sum()}')
    logger.info(f'  Final elements passing local depth check:  {passed_tm_check.sum()}')
    
    return in_scar_final


# Apply the new Local volumetric logic
scar_vox_pts_fully_aligned = (T_icp @ np.hstack([scar_vox_pts_aligned, np.ones((len(scar_vox_pts_aligned), 1))]).T).T[:, :3]

in_scar_retagged = filter_by_transmural_depth_local(
    elem_centroids, elem_tm, in_scar_lateral, 
    scar_vox_pts_fully_aligned, scar_tm_lge, tm_margin=TM_MARGIN, k=20
)

# Final small-component cleanup
logger.info('\nRemoving small spurious components (post-retag)...')
in_scar_final = remove_small_scar_components(
    msh_elems, elem_centroids, in_scar_retagged,
    min_elems=2, radius=0.5
)

# Make sure there are no myo elements trapped inside scar
logger.info('\nRemoving trapped healthy myo islands to prevent PDE singularities...')

def remove_trapped_myo_islands(elems, elem_centroids, scar_mask, radius=2.0):
    from scipy.sparse.csgraph import connected_components as sp_cc
    
    # 1. Isolate healthy myocardium (everything NOT scar)
    myo_indices = np.where(~scar_mask)[0]
    if len(myo_indices) == 0:
        return scar_mask
        
    myo_centroids = elem_centroids[myo_indices]
    logger.info(f'  Finding connected components among {len(myo_indices)} healthy myo elements...')

    # 2. Build adjacency graph for healthy myo
    nbrs = NearestNeighbors(radius=radius, algorithm='ball_tree').fit(myo_centroids)
    adj  = nbrs.radius_neighbors_graph(myo_centroids, mode='connectivity')
    n_components, labels = sp_cc(adj, directed=False)

    # 3. Find the main ventricular body (the largest connected component)
    component_sizes = np.bincount(labels)
    main_component_label = np.argmax(component_sizes)

    # 4. Identify trapped islands (any component that IS NOT the main body)
    trapped_mask = (labels != main_component_label)
    trapped_indices = myo_indices[trapped_mask]
    
    # Visualise rapped elements
    if len(trapped_indices) > 0:
        trapped_pts = elem_centroids[trapped_indices]
        visualize_point_clouds(1, pc_list=[trapped_pts], labels=['Trapped Myo Islands'])

    # 5. Convert trapped islands to scar
    new_scar_mask = scar_mask.copy()
    new_scar_mask[trapped_indices] = True

    logger.info(f'  Found {n_components} distinct healthy myo components.')
    logger.info(f'  Converted {len(trapped_indices)} trapped myo elements into scar.')
    
    return new_scar_mask

from sklearn.neighbors import NearestNeighbors
nbrs = NearestNeighbors(n_neighbors=2).fit(elem_centroids)
dists, _ = nbrs.kneighbors(elem_centroids)                                                                                
logger.info(f"Median nearest-neighbor dist: {np.median(dists[:,1])}")
logger.info(f"95th pct nearest-neighbor dist: {np.percentile(dists[:,1], 95)}")

# Execute the island scrubber
in_scar_final = remove_trapped_myo_islands(
    msh_elems, elem_centroids, in_scar_final, radius=0.5
)

# --- Write outputs ---
def write_elem_with_scar(elems, scar_mask, outpath, scar_tag=2):
    new_elems = elems.copy()
    new_elems[scar_mask, -1] = str(scar_tag)
    with open(outpath, 'w') as f:
        f.write(f'{len(new_elems)}\n')
        for row in new_elems:
            f.write(' '.join(row) + '\n')
    logger.info(f'  Saved: {outpath}')

write_elem_with_scar(msh_elems, in_scar_final, _subj.paths.lv_myo_scar_elem, scar_tag=SCAR_TAG)

logger.info(f'\nSummary:')
logger.info(f'  eidx length:        {len(eidx)}')
logger.info(f'  in_scar_final size: {len(in_scar_final)}')
logger.info(f'  elems size:         {len(msh_elems)}')
logger.info(f'  Torso elements:     {len(torso_elems)}')
logger.info(f'  eidx max:           {eidx.max()}') 

# Map LV_myo scar tags back to torso mesh
for submesh_idx, torso_idx in enumerate(eidx):
    if in_scar_final[submesh_idx]:
        torso_elems[torso_idx, -1] = str(SCAR_TAG)

with open(_subj.paths.torso_scar_elem, 'w') as f:
    f.write(f'{len(torso_elems)}\n')
    for row in torso_elems:
        f.write(' '.join(row) + '\n')
logger.info(f'  Saved: {_subj.paths.torso_scar_elem}')

#---------------------------------------------------------#
# 9. Clinical Validation: Mesh Volume vs. Clinical 5SD    #
#---------------------------------------------------------#
def calculate_tetrahedron_volumes(pts, elems):
    node_ids = elems[:, 1:-1].astype(int)
    
    A = pts[node_ids[:, 0]]
    B = pts[node_ids[:, 1]]
    C = pts[node_ids[:, 2]]
    D = pts[node_ids[:, 3]]
    
    cross_prod = np.cross(B - D, C - D)
    dot_prod   = np.einsum('ij,ij->i', A - D, cross_prod)
    volumes    = np.abs(dot_prod) / 6.0
    
    return volumes

logger.info('\n--- Clinical Validation Metrics ---')

tet_volumes_mm3 = calculate_tetrahedron_volumes(msh_pts_full, msh_elems)
tet_volumes_cm3 = tet_volumes_mm3 / 1000.0

total_myo_vol_cm3 = tet_volumes_cm3.sum()
scar_vol_cm3      = tet_volumes_cm3[in_scar_final].sum()

MYO_DENSITY = 1.05  
total_myo_mass_g = total_myo_vol_cm3 * MYO_DENSITY
scar_mass_g      = scar_vol_cm3 * MYO_DENSITY

mesh_scar_burden_pct = (scar_mass_g / total_myo_mass_g) * 100

logger.info(f"Mesh Total Myo Mass: {total_myo_mass_g:.2f} g  (Vol: {total_myo_vol_cm3:.2f} cm)")
logger.info(f"Mesh Scar Mass:      {scar_mass_g:.2f} g  (Vol: {scar_vol_cm3:.2f} cm)")
logger.info(f"Mesh Scar Burden:    {mesh_scar_burden_pct:.2f}%")
logger.info("-" * 35)
logger.info(f"Clinical Scar Mass:   {clinician_scar_mass} g")
logger.info(f"Clinical Scar Burden: {clinician_scar_burden}%")

mass_error   = abs(scar_mass_g - clinician_scar_mass)
burden_error = abs(mesh_scar_burden_pct - clinician_scar_burden)

logger.info(f"\nDiscrepancy:")
logger.info(f"  Absolute Mass Diff: {mass_error:.2f} g")
logger.info(f"  Burden Difference:  {burden_error:.2f} percentage points")

# Save stats to a text file
with open(f'{mesh_path}/validation_metrics.txt', 'w') as f:
    f.write('Validation Metrics:\n')
    f.write(f'  Dice Coefficient: {dice:.4f}\n')
    f.write(f'  Hausdorff HD-95:  {hd_95:.2f} mm\n')
    f.write(f'  Mesh Total Myo Mass:  {total_myo_mass_g:.2f} g\n')
    f.write(f'  Mesh Scar Mass:       {scar_mass_g:.2f} g\n')
    f.write(f'  Mesh Scar Burden:     {mesh_scar_burden_pct:.2f}%\n')
    f.write(f'  Clinical Scar Mass:   {clinician_scar_mass} g\n')
    f.write(f'  Clinical Scar Burden: {clinician_scar_burden}%\n')
    f.write(f'  Absolute Mass Diff:     {mass_error:.2f} g\n')
    f.write(f'  Burden Difference:        {burden_error:.2f} percentage points\n')
logger.info(f'\nSaved validation metrics to {mesh_path}/validation_metrics.txt')

#---------------------------------------------------------#
# 10. Final Spatial Validation (Post-Stage 8)             #
#---------------------------------------------------------#
logger.info('\n--- Stage 10: Final Spatial Validation (Mesh vs NIfTI) ---')

def evaluate_mesh_tagging(msh_pts, msh_elems, target_element_mask, T_icp_full, ref_mask):
    '''
    Maps targeted tetrahedral elements back to the original MRI voxel space.
    '''
    tagged_idx = np.where(target_element_mask)[0]
    
    dense_points = []
    for idx in tagged_idx:
        node_ids = msh_elems[idx, 1:-1].astype(int)
        pts = msh_pts[node_ids]
        dense_points.extend(pts)
        dense_points.append(pts.mean(axis=0))
        
    dense_points = np.array(dense_points)
    
    inv_T = np.linalg.inv(T_icp_full)
    pts_h = np.hstack([dense_points, np.ones((len(dense_points), 1))])
    mapped_pts = (inv_T @ pts_h.T).T[:, :3]
    
    final_mask = sitk.Image(ref_mask.GetSize(), sitk.sitkUInt8)
    final_mask.CopyInformation(ref_mask)
    
    for pt in mapped_pts:
        idx = final_mask.TransformPhysicalPointToIndex(pt)
        if all(0 <= idx[i] < final_mask.GetSize()[i] for i in range(3)):
            final_mask[idx] = 1
            
    closing_filter = sitk.BinaryMorphologicalClosingImageFilter()
    closing_filter.SetKernelRadius(1)
    closing_filter.SetKernelType(sitk.sitkBall)
    return closing_filter.Execute(final_mask)

# 1. Get Original Masks
original_scar_mask = binary_mask_from_file(scar_seg_path, label=SCAR_LABEL)
original_myo_mask  = get_union_mask(scar_seg_path, MYO_LABEL, SCAR_LABEL)

# 2. Map Mesh Scar Back
final_mapped_scar_mask = evaluate_mesh_tagging(
    msh_pts_full, msh_elems, in_scar_final, T_icp_full, original_scar_mask
)

# 3. Map ENTIRE Mesh Myocardium Back
logger.info("  Mapping entire mesh myocardium back for visual context...")
all_elems_mask = np.ones(len(msh_elems), dtype=bool)
final_mapped_myo_mask = evaluate_mesh_tagging(
    msh_pts_full, msh_elems, all_elems_mask, T_icp_full, original_scar_mask
)

# Compute metrics
final_dice = dice_coefficient(original_scar_mask, final_mapped_scar_mask)
final_hd_95, final_hd_max = hausdorff_distance(original_scar_mask, final_mapped_scar_mask)

logger.info(f'\nFinal Mesh Tagging vs Original Clinical Mask:')
logger.info(f'  Dice Coefficient: {final_dice:.4f}')
logger.info(f'  Hausdorff HD-95:  {final_hd_95:.2f} mm')
logger.info(f'  Hausdorff HD-max: {final_hd_max:.2f} mm')


# --- VISUALIZATION 1: OVERLAY ---
def visualize_advanced_overlay(orig_scar, mapped_scar, orig_myo, mapped_myo, 
                               slice_axis=0, zoom_to_roi=True, roi_margin=10, 
                               dice=None, hd_95=None):
    arr_orig_scar   = sitk.GetArrayFromImage(orig_scar)
    arr_mapped_scar = sitk.GetArrayFromImage(mapped_scar)
    arr_orig_myo    = sitk.GetArrayFromImage(orig_myo)
    arr_mapped_myo  = sitk.GetArrayFromImage(mapped_myo)
    num_slices = arr_orig_scar.shape[slice_axis]

    if zoom_to_roi:
        combined = (arr_orig_myo > 0) | (arr_mapped_myo > 0)
        coords   = np.argwhere(combined)
        if len(coords) > 0:
            mn, mx = coords.min(axis=0), coords.max(axis=0)
            roi_slices = [
                slice(max(0, mn[i] - roi_margin),
                      min(combined.shape[i], mx[i] + roi_margin + 1))
                for i in range(3)
            ]
        else:
            roi_slices = [slice(None)] * 3
    else:
        roi_slices = [slice(None)] * 3

    cols = 5
    rows = int(np.ceil(num_slices / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows), layout='constrained')
    if rows == 1 and cols == 1: axes = np.array([axes])
    axes = axes.flatten()

    for i in range(num_slices):
        ax = axes[i]
        if slice_axis == 0:
            s_orig_scar   = arr_orig_scar[i, roi_slices[1], roi_slices[2]]
            s_mapped_scar = arr_mapped_scar[i, roi_slices[1], roi_slices[2]]
            s_orig_myo    = arr_orig_myo[i, roi_slices[1], roi_slices[2]]
            s_mapped_myo  = arr_mapped_myo[i, roi_slices[1], roi_slices[2]]
        # (Assuming axial slices for brevity here)
            
        ax.imshow(s_orig_myo, cmap='gray', alpha=0.3)
        
        # Plot Myocardium Outlines (Dashed)
        ax.contour(s_orig_myo, levels=[0.5], colors='lightcoral', linewidths=1.5, linestyles='dashed')
        ax.contour(s_mapped_myo, levels=[0.5], colors='cornflowerblue', linewidths=1.5, linestyles='dashed')
        
        # Plot Scar Outlines (Solid)
        ax.contour(s_orig_scar, levels=[0.5], colors='crimson', linewidths=2)
        ax.contour(s_mapped_scar, levels=[0.5], colors='mediumblue', linewidths=2)
        ax.axis('off')

    for j in range(i + 1, len(axes)): axes[j].axis('off')

    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([0], [0], color='lightcoral', lw=1.5, ls='--', label='Original Myo Wall'),
        Line2D([0], [0], color='crimson', lw=2.5, label='Original Scar Mask'),
        Line2D([0], [0], color='cornflowerblue', lw=1.5, ls='--', label='Mapped Mesh Wall'),
        Line2D([0], [0], color='mediumblue', lw=2.5, label='Mapped Mesh Scar'),
    ], loc='upper right', fontsize=12)

    title_str = 'Scar & Myocardium Transmural Overlay'
    if dice is not None: title_str += f'\nDice: {dice:.4f} | HD-95: {hd_95:.2f} mm'
    plt.suptitle(title_str, fontsize=14, y=0.98, bbox=dict(boxstyle='round', facecolor='floralwhite', alpha=0.8))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(f'{mesh_path}/registration_overlay.png', dpi=300)
    plt.show()


# --- VISUALIZATION 2: SIDE-BY-SIDE ---
def visualize_side_by_side_comparison(orig_scar, mapped_scar, orig_myo, mapped_myo, 
                                      slice_axis=0, zoom_to_roi=True, roi_margin=10):
    arr_orig_scar   = sitk.GetArrayFromImage(orig_scar)
    arr_mapped_scar = sitk.GetArrayFromImage(mapped_scar)
    arr_orig_myo    = sitk.GetArrayFromImage(orig_myo)
    arr_mapped_myo  = sitk.GetArrayFromImage(mapped_myo)
    num_slices = arr_orig_scar.shape[slice_axis]

    if zoom_to_roi:
        combined = (arr_orig_myo > 0) | (arr_mapped_myo > 0)
        coords   = np.argwhere(combined)
        if len(coords) > 0:
            mn, mx = coords.min(axis=0), coords.max(axis=0)
            roi_slices = [
                slice(max(0, mn[i] - roi_margin),
                      min(combined.shape[i], mx[i] + roi_margin + 1))
                for i in range(3)
            ]
        else:
            roi_slices = [slice(None)] * 3
    else:
        roi_slices = [slice(None)] * 3

    # Layout: 3 slices per row. Each slice gets 2 columns (Orig, Mapped) -> 6 columns total
    slices_per_row = 3
    cols = slices_per_row * 2
    rows = int(np.ceil(num_slices / slices_per_row))
    
    fig, axes = plt.subplots(rows, cols, figsize=(18, 4 * rows), layout='constrained')
    if rows == 1: axes = np.array([axes])
    axes_flat = axes.flatten()

    for i in range(num_slices):
        ax_orig = axes_flat[2 * i]
        ax_map  = axes_flat[2 * i + 1]
        
        if slice_axis == 0:
            s_orig_scar   = arr_orig_scar[i, roi_slices[1], roi_slices[2]]
            s_mapped_scar = arr_mapped_scar[i, roi_slices[1], roi_slices[2]]
            s_orig_myo    = arr_orig_myo[i, roi_slices[1], roi_slices[2]]
            s_mapped_myo  = arr_mapped_myo[i, roi_slices[1], roi_slices[2]]
            
        # Left Panel: Original LGE
        ax_orig.imshow(s_orig_myo, cmap='gray', alpha=0.3)
        ax_orig.contour(s_orig_myo, levels=[0.5], colors='lightcoral', linewidths=1.5, linestyles='dashed')
        ax_orig.contour(s_orig_scar, levels=[0.5], colors='crimson', linewidths=2)
        ax_orig.set_title(f'Slice {i+1}: Original LGE', fontsize=12, color='darkred')
        ax_orig.axis('off')
        
        # Right Panel: Mapped Mesh
        # We plot the original myo faintly in the background just to ground the image, 
        # but the actual active contours are purely from the mesh.
        ax_map.imshow(s_orig_myo, cmap='gray', alpha=0.1) 
        ax_map.contour(s_mapped_myo, levels=[0.5], colors='cornflowerblue', linewidths=1.5, linestyles='dashed')
        ax_map.contour(s_mapped_scar, levels=[0.5], colors='mediumblue', linewidths=2)
        ax_map.set_title(f'Slice {i+1}: Mapped Mesh', fontsize=12, color='darkblue')
        ax_map.axis('off')

    # Hide any unused subplots
    for j in range(2 * num_slices, len(axes_flat)):
        axes_flat[j].axis('off')

    plt.suptitle('Side-by-Side Validation: Original LGE vs Mapped Mesh', fontsize=16, y=0.98, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.subplots_adjust(wspace=0.05, hspace=0.2)
    plt.savefig(f'{mesh_path}/registration_side_by_side.png', dpi=300)
    plt.show()

# Run BOTH visualizers
visualize_advanced_overlay(
    original_scar_mask, final_mapped_scar_mask, 
    original_myo_mask, final_mapped_myo_mask,
    slice_axis=0, zoom_to_roi=True, dice=final_dice, hd_95=final_hd_95
)

visualize_side_by_side_comparison(
    original_scar_mask, final_mapped_scar_mask, 
    original_myo_mask, final_mapped_myo_mask,
    slice_axis=0, zoom_to_roi=True
)