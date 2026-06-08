#!/usr/bin/env python3
# -*-coding:utf-8 -*-

"""
APEX-AWARE REGISTRATION: Handles LV tapering from base to apex
Adapts registration strategy based on myocardium size and slice position
"""

import os
import logging
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("ScarRegisterApexAware")

from cemrg_bivbuilder.config import build_arg_parser, subject_from_args

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False
    logger.error("SimpleITK required")
    exit(1)

__author__  = "Shambhavi Malik"
__date__    = "2025/02/18"
__version__ = "4.3 - Apex-Aware Registration"
__email__   = "s.malik23@imperial.ac.uk"

#--------------#
# CONFIGURATION #
#--------------#
USE_MASK_BASED_REGISTRATION = True
CLIP_SCAR_TO_MYO = True
GAP_FILL_METHOD = "weighted_median"
MAX_GAP_SIZE = 3

# Apex detection
APEX_THRESHOLD = 0.4  # Slices with <40% of max myo area are "apex"
USE_PROPAGATED_TRANSFORM = True  # Use previous slice's transform as init

# Base registration (large myocardium)
BASE_METHOD = "rigid"
BASE_SAMPLING = 0.7
BASE_ITERATIONS = 1000

# Apex registration (small myocardium) 
APEX_METHOD = "translation"  # More conservative for small regions
APEX_SAMPLING = 0.9  # Use more pixels for small regions
APEX_ITERATIONS = 500

CORRELATION_THRESHOLD = 0.4
VISUALIZE = True

def main(subj):
    logger.info("="*70)
    logger.info("APEX-AWARE SCAR REGISTRATION")
    logger.info("="*70)
    logger.info(f"Base method: {BASE_METHOD}")
    logger.info(f"Apex method: {APEX_METHOD} (conservative)")
    logger.info(f"Transform propagation: {USE_PROPAGATED_TRANSFORM}")
    logger.info("="*70)

    #-----------#
    # Load data #
    #-----------#
    logger.info("\nLoading data...")

    required = {
        "cine stack": subj.paths.cine_stack,
        "LGE volume":  subj.paths.volume_nifti,
        "scar segmentation": subj.paths.segmentation_nifti,
    }
    missing = [(label, p) for label, p in required.items() if not p.exists()]
    if missing:
        lines = ["Required inputs for script 4 are missing:"]
        for label, p in missing:
            lines.append(f"  - {label}: {p}")
        lines.append("")
        lines.append("Notes:")
        lines.append("  * The cine stack (Patient-<id>-LVSA-stack.nii.gz) is currently a")
        lines.append("    manual pipeline step (see .claude/legacy_fixed.md S1.1). Place it")
        lines.append("    at the path above, or override `cine_stack_template` in config.yaml")
        lines.append("    to match the filename you have.")
        lines.append("  * volume.nii.gz / segmentation.nii.gz come from script 3.")
        raise FileNotFoundError("\n".join(lines))

    os.chdir(subj.paths.output_dir)

    cine_nii = nib.load(subj.paths.cine_stack)
    lge_nii  = nib.load(subj.paths.volume_nifti)
    scar_nii = nib.load(subj.paths.segmentation_nifti)

    try:
        cine_myo_nii = nib.load("cine_myocardium.nii.gz")
        cine_myo_vol = cine_myo_nii.get_fdata()
        logger.info("Loaded cine myocardium")
    except:
        cine_myo_vol = None
        logger.warning("No cine myocardium, will create from boundaries")

    try:
        lge_myo_nii = nib.load("lge_myocardium.nii.gz")
        lge_myo_vol = lge_myo_nii.get_fdata()
        logger.info("Loaded LGE myocardium")
    except:
        lge_myo_vol = None

    cine_data = cine_nii.get_fdata()
    if cine_data.ndim == 4:
        cine_vol = cine_data[..., 0]
    else:
        cine_vol = cine_data

    lge_vol = lge_nii.get_fdata()
    scar_vol = scar_nii.get_fdata()

    logger.info(f"Cine shape: {cine_vol.shape}")
    logger.info(f"LGE shape: {lge_vol.shape}")

    # Create LGE myocardium if needed
    if lge_myo_vol is None:
        from scipy.ndimage import binary_dilation
        lge_myo_vol = np.zeros_like(scar_vol)
        for z in range(scar_vol.shape[2]):
            if scar_vol[:, :, z].max() > 0:
                lge_myo_vol[:, :, z] = binary_dilation(scar_vol[:, :, z] > 0, iterations=15)

    #-------------------------------------------------------#
    # STEP 1: Resample                                      #
    #-------------------------------------------------------#
    logger.info("\n" + "="*70)
    logger.info("STEP 1: RESAMPLING")
    logger.info("="*70)

    zoom_x = cine_vol.shape[0] / lge_vol.shape[0]
    zoom_y = cine_vol.shape[1] / lge_vol.shape[1]
    logger.info(f"Zoom factors: x={zoom_x:.4f}, y={zoom_y:.4f}")

    lge_resampled = np.zeros((cine_vol.shape[0], cine_vol.shape[1], lge_vol.shape[2]))
    scar_resampled = np.zeros((cine_vol.shape[0], cine_vol.shape[1], scar_vol.shape[2]), dtype=scar_vol.dtype)
    lge_myo_resampled = np.zeros((cine_vol.shape[0], cine_vol.shape[1], lge_myo_vol.shape[2]))

    for z in range(lge_vol.shape[2]):
        lge_resampled[:, :, z] = zoom(lge_vol[:, :, z], (zoom_x, zoom_y), order=1)
        scar_resampled[:, :, z] = zoom(scar_vol[:, :, z], (zoom_x, zoom_y), order=0)
        lge_myo_resampled[:, :, z] = zoom(lge_myo_vol[:, :, z], (zoom_x, zoom_y), order=0)

    #-------------------------------------------------------#
    # STEP 2: Analyze myocardium size (detect apex)         #
    #-------------------------------------------------------#
    logger.info("\n" + "="*70)
    logger.info("STEP 2: MYOCARDIUM SIZE ANALYSIS")
    logger.info("="*70)

    # Compute myocardium area for each cine slice
    myo_areas = []
    for cine_idx in range(cine_vol.shape[2]):
        if cine_myo_vol is not None:
            area = np.sum(cine_myo_vol[:, :, cine_idx] > 0)
        else:
            # Estimate from intensity if no segmentation
            threshold = cine_vol[:, :, cine_idx].mean() + 0.5 * cine_vol[:, :, cine_idx].std()
            area = np.sum(cine_vol[:, :, cine_idx] > threshold)
        myo_areas.append(area)

    myo_areas = np.array(myo_areas)
    max_myo_area = myo_areas.max()

    # Classify slices as base, mid, or apex
    slice_classification = {}
    for cine_idx in range(len(myo_areas)):
        relative_area = myo_areas[cine_idx] / max_myo_area
    
        if relative_area > 0.7:
            slice_type = "BASE"
        elif relative_area > APEX_THRESHOLD:
            slice_type = "MID"
        else:
            slice_type = "APEX"
    
        slice_classification[cine_idx] = slice_type
        logger.info(f"  Slice {cine_idx:2d}: area={myo_areas[cine_idx]:6.0f} ({relative_area*100:5.1f}%) → {slice_type}")

    #-------------------------------------------------------#
    # STEP 3: Match slices                                  #
    #-------------------------------------------------------#
    logger.info("\n" + "="*70)
    logger.info("STEP 3: SLICE MATCHING")
    logger.info("="*70)

    def normalize_slice(img):
        img_flat = img.flatten()
        if img_flat.std() < 1e-6:
            return np.zeros_like(img_flat)
        return (img_flat - img_flat.mean()) / img_flat.std()

    correlation_matrix = np.zeros((cine_vol.shape[2], lge_resampled.shape[2]))

    for cine_idx in range(cine_vol.shape[2]):
        cine_norm = normalize_slice(cine_vol[:, :, cine_idx])
        for lge_idx in range(lge_resampled.shape[2]):
            lge_norm = normalize_slice(lge_resampled[:, :, lge_idx])
            if np.all(cine_norm == 0) or np.all(lge_norm == 0):
                correlation_matrix[cine_idx, lge_idx] = -1
            else:
                corr = np.corrcoef(cine_norm, lge_norm)[0, 1]
                correlation_matrix[cine_idx, lge_idx] = corr if not np.isnan(corr) else -1

    slice_matches = {}
    for cine_idx in range(cine_vol.shape[2]):
        best_lge_idx = np.argmax(correlation_matrix[cine_idx, :])
        best_corr = correlation_matrix[cine_idx, best_lge_idx]
        if best_corr > CORRELATION_THRESHOLD:
            slice_matches[cine_idx] = best_lge_idx

    logger.info(f"Found {len(slice_matches)} matches")

    #-------------------------------------------------------#
    # STEP 4: Apex-aware registration                        #
    #-------------------------------------------------------#
    logger.info("\n" + "="*70)
    logger.info("STEP 4: APEX-AWARE REGISTRATION")
    logger.info("="*70)

    def register_adaptive(fixed_img, moving_img, moving_scar, fixed_mask, moving_mask,
                          slice_type, prev_transform=None):
        """
        Adaptive registration based on slice type (BASE/MID/APEX).
    
        Args:
            slice_type: "BASE", "MID", or "APEX"
            prev_transform: Optional previous slice transform for initialization
        """
        fixed_sitk = sitk.GetImageFromArray(fixed_img.astype(np.float32))
        moving_sitk = sitk.GetImageFromArray(moving_img.astype(np.float32))
        scar_sitk = sitk.GetImageFromArray(moving_scar.astype(np.float32))
    
        # Adaptive parameters based on slice type
        if slice_type == "APEX":
            method = APEX_METHOD
            sampling = APEX_SAMPLING
            iterations = APEX_ITERATIONS
        else:  # BASE or MID
            method = BASE_METHOD
            sampling = BASE_SAMPLING
            iterations = BASE_ITERATIONS
    
        reg = sitk.ImageRegistrationMethod()
    
        # Use mask if available
        if USE_MASK_BASED_REGISTRATION and moving_mask is not None:
            moving_mask_sitk = sitk.GetImageFromArray(moving_mask.astype(np.uint8))
            reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
            reg.SetMetricSamplingPercentage(sampling)
            reg.SetMetricMovingMask(moving_mask_sitk)
        else:
            reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
            reg.SetMetricSamplingPercentage(sampling)
    
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=0.5, minStep=0.00001, numberOfIterations=iterations,
            gradientMagnitudeTolerance=1e-6
        )
        reg.SetOptimizerScalesFromPhysicalShift()
    
        # Create transform
        if method == "translation":
            transform = sitk.TranslationTransform(2)
        elif method == "rigid":
            transform = sitk.Euler2DTransform()
        else:
            transform = sitk.AffineTransform(2)
    
        # Initialize from previous transform if available
        if USE_PROPAGATED_TRANSFORM and prev_transform is not None:
            try:
                # Copy parameters from previous transform
                if method == "translation" and len(prev_transform) >= 2:
                    transform.SetParameters(prev_transform[:2])
                elif method == "rigid" and len(prev_transform) >= 3:
                    transform.SetParameters(prev_transform[:3])
                else:
                    # Standard initialization
                    transform = sitk.CenteredTransformInitializer(
                        fixed_sitk, moving_sitk, transform,
                        sitk.CenteredTransformInitializerFilter.GEOMETRY
                    )
            except:
                transform = sitk.CenteredTransformInitializer(
                    fixed_sitk, moving_sitk, transform,
                    sitk.CenteredTransformInitializerFilter.GEOMETRY
                )
        else:
            transform = sitk.CenteredTransformInitializer(
                fixed_sitk, moving_sitk, transform,
                sitk.CenteredTransformInitializerFilter.GEOMETRY
            )
    
        reg.SetInitialTransform(transform, inPlace=False)
        reg.SetInterpolator(sitk.sitkLinear)
    
        # Adaptive multi-resolution
        if slice_type == "APEX":
            # Simpler for apex
            reg.SetShrinkFactorsPerLevel([4, 2, 1])
            reg.SetSmoothingSigmasPerLevel([2, 1, 0])
        else:
            reg.SetShrinkFactorsPerLevel([8, 4, 2, 1])
            reg.SetSmoothingSigmasPerLevel([4, 2, 1, 0])
    
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    
        try:
            final_transform = reg.Execute(fixed_sitk, moving_sitk)
            reg_lge = sitk.Resample(moving_sitk, fixed_sitk, final_transform, sitk.sitkLinear, 0.0)
            reg_scar = sitk.Resample(scar_sitk, fixed_sitk, final_transform, sitk.sitkNearestNeighbor, 0.0)
        
            return (sitk.GetArrayFromImage(reg_lge), 
                    sitk.GetArrayFromImage(reg_scar),
                    final_transform.GetParameters())
        except Exception as e:
            logger.error(f"    Registration failed: {e}")
            return moving_img, moving_scar, None

    # Register with apex awareness
    registered_scar = {}
    registration_params = {}
    previous_transform = None

    for cine_idx, lge_idx in sorted(slice_matches.items()):
        slice_type = slice_classification.get(cine_idx, "MID")
    
        logger.info(f"Cine {cine_idx} ({slice_type:4s}) <-> LGE {lge_idx}...")
    
        cine_mask = cine_myo_vol[:, :, cine_idx] if cine_myo_vol is not None else None
        lge_mask = lge_myo_resampled[:, :, lge_idx]
    
        reg_lge, reg_scar, params = register_adaptive(
            cine_vol[:, :, cine_idx],
            lge_resampled[:, :, lge_idx],
            scar_resampled[:, :, lge_idx],
            cine_mask, lge_mask,
            slice_type=slice_type,
            prev_transform=previous_transform
        )
    
        if CLIP_SCAR_TO_MYO and cine_myo_vol is not None:
            reg_scar = reg_scar * (cine_myo_vol[:, :, cine_idx] > 0)
    
        registered_scar[cine_idx] = reg_scar
        registration_params[cine_idx] = params
    
        # Save for next slice
        if params is not None:
            previous_transform = params
        
            if slice_type == "APEX" and APEX_METHOD == "translation":
                logger.info(f"✓ T=[{params[0]:+.2f},{params[1]:+.2f}]")
            elif BASE_METHOD == "rigid" and len(params) >= 3:
                angle = np.rad2deg(params[0])
                logger.info(f"✓ θ={angle:+.2f}°, T=[{params[1]:+.2f},{params[2]:+.2f}]")
            else:
                logger.info("✓")
        else:
            logger.info("✗")
            previous_transform = None  # Reset on failure

    #-------------------------------------------------------#
    # Gap filling (same smart method)                       #
    #-------------------------------------------------------#
    logger.info("\n" + "="*70)
    logger.info("STEP 5: GAP FILLING")
    logger.info("="*70)

    def fill_gap_smart(scar_volume, start_idx, end_idx, cine_myo, method="weighted_median"):
        gap = end_idx - start_idx
        start_scar = scar_volume[:, :, start_idx].astype(float)
        end_scar = scar_volume[:, :, end_idx].astype(float)
    
        for fill_idx in range(start_idx + 1, end_idx):
            dist_to_start = fill_idx - start_idx
            dist_to_end = end_idx - fill_idx
            weight_start = dist_to_end / gap
            weight_end = dist_to_start / gap
        
            if method == "weighted_median":
                intersection = (start_scar > 0) & (end_scar > 0)
                union = (start_scar > 0) | (end_scar > 0)
                filled = weight_start * start_scar + weight_end * end_scar
                result = np.zeros_like(start_scar, dtype=np.uint8)
                result[intersection] = 1
                transition = (filled > 0.7) & union
                result[transition] = 1
            else:
                filled = weight_start * start_scar + weight_end * end_scar
                result = (filled > 0.5).astype(np.uint8)
        
            if cine_myo is not None:
                result = result * (cine_myo[:, :, fill_idx] > 0)
        
            scar_volume[:, :, fill_idx] = result

    target_scar = np.zeros_like(cine_vol, dtype=scar_vol.dtype)

    for cine_idx, scar_slice in registered_scar.items():
        target_scar[:, :, cine_idx] = scar_slice

    matched_indices = sorted(registered_scar.keys())
    if len(matched_indices) >= 2:
        for i in range(len(matched_indices) - 1):
            start_idx = matched_indices[i]
            end_idx = matched_indices[i + 1]
            gap = end_idx - start_idx
        
            if 1 < gap <= MAX_GAP_SIZE:
                if target_scar[:, :, start_idx].max() > 0 and target_scar[:, :, end_idx].max() > 0:
                    fill_gap_smart(target_scar, start_idx, end_idx, cine_myo_vol, GAP_FILL_METHOD)

    #-------------------------------------------------------#
    # Visualization                                          #
    #-------------------------------------------------------#
    if VISUALIZE:
        logger.info("\n" + "="*70)
        logger.info("VISUALIZATION")
        logger.info("="*70)
    
        # Show base, mid, and apex examples
        base_slices = [idx for idx, t in slice_classification.items() if t == "BASE" and idx in slice_matches]
        mid_slices = [idx for idx, t in slice_classification.items() if t == "MID" and idx in slice_matches]
        apex_slices = [idx for idx, t in slice_classification.items() if t == "APEX" and idx in slice_matches]
    
        examples = []
        if base_slices: examples.append(("BASE", base_slices[0]))
        if mid_slices: examples.append(("MID", mid_slices[0]))
        if apex_slices: examples.append(("APEX", apex_slices[0]))
    
        n_show = len(examples)
        if n_show > 0:
            fig, axes = plt.subplots(n_show, 3, figsize=(12, 4*n_show))
            if n_show == 1:
                axes = axes.reshape(1, -1)
        
            fig.suptitle("Apex-Aware Registration", fontsize=16, fontweight="bold")
        
            for i, (slice_type, cine_idx) in enumerate(examples):
                lge_idx = slice_matches[cine_idx]
            
                # Cine
                axes[i, 0].imshow(cine_vol[:, :, cine_idx].T, cmap="gray", origin="lower")
                if cine_myo_vol is not None:
                    axes[i, 0].contour(cine_myo_vol[:, :, cine_idx].T, levels=[0.5], 
                                      colors="yellow", linewidths=2)
                axes[i, 0].set_title(f"Cine {cine_idx} ({slice_type})", fontweight="bold")
                axes[i, 0].axis("off")
            
                # Before
                axes[i, 1].imshow(cine_vol[:, :, cine_idx].T, cmap="gray", origin="lower", alpha=0.6)
                if scar_resampled[:, :, lge_idx].max() > 0:
                    axes[i, 1].contour(scar_resampled[:, :, lge_idx].T, levels=[0.5], 
                                      colors="red", linewidths=2, linestyles="--")
                axes[i, 1].set_title("Before", fontweight="bold", color="orange")
                axes[i, 1].axis("off")
            
                # After
                axes[i, 2].imshow(cine_vol[:, :, cine_idx].T, cmap="gray", origin="lower", alpha=0.6)
                if cine_myo_vol is not None:
                    axes[i, 2].contour(cine_myo_vol[:, :, cine_idx].T, levels=[0.5], 
                                      colors="yellow", linewidths=2, alpha=0.7)
                if target_scar[:, :, cine_idx].max() > 0:
                    axes[i, 2].contour(target_scar[:, :, cine_idx].T, levels=[0.5], 
                                      colors="purple", linewidths=2)
                axes[i, 2].set_title("After (apex-aware)", fontweight="bold", color="green")
                axes[i, 2].axis("off")
        
            plt.tight_layout()
            plt.savefig(subj.paths.registration_viz_png, dpi=150, bbox_inches="tight")
            logger.info(f"Saved: {subj.paths.registration_viz_png}")
            plt.show()

    #-------------------------------------------------------#
    # Save                                                   #
    #-------------------------------------------------------#
    logger.info("\n" + "="*70)
    logger.info("RESULTS")
    logger.info("="*70)

    total_voxels = np.sum(target_scar > 0)
    voxel_vol = np.prod(np.abs(np.diag(cine_nii.affine[:3, :3])))
    scar_vol_ml = total_voxels * voxel_vol / 1000

    logger.info(f"Total scar voxels: {total_voxels}")
    logger.info(f"Scar volume: {scar_vol_ml:.2f} mL")

    out_nii = nib.Nifti1Image(target_scar, cine_nii.affine, cine_nii.header)
    nib.save(out_nii, subj.paths.output_scar_nifti)

    logger.info(f"Saved: {subj.paths.output_scar_nifti}")
    logger.info("\nCOMPLETE!")


if __name__ == "__main__":
    parser = build_arg_parser("Apex-aware LGE-to-cine scar registration.")
    main(subject_from_args(parser.parse_args()))
