#!/usr/bin/env python3
# -*-coding:utf-8 -*-

'''
Scar detection using CVI42 reference contours.
'''

## Imports
import os
import logging
import cv2
import numpy as np
import pandas as pd
import pydicom
from skimage import io
import matplotlib.pyplot as plt

from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("ScarDetection")

from config import (
    build_arg_parser,
    detection_params_from_args,
    subject_from_args,
)

__author__  = 'Shambhavi Malik'
__date__    = '2026/01/19 15:36:41'
__version__ = '1.0'
__email__   = 's.malik23@imperial.ac.uk'

#-----------#
# Functions #
#-----------#
def get_myocardial_mask(contours, Y, X):
    '''
    Create binary mask of full myocardium (epi - endo).
        - Extracts epicardial and endocardial contours from CVI42 workspace
        - Creates a binary image mask where myocardium = 1, everything else = 0
        
    Parameters
    ----------
    contours: dict
        Dictionary containing contour data from CVI42 pickle file
        Expected keys: 'saepicardialContour', 'saendocardialContour'
        Values are numpy arrays of (x, y) coordinates
    Y: int
        Height of the image in pixels (number of rows)
    X: int
        Width of the image in pixels (number of columns)
    
    Returns
    -------
    mask: numpy.ndarray, shape (Y, X), dtype uint8
    '''
    mask = np.zeros((Y, X), dtype=np.uint8)
    
    if 'saepicardialContour' in contours and 'saendocardialContour' in contours:
        epi = contours['saepicardialContour']
        endo = contours['saendocardialContour']
        
        epi_coords = np.round(epi).astype(int)
        cv2.fillPoly(mask, [epi_coords], 1)
        
        endo_coords = np.round(endo).astype(int)
        cv2.fillPoly(mask, [endo_coords], 0)
    
    return mask

def get_reference_myocardium_mask(contours, Y, X):
    '''
    Get normal myocardium reference mask from saReferenceMyoContour. 
    CVI42 used this region as "normal" for threshold-based scar detection.
    
    Parameters
    ----------
    contours: dict
        Dictionary containing contour data from CVI42 pickle file
        Must have key: 'saReferenceMyoContour' (may not exist in all slices)
    Y: int
        Height of the image in pixels
    X: int
        Width of the image in pixels
    
    Returns
    -------
    mask: numpy.ndarray, shape (Y, X), dtype uint8
        Binary mask where 1 is pixel is in reference (normal) myocardium, 0 otherwise
    has_reference: bool
        True if saReferenceMyoContour was found in contours, else False
    '''
    mask = np.zeros((Y, X), dtype=np.uint8)
    
    if 'saReferenceMyoContour' not in contours:
        return mask, False
    
    ref_contour = contours['saReferenceMyoContour']
    
    up = 4
    mask_up = np.zeros((Y * up, X * up), dtype=np.uint8)
    coords = np.round(ref_contour * up).astype(int)
    cv2.fillPoly(mask_up, [coords], 1)
    
    mask_up_t = mask_up.transpose()
    mask_down = mask_up_t[::up, ::up].transpose()
    
    return mask_down, True

def get_exclude_enhancement_mask(contours, Y, X):
    '''
    Get exclusion mask from excludeEnhancementAreaContour contours.
    Regions in this mask should be excluded from scar detection results,
    as they were falsely detected as scar in the original CVI42 analysis.
    
    Parameters
    ----------
    contours: dict
        Dictionary containing contour data from CVI42 pickle file
        May have keys: 'excludeEnhancementAreaContour', 'excludeEnhancementAreaContour0001', etc.
        (may not exist in all slices)
    Y: int
        Height of the image in pixels
    X: int
        Width of the image in pixels
    
    Returns
    -------
    mask: numpy.ndarray, shape (Y, X), dtype uint8
        Binary mask where 1 is region to exclude from scar, 0 otherwise
    has_exclude: bool
        True if any excludeEnhancementAreaContour* key was found in contours, else False
    '''
    mask = np.zeros((Y, X), dtype=np.uint8)
    
    # Find all keys that match the excludeEnhancementAreaContour pattern
    exclude_keys = [k for k in contours.keys() if k.startswith('excludeEnhancementAreaContour')]
    
    if not exclude_keys:
        return mask, False
    
    # Process all matching contours
    for key in exclude_keys:
        exclude_contour = contours[key]
        
        # Handle if it's a list of multiple contours
        if isinstance(exclude_contour, list):
            for contour in exclude_contour:
                coords = np.round(contour).astype(int)
                cv2.fillPoly(mask, [coords], 1)
        else:
            coords = np.round(exclude_contour).astype(int)
            cv2.fillPoly(mask, [coords], 1)
    
    return mask, True

def auto_detect_reference(lge_image, myo_mask, percentile=40):
    '''
    Automatic reference detection for slices without saReferenceMyoContour
    Uses darkest percentile as reference (fallback method)
    
    Parameters
    ----------
    lge_image: numpy.ndarray, shape (Y, X), dtype float32
        Late gadolinium enhancement image (pixel intensities)
    myo_mask: numpy.ndarray, shape (Y, X), dtype uint8
        Binary mask of full myocardium (1 = myocardium, 0 = not)
    percentile: float, default=40
        Which percentile to use as cutoff for "normal", default = 40
    
    Returns
    -------
    ref_mean: float or None
        Mean intensity of the reference (normal) region, None if detection failed
    ref_std: float or None
        Standard deviation of intensity in reference region, None if detection failed
    '''
    myo_intensities = lge_image[myo_mask > 0]
    
    if len(myo_intensities) == 0:
        return None, None
    
    threshold = np.percentile(myo_intensities, percentile)
    ref_mask = (myo_mask > 0) & (lge_image <= threshold)
    ref_intensities = lge_image[ref_mask]
    
    if len(ref_intensities) == 0:
        return None, None
    
    return np.mean(ref_intensities), np.std(ref_intensities)

def calculate_reference_stats_from_mask(lge_image, ref_mask):
    '''
    Calculate mean and std from reference mask
    
    Parameters
    ----------
    lge_image: numpy.ndarray, shape (Y, X), dtype float32
        Late gadolinium enhancement image
    ref_mask: numpy.ndarray, shape (Y, X), dtype uint8
        Binary mask of reference region (1 = reference, 0 = not)
    
    Returns
    -------
    ref_mean: float or None
        Mean intensity of pixels in reference region, None if no pixels in mask
    ref_std: float or None
        Standard deviation of intensity in reference region, None if no pixels in mask
    ref_pixels: int
        Number of pixels in reference region, 0 if mask is empty
    '''
    ref_intensities = lge_image[ref_mask > 0]
    
    if len(ref_intensities) == 0:
        return None, None, 0
    
    return np.mean(ref_intensities), np.std(ref_intensities), len(ref_intensities)

def detect_scar_with_stats(lge_image, myo_mask, ref_mean, ref_std, method='fwhm', n_sd=5):
    '''
    Detect scar using provided threshold based method and reference statistics.
    
    Parameters
    ----------
    lge_image: numpy.ndarray, shape (Y, X), dtype float32
        Late gadolinium enhancement image
    myo_mask: numpy.ndarray, shape (Y, X), dtype uint8
        Binary mask of myocardium (search space for scar)
    ref_mean: float
        Mean intensity of reference (normal) myocardium
    ref_std: float
        Standard deviation of reference myocardium
    method: str, default='fwhm'
        Threshold calculation method, 'fwhm': Full Width Half Maximum or 'nsd': n standard deviations
    n_sd: float, default=5
        Number of standard deviations above mean, only used if method='nsd'
    
    Returns
    -------
    scar_mask: numpy.ndarray, shape (Y, X), dtype bool
        Binary mask where, True = pixel is scar and False = pixel is not scar
    threshold: float
        Intensity threshold used for detection
    scar_pixels: int
        Number of pixels detected as scar
    scar_percentage: float
        Percentage of myocardium that is scar
    '''
    
    # Calculate threshold
    if method == 'fwhm':
        myo_intensities = lge_image[myo_mask > 0]
        if len(myo_intensities) > 0:
            max_intensity = np.max(myo_intensities)
            threshold = (max_intensity + ref_mean) / 2.0
        else:
            threshold = ref_mean + 5 * ref_std
    else:
        threshold = ref_mean + n_sd * ref_std
    
    # Detect scar
    scar_mask = (myo_mask > 0) & (lge_image >= threshold)
    
    # Calculate stats
    scar_pixels = np.sum(scar_mask)
    myo_pixels = np.sum(myo_mask)
    scar_percentage = 100 * scar_pixels / myo_pixels if myo_pixels > 0 else 0
    
    return scar_mask, threshold, scar_pixels, scar_percentage

def process_with_reference_fallback(
    lge_dicom_dir,
    pickle_dir,
    output_masks_dir,
    output_images_dir,
    output_viz_dir,
    method='fwhm',
    n_sd=5,
    min_scar_size=5,
    fallback_method='average'  # 'average', 'nearest', or 'auto'
):
    '''
    Main processing function - handles all slices with fallback strategy
        - Two-pass algorithm:
        PASS 1: Collect reference statistics from slices that have them
        PASS 2: Process all slices, using fallback for those without reference
        - Saves scar masks, visualizations, LGE images, and detailed results
        - Tracks which slices used own reference vs fallback
    
    Parameters
    ----------
    lge_dicom_dir: str
        Path to directory containing DICOM subdirectories
    pickle_dir: str
        Path to directory containing pickle files from CVI42 workspace
    output_masks_dir: str
        Path where scar masks will be saved (PNG files) (85=myocardium, 255=scar)
    output_images_dir: str
        Path where LGE images will be saved as PNG files (normalized to 0-255)
    output_viz_dir: str
        Path where visualizations will be saved (PNG files)
    method: str, default='fwhm'
        Scar detection method, 'fwhm': Full Width Half Maximum or 'nsd': n standard deviations
    n_sd: float, default=5
        Number of standard deviations for 'nsd' method
    min_scar_size: int, default=5
        Minimum connected component size in pixels
    fallback_method: str, default='average'
        Strategy for slices without saReferenceMyoContour:
        - 'average': Use mean of all reference statistics
        - 'nearest': Use reference from nearest slice
        - 'auto': Use automatic detection (darkest 40%)
    
    Returns
    -------
    stats_all : dict
        Overall processing statistics
    all_results : list of dict
        Per-slice results
    '''
    os.makedirs(output_masks_dir, exist_ok=True)
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_viz_dir, exist_ok=True)
    
    logger.info(f"\n{'='*80}")
    logger.info(f"SCAR DETECTION WITH REFERENCE FALLBACK")
    logger.info(f"Method: {method.upper()}")
    if method == 'nsd':
        logger.info(f"n-SD: {n_sd}")
    logger.info(f"Fallback strategy: {fallback_method.upper()}")
    logger.info(f"{'='*80}\n")
    
    # Get DICOM subdirectories
    dicom_subdirs = [d for d in os.listdir(lge_dicom_dir) 
                     if os.path.isdir(os.path.join(lge_dicom_dir, d))]
    
    # PASS 1: Collect reference statistics from slices that have them
    logger.info("PASS 1: Collecting reference statistics from slices with saReferenceMyoContour...")
    logger.info("-" * 80)
    
    reference_database = []  # Store reference stats from each slice
    slice_info = []  # Store info about all slices
    global_slice_idx = 0  # Global enumeration across all subdirectories
    
    for subdir in dicom_subdirs:
        subdir_path = os.path.join(lge_dicom_dir, subdir)
        dicom_files = sorted([f for f in os.listdir(subdir_path) 
                             if f.lower().endswith('.dcm')])
        
        for idx, dicom_file in enumerate(dicom_files):
            dicom_path = os.path.join(subdir_path, dicom_file)
            
            try:
                ds = pydicom.dcmread(dicom_path)
                uid = ds.SOPInstanceUID
                pickle_filename = f"{uid}.pickle"
                pickle_path = os.path.join(pickle_dir, pickle_filename)
                
                if not os.path.exists(pickle_path):
                    continue
                
                lge_image = ds.pixel_array.astype(np.float32)
                X, Y = ds.Columns, ds.Rows
                contours = pd.read_pickle(pickle_path)
                
                if 'saepicardialContour' not in contours or 'saendocardialContour' not in contours:
                    continue
                
                myo_mask = get_myocardial_mask(contours, Y, X)
                if np.sum(myo_mask) == 0:
                    continue
                
                # Check for reference contour
                ref_mask, has_reference = get_reference_myocardium_mask(contours, Y, X)
                
                # Check for exclude enhancement area contour
                exclude_mask, has_exclude = get_exclude_enhancement_mask(contours, Y, X)
                
                slice_data = {
                    'filename': dicom_file,
                    'dicom_path': dicom_path,
                    'pickle_path': pickle_path,
                    'slice_index': global_slice_idx,
                    'subdir': subdir,
                    'has_reference': has_reference,
                    'has_exclude': has_exclude,
                    'lge_image': lge_image,
                    'myo_mask': myo_mask,
                    'ref_mask': ref_mask if has_reference else None,
                    'exclude_mask': exclude_mask if has_exclude else None,
                    'X': X,
                    'Y': Y
                }
                
                if has_reference and np.sum(ref_mask) > 0:
                    # Calculate reference statistics
                    ref_mean, ref_std, ref_pixels = calculate_reference_stats_from_mask(
                        lge_image, ref_mask
                    )
                    
                    if ref_mean is not None:
                        reference_database.append({
                            'slice_index': global_slice_idx,
                            'filename': dicom_file,
                            'subdir': subdir,
                            'ref_mean': ref_mean,
                            'ref_std': ref_std,
                            'ref_pixels': ref_pixels
                        })
                        
                        slice_data['ref_mean'] = ref_mean
                        slice_data['ref_std'] = ref_std
                        slice_data['ref_pixels'] = ref_pixels
                        
                        logger.info(f"   {dicom_file}: ref_mean={ref_mean:.1f}, ref_std={ref_std:.1f}")
                
                slice_info.append(slice_data)
                global_slice_idx += 1
                
            except Exception as e:
                logger.info(f"  ERROR: {dicom_file}: {e}")
                global_slice_idx += 1
    
    # Calculate fallback statistics
    logger.info(f"\n{'-'*80}")
    logger.info(f"Found {len(reference_database)} slices with reference ROI")
    logger.info(f"Found {len(slice_info)} total slices to process")
    logger.info(f"Slices needing fallback: {len(slice_info) - len(reference_database)}")
    
    if len(reference_database) == 0:
        logger.info("\n ERROR: No slices have saReferenceMyoContour!")
        logger.info("Cannot use fallback method. Consider using automatic detection for all slices.")
        return None, None
    
    # Calculate average reference statistics
    avg_ref_mean = np.mean([r['ref_mean'] for r in reference_database])
    avg_ref_std = np.mean([r['ref_std'] for r in reference_database])
    
    logger.info(f"\nAverage reference statistics (from {len(reference_database)} slices):")
    logger.info(f"  Mean: {avg_ref_mean:.2f}")
    logger.info(f"  Std:  {avg_ref_std:.2f}")
    
    # PASS 2: Process all slices, using fallback for those without reference
    logger.info(f"\n{'='*80}")
    logger.info("PASS 2: Processing all slices with scar detection...")
    logger.info(f"{'='*80}\n")
    
    stats_all = {
        'total_slices': len(slice_info),
        'slices_with_own_reference': len(reference_database),
        'slices_with_fallback': 0,
        'slices_with_scar': 0,
        'total_scar_pixels': 0,
        'scar_percentages': []
    }
    
    all_results = []
    
    for slice_data in slice_info:
        filename = slice_data['filename']
        lge_image = slice_data['lge_image']
        myo_mask = slice_data['myo_mask']
        has_reference = slice_data['has_reference']
        
        try:
            # Determine which reference statistics to use
            if has_reference and 'ref_mean' in slice_data:
                # Use this slice's own reference
                ref_mean = slice_data['ref_mean']
                ref_std = slice_data['ref_std']
                ref_pixels = slice_data['ref_pixels']
                ref_source = 'own'
                
            else:
                # Use fallback
                stats_all['slices_with_fallback'] += 1
                
                if fallback_method == 'average':
                    # Use average from all slices with reference
                    ref_mean = avg_ref_mean
                    ref_std = avg_ref_std
                    ref_pixels = int(np.mean([r['ref_pixels'] for r in reference_database]))
                    ref_source = 'average'
                    
                elif fallback_method == 'nearest':
                    # Find nearest slice with reference (by global index)
                    idx = slice_data['slice_index']
                    distances = [abs(r['slice_index'] - idx) for r in reference_database]
                    nearest_idx = np.argmin(distances)
                    nearest_ref = reference_database[nearest_idx]
                    
                    ref_mean = nearest_ref['ref_mean']
                    ref_std = nearest_ref['ref_std']
                    ref_pixels = nearest_ref['ref_pixels']
                    ref_source = f"nearest ({nearest_ref['subdir']}, position {nearest_ref['slice_index']})"
                    
                elif fallback_method == 'auto':
                    # Use automatic detection
                    ref_mean, ref_std = auto_detect_reference(lge_image, myo_mask)
                    if ref_mean is None:
                        logger.info(f"  ⊘ {filename} - automatic detection failed")
                        continue
                    ref_pixels = int(0.4 * np.sum(myo_mask))
                    ref_source = 'auto (darkest 40%)'
            
            # Detect scar using reference statistics
            scar_mask, threshold, scar_pixels, scar_percentage = detect_scar_with_stats(
                lge_image, myo_mask, ref_mean, ref_std, method, n_sd
            )
            
            # Remove small regions
            from skimage import measure
            labeled = measure.label(scar_mask)
            scar_mask_cleaned = np.zeros_like(scar_mask)
            for region in measure.regionprops(labeled):
                if region.area >= min_scar_size:
                    scar_mask_cleaned[labeled == region.label] = True
            
            # Apply exclusion mask if present
            excluded_pixels = 0
            if slice_data['has_exclude'] and slice_data['exclude_mask'] is not None:
                exclude_mask = slice_data['exclude_mask']
                excluded_pixels = np.sum(scar_mask_cleaned & (exclude_mask > 0))
                scar_mask_cleaned = scar_mask_cleaned & (exclude_mask == 0)
            
            scar_pixels_cleaned = np.sum(scar_mask_cleaned)
            scar_pct_cleaned = 100 * scar_pixels_cleaned / np.sum(myo_mask)
            
            # Update stats
            if scar_pixels_cleaned > 0:
                stats_all['slices_with_scar'] += 1
                stats_all['total_scar_pixels'] += scar_pixels_cleaned
                stats_all['scar_percentages'].append(scar_pct_cleaned)
            
            # Log
            logger.info(f"\n  {filename}")
            logger.info(f"    Reference source: {ref_source}")
            logger.info(f"    Reference: mean={ref_mean:.1f}, std={ref_std:.1f}")
            logger.info(f"    Threshold: {threshold:.1f}")
            if excluded_pixels > 0:
                logger.info(f"    Excluded (false positives): {excluded_pixels} pixels")
            logger.info(f"    Scar: {scar_pixels_cleaned} pixels ({scar_pct_cleaned:.1f}%)")
            
            if scar_pixels_cleaned > 0:
                logger.info(f"    ★★★ SCAR DETECTED ★★★")
            
            # Save masks (only two labels: myocardium and scar)
            Y, X = slice_data['Y'], slice_data['X']
            output_mask = np.zeros((Y, X), dtype=np.uint8)
            output_mask[myo_mask > 0] = 85  # Myocardium
            output_mask[scar_mask_cleaned] = 255  # Scar (overwrites myocardium where scar exists)
            
            output_name = filename.replace('.dcm', '.png')
            mask_path = os.path.join(output_masks_dir, output_name)
            io.imsave(mask_path, output_mask)
            
            # Save LGE image (normalized to 0-255)
            lge_normalized = ((lge_image - np.min(lge_image)) / 
                             (np.max(lge_image) - np.min(lge_image) + 1e-8) * 255).astype(np.uint8)
            image_path = os.path.join(output_images_dir, output_name)
            io.imsave(image_path, lge_normalized)
            
            # Save visualization
            create_viz_with_fallback(
                lge_image, myo_mask, 
                slice_data['ref_mask'] if has_reference else None,
                scar_mask_cleaned, 
                method, n_sd,
                ref_mean, ref_std, threshold,
                scar_pct_cleaned, ref_source,
                output_viz_dir, output_name,
                exclude_mask=slice_data['exclude_mask'] if slice_data['has_exclude'] else None
            )
            
            # Store results
            result = {
                'filename': filename,
                'has_own_reference': has_reference,
                'has_exclude_area': slice_data['has_exclude'],
                'excluded_false_positives': int(excluded_pixels),
                'reference_source': ref_source,
                'ref_mean': float(ref_mean),
                'ref_std': float(ref_std),
                'threshold': float(threshold),
                'method': method if method == 'fwhm' else f'{n_sd}-SD',
                'myo_pixels': int(np.sum(myo_mask)),
                'scar_pixels': int(scar_pixels_cleaned),
                'scar_percentage': float(scar_pct_cleaned)
            }
            all_results.append(result)
            
        except Exception as e:
            logger.info(f"  ERROR: {filename}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print summary
    print_summary_with_fallback(stats_all, all_results, output_masks_dir)
    
    # Save CSV
    if all_results:
        results_df = pd.DataFrame(all_results)
        csv_path = os.path.join(os.path.dirname(output_masks_dir), 
                                f'scar_detection_results_fallback_{fallback_method}.csv')
        results_df.to_csv(csv_path, index=False)
        logger.info(f"\n Saved results to: {csv_path}")
    
    return stats_all, all_results

def create_viz_with_fallback(lge_image, myo_mask, ref_mask, scar_mask,
                             scar_thres_method, n_sd,
                             ref_mean, ref_std, threshold, scar_pct,
                             ref_source, output_dir, filename, exclude_mask=None):
    '''
    Create scar visualization with reference source and exclusion areas
    
    Parameters
    ----------
    lge_image: numpy.ndarray, shape (Y, X)
        Late gadolinium enhancement image
    myo_mask: numpy.ndarray, shape (Y, X)
        Binary mask of myocardium
    ref_mask: numpy.ndarray, shape (Y, X) or None
        Binary mask of reference region, None if slice had no own reference
    scar_mask : numpy.ndarray, shape (Y, X)
        Binary mask of detected scar (after exclusions applied)
    ref_mean : float
        Reference mean intensity used
    ref_std : float
        Reference std deviation used
    threshold : float
        Threshold used for scar detection
    scar_pct : float
        Scar percentage detected
    ref_source : str
        Where reference came from:
        - 'own': This slice's saReferenceMyoContour
        - 'average': Average from other slices
        - 'nearest (slice N)': From slice N
        - 'auto (darkest 40%)': Automatic detection
    output_dir : str
        Directory to save visualization
    filename : str
        Filename for saved visualization (e.g., 'slice01.png')
    exclude_mask : numpy.ndarray, shape (Y, X) or None
        Binary mask of regions excluded from scar (false positives), None if not present
    
    Returns
    -------
    None 
    '''
    if scar_thres_method=='nsd':
        scar_thres_method_label = f'{n_sd}SD'
    
    elif scar_thres_method=='fwhm':
        scar_thres_method_label = 'FWHM'
            
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # LGE + contours
    axes[0].imshow(lge_image, cmap='gray')
    axes[0].contour(myo_mask, colors='green', linewidths=2)
    if ref_mask is not None:
        axes[0].contour(ref_mask, colors='blue', linewidths=2)
    if exclude_mask is not None:
        axes[0].contour(exclude_mask, colors='orange', linewidths=2)
    axes[0].set_title('Green: Myo,\nBlue: Reference,\nOrange: Excluded')
    axes[0].axis('off')
    
    # Reference info
    axes[1].imshow(lge_image, cmap='gray')
    if ref_mask is not None:
        ref_overlay = np.zeros((*lge_image.shape, 4))
        ref_overlay[ref_mask > 0] = [0, 0, 1, 0.6]
        axes[1].imshow(ref_overlay)
    axes[1].set_title(
        f'Reference: {ref_source}\n'
        #f'Mean={ref_mean:.1f}, SD={ref_std:.1f}'
    )
    axes[1].axis('off')
    
    # Scar detection
    axes[2].imshow(lge_image, cmap='gray')
    scar_overlay = np.zeros((*lge_image.shape, 4))
    scar_overlay[myo_mask > 0] = [0, 1, 0, 0.2]
    scar_overlay[scar_mask] = [1, 0, 0, 0.8]
    if exclude_mask is not None and np.sum(exclude_mask) > 0:
        scar_overlay[exclude_mask > 0] = [1, 0.5, 0, 0.6]  # Orange for excluded areas
    axes[2].imshow(scar_overlay)
    axes[2].set_title(f'Scar Detection: {scar_thres_method_label}\n(Red: Scar, Orange: Excluded)') #\n{scar_pct:.1f}% of myocardium
    axes[2].axis('off')
    
    # Stats text at bottom
    stats_text = (
        f'DETECTION INFO | Reference: {ref_source} | '
        #f'Mean={ref_mean:.2f}, SD={ref_std:.2f} | '
        #f'Threshold={threshold:.2f} | '
        f'Scar: {scar_pct:.2f}% of myo'
    )
    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=10, family='monospace')
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    viz_path = os.path.join(output_dir, filename)
    plt.savefig(viz_path, dpi=100, bbox_inches='tight')
    plt.close()

def print_summary_with_fallback(stats_all, all_results, output_dir):
    '''
    Print summary with fallback information and exclusion statistics
    
    Parameters
    ----------
    stats_all: dict
        Overall statistics from processing
    all_results: list of dict
        Per-slice results
    output_dir: str
        Directory where outputs were saved
    
    Returns
    -------
    None 
    '''
    logger.info("\n" + "="*80)
    logger.info("PROCESSING SUMMARY")
    logger.info("="*80)
    logger.info(f"Total slices processed: {stats_all['total_slices']}")
    logger.info(f"Slices with own reference: {stats_all['slices_with_own_reference']}")
    logger.info(f"Slices using fallback: {stats_all['slices_with_fallback']}")
    logger.info(f"Slices with SCAR: {stats_all['slices_with_scar']}")
    logger.info(f"Total scar pixels: {stats_all['total_scar_pixels']}")
    
    if stats_all['scar_percentages']:
        logger.info(f"\nScar burden statistics:")
        logger.info(f"  Mean: {np.mean(stats_all['scar_percentages']):.2f}%")
        logger.info(f"  Median: {np.median(stats_all['scar_percentages']):.2f}%")
        logger.info(f"  Range: [{np.min(stats_all['scar_percentages']):.2f}%, {np.max(stats_all['scar_percentages']):.2f}%]")
    
    # Breakdown by reference source
    if all_results:
        logger.info(f"\nBreakdown by reference source:")
        sources = [r['reference_source'] for r in all_results]
        for source in set(sources):
            count = sources.count(source)
            with_scar = sum(1 for r in all_results if r['reference_source'] == source and r['scar_pixels'] > 0)
            logger.info(f"  {source}: {count} slices ({with_scar} with scar)")
    
    # Exclusion statistics
    if all_results:
        slices_with_exclude = sum(1 for r in all_results if r.get('has_exclude_area', False))
        total_excluded = sum(r.get('excluded_false_positives', 0) for r in all_results)
        logger.info(f"\nExclusion (false positive removal) statistics:")
        logger.info(f"  Slices with exclude area: {slices_with_exclude}")
        logger.info(f"  Total excluded pixels: {total_excluded}")
        if slices_with_exclude > 0:
            avg_excluded = total_excluded / slices_with_exclude
            logger.info(f"  Average excluded per slice: {avg_excluded:.1f} pixels")
    
    logger.info(f"\n Outputs saved to: {output_dir}")


def _resolve_pickle_dir(subj):
    """Script 1 writes pickles under <pickle_root>/<cvi42wsx-filename>/.
    If a single subdir exists, use it; otherwise use pickle_dir itself."""
    root = subj.paths.pickle_dir
    if root.is_dir():
        subdirs = [p for p in root.iterdir() if p.is_dir()]
        if len(subdirs) == 1:
            return subdirs[0]
    return root


def main(subj, params):
    pickle_dir = _resolve_pickle_dir(subj)
    stats, results = process_with_reference_fallback(
        lge_dicom_dir=str(subj.paths.dicom_dir),
        pickle_dir=str(pickle_dir),
        output_masks_dir=str(subj.paths.output_masks_dir),
        output_images_dir=str(subj.paths.output_images_dir),
        output_viz_dir=str(subj.paths.output_viz_dir),
        method=params.method,
        n_sd=params.n_sd,
        min_scar_size=params.min_scar_size,
        fallback_method=params.fallback_method,
    )
    return stats, results


if __name__ == "__main__":
    parser = build_arg_parser(
        "Detect scar from LGE DICOMs using CVI42 contours with fallback."
    )
    parser.add_argument(
        "--method",
        choices=("nsd", "fwhm"),
        default=None,
        help="Thresholding method (overrides config).",
    )
    parser.add_argument(
        "--n-sd",
        type=float,
        default=None,
        help="Number of SDs above reference myo mean (nsd method).",
    )
    parser.add_argument(
        "--min-scar-size",
        type=int,
        default=None,
        help="Minimum connected-component size to keep (pixels).",
    )
    parser.add_argument(
        "--fallback-method",
        choices=("average", "nearest", "auto"),
        default=None,
        help="Strategy when saReferenceMyoContour is missing on a slice.",
    )
    args = parser.parse_args()
    main(subject_from_args(args), detection_params_from_args(args))
