#!/usr/bin/env python3
# -*-coding:utf-8 -*-

'''
Saves contour image and masks (.png) as nifti files
'''

## Imports
import logging
import glob
import SimpleITK as sitk
from typing import List
from pathlib import Path

from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("SaveNifti")

from cemrg_bivbuilder.config import build_arg_parser, subject_from_args

__author__  = 'Shambhavi Malik'
__date__    = '2025/02/11 14:40:23'
__version__ = '1.0'
__email__   = 's.malik23@imperial.ac.uk'


def save_nifti(path_to_png: str,
               png_type: str,
               reorder: list = [],
               save_as_series: bool = False,) -> None:
    '''
    Saves .png files as .nii.gz files
    
    Parameters
    ----------
    path_to_png : str
        Path to .png files/folder containing .png files
    png_type : str
        Type of .png files, either 'volume' or 'segmentation'
    reorder : list, optional
        Order in which to reorder slices, by default []
    save_as_series : bool, optional
        Save all .pngs as a single nifti series, by default False
        
    Returns
    -------
    None
    '''
    
    if save_as_series:
        pngs = []
        for f in glob.glob(path_to_png + '/*.png'):
            pngs.append(f)
        logger.info(f'Default order: {pngs}')
        if reorder:
            pngs_reordered = []
            # pngs = [pngs[i-1] for i in reorder]
            for i in reorder:
                if i < 10:
                    to_check = 'img000' + str(i)
                else:
                    to_check = 'img00' + str(i)
                for png in pngs:
                    if to_check in png:
                        pngs_reordered.append(png)
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(pngs_reordered)
        img = reader.Execute()
        sitk.WriteImage(img, f'{png_type}.nii.gz')
        logger.info(f"Saved {png_type}.nii.gz with {len(pngs_reordered)} slices.")
        
    else:
        for f in glob.glob(path_to_png + '/*.png'):
            img = sitk.ReadImage(f)
            sitk.WriteImage(img, f.replace('.png', '.nii.gz'))
            
    return

def save_subject_nifti(subj, png_type: str, reorder: List[int] = [], save_as_series: bool = False) -> None:

    path_to_png = str(subj.paths.output_images_dir) if png_type == 'volume' else str(subj.paths.output_masks_dir)
    if save_as_series:
        pngs: List[Path] = []
        for f in glob.glob(path_to_png + '/*.png'):
            pngs.append(Path(f))
        logger.info(f'Default order: {path_to_png}')
        for ix, png in enumerate(pngs):
            logger.info(f'\t[{ix+1}.] {png.name}')
        
        if reorder:
            pngs_reordered:List[Path] = []
            # pngs = [pngs[i-1] for i in reorder]
            for i in reorder:
                if i < 10:
                    to_check = 'img000' + str(i)
                else:
                    to_check = 'img00' + str(i)
                for png in pngs:
                    if to_check in png.name:
                        pngs_reordered.append(png)
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(pngs_reordered)
        img = reader.Execute()
        sitk.WriteImage(img, subj.paths.output_dir / f'{png_type}.nii.gz')
        logger.info(f"Saved {png_type}.nii.gz with {len(pngs_reordered)} slices.")
        
    else:
        for f in glob.glob(path_to_png + '/*.png'):
            img = sitk.ReadImage(f)
            sitk.WriteImage(img, f.replace('.png', '.nii.gz'))



def main(subj, order):
    save_as_series = True
    save_subject_nifti(subj, 'volume', list(order), save_as_series)
    save_subject_nifti(subj, 'segmentation', list(order), save_as_series)
    logger.info('Nifti files saved successfully!')


if __name__ == '__main__':
    parser = build_arg_parser(
        "Convert PNG image/mask stacks to NIfTI series."
    )
    parser.add_argument(
        "--reorder-stack",
        nargs="+",
        type=int,
        default=None,
        help="1-based slice order for assembling the PNG stack into a "
             "NIfTI series. Overrides reorder_stack from config.yaml.",
    )
    args = parser.parse_args()
    subj = subject_from_args(args)
    order = args.reorder_stack if args.reorder_stack else subj.reorder_stack
    if not order:
        raise ValueError(
            "reorder_stack is not set in config.yaml and --reorder-stack "
            "was not passed. Script 3 needs an explicit slice order; see "
            ".claude/legacy_fixed.md S3.3 for context."
        )
    main(subj, order)
