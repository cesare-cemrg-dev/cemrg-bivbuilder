#!/usr/bin/env python3
# -*-coding:utf-8 -*-

'''
Saves contour image and masks (.png) as nifti files
'''

## Imports
import glob
import SimpleITK as sitk

from config import build_arg_parser, subject_from_args

__author__  = 'Shambhavi Malik'
__date__    = '2025/02/11 14:40:23'
__version__ = '1.0'
__email__   = 's.malik23@imperial.ac.uk'


def save_nifti(path_to_png: str,
               png_type: str,
               reorder: list = [],
               save_as_series: bool = False,):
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
        print('Default order:', pngs)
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
        
    else:
        for f in glob.glob(path_to_png + '/*.png'):
            img = sitk.ReadImage(f)
            sitk.WriteImage(img, f.replace('.png', '.nii.gz'))
            
    return


def main(subj):
    path_to_images = str(subj.images_dir)
    path_to_masks = str(subj.masks_dir)

    save_as_series = True
    order = [2, 9, 3, 10, 4, 11, 5, 12]

    save_nifti(path_to_images, 'volume', order, save_as_series)
    save_nifti(path_to_masks, 'segmentation', order, save_as_series)
    print('Nifti files saved successfully!')


if __name__ == '__main__':
    parser = build_arg_parser(
        "Convert PNG image/mask stacks to NIfTI series."
    )
    main(subject_from_args(parser.parse_args()))
