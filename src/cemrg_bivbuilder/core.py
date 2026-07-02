"""Stateless logic lives here. Orchestrators in scripts/ inject dependencies."""

from pathlib import Path

import numpy as np
import nibabel as nib

def flip_content(img: "nib.Nifti1Image", axis: int = 2) -> "nib.Nifti1Image":
    # asanyarray(dataobj) keeps the on-disk dtype (get_fdata would cast to float64).
    data = np.asanyarray(img.dataobj)
    if axis < 0 or axis >= data.ndim:
        raise ValueError(f"axis {axis} out of range for array shape {data.shape}")
    flipped = np.flip(data, axis=axis)
    # Same affine + header on purpose: content moves, geometry stays.
    return nib.Nifti1Image(flipped, img.affine, img.header)