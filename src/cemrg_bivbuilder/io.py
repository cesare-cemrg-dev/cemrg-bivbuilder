from pathlib import Path

import numpy as np
import nibabel as nib

def load_nib_image(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI image from disk, expanding ``~`` and resolving relative paths."""
    return nib.load(Path(path).expanduser().resolve())

def save_nib_image(img: nib.Nifti1Image, path: Path, force: bool = False) -> None:
    """Save a NIfTI image to disk, expanding ``~`` and resolving relative paths."""
    path = Path(path).expanduser().resolve()
    if path.exists() and not force:
        raise FileExistsError(f"File already exists: {path}. Stopping to avoid overwriting. Use force=True to overwrite.")
    nib.save(img, path)