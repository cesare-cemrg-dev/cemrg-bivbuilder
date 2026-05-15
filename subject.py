"""Subject: per-patient path contract for the scar pipeline.

Pure data. No file I/O, no parsing. Constructable for non-existent
patients; consuming code is responsible for failing loudly if a
referenced path is missing on disk.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Subject:
    patient_id: str
    data_root: Path
    mesh_root: Path
    carp_install_dir: Path

    cvi42wsx_dirname: str = "cvi42wsx"
    dicom_dirname: str = "dicom"
    pickle_dirname: str = "SAX_data_AA"
    output_dirname: str = "output_nearest"
    mesh_name: str = "torso_tet"
    scar_nifti_name: str = "scar_registered_apex_aware.nii.gz"

    @property
    def subject_dir(self) -> Path:
        return self.data_root / self.patient_id

    @property
    def cvi42wsx_dir(self) -> Path:
        return self.subject_dir / self.cvi42wsx_dirname

    @property
    def dicom_dir(self) -> Path:
        return self.subject_dir / self.dicom_dirname

    @property
    def pickle_dir(self) -> Path:
        return self.subject_dir / self.pickle_dirname

    @property
    def output_dir(self) -> Path:
        return self.subject_dir / self.output_dirname

    @property
    def images_dir(self) -> Path:
        return self.output_dir / "images"

    @property
    def masks_dir(self) -> Path:
        return self.output_dir / "masks"

    @property
    def viz_dir(self) -> Path:
        return self.output_dir / "visualizations"

    @property
    def scar_nifti(self) -> Path:
        return self.output_dir / self.scar_nifti_name

    @property
    def mesh_dir(self) -> Path:
        return self.mesh_root / self.patient_id / "mesh"

    @property
    def meshtool_bin(self) -> Path:
        return self.carp_install_dir / "meshtool" / "meshtool"


@dataclass(frozen=True)
class DetectionParams:
    method: str = "nsd"            # "nsd" | "fwhm"
    n_sd: float = 3.0
    min_scar_size: int = 5
    fallback_method: str = "nearest"
