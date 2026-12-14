"""Subject: per-patient path contract for the scar pipeline.

Two frozen dataclasses:

- ``SubjectPaths`` is the typed bundle of every per-subject artefact path
  the pipeline reads or writes.  No I/O, no parsing.
- ``Subject`` carries the constructor inputs, computes a ``SubjectPaths``
  in ``__post_init__``, and exposes it as ``subj.paths``.

Helpers ``create_workspace`` and ``to_json`` are module-level functions
(not methods) so the contract itself stays pure.

Constructor coupling note
-------------------------
``data_root`` is the per-subject root; meshes live under
``<data_root>/<patient_id>/<mesh_subdir>/`` alongside every other
per-subject artefact.  ``meshtool_dir`` / ``carp_install_dir`` are
*system / runner* config; both optional and kept on ``Subject`` for now so
the legacy scripts keep working, but they should move to a runner-config
dataclass when the suite refactor (S2/S3 in ``.claude/pycermg_plan.html``)
lands.  The one genuinely runner-side accessor (``meshtool_bin``) lives on
``Subject`` itself, not inside ``SubjectPaths`` -- that's the seam to delete
when the runners take over.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


def nii_stem(path: Path) -> str:
    """Filename without its NIfTI extension (``Path.stem`` leaves ``.nii``).

    ``Path("a_lge.nii.gz").stem`` is ``"a_lge.nii"``, so deriving a sibling
    name from it yields ``a_lge.nii_masked.nii.gz``. Everything that names a
    file after an existing NIfTI goes through here instead.
    """
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


# --------------------------------------------------------------------- #
# Per-subject data paths                                                 #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class SubjectPaths:
    """The strict per-subject file contract.

    Every path the five scripts read or write, resolved against the roots
    and layout overrides supplied to ``Subject``.  No system config here
    (no ``meshtool_bin``, no CARP install).
    """

    # Identity and roots
    patient_id: str
    root: Path                         # data_root, parent of all subjects
    subject_dir: Path                  # <root>/<patient_id>/
    config_file: Path                  # config.yaml that built this subject (provenance)
    config_dir: Path                   # project-level: <root>/config/  (labels.yaml home)

    # 01 Inputs
    dicom_dir: Path                    # <subject_dir>/<dicom_dirname>/
    contours_dir: Path                 # <subject_dir>/<cvi42wsx_dirname>/  (CVI42 workspace)

    # 06 anatomy segmentation + refinement (script 6)
    anatomy_dir: Path                  # <subject_dir>/<anatomy_dirname>/
    anatomy_config_dir: Path           # <config_dir>/<anatomy_config_dirname>/
    cine_sax: Path                     # <anatomy_dir>/<cine_sax_name>   (user-dropped)
    cine_lax2: Path                    # <anatomy_dir>/<cine_lax2_name>  (user-dropped)
    cine_lax4: Path                    # <anatomy_dir>/<cine_lax4_name>  (user-dropped)
    seg_whole_heart: Path              # <anatomy_dir>/<id>_whole_heart_segmentation.nii.gz
    seg_whole_heart_label4_handled: Path  # <anatomy_dir>/<id>_whole_heart_label4_handled.nii.gz
    seg_anatomy_refined: Path          # <anatomy_dir>/<id>_anatomy_refined.nii.gz  (refine output; coarse mesh source)
    seg_anatomy_smooth: Path           # <anatomy_dir>/<id>_anatomy_smooth.nrrd  (segsmooth output — NRRD only; preferred mesh source)
    # segsmooth's input, and the only surviving record of the rotation it drops.
    # Declared (not just written in passing) because the frame recovery reads it
    # back: nothing else on disk still knows how the mesh relates to the image.
    seg_anatomy_resampled: Path        # <anatomy_dir>/<id>_anatomy_resampled.nrrd  (segsmooth input)
    # The geometry captured either side of segsmooth, so recovery never depends
    # on an intermediate file surviving.
    anatomy_frame_sidecar: Path        # <anatomy_dir>/<id>_anatomy_frame.json
    # meshtools3d input. One .inr per possible mesh source, so the filename
    # keeps saying which segmentation it came from. Which of the two is used is
    # an I/O question (does the smooth output exist?) and so is decided in
    # ``pipeline.anatomy``, not here -- SubjectPaths never touches the disk.
    seg_anatomy_refined_inr: Path      # <anatomy_dir>/<id>_anatomy_refined.inr
    seg_anatomy_smooth_inr: Path       # <anatomy_dir>/<id>_anatomy_smooth.inr
    # CardioForm source-label registry (LabelMapper's source side). Two scopes:
    # the project default, and a per-subject override for when CardioForm emits
    # different integers for this subject (missing labels, or swapped ones).
    anatomy_labels_project: Path       # <anatomy_config_dir>/anatomy_labels.yaml
    anatomy_labels_subject: Path       # <subject_dir>/anatomy_labels.yaml  (override)

    # 07 LGE scar segmentation (scar segment / VentriScar)
    # Deliberately NOT under <output_dirname> ("output_nearest"): that folder is
    # named for the PNG nearest-neighbour round-trip and holds the files with the
    # known (1,1,1) spacing bug. The LGE volume is the *fixed reference* for a
    # later co-registration, so it must keep its native grid, and a file sitting
    # here must be readable as "native spacing, trustworthy geometry".
    lge_dir: Path                      # <subject_dir>/<lge_dirname>/  (user-dropped)
    lge_volume: Path                   # <lge_dir>/<id>_lge.nii.gz      (co-reg reference)
    lge_scar_seg: Path                 # <lge_dir>/<id>_lge_seg.nii.gz  (VentriScar output)
    lge_config_dir: Path               # <config_dir>/<lge_config_dirname>/
    lge_models_manifest: Path          # <lge_config_dir>/lge_models.yaml  (AssetManager)

    # 07b LGE masked to myocardium + scar (``scar mask`` — cardioscar's input
    # prep). Derived from lge_volume / lge_scar_seg rather than given templates
    # of their own, so they follow whatever those two are configured to be.
    #
    # These three are in the SAME frame as whatever ``mask`` was fed, which is
    # the flipped copy when ``flip_lge`` is set. Nothing in the filename says
    # so — exactly as with ``lge_scar_seg``. The record is ``scar_mask_sidecar``,
    # and ``mask`` re-runs itself when that sidecar disagrees with the flag.
    lge_myomask: Path                  # <lge_dir>/<id>_lge_myomask.nii.gz
    lge_masked: Path                   # <lge_dir>/<id>_lge_masked.nii.gz
    lge_seg_masked: Path               # <lge_dir>/<id>_lge_seg_masked.nii.gz

    # 09-12 cardioscar arm (scar align / prepare / train / apply / zero).
    # <subject>/scar/ carries TWO arms per subject (lge + seg), so the per-arm
    # artefacts are built by ``pipeline.cardioscar.training_npz(subj, arm)`` and
    # its siblings rather than by eight fields whose names encode the arm.
    scar_dir: Path                     # <subject_dir>/<scar_dirname>/
    scar_align_sidecar: Path           # <scar_dir>/<id>_scar_align.json
    scar_mask_sidecar: Path            # <scar_dir>/<id>_scar_mask.json
    scar_run_sidecar: Path             # <scar_dir>/<id>_scar_run.json  (provenance)

    # 01 Output (script 1)
    pickle_dir: Path                   # <subject_dir>/SAX_data_AA/<wsx-name>/<UID>.pickle

    # 02 output_nearest layout (scripts 2 + 3 + 4 share)
    output_dir: Path
    output_images_dir: Path            # <output_dir>/images
    output_masks_dir: Path             # <output_dir>/masks
    output_viz_dir: Path               # <output_dir>/visualizations

    # 03 outputs (script 3)
    volume_nifti: Path                 # <output_dir>/volume.nii.gz
    segmentation_nifti: Path           # <output_dir>/segmentation.nii.gz

    # 04 input + outputs (script 4)
    cine_stack: Path                   # <output_dir>/Patient-<id>-LVSA-stack.nii.gz
    output_scar_nifti: Path            # <output_dir>/scar_registered_apex_aware.nii.gz
    registration_viz_png: Path         # <output_dir>/registration_apex_aware.png

    # 06 native biventricular mesh (anatomy mesh) -- under anatomy_dir, NOT
    # <mesh_subdir> (that one holds the external/scar-arm CARP meshes).
    heart_mesh_dir: Path               # <anatomy_dir>/<heart_mesh_dirname>/
    heart_mesh_base: Path              # <heart_mesh_dir>/<id>_heart_mesh  (basename, no ext)
    heart_mesh_parfile: Path           # <heart_mesh_dir>/<id>_heart_mesh.par
    # 4x4 taking mesh nodes (micrometres) to world LPS mm. meshtools3d pins the
    # mesh to the .inr array corner, and the INR header carries no origin or
    # orientation, so without this the mesh has no relation to the image.
    mesh_to_world: Path                # <heart_mesh_dir>/<id>_heart_mesh_to_world.txt
    # The heart mesh with its nodes carried into world LPS mm by
    # `anatomy world`. No consumer downstream -- it is the artefact you open in
    # ParaView against the segmentation to see the frame is right. Derived from
    # heart_mesh_base (+ "_world"), like its myo counterpart below.
    heart_mesh_world_base: Path        # <heart_mesh_dir>/<id>_heart_mesh_world

    # 06 myocardium model (anatomy model) -- the biv tet mesh post-processed
    # into a myocardium-only model. `model_dir` is the ROOT handed to
    # pycemrg-model-creation's RefinementPathBuilder, which hangs `refined/`
    # (the result) and `tmp/` (intermediates) off it -- so the mesh does NOT
    # land in model_dir itself.
    model_dir: Path                    # <anatomy_dir>/<model_dirname>/
    myo_mesh_dir: Path                 # <model_dir>/refined/
    myo_mesh_base: Path                # <myo_mesh_dir>/<id>_myo  (basename, no ext)
    # The same model with its nodes carried into world LPS mm by
    # `anatomy world`. This is the mesh cardioscar consumes:
    # it is the only one in the LGE's own coordinate system. Derived from
    # myo_mesh_base (+ "_world") rather than given its own template, so the two
    # cannot drift apart.
    myo_mesh_world_base: Path          # <myo_mesh_dir>/<id>_myo_world  (basename)
    # `scar align`'s output: the same world mesh translated onto the LGE. Only
    # written when the translation improved containment, so its absence is a
    # result, not a failure -- resolve_scar_mesh() prefers it when it exists.
    myo_mesh_aligned_base: Path        # <myo_mesh_dir>/<id>_myo_world_aligned
    # Element-tag registries for the model step. Source = "what the mesh tags
    # mean now" (varies per subject: some meshes come out compacted to 1..N,
    # hence the override); target = "what they should be" (project-wide by
    # construction -- the point is every subject landing on the same tags).
    mesh_labels_project: Path          # <anatomy_config_dir>/mesh_labels.yaml
    mesh_labels_subject: Path          # <subject_dir>/mesh_labels.yaml  (override)
    model_labels_project: Path         # <anatomy_config_dir>/model_labels.yaml

    # 05 mesh artefacts (script 5) -- collocated under subject_dir
    output_mesh_dir: Path              # <subject_dir>/<mesh_subdir>/
    torso_mesh_base: Path              # <output_mesh_dir>/torso_tet  (CARP basename)
    lv_myo_mesh_base: Path             # <output_mesh_dir>/LV_myo     (CARP basename)
    lv_myo_scar_elem: Path             # <output_mesh_dir>/LV_myo_scar.elem
    torso_scar_elem: Path              # <output_mesh_dir>/torso_scar.elem



# --------------------------------------------------------------------- #
# Subject                                                                #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class Subject:
    """Constructor inputs + derived ``paths`` bundle.

    Required (per-subject):
        patient_id
        data_root
        config_file        path to the config.yaml that built this subject

    Optional (runner / system config, kept here transitionally):
        meshtool_dir       local meshtool install dir (default source)
        carp_install_dir   CARPentry install; overrides meshtool_dir
        Only script 5 consumes these, and only it fails loudly if both
        are absent.

    Layout overrides default to the names the project ships with;
    override per-subject (via config.yaml) when the on-disk layout
    diverges, e.g. ``cvi42wsx_dirname: CMR workspace 2021`` or
    ``dicom_dirname: SUBJECT_CMR``.
    """

    # Required
    patient_id: str
    data_root: Path
    config_file: Path                  # provenance: which config.yaml built this
    flip_sax: bool = False                 # SAX stack is upside-down 
    flip_lge: bool = False                 # LGE stack is upside-down

    # Runner / system config (transitional). Both optional; only script 5
    # needs a meshtool, and it fails loudly there if neither is set.
    # `meshtool_dir` (a local meshtool install) is the default source;
    # `carp_install_dir` (a CARPentry install) overrides it when set.s
    meshtool_dir: Path | None = None
    carp_install_dir: Path | None = None
    # segtools install dir (holds `.venv/bin/activate`); only `anatomy smooth`
    # needs it, and it fails loudly there if unset. Same transitional seam as
    # the meshtool fields above.
    segtools_dir: Path | None = None
    # meshtools3d install dir -- the directory *containing* the binary, never
    # the binary itself (a CMake build tree puts it at the top level, a bundled
    # release at `<install>/bin`; `config.py` rejects a file here with a
    # pointer to its parent). Bundled releases also ship `<install>/lib`, which
    # pycemrg-meshing picks up as `binary.parent.parent/"lib"`.
    # NB meshtools3d (in-house mesher) is NOT meshtool (CARP's mesh utility):
    # two different programs, two different handlers, two different config
    # keys. Only `anatomy mesh` needs this one.
    m3d_dir: Path | None = None
    # cardioscar install dir -- the directory holding the `cardioscar` and
    # `cardioscar-utils` binaries (a conda env's `bin/`). Setting it selects
    # LOCAL execution for the cardioscar arm; leaving it unset falls back to
    # the Docker image in CardioscarParams. Local is the faster path where a
    # GPU is present, and needs no bind mounts or container-path translation.
    cardioscar_dir: Path | None = None

    # Layout overrides -- subject data side
    cvi42wsx_dirname: str = "cvi42wsx"
    dicom_dirname: str = "dicom"
    pickle_dirname: str = "SAX_data_AA"
    output_dirname: str = "output_nearest"
    config_dirname: str = "config"     # at data_root level

    # Layout overrides -- mesh side (collocated under subject_dir)
    mesh_subdir: str = "mesh"          # <subject_dir>/<mesh_subdir>/
    torso_mesh_name: str = "torso_tet"
    lv_myo_name: str = "LV_myo"

    # Layout overrides -- anatomy side (script 6)
    anatomy_dirname: str = "anatomy"           # <subject_dir>/<anatomy_dirname>/
    anatomy_config_dirname: str = "anatomy"    # <config_dir>/<anatomy_config_dirname>/
    # CINE input filenames default to CardioForm's glob-friendly names so both
    # explicit -sax/-ch2/-ch4 and --input-dir discovery resolve them.
    cine_sax_name: str = "CINE_image_SAX.nii.gz"
    cine_lax2_name: str = "CINE_image_CH2.nii.gz"
    cine_lax4_name: str = "CINE_image_CH4.nii.gz"
    # Same filename in both scopes; the resolver prefers the per-subject copy.
    anatomy_labels_name: str = "anatomy_labels.yaml"

    # Layout overrides -- LGE side (scar segment). The volume/seg templates keep
    # the patient id in the filename so a file is self-identifying once it
    # leaves the subject folder (these travel to collaborators).
    lge_dirname: str = "lge"                   # <subject_dir>/<lge_dirname>/
    lge_config_dirname: str = "lge"            # <config_dir>/<lge_config_dirname>/
    lge_volume_template: str = "{patient_id}_lge.nii.gz"
    lge_seg_template: str = "{patient_id}_lge_seg.nii.gz"
    lge_models_name: str = "lge_models.yaml"

    # Layout overrides -- cardioscar side (scar align/mask/prepare/train/apply).
    # Only the directory is a knob: the artefacts inside it keep the names the
    # cohort already carries on disk (training_<arm>_masked.npz and friends),
    # which pipeline.cardioscar builds per arm.
    scar_dirname: str = "scar"                 # <subject_dir>/<scar_dirname>/

    # Layout overrides -- native mesh side (anatomy mesh, under anatomy_dir)
    heart_mesh_dirname: str = "heart_mesh"
    heart_mesh_template: str = "{patient_id}_heart_mesh"

    # Layout overrides -- myocardium model side (anatomy model). The `refined/`
    # subdir is NOT an override: RefinementPathBuilder owns that name, and
    # restating it as a knob here would let the two disagree.
    model_dirname: str = "model"
    myo_mesh_template: str = "{patient_id}_myo"
    # Same filename in both scopes; the resolver prefers the per-subject copy.
    mesh_labels_name: str = "mesh_labels.yaml"
    model_labels_name: str = "model_labels.yaml"

    # Filename templates
    cine_stack_template: str = "Patient-{patient_id}-LVSA-stack.nii.gz"
    volume_nifti_name: str = "volume.nii.gz"
    segmentation_nifti_name: str = "segmentation.nii.gz"
    scar_registered_name: str = "scar_registered_apex_aware.nii.gz"
    registration_viz_name: str = "registration_apex_aware.png"

    # Per-subject knobs
    reorder_stack: tuple[int, ...] | None = None  # 1-based PNG slice order

    # Computed in __post_init__
    paths: SubjectPaths = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", self._build_paths())

    def _build_paths(self) -> SubjectPaths:
        subject_dir = self.data_root / self.patient_id
        output_dir = subject_dir / self.output_dirname
        mesh_dir = subject_dir / self.mesh_subdir
        cine_stack_name = self.cine_stack_template.format(patient_id=self.patient_id)
        anatomy_dir = subject_dir / self.anatomy_dirname
        config_dir = self.data_root / self.config_dirname
        lge_dir = subject_dir / self.lge_dirname
        lge_config_dir = config_dir / self.lge_config_dirname
        heart_mesh_dir = anatomy_dir / self.heart_mesh_dirname
        heart_mesh_name = self.heart_mesh_template.format(patient_id=self.patient_id)
        anatomy_config_dir = config_dir / self.anatomy_config_dirname
        model_dir = anatomy_dir / self.model_dirname
        # "refined" is RefinementPathBuilder's default subdir; spelled here so
        # SubjectPaths names the same file the builder will write.
        myo_mesh_dir = model_dir / "refined"
        myo_mesh_name = self.myo_mesh_template.format(patient_id=self.patient_id)
        scar_dir = subject_dir / self.scar_dirname
        lge_volume_name = self.lge_volume_template.format(patient_id=self.patient_id)
        lge_seg_name = self.lge_seg_template.format(patient_id=self.patient_id)

        return SubjectPaths(
            patient_id=self.patient_id,
            root=self.data_root,
            subject_dir=subject_dir,
            config_file=self.config_file,
            config_dir=config_dir,
            dicom_dir=subject_dir / self.dicom_dirname,
            contours_dir=subject_dir / self.cvi42wsx_dirname,
            pickle_dir=subject_dir / self.pickle_dirname,
            output_dir=output_dir,
            output_images_dir=output_dir / "images",
            output_masks_dir=output_dir / "masks",
            output_viz_dir=output_dir / "visualizations",
            volume_nifti=output_dir / self.volume_nifti_name,
            segmentation_nifti=output_dir / self.segmentation_nifti_name,
            cine_stack=output_dir / cine_stack_name,
            output_scar_nifti=output_dir / self.scar_registered_name,
            registration_viz_png=output_dir / self.registration_viz_name,
            output_mesh_dir=mesh_dir,
            torso_mesh_base=mesh_dir / self.torso_mesh_name,
            lv_myo_mesh_base=mesh_dir / self.lv_myo_name,
            lv_myo_scar_elem=mesh_dir / f"{self.lv_myo_name}_scar.elem",
            torso_scar_elem=mesh_dir / f"{self.torso_mesh_name}_scar.elem",
            lge_dir=lge_dir,
            lge_volume=lge_dir / self.lge_volume_template.format(
                patient_id=self.patient_id
            ),
            lge_scar_seg=lge_dir / self.lge_seg_template.format(
                patient_id=self.patient_id
            ),
            lge_config_dir=lge_config_dir,
            lge_models_manifest=lge_config_dir / self.lge_models_name,
            lge_myomask=lge_dir / f"{nii_stem(Path(lge_volume_name))}_myomask.nii.gz",
            lge_masked=lge_dir / f"{nii_stem(Path(lge_volume_name))}_masked.nii.gz",
            lge_seg_masked=lge_dir / f"{nii_stem(Path(lge_seg_name))}_masked.nii.gz",
            scar_dir=scar_dir,
            scar_align_sidecar=scar_dir / f"{self.patient_id}_scar_align.json",
            scar_mask_sidecar=scar_dir / f"{self.patient_id}_scar_mask.json",
            scar_run_sidecar=scar_dir / f"{self.patient_id}_scar_run.json",
            anatomy_dir=anatomy_dir,
            anatomy_config_dir=anatomy_config_dir,
            cine_sax=anatomy_dir / self.cine_sax_name,
            cine_lax2=anatomy_dir / self.cine_lax2_name,
            cine_lax4=anatomy_dir / self.cine_lax4_name,
            seg_whole_heart=(
                anatomy_dir / f"{self.patient_id}_whole_heart_segmentation.nii.gz"
            ),
            seg_whole_heart_label4_handled=(
                anatomy_dir / f"{self.patient_id}_whole_heart_label4_handled.nii.gz"
            ),
            seg_anatomy_refined=(
                anatomy_dir / f"{self.patient_id}_anatomy_refined.nii.gz"
            ),
            seg_anatomy_smooth=(
                anatomy_dir / f"{self.patient_id}_anatomy_smooth.nrrd"
            ),
            seg_anatomy_resampled=(
                anatomy_dir / f"{self.patient_id}_anatomy_resampled.nrrd"
            ),
            anatomy_frame_sidecar=(
                anatomy_dir / f"{self.patient_id}_anatomy_frame.json"
            ),
            seg_anatomy_refined_inr=(
                anatomy_dir / f"{self.patient_id}_anatomy_refined.inr"
            ),
            seg_anatomy_smooth_inr=(
                anatomy_dir / f"{self.patient_id}_anatomy_smooth.inr"
            ),
            heart_mesh_dir=heart_mesh_dir,
            heart_mesh_base=heart_mesh_dir / heart_mesh_name,
            heart_mesh_parfile=heart_mesh_dir / f"{heart_mesh_name}.par",
            mesh_to_world=heart_mesh_dir / f"{heart_mesh_name}_to_world.txt",
            heart_mesh_world_base=heart_mesh_dir / f"{heart_mesh_name}_world",
            model_dir=model_dir,
            myo_mesh_dir=myo_mesh_dir,
            myo_mesh_base=myo_mesh_dir / myo_mesh_name,
            myo_mesh_world_base=myo_mesh_dir / f"{myo_mesh_name}_world",
            myo_mesh_aligned_base=myo_mesh_dir / f"{myo_mesh_name}_world_aligned",
            mesh_labels_project=anatomy_config_dir / self.mesh_labels_name,
            mesh_labels_subject=subject_dir / self.mesh_labels_name,
            model_labels_project=anatomy_config_dir / self.model_labels_name,
            anatomy_labels_project=(
                anatomy_config_dir / self.anatomy_labels_name
            ),
            anatomy_labels_subject=subject_dir / self.anatomy_labels_name,
        )

    # System-config accessor.  Lives on Subject (not SubjectPaths) so it's
    # easy to spot and delete when CarpRunner / MeshtoolWrapper take over.
    # CARPentry's bundled meshtool takes precedence (override); otherwise the
    # standalone `meshtool_dir`. Raises if neither is configured.
    @property
    def meshtool_bin(self) -> Path:
        if self.carp_install_dir is not None:
            return self.carp_install_dir / "meshtool" / "meshtool"
        if self.meshtool_dir is not None:
            return self.meshtool_dir / "meshtool"
        raise ValueError(
            "Subject has neither carp_install_dir nor meshtool_dir; "
            "cannot locate a meshtool binary."
        )

    @property
    def cardioscar_bin(self) -> Path:
        """The local ``cardioscar`` binary. Raises when local mode is not set up.

        Callers that can fall back to Docker must check ``cardioscar_dir is
        None`` first rather than catching this: an unset dir means "use Docker",
        which is a choice, not a failure.
        """
        if self.cardioscar_dir is None:
            raise ValueError(
                "Subject has no cardioscar_dir; cannot locate a local "
                "cardioscar binary. Set 'cardioscar_dir' in config.yaml to the "
                "directory holding the binary (e.g. <conda env>/bin), or leave "
                "it unset to run the Docker image instead."
            )
        return self.cardioscar_dir / "cardioscar"

    @property
    def cardioscar_utils_bin(self) -> Path:
        """The local ``cardioscar-utils`` binary (slice QC; ships beside it)."""
        if self.cardioscar_dir is None:
            raise ValueError(
                "Subject has no cardioscar_dir; cannot locate cardioscar-utils."
            )
        return self.cardioscar_dir / "cardioscar-utils"

    # Deliberately NOT folded into `meshtool_bin`: meshtools3d is the in-house
    # volumetric mesher, meshtool is CARP's mesh utility. Different binaries,
    # different installs, different resolution -- keeping two accessors makes a
    # mix-up a NameError rather than a confusing runtime failure.
    @property
    def meshtools3d_bin(self) -> Path:
        if self.m3d_dir is None:
            raise ValueError(
                "Subject has no m3d_dir; cannot locate a meshtools3d binary. "
                "Set 'm3d_dir' in config.yaml to the directory holding the "
                "meshtools3d binary (the directory, not the binary)."
            )
        return self.m3d_dir / "meshtools3d"


# --------------------------------------------------------------------- #
# Detection params                                                       #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class DetectionParams:
    method: str = "nsd"                # "nsd" | "fwhm"
    n_sd: float = 3.0
    min_scar_size: int = 5
    fallback_method: str = "nearest"


# --------------------------------------------------------------------- #
# Anatomy params (script 6)                                              #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class AnatomyParams:
    """Run-knobs for anatomy segmentation + refinement (script 6).

    ``device``/``use_gpu`` drive the CardioForm Docker call; ``merge_label4``
    drives the refinement's label-4 (MYO septum) handling.
    """

    docker_image: str = "cemrg/cardio-form:0.3.0"
    device: str = "cpu"                # "cpu" | "cuda" | "auto"
    use_gpu: bool = False              # adds --gpus=all (requires a GPU image)
    merge_label4: bool = True          # True: merge label 4 into RV BP; else drop


# --------------------------------------------------------------------- #
# LGE params (scar segment / VentriScar)                                 #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class LgeParams:
    """Run-knobs for ``scar segment`` (VentriScar nnU-Net in Docker).

    ``docker_image`` is deliberately unpinned. VentriScar is a golden image:
    the weights are versioned through the asset manifest instead, so a genuine
    model change arrives as a new ``model_version`` (or a different image), not
    as a new tag on this one.

    ``cache_dir`` is where the asset manager unpacks the nnU-Net weights (~1 GB).
    It is a *knob*, not a path on ``SubjectPaths``: it is machine-scoped and
    shared by every subject, so it belongs with the run config rather than the
    per-subject contract. ``None`` means ``~/.cache/ventri_scar``, resolved in
    the pipeline (a default that reads ``Path.home()`` must not be baked into a
    frozen dataclass field).
    """

    docker_image: str = "cemrg/ventriscar:latest"
    model_key: str = "scar_segmenter"   # top-level key in lge_models.yaml
    model_version: str = "default"      # 'default' follows the manifest's own default
    cache_dir: Path | None = None       # None -> ~/.cache/ventri_scar


# --------------------------------------------------------------------- #
# Cardioscar params (scar align / mask / prepare / train / apply / zero)  #
# --------------------------------------------------------------------- #
# The two training arms. "lge" learns from the masked LGE intensity, "seg"
# from the masked VentriScar segmentation -- the same mesh, two sources of
# truth, kept side by side so one can be read against the other. Every mode
# below is per-arm, and every per-arm artefact carries the arm in its name.
SCAR_ARMS: tuple[str, ...] = ("lge", "seg")


@dataclass(frozen=True)
class CardioscarParams:
    """Run-knobs for the cardioscar arm.

    ``docker_image`` is the FALLBACK backend. Local execution (``Subject.
    cardioscar_dir``) is preferred where it is available: it needs no bind
    mounts, no container-path translation and no uid/gid juggling, and it can
    reach a GPU that the CPU-only image cannot. The image is pinned by tag
    here and should be pinned by digest in a config that must be reproducible.

    ``mask_labels`` is what ``mask`` keeps from the VentriScar segmentation.
    The default includes the blood pool (label 1) because that is the variant
    measured to work; ``--no-include-bloodpool`` drops to ``(2, 3, 4)``, which
    makes a poor alignment more visible and is a diagnostic rather than the
    normal path. Label 4 is empty across the Stanford cohort, so ``(2, 3, 4)``
    selects ``{2, 3}`` there -- it stays in the tuple because it is part of the
    scheme and does appear in other cohorts.
    """

    docker_image: str = "cemrg/cardioscar:0.3.0"
    arms: tuple[str, ...] = SCAR_ARMS
    # -- mask
    mask_labels: tuple[int, ...] = (1, 2, 3, 4)
    # -- prepare
    slice_axis: str = "z"              # x | y | z; z is the slice axis here
    exclude_zero_intensity: bool = True  # after mask, 0.0 means "outside"
    # `prepare` drops nodes outside the image volume silently, so a wrong frame
    # or a missed flip still writes a plausible .npz. The FRACTION is the real
    # signal -- a broken subject keeps a few hundred of 66,490 (0.5%) while a
    # healthy one keeps about half -- so the fraction is checked whenever the
    # mesh node count is known, and the absolute floor is only the fallback for
    # when it is not. An absolute floor alone cries wolf on a small mesh.
    min_retained_nodes: int = 5000     # fallback when the node total is unknown
    min_retained_fraction: float = 0.15  # of the mesh's nodes; expect ~0.5
    # -- train
    max_epochs: int | None = None      # None -> cardioscar's own default
    batch_size: int | None = None
    hidden_size: int | None = None
    hidden_layers: int | None = None
    # -- apply
    mc_samples: int = 10
    # -- train + apply
    use_cpu: bool = False              # passes --cpu to both
    # Passes --deterministic to both: repeatable GPU runs. Needs a local
    # cardioscar that has the flag (not the 0.3.0 Docker image).
    deterministic: bool = False
    # -- zero
    lv_tag: int = 1                    # model_labels.yaml: LV_myo -> 1
    # -- align
    # Below this containment gain (percentage points) the translation is not
    # worth the second mesh on disk, so align reverts. Zero would keep a
    # translation that changed nothing measurable.
    min_align_gain: float = 1.0
    # Largest translation along the LGE slice normal (mm); <= 0 turns it off.
    # See pipeline.cardioscar.cap_through_plane.
    max_align_through_plane_mm: float = 10.0


# --------------------------------------------------------------------- #
# Smooth params (anatomy smooth)                                         #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class SmoothParams:
    """Run-knobs for ``anatomy smooth`` (resample + segsmooth of the refined seg).

    ``resample_spacing`` / ``smooth_resolution`` are the two spacing levers users
    routinely turn (exposed as CLI flags); ``fuzz`` / ``padding`` are segsmooth
    tuning knobs that live in config only. All isotropic (mm).
    """

    resample_spacing: float = 0.5      # isotropic spacing after resampling refined
    smooth_resolution: float = 0.25    # segsmooth -r (isotropic)
    fuzz: float = 3.0                  # segsmooth --fuzz-factor
    padding: int = 0                   # segsmooth --padding (0 = none, recommended)


# --------------------------------------------------------------------- #
# Mesh params (anatomy mesh)                                             #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class MeshParams:
    """Run-knobs for ``anatomy mesh`` (meshtools3d ``.par`` values we promote).

    Only ``out_vtk`` is promoted, because it is the one that *breaks runs*:
    pycemrg-meshing defaults ``[output] out_vtk = 1``, and ``expected_outputs``
    then requires a ``.vtk`` that this meshtools3d build does not reliably
    write -- so the run fails its post-run output check. Defaulting it off and
    producing the VTK via ``meshtool convert`` is the working path. Everything
    else in the ``.par`` schema is reachable through ``--set section.key=val``.
    """

    out_vtk: bool = False              # [output] out_vtk; see above before enabling


# --------------------------------------------------------------------- #
# Model params (anatomy model)                                           #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelParams:
    """Run-knobs for ``anatomy model`` (biv mesh -> myocardium model).

    ``simplify`` drives ``simplify_tag_topology``. It is a config knob rather
    than a hardcoded default because the standalone is not part of every
    meshtool install: a site without it must be able to turn the step off
    once, in config, instead of remembering ``--no-simplify`` every run.
    Turning it off is not free -- an unsimplified mesh is indistinguishable
    from a simplified one on disk, so the mode says which it produced.
    """

    simplify: bool = True              # run simplify_tag_topology


# --------------------------------------------------------------------- #
# Helpers (module-level so Subject stays pure)                           #
# --------------------------------------------------------------------- #
_DATA_DIRS_TO_CREATE = (
    "contours_dir", "dicom_dir", "pickle_dir",
    "output_dir", "output_images_dir", "output_masks_dir", "output_viz_dir",
    "anatomy_dir",
    "lge_dir",          # drop zone for the LGE volume, like anatomy_dir for CINE
    "scar_dir",         # cardioscar arm outputs (two arms per subject)
)


def create_workspace(subj: Subject, include_mesh: bool = False) -> None:
    """Create the per-subject directory tree under ``data_root/<patient_id>/``.

    Idempotent. Skips ``output_mesh_dir`` unless ``include_mesh=True``
    (off by default since meshes usually pre-exist).
    """
    p = subj.paths
    for name in _DATA_DIRS_TO_CREATE:
        getattr(p, name).mkdir(parents=True, exist_ok=True)
    if include_mesh:
        p.output_mesh_dir.mkdir(parents=True, exist_ok=True)


def to_json(subj: Subject, filepath: Path | None = None) -> str:
    """Serialise the subject manifest as JSON.

    Returns the JSON string. If ``filepath`` is given, also writes it.
    """
    payload = {
        "patient_id": subj.patient_id,
        "data_root": str(subj.data_root),
        "config_file": str(subj.config_file),
        "meshtool_dir": str(subj.meshtool_dir) if subj.meshtool_dir else None,
        "carp_install_dir": (
            str(subj.carp_install_dir) if subj.carp_install_dir else None
        ),
        "segtools_dir": str(subj.segtools_dir) if subj.segtools_dir else None,
        "cardioscar_dir": (
            str(subj.cardioscar_dir) if subj.cardioscar_dir else None
        ),
        "paths": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in asdict(subj.paths).items()
        },
    }
    blob = json.dumps(payload, indent=4)
    if filepath is not None:
        Path(filepath).write_text(blob)
    return blob
