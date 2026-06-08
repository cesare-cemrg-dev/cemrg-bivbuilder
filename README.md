# cemrg-bivbuilder — scar segmentation, registration & mesh tagging

Cardiac MR (LGE) pipeline: parse CVI42 contours, detect scar, convert to
NIfTI, register onto a cine reference, and tag scar elements onto a
CARPentry tetrahedral mesh.

Five numbered scripts run sequentially. Configuration is centralised in
`config.yaml` and a `Subject` dataclass; nothing is hardcoded to a
specific machine.

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`
- `pip install -e .` — orchestrators in `scripts/` import the contract from
  the `cemrg_bivbuilder` package.
- External `meshtool` binary from a CARPentry install (script 5 only).
  The script sources `<carp_install_dir>/config.sh` automatically so
  `libngbase.so` and friends are on the runtime linker path — no need
  to source it in your shell first.

## Quick start

```bash
# 1. Generate config.yaml (interactive prompts; defaults from config.example.yaml).
python scripts/0_setup_project.py

# 2. Drop your inputs under <data_root>/<patient_id>/
#    cvi42wsx/                          -> *.cvi42wsx workspace exports
#    dicom/                             -> LGE DICOM series
#    output_nearest/Patient-<id>-LVSA-stack.nii.gz   -> cine LVSA stack (script 4)
#    mesh/torso_tet.{pts,elem,lon}      -> CARPentry tet mesh (script 5)
#
# Directory names above are defaults; override per-subject in config.yaml
# (e.g. `cvi42wsx_dirname: CMR_workspace_2021`).

# 3. Run the pipeline. -c/--config is required.
python scripts/1_extract_cvi42wsx_files.py     -c config.yaml
python scripts/2_scar_detection_with_fallback.py -c config.yaml
python scripts/3_save_nifti.py                 -c config.yaml
python scripts/4_scar_register_apex_aware.py   -c config.yaml
python scripts/5_scar_to_mesh.py               -c config.yaml
```

The cine LVSA stack and the torso tet mesh are currently external
inputs — see `.claude/master_plan.md` §8 (legacy punch list, §1.1 and §1.3) for the missing
pipeline steps.

## Configuration

Two layers, in order of precedence:

1. **CLI flags** — every script accepts `-c/--config PATH` and
   `-p/--patient-id ID`. Script 2 also accepts `--method`, `--n-sd`,
   `--min-scar-size`, `--fallback-method`.
2. **`config.yaml`** — written by `scripts/0_setup_project.py` from
   `config.example.yaml`. The `SCAR_CONFIG` env var can point at a
   non-default location.

Required fields:

| Field | Meaning |
|---|---|
| `patient_id` | e.g. `p5`; used as the subject subdirectory name |
| `data_root` | parent of `<patient_id>/{cvi42wsx,dicom,output_nearest,mesh}` |
| `carp_install_dir` | directory containing `meshtool/meshtool` |
| `detection.*` | thresholding method, `n_sd`, `min_scar_size`, fallback |

### Setup script flags

`0_setup_project.py` is fully scriptable for batch use:

```bash
python scripts/0_setup_project.py \
  --patient-id p7 \
  --data-root ./data \
  --carp-install-dir /opt/CARPentry_ICL_latest \
  --non-interactive --force
```

Without `--non-interactive` it prompts for each field, using
`config.example.yaml` (and any flags passed) as the default.

## Subject contract

`src/cemrg_bivbuilder/subject.py` defines the data contract every script reads. Two frozen
dataclasses: `Subject` (constructor inputs) and `SubjectPaths` (every
per-subject file path), exposed as `subj.paths`.

```python
@dataclass(frozen=True)
class Subject:
    patient_id: str
    data_root: Path
    config_file: Path
    carp_install_dir: Path
    # ... layout overrides; paths computed in __post_init__
```

Read paths via `subj.paths.<field>`: `contours_dir`, `dicom_dir`,
`pickle_dir`, `output_dir`, `output_images_dir`, `output_masks_dir`,
`output_viz_dir`, `volume_nifti`, `segmentation_nifti`, `cine_stack`,
`output_scar_nifti`, `registration_viz_png`, `output_mesh_dir`,
`torso_mesh_base`, `lv_myo_mesh_base`, `lv_myo_scar_elem`,
`torso_scar_elem`. `subj.meshtool_bin` lives on `Subject` itself
(transitional, will move to a runner). Scripts never build paths by
string concatenation against globals.

## Pipeline reference

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `1_extract_cvi42wsx_files.py` | `<subject>/cvi42wsx/*.cvi42wsx` | `<subject>/SAX_data_AA/<file>/*.pickle` |
| 2 | `2_scar_detection_with_fallback.py` | LGE DICOMs + pickles | `output_nearest/{images,masks,visualizations}/` |
| 3 | `3_save_nifti.py` | PNG stacks | `output_nearest/{volume,segmentation}.nii.gz` |
| 4 | `4_scar_register_apex_aware.py` | cine + LGE NIfTIs | `output_nearest/scar_registered_apex_aware.nii.gz` |
| 5 | `5_scar_to_mesh.py` | scar NIfTI + torso tet mesh | `<subject>/mesh/{LV_myo,torso}_scar.elem` |

See `CLAUDE.md` for domain terminology (FWHM, n-SD, transmural
coordinate, apex-aware registration) and known gotchas.

## Examples

Run a different patient without editing `config.yaml`:

```bash
python scripts/1_extract_cvi42wsx_files.py -c config.yaml -p p9
```

Override detection thresholding:

```bash
python scripts/2_scar_detection_with_fallback.py -c config.yaml --method fwhm --n-sd 4 --min-scar-size 10
```

Point at a non-default config:

```bash
python scripts/4_scar_register_apex_aware.py -c configs/p9.yaml
# or
SCAR_CONFIG=configs/p9.yaml python scripts/4_scar_register_apex_aware.py -c configs/p9.yaml
```

Inspect the tagged mesh as VTK (manual step, not yet wired):

```bash
cd data/<patient_id>/mesh
cp LV_myo.pts LV_myo_scar.pts        # meshtool convert needs .pts alongside .elem
meshtool convert -imsh=LV_myo_scar -ifmt=carp_txt -ofmt=vtk \
                 -omsh=LV_myo_scar -scale=0.001
```

## Layout

```
.
├── scripts/                  # thin orchestrators (run these)
│   ├── 0_setup_project.py        # config bootstrapper
│   ├── 1_extract_cvi42wsx_files.py
│   ├── 2_scar_detection_with_fallback.py
│   ├── 3_save_nifti.py
│   ├── 4_scar_register_apex_aware.py
│   └── 5_scar_to_mesh.py
├── src/cemrg_bivbuilder/      # installable package (pip install -e .)
│   ├── subject.py                # Subject + DetectionParams dataclasses
│   ├── config.py                 # YAML loader + argparse helpers
│   └── constants.py              # interim label/tag ints
├── config.example.yaml       # template (checked in)
├── config.yaml               # generated, gitignored
├── pyproject.toml
├── requirements.txt
└── data/                     # sample data drop zone (gitignored)
```
