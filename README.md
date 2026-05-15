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
- External `meshtool` binary from a CARPentry install (script 5 only)

## Quick start

```bash
# 1. Generate config.yaml (interactive prompts; defaults from config.example.yaml).
python 0_setup_project.py

# 2. Drop your inputs under <data_root>/<patient_id>/
#    cvi42wsx/    -> *.cvi42wsx workspace exports
#    dicom/       -> LGE DICOM series

# 3. Run the pipeline. Each script accepts --help.
python 1_extract_cvi42wsx_files.py
python 2_scar_detection_with_fallback.py
python 3_save_nifti.py
python 4_scar_register_apex_aware.py
python 5_scar_to_mesh.py
```

## Configuration

Two layers, in order of precedence:

1. **CLI flags** — every script accepts `-c/--config PATH` and
   `-p/--patient-id ID`. Script 2 also accepts `--method`, `--n-sd`,
   `--min-scar-size`, `--fallback-method`.
2. **`config.yaml`** — written by `0_setup_project.py` from
   `config.example.yaml`. The `SCAR_CONFIG` env var can point at a
   non-default location.

Required fields:

| Field | Meaning |
|---|---|
| `patient_id` | e.g. `p5`; used as the subject subdirectory name |
| `data_root` | parent of `<patient_id>/{cvi42wsx,dicom,output_nearest}` |
| `mesh_root` | parent of `<patient_id>/mesh/torso_tet.*` |
| `carp_install_dir` | directory containing `meshtool/meshtool` |
| `detection.*` | thresholding method, `n_sd`, `min_scar_size`, fallback |

### Setup script flags

`0_setup_project.py` is fully scriptable for batch use:

```bash
python 0_setup_project.py \
  --patient-id p7 \
  --data-root ./data \
  --mesh-root ./data/mesh \
  --carp-install-dir /opt/CARPentry_ICL_latest \
  --non-interactive --force
```

Without `--non-interactive` it prompts for each field, using
`config.example.yaml` (and any flags passed) as the default.

## Subject contract

`subject.py` defines the data contract every script reads:

```python
@dataclass(frozen=True)
class Subject:
    patient_id: str
    data_root: Path
    mesh_root: Path
    carp_install_dir: Path
    # ... layout overrides + derived path properties
```

Derived properties (`cvi42wsx_dir`, `pickle_dir`, `images_dir`,
`masks_dir`, `viz_dir`, `scar_nifti`, `mesh_dir`, `meshtool_bin`, ...)
are the single source of truth for file locations. Scripts never build
paths by string concatenation against globals.

## Pipeline reference

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `1_extract_cvi42wsx_files.py` | `<subject>/cvi42wsx/*.cvi42wsx` | `<subject>/SAX_data_AA/<file>/*.pickle` |
| 2 | `2_scar_detection_with_fallback.py` | LGE DICOMs + pickles | `output_nearest/{images,masks,visualizations}/` |
| 3 | `3_save_nifti.py` | PNG stacks | `output_nearest/{volume,segmentation}.nii.gz` |
| 4 | `4_scar_register_apex_aware.py` | cine + LGE NIfTIs | `output_nearest/scar_registered_apex_aware.nii.gz` |
| 5 | `5_scar_to_mesh.py` | scar NIfTI + CARPentry tet mesh | `<mesh>/torso_scar.elem`, validation outputs |

See `CLAUDE.md` for domain terminology (FWHM, n-SD, transmural
coordinate, apex-aware registration) and known gotchas.

## Examples

Run a different patient without editing `config.yaml`:

```bash
python 1_extract_cvi42wsx_files.py -p p9
```

Override detection thresholding:

```bash
python 2_scar_detection_with_fallback.py --method fwhm --n-sd 4 --min-scar-size 10
```

Point at a non-default config:

```bash
python 4_scar_register_apex_aware.py -c configs/p9.yaml
# or
SCAR_CONFIG=configs/p9.yaml python 4_scar_register_apex_aware.py
```

## Layout

```
.
├── 0_setup_project.py        # config bootstrapper
├── 1_extract_cvi42wsx_files.py
├── 2_scar_detection_with_fallback.py
├── 3_save_nifti.py
├── 4_scar_register_apex_aware.py
├── 5_scar_to_mesh.py
├── subject.py                # Subject + DetectionParams dataclasses
├── config.py                 # YAML loader + argparse helpers
├── config.example.yaml       # template (checked in)
├── config.yaml               # generated, gitignored
├── requirements.txt
└── data/                     # sample data drop zone (gitignored)
```
