# Pipeline

cemrg-bivbuilder is **two arms that converge**: an image-derived *anatomy* arm
and an LGE *scar* arm. They meet where scar is tagged onto the mesh.

```
scar:    extract -> detect -> to-nifti -> register ─┐
anatomy: segment -> refine -> mesh ─────────────────┴─> tag (scar onto mesh)
```

Each step is run as 

+ `bivbuilder-scar <mode>`, or 
+ `bivbuilder-anatomy <mode>`, 

plus a cross-cutting `bivbuilder` for config and
inspection. This doc walks **setup → anatomy `segment`**. The rest of the arms
are being wired incrementally (see status at the bottom).

## Step 0 — DICOM → CINE (manual, external tool)

CardioForm is fed three CINE NIfTIs. Producing them from DICOM is **not** part of
this repo — it's done with the separate `cine2nifti` tool (its own conda env).
The output you need is three files: a SAX cine, a 2-chamber cine, a 4-chamber
cine.

**Fill in your local cine2nifti workflow here.**
See `docs/running_instructions.md` for the p2 walkthrough. In short:
```
conda activate cine2nifti
cine2nifti setup -c <cfg> # select Cine_LVSA, Cine 2ch, Cine 4ch
cine2nifti convert -c <cfg> --subject-id <SUBJECT>
```
> Output: `cine_sax.nii.gz`, `cine_2ch.nii.gz`, `cine_4ch.nii.gz`.
> _(Notes / gotchas specific to your data go here.)_

## Step 1 — Create the config

The **data folder is the anchor**. One `config.yaml` per data root is shared by
every subject under it:

```bash
bivbuilder config init --root ./data          # writes ./data/config.yaml
bivbuilder config show  --root ./data          # review it (commented)
```

Inspect or edit any key from the terminal (no IDE needed):

```bash
bivbuilder config get anatomy.device      --root ./data
bivbuilder config set anatomy.docker_image cemrg/cardio-form:0.3.0 --root ./data
```

`config init` writes every key any mode may read (optionals commented out).

## Step 2 — Drop the CINE files into the subject's anatomy folder

Copy + rename the Step-0 output into `<data_root>/<patient>/anatomy/` with these
exact names:

```
cine_sax.nii.gz  -> CINE_image_SAX.nii.gz
cine_2ch.nii.gz  -> CINE_image_CH2.nii.gz
cine_4ch.nii.gz  -> CINE_image_CH4.nii.gz
```

Check what's present before running:

```bash
bivbuilder status --root ./data -p <patient>
```

## Step 3 — Segment anatomy (CardioForm, Docker)

```bash
bivbuilder-anatomy segment --root ./data -p <patient>
```

Writes `<patient>/anatomy/<patient>_whole_heart_segmentation.nii.gz`. It's
idempotent — re-running skips unless you pass `--force`. Options: `--device
cpu|cuda|auto`, `--gpu`, `--print-config` (preview resolved config first).

Inspect the labels it produced vs what the pipeline assumes:

```bash
bivbuilder labels segmentation --root ./data -p <patient>
```

## Assumptions

- **Layout.** `subject_dir = data_root/<patient>`. CINE inputs and the
  segmentation output live in `<subject>/anatomy/`. Config lives at
  `data_root/config.yaml`; per-subject label configs under
  `data_root/config/anatomy/`.
- **Patient selection.** `config.yaml` is shared; `patient_id` in it is only a
  default. `-p` is **required** on arm commands and selects the subject per run.
- **Filenames are fixed** (`CINE_image_{SAX,CH2,CH4}.nii.gz`), overridable via
  the `cine_*_name` config keys.
- **`flip_sax`.** If your SAX stack is upside-down, set `flip_sax: true`;
  `segment` feeds CardioForm an axis-flipped copy (your input is left intact).
- **`flip_lge`.** The same knob for the scar arm: `scar segment` feeds
  VentriScar an axis-flipped copy of the LGE volume, and its segmentation then
  lives in that flipped frame.
- **Docker.** `segment` mounts `subject_dir` at `/data` and runs as your uid:gid.

## Status (what's wired)

| Command | State |
|---|---|
| `bivbuilder config init/show/get/set/validate` | ✅ |
| `bivbuilder status`, `bivbuilder labels segmentation` | ✅ |
| `bivbuilder-anatomy segment` | ✅ |
| `bivbuilder-anatomy refine` | deferred (use legacy `scripts/6_segment_anatomy.py` Stage B) |
| `bivbuilder-anatomy mesh` | not yet (Phase D) |
| `bivbuilder-scar *` | not yet (use legacy `scripts/1..5`) |
