# Running a new dataset

Two tools, two conda envs: `cine2nifti` (DICOM -> NIfTI, not installed here)
and `cemrg-bivbuilder` (this repo). Paths below use the p2 test dataset; swap
in your own.

## 1. cine2nifti

```
conda activate cine2nifti
cine2nifti setup -c /home/jsolisle/dev/python/cemrg-bivbuilder/data/p2_anatomy_pipeline_test/dcm2nii.yaml
```

+ Select folder *containing* the DICOM folder (not the DICOM folder itself)
+ Select: Cine 2ch, Cine 4ch, Cine_LVOT, Cine_LVSA, LG_10_slice_overview_MAG

### `cine2nifti setup` interactive questions

```
? Where is your dataset root?  (the folder that holds one subfolder per subject) /home/jsolisle/dev/python/cemrg-bivbuilder/data/p2_anatomy_pipeline_test
? Pick one subject to probe the folder layout: SUBJECT_CMR
[cine2nifti.setup_wizard]   Detected layout: flat (series folders directly under 'SUBJECT_CMR').
? Use the flat layout? Yes
  Scanning 76 series folder(s) inside 'SUBJECT_CMR'...
  Found 61 unique SeriesDescription value(s).
? Which series do you want to convert?  (space to select, enter to confirm) done (5 selections)
?   Clean name for 'Cine 2ch' cine_2ch
?   Clean name for 'Cine 4ch' cine_4ch
?   Clean name for 'Cine_LVOT' cine_lvot
?   Clean name for 'Cine_LVSA' cine_sax
?   Clean name for 'LG_10_slice_overview_MAG' lg_10_slice_overview_mag
  These series span multiple folders (likely one per slice): Cine_LVSA.
? Merge each series' per-slice NIfTIs into one (X, Y, N, T) volume?  (merge_2d_slices) Yes
? Where should NIfTI output be written? /home/jsolisle/dev/python/cemrg-bivbuilder/data/p2_anatomy_pipeline_test/nii
? Config file path? /home/jsolisle/dev/python/cemrg-bivbuilder/data/p2_anatomy_pipeline_test/dcm2nii.yaml
```

```
cine2nifti convert -c /home/jsolisle/dev/python/cemrg-bivbuilder/data/p2_anatomy_pipeline_test/dcm2nii.yaml --subject-id SUBJECT_CMR
conda deactivate
```

Output lands in `.../p2_anatomy_pipeline_test/nii/` (cine_sax.nii.gz, cine_2ch.nii.gz, ...).

## 2. cemrg-bivbuilder

```
conda activate cemrg-bivbuilder
cd ~/dev/python/cemrg-bivbuilder
python scripts/0_setup_project.py -o data/p2_anatomy_pipeline_test/config.yaml
```

### Copy CINE files into the anatomy folder

Script 6 reads three specifically-named files from `<subject>/anatomy/`. Copy +
rename from the cine2nifti output:

```
cine_sax.nii.gz -> CINE_image_SAX.nii.gz
cine_2ch.nii.gz -> CINE_image_CH2.nii.gz
cine_4ch.nii.gz -> CINE_image_CH4.nii.gz
```

### Run script 6

```
python scripts/6_segment_anatomy.py -c data/p2_anatomy_pipeline_test/config.yaml --scaffold-config   # once
cp config/anatomy_labels.example.yaml data/p2_anatomy_pipeline_test/config/anatomy/anatomy_labels.yaml   # once, edit if CardioForm version differs
python scripts/6_segment_anatomy.py -c data/p2_anatomy_pipeline_test/config.yaml
```

(needs Docker + cemrg/cardio-form image)
