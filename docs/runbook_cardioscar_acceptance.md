# Acceptance test — the `bivbuilder-scar` cardioscar arm

> Checks the new arm against real cohort data on the workstation, one claim per step.

Each step states what you should see.
A step that does not match is a finding: record it and keep going.

Nothing here writes over a delivered file.
Steps 6 onward write into `<subject>/scar/` and derived names under `<subject>/lge/`.

**Before step 1:** a machine with the Stanford project root, the `cemrg-bivbuilder` and `cardioscar` conda environments, and the T400.

> The arm was only ever run against synthetic data on a laptop. More in §A1.

# Part I — Procedure

## 1. Set the variables

```shell
ROOT_DIR=/data/15_lge_ventricle_interp/02_project_stanford
LIST=$HOME/research/cemrg.research-stanford-data/ready_subjects.txt
BIVB=$HOME/dev/python/cemrg-bivbuilder

DEV=AJR5d03314     # the good case: 1.2 mm offset, 79.8% containment
BAD=AJR5d03338     # the poor case: 15.6 mm, 24.5%
NOSCAR=AJR5d032e2  # no label-3 voxels at all

conda activate cemrg-bivbuilder
```

## 2. Install and run the unit tests

```shell
cd $BIVB && git pull
pip install -e .
pytest tests/ -q
```

Expect `42 passed`.

`pip install -e .` is required: `bivbuilder-contour` is a new entry point.

```shell
which bivbuilder-contour
```

## 3. Check the arm split

```shell
bivbuilder-scar --help
bivbuilder-contour --help
```

`bivbuilder-scar` lists `segment, align, mask, prepare, train, apply, zero`.
`bivbuilder-contour` lists `extract, detect, to-nifti, register, tag`.

Neither lists the other's modes.

### 3.1 Check the registry wiring (Optional)

```shell
bivbuilder config validate -r $ROOT_DIR
```

Expect 18 lines, all `OK`, covering `anatomy:`, `scar:` and `contour:`.

## 4. Add the new config keys

```shell
bivbuilder config set cardioscar_dir $HOME/opt/anaconda3/envs/cardioscar/bin -r $ROOT_DIR
bivbuilder config get cardioscar_dir -r $ROOT_DIR
```

The existing `config.yaml` is not regenerated, so the `cardioscar:` block is absent until you set a key.
Defaults apply meanwhile.

```shell
# bivbuilder config init -r /tmp/probe
# Optional: render a fresh config elsewhere to read the full cardioscar: block
# with its inline help, without touching the project config.
```

## 5. Confirm no flip happens without the flag

**This is the claim to check first.**
Run it on a subject before setting `flip_lge`.

```shell
bivbuilder config get flip_lge -p $DEV -r $ROOT_DIR
ls $ROOT_DIR/$DEV/lge/*_flipped.nii.gz 2>/dev/null

bivbuilder-scar align -r $ROOT_DIR -p $DEV
ls $ROOT_DIR/$DEV/lge/*_flipped.nii.gz 2>/dev/null
```

No `*_flipped.nii.gz` should exist either before or after.

```shell
grep '"segmentation"' $ROOT_DIR/$DEV/scar/${DEV}_scar_align.json
```

Expect `${DEV}_lge_seg.nii.gz`, the delivered name, with no `_flipped`.

> The arm reads the delivered pair unchanged unless `flip_lge` is true.

## 6. Set the flip and confirm it takes effect

```shell
bivbuilder config set flip_lge true -p $DEV -r $ROOT_DIR
bivbuilder-scar align -r $ROOT_DIR -p $DEV --force

grep '"segmentation"' $ROOT_DIR/$DEV/scar/${DEV}_scar_align.json
ls -la $ROOT_DIR/$DEV/lge/*_flipped.nii.gz
```

Now expect `${DEV}_lge_seg_flipped.nii.gz`, and two flipped files on disk.

```shell
ls -la $ROOT_DIR/$DEV/lge/${DEV}_lge.nii.gz $ROOT_DIR/$DEV/lge/${DEV}_lge_seg.nii.gz
```

The two delivered files must be unchanged.
Compare their timestamps against what they were before step 5.

## 7. Check the alignment numbers against the cohort

```shell
for ID in $DEV $BAD; do
    bivbuilder config set flip_lge true -p $ID -r $ROOT_DIR
    bivbuilder-scar align -r $ROOT_DIR -p $ID --force
done

python3 -c "
import json, glob, os
for f in sorted(glob.glob('$ROOT_DIR/*/scar/*_scar_align.json')):
    d = json.load(open(f))
    print(f\"{d['patient_id']:<12} {100*d['containment_before']:5.1f}% -> \"
          f\"{100*d.get('containment_after', d['containment_before']):5.1f}%  \"
          f\"offset {d.get('offset_norm_mm', 0):5.1f}mm  kept={d['translated']}\")
"
```

Expect `$DEV` at about **79.8%** and **1.2 mm**, with `kept=False`.
Expect `$BAD` at about **24.5%** and **15.6 mm**.

`$BAD` is the subject that should exercise the revert-if-worse branch.
Record whether it kept or reverted.

> These are the numbers from the 2026-09-01 cohort measurement. More in §A2.

## 8. Mask, and check it matches the imatools route

```shell
bivbuilder-scar mask -r $ROOT_DIR -p $DEV
```

```shell
conda activate imatools-dev
LGE=$ROOT_DIR/$DEV/lge
imatools-segmentation extract-label \
    -in $LGE/${DEV}_lge_seg_flipped.nii.gz -l 1 2 3 4 \
    -out /tmp/ref_myomask.nii.gz --overwrite
imatools-segmentation mask-inverse \
    -in $LGE/${DEV}_lge_flipped.nii.gz \
    -mask /tmp/ref_myomask.nii.gz \
    -out /tmp/ref_lge_masked.nii.gz --overwrite
conda deactivate
```

```shell
conda activate cemrg-bivbuilder
python3 -c "
import SimpleITK as sitk, numpy as np
a = sitk.ReadImage('$ROOT_DIR/$DEV/lge/${DEV}_lge_masked.nii.gz')
b = sitk.ReadImage('/tmp/ref_lge_masked.nii.gz')
aa, bb = sitk.GetArrayFromImage(a), sitk.GetArrayFromImage(b)
print('arrays identical:', np.array_equal(aa, bb))
print('spacing  match:', np.allclose(a.GetSpacing(), b.GetSpacing()))
print('origin   match:', np.allclose(a.GetOrigin(), b.GetOrigin()))
print('direction match:', np.allclose(a.GetDirection(), b.GetDirection()))
"
```

All four must print `True`.

This is the one step that proves the `imatools-dev` dependency can be dropped.

### 8.1 Check the stale-mask guard (Optional)

```shell
bivbuilder-scar mask -r $ROOT_DIR -p $DEV
bivbuilder-scar mask -r $ROOT_DIR -p $DEV --no-include-bloodpool
```

The first prints `mask skip`.
The second prints `mask: re-running — it kept labels [1, 2, 3, 4], this run wants [2, 3, 4]`.

```shell
bivbuilder-scar mask -r $ROOT_DIR -p $DEV --force
```

Restore the default before step 9.

## 9. Prepare, and check the node count

```shell
bivbuilder-scar prepare -r $ROOT_DIR -p $DEV
```

Expect **34,156 of 66,490 nodes (51.4%)** on the `lge` arm.
No `LOW NODE COUNT` warning.

```shell
bivbuilder-scar prepare -r $ROOT_DIR -p $NOSCAR
```

`$NOSCAR` should still produce a `.npz`.
Record its node count.

## 10. Train, and check the per-arm guard

```shell
time bivbuilder-scar train -r $ROOT_DIR -p $DEV
```

Expect about 5 minutes per arm on the T400.

Confirm the GPU is used, not the CPU fallback.

```shell
rm $ROOT_DIR/$DEV/scar/model_weights_lge_masked.pth
bivbuilder-scar train -r $ROOT_DIR -p $DEV
```

Expect exactly two lines: `skip [seg]` and `train [lge]`.
Only the deleted arm rebuilds.

This is the bug the CLI exists to prevent.

## 11. Apply, and confirm `raw_lge` appears

```shell
bivbuilder-scar apply -r $ROOT_DIR -p $DEV
```

Expect `fields on ...: ['scar_probability', 'scar_uncertainty', 'raw_lge']` and three `min/mean/max` lines.

`raw_lge` must be present.
It is in raw LGE intensity units, so expect a range in the hundreds, not 0–1.

No `NO raw_lge` warning.
That warning is the only check needed on the build behind either backend: a build too old to persist an intensity range cannot produce the field, and this is where it shows.

> The 36 existing checkpoints from the first cohort run cannot produce it. More in §A3.

## 12. Zero, and confirm `raw_lge` is covered

```shell
bivbuilder-scar zero -r $ROOT_DIR -p $DEV
```

Expect three `zeroed N nodes` lines, one of them `raw_lge`, with a non-zero `sum outside LV was`.

```shell
python3 -c "
import pyvista as pv, numpy as np
m = pv.read('$ROOT_DIR/$DEV/scar/${DEV}_myo_scar_lge_masked_lvfield.vtk')
tags = np.asarray(m.cell_data['elemTag'])
rv = np.setdiff1d(np.arange(m.n_points),
                  np.asarray(m.extract_cells(np.flatnonzero(tags == 1))
                              .point_data['vtkOriginalPointIds']))
print('cells kept:', m.n_cells, ' tags:', sorted(np.unique(tags).tolist()))
for name in m.point_data.keys():
    v = np.asarray(m.point_data[name])
    if v.dtype.kind == 'f':
        print(f'  {name:<20} max outside LV = {v[rv].max() if len(rv) else 0}')
"
```

Every float field must show `max outside LV = 0.0`.
`tags` must still be `[1, 2]` and the cell count unchanged.

This is the fix for the bug that left `raw_lge` un-zeroed.

## 13. Check the Docker backend

```shell
docker pull cemrg/cardioscar:0.3.0
bivbuilder config set cardioscar_dir null -r $ROOT_DIR
bivbuilder config get cardioscar.docker_image -r $ROOT_DIR
```

The image must be `cemrg/cardioscar:0.3.0`.
Never `cardioscar:dev` — that is one laptop's development artefact, not a release.

```shell
cp -r $ROOT_DIR/$DEV/scar /tmp/scar_local_backup
rm $ROOT_DIR/$DEV/scar/training_*.npz $ROOT_DIR/$DEV/scar/model_weights_*.pth
bivbuilder-scar prepare -r $ROOT_DIR -p $DEV
```

The command line should start `docker run --rm --user` and every path passed to cardioscar should start `/subject/`.

```shell
python3 -c "
import numpy as np
a = np.load('$ROOT_DIR/$DEV/scar/training_lge_masked.npz')
b = np.load('/tmp/scar_local_backup/training_lge_masked.npz')
print('same keys:', sorted(a.files) == sorted(b.files))
for k in a.files:
    print(f'  {k:<16} allclose={np.allclose(a[k], b[k])}')
"
```

`prepare` is deterministic, so the two backends should agree exactly.
`train` is not: compare its outputs by field statistics, not by equality.

Check the key sets too, not just the shared values:

> This is the first time the two backends meet on the same build. More in §A5.

```shell
python3 -c "
import numpy as np
a = np.load('$ROOT_DIR/$DEV/scar/training_lge_masked.npz')
b = np.load('/tmp/scar_local_backup/training_lge_masked.npz')
print('docker only:', sorted(set(a.files) - set(b.files)))
print('local  only:', sorted(set(b.files) - set(a.files)))
"
```

Both lines must be empty.
`local only: ['intensity_max', 'intensity_min']` means the image is older than 0.3.0 and cannot produce `raw_lge`.

```shell
bivbuilder config set cardioscar_dir $HOME/opt/anaconda3/envs/cardioscar/bin -r $ROOT_DIR
cp /tmp/scar_local_backup/* $ROOT_DIR/$DEV/scar/
```

Restore local mode before step 14.

## 14. Check the provenance sidecar

```shell
cat $ROOT_DIR/$DEV/scar/${DEV}_scar_run.json
```

Expect one block per mode run, each carrying `backend`, `arms` and `ran`.

Under local mode expect `"commit"` to hold a 40-character SHA.
It should be `f58dd83945c4ca229aa5e2bc3638a884d57d98c7` for the `v0.3.0-raw_lge` checkout.

Under Docker expect `"image": "cemrg/cardioscar:0.3.0"`.

## 15. Run the cohort

```shell
for ID in $(cat $LIST); do
    bivbuilder config set flip_lge true -p $ID -r $ROOT_DIR
done
```

Run steps 3 and 4 of `runbook_cardioscar.md` over the cohort first, then:

```shell
for ID in $(cat $LIST); do
    echo "=== $ID ==="
    for MODE in align mask prepare train apply zero; do
        bivbuilder-scar $MODE -r $ROOT_DIR -p $ID || break
    done
done 2>&1 | tee $HOME/cardioscar_acceptance_$(date +%Y%m%d).log
```

Expect about 170 minutes on the T400 for 18 subjects, 68 arms.

### 15.1 Read the results (Optional)

```shell
grep -c "LOW NODE COUNT" $HOME/cardioscar_acceptance_*.log
grep -c "NO raw_lge"     $HOME/cardioscar_acceptance_*.log
grep    "NO SCAR"        $HOME/cardioscar_acceptance_*.log
```

Expect zero `NO raw_lge`.
Expect `NO SCAR` for `$NOSCAR` only.

```shell
grep -l '"translated": true' $ROOT_DIR/*/scar/*_scar_align.json | wc -l
```

The 2026-09-01 measurement said a centroid translation helps 12 of 18 and hurts 5.
With the one-point threshold, expect somewhere near 12 kept.

## 16. Compare against the old cohort output (Optional)

The first cohort run wrote `*_lvonly.vtk` under the same `scar/` folders.
Those files are legacy: their checkpoints predate 0.3.0, so they carry no `raw_lge`.

```shell
ls $ROOT_DIR/$DEV/scar/*_lvonly.vtk 2>/dev/null
```

Keep them or delete them; nothing in the arm reads them.

`render_scar_grid.py` still builds paths from `_lvonly` and will not find the new `_lvfield` files.

> Not updated. More in §A4.

# Part II — Evidence

## A1. What was verified before this runbook

The arm was exercised end to end on 2026-09-17, on a laptop with no CUDA and no cohort data, against synthetic images and meshes, driving the real `cardioscar` binary in local mode.

Confirmed there: all six modes chain; `raw_lge` is emitted by a 0.3.0-trained checkpoint and zeroed by `zero`; the per-arm guard rebuilds only the deleted arm; local mode derives the checkout commit; `mask` preserves spacing and origin and re-runs when `flip_lge` or the label list changed.

Unit tests cover argv construction, the guards, both backends' path handling, masking numerics, the align accept/reject branches, and field discovery.
None of them touches real data or launches a process.

Steps 7, 9, 10, 11 and 13 above are the ones that cannot be faked.

## A2. The alignment numbers

Measured over 18 subjects on 2026-09-01: offset median **8.4 mm** (range 1.2–29.6), containment median **51.3%** (range 4.1–79.8).
Six subjects exceed 10 mm: `032a4`, `032be`, `032e2`, `03326`, `03338`, `0333e`.

`AJR5d03314` is the best subject at 1.2 mm and 79.8%.
Every registration variant tried made it worse, which is why there is no registration step.

`AJR5d032e2` at 29.6 mm and 4.1% is broken independently of alignment: its segmentation carries labels `[0, 1, 2]` over 4 slices and no scar.

A cohort-wide LV-centroid translation improves 12 of 18 and worsens 5, worst −12.5 points on `AJR5d0333e`.
`align` decides per subject on re-measured containment instead.

Containment cannot reach 100%: the segmentation labels a dozen thick slices while the mesh spans the full LV.

## A3. Why `raw_lge` needs a re-run

`raw_lge` appears only when the checkpoint carries a persisted intensity range, which means it was trained from image input under 0.3.0 or later.

The 36 checkpoints from the first cohort run are legacy.
`training_lge_masked.npz` carries `coordinates, group_ids, group_sizes, intensities, scaler_max, scaler_min` and no `intensity_min`/`intensity_max`.
`model_weights_lge_masked.pth` carries `dataset_info, history, hyperparameters, model_state_dict` and no intensity range.

Re-running `apply` on one of those cannot produce `raw_lge`.
Both `prepare` and `train` have to be re-run, which is why step 15 is a full cohort rebuild rather than a re-apply.

`cardioscar --version` reports `0.2.0` from a hard-coded literal at `src/cardioscar/cli.py:43` while the package metadata says `0.3.0`.
Nothing gates on that string, and step 14 checks the commit instead.

## A4. Known gaps

+ **`render_scar_grid.py` was not updated.** It lives in `cemrg.research-stanford-data/scripts/` and builds its paths from `_lvonly`, which `zero` no longer writes. Its `--clim 0.0 1.0` also needs a data-driven range under `raw_lge`. Deferred deliberately.
+ **There is no `report` mode.** Stage 14 of the old runbook has no equivalent in the arm.
+ **`scar segment` does not record whether it ran flipped.** If a subject's VentriScar segmentation was produced with `flip_lge` already set, the arm would flip it a second time and invert it. The whole Stanford cohort is in the other regime, so this does not bite here. It shows up as near-zero containment at step 7.
+ **The aligned mesh is VTK only.** No `.pts`/`.elem` pair is written for it, because nothing downstream reads one yet.

## A5. Backend parity is not established

The two backends have **not** been compared on the image that will actually run.

A comparison was made on 2026-09-17 between the local conda checkout and an image tagged `cardioscar:dev`, and the two disagreed: `cardioscar:dev` wrote an `.npz` with no `intensity_min`/`intensity_max`, which is the range `raw_lge` depends on.

That result is void.
`cardioscar:dev` is a development artefact local to one laptop and is not the fallback image.
It is not `cemrg/cardioscar:0.3.0` and must not be used.

What the comparison does show is that the arm's Docker path builds a working command: the run reached the container, mounted the subject folder, translated every path to `/subject/...`, and produced a valid `.npz` whose shared arrays matched the local run exactly.
The plumbing works. Which build sits behind it was not controlled.

Step 13 is therefore the first real parity test.
