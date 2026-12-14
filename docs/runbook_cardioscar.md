# Scar interpolation — the `bivbuilder-scar` cardioscar arm

> Takes an LGE volume and a myocardium model to a continuous scar field on the mesh, one subject at a time.

This replaces the hand-driven `scar_interpolation_batch.md`: 14 numbered stages across three conda environments become seven modes in one.

**Before step 1 you need**, per subject, under `<data_root>/<patient_id>/`:

+ `lge/<id>_lge.nii.gz` — the delivered LGE, never modified
+ `lge/<id>_lge_seg.nii.gz` — the VentriScar segmentation, from `bivbuilder-scar segment`
+ `anatomy/model/refined/<id>_myo.{pts,elem}` — the myocardium model, from `bivbuilder-anatomy model`

# Part I — Procedure

## 1. Set the variables

```shell
ROOT_DIR=/data/15_lge_ventricle_interp/02_project_stanford
LIST=$HOME/research/cemrg.research-stanford-data/ready_subjects.txt
ID=AJR5d03314

conda activate cemrg-bivbuilder
```

Every step below runs in `cemrg-bivbuilder`.
There is no second `conda activate`.

> `imatools-dev` is no longer needed. More in §A1.

## 2. Configure the backend, once per machine

```shell
bivbuilder config set cardioscar_dir $HOME/opt/anaconda3/envs/cardioscar/bin -r $ROOT_DIR
```

Point it at the directory holding the binary, not at the binary.
Leave it unset to run `cardioscar.docker_image` instead.

```shell
# bivbuilder config set cardioscar.docker_image cemrg/cardioscar@sha256:<digest> -r $ROOT_DIR
# unsure: the default is the cemrg/cardioscar:0.3.0 tag, not a pinned digest.
# Set this if a run has to be reproducible later.
```

> Local is the faster backend where a GPU is present. More in §A2.

### 2.1 Check the config resolves (Optional)

```shell
bivbuilder config validate -m scar:prepare -r $ROOT_DIR
bivbuilder status -r $ROOT_DIR -p $ID
```

`status` groups the cardioscar artefacts under `cardioscar:`.
A `--` there means the mode has not run yet.

## 3. Build the world-space mesh

Run this after `bivbuilder-anatomy model`.

```shell
bivbuilder-anatomy world -r $ROOT_DIR -p $ID
```

This writes `<id>_myo_world.{pts,elem,vtk}` and
`<id>_heart_mesh_world.{pts,elem,vtk}`.
No `-scale` anywhere: the transform already emits millimetres.

The `.lon` is not carried across.
Fibre vectors are tangent directions, so they need `normalise(A[:3,:3] @ v)`
applied, not a copy — the affine carries rotation and an anisotropic stretch.
Today's `.lon` is a placeholder, so nothing is lost.

> `world` prints `in-segmentation X% -> Y%` per mesh. The `[model]` line should land at 86.3–92.8%, `[heart]` at 90% or better.

Add `--force` to rebuild, `--no-check` to skip the verification.

## 4. Set the flip, once per subject

```shell
bivbuilder config set flip_lge true -p $ID -r $ROOT_DIR
```

Set this for every subject in the Stanford cohort.

> Check §A3 before setting it on a subject from another cohort.

## 5. Measure the alignment

```shell
bivbuilder-scar align -r $ROOT_DIR -p $ID
```

Read `containment_before` from `$ROOT_DIR/$ID/scar/${ID}_scar_align.json`.
Expect 24–80%, median about 51%.
Below 10% means step 3 or step 4 went wrong for this subject.

A translated mesh is written only when it improved containment by at least one point.
Its absence is a result, not a failure.

> The LGE is never resampled. The mesh moves to meet it. More in §A4.

## 6. Mask the LGE to myocardium and scar

```shell
bivbuilder-scar mask -r $ROOT_DIR -p $ID
```

Writes `<id>_lge_myomask.nii.gz`, `<id>_lge_masked.nii.gz` and `<id>_lge_seg_masked.nii.gz`.

```shell
# bivbuilder-scar mask -r $ROOT_DIR -p $ID --no-include-bloodpool
# unsure: excluding the blood pool makes a poor alignment more visible.
# Use it as a diagnostic on a subject that looks wrong, not as the default.
```

> `NO SCAR` in the output means the subject has no label-3 voxel. More in §A5.

## 7. Prepare the training data

```shell
bivbuilder-scar prepare -r $ROOT_DIR -p $ID
```

Runs both arms.
Expect roughly half the model's nodes to be retained.

Stop and go back to step 3 if the output says `LOW NODE COUNT`.

### 7.1 Inspect the slices (Optional)

```shell
$HOME/opt/anaconda3/envs/cardioscar/bin/cardioscar-utils image-to-slices \
    --image $ROOT_DIR/$ID/lge/${ID}_lge_masked.nii.gz \
    --output-dir $ROOT_DIR/$ID/scar/slices \
    --slice-axis z
```

Open the `.vtk` planes in ParaView against `${ID}_myo_world.vtk`.
Each plane sits in physical space, so the two overlay directly.

## 8. Train

```shell
bivbuilder-scar train -r $ROOT_DIR -p $ID
```

About 5 minutes per arm.

```shell
# bivbuilder-scar train -r $ROOT_DIR -p $ID --cpu
# Use if the T400 runs out of memory. 48 cores behind the fallback.
```

Delete one arm's `.pth` and re-run to rebuild only that arm.

> The guard is per arm. More in §A6.

## 9. Apply

```shell
bivbuilder-scar apply -r $ROOT_DIR -p $ID
```

Check the output lists `raw_lge` among the fields.

Re-run steps 7 and 8 with `--force` if it does not.

> `raw_lge` is the primary field. More in §A7.

## 10. Zero the field outside the LV

```shell
bivbuilder-scar zero -r $ROOT_DIR -p $ID
```

Writes `<id>_myo_scar_<arm>_masked_lvfield.vtk`.

Every float field is zeroed, `raw_lge` included.

> The file is not LV-only. More in §A8.

## 11. Run the cohort

```shell
for ID in $(cat $LIST); do
    echo "=== $ID ==="
    bivbuilder-scar align   -r $ROOT_DIR -p $ID || continue
    bivbuilder-scar mask    -r $ROOT_DIR -p $ID || continue
    bivbuilder-scar prepare -r $ROOT_DIR -p $ID || continue
    bivbuilder-scar train   -r $ROOT_DIR -p $ID || continue
    bivbuilder-scar apply   -r $ROOT_DIR -p $ID || continue
    bivbuilder-scar zero    -r $ROOT_DIR -p $ID || continue
done 2>&1 | tee $HOME/cardioscar_$(date +%Y%m%d).log
```

Every mode skips a subject whose output exists.
Interrupt any stage and re-run the loop.

Steps 3 and 4 are not in the loop: run them over the cohort first.

### 11.1 Check the cohort (Optional)

```shell
printf "%-12s %-8s %-8s %-8s\n" ID prepare train lvfield
for ID in $(cat $LIST); do
    SC=$ROOT_DIR/$ID/scar
    printf "%-12s %-8s %-8s %-8s\n" $ID \
        "$([ -f $SC/training_seg_masked.npz ]      && echo OK || echo --)" \
        "$([ -f $SC/model_weights_seg_masked.pth ] && echo OK || echo --)" \
        "$([ -f $SC/${ID}_myo_scar_seg_masked_lvfield.vtk ] && echo OK || echo --)"
done
```

```shell
grep -l '"translated": true' $ROOT_DIR/*/scar/*_scar_align.json
```

The second command lists the subjects whose mesh was translated.

# Part II — Evidence

## A1. Environments

The arm runs entirely in `cemrg-bivbuilder`.

The old stage 7 shelled into `imatools-dev` for `imatools-segmentation mask-inverse`, which exists only on that environment — the `imatools` environment tracks `main` and fails with `invalid choice: 'mask-inverse'`.
Running stage 7 on the wrong environment was the most documented failure in the project.

`bivbuilder-scar mask` reimplements the rule in-process.
It is `keep_labels` from `pycemrg-image-analysis` for the mask, then `simple_mask_inverse`'s body: `masked[mask == 0] = 0` followed by `CopyInformation`, which is `imatools/core/image.py:350`.
No resampling, no tolerance, input dtype and geometry preserved.

## A2. The two backends

| | Local (`cardioscar_dir`) | Docker |
| --- | --- | --- |
| torch | 2.10.0+cu128, uses the T400 | 2.14.0+cpu |
| Cohort cost, 68 arms | ~170 min | ~8–14 h |
| Plumbing | none | bind mount, container-path translation, uid/gid |

Local mode injects an explicit environment rather than inheriting the shell's, so the arm behaves the same whether or not the `cardioscar` environment is active.

**Not every cardioscar build emits `raw_lge`.**
It appears only when the build persists an intensity range into the `.npz`, which 0.3.0 does and earlier builds do not.
Step 9 checks for it, and there is nothing to check earlier: `apply` warns `NO raw_lge` when the checkpoint cannot produce the field.

`cardioscar --version` is not recorded anywhere and must not be gated on.
It reads a hard-coded `0.2.0` literal at `src/cardioscar/cli.py:43` that was never bumped, while the package metadata says `0.3.0`.
The run sidecar records the checkout's commit instead, derived at run time.

## A3. The flip

The LGE and its segmentation are upside-down relative to the CINE, and so relative to the model.
17 of 17 subjects where the LV long axes agree well enough to call it are reversed.
Axis 2 is the slice axis on all 33 subjects carrying an LGE: in-plane 0.55–1.56 mm against 8–12 mm through-plane.

`flip_lge` writes derivatives named `<stem>_flipped.nii.gz` and leaves the delivered files alone.
They are regenerated on every call, so a re-run cannot double-flip.

**The arm flips both the volume and the segmentation.**
That is correct when VentriScar ran on the as-delivered volume, which is the case for the whole Stanford cohort — `flip_lge` was unset when `scar segment` ran.

It is wrong for a subject where `scar segment` itself ran with `flip_lge` set: that segmentation is already in the flipped frame, and flipping it again inverts it.
Nothing on disk records which regime a segmentation came from.
A double flip shows up as near-zero containment at step 5.

The masked filenames do not encode the flip.
`<subject>/scar/<id>_scar_mask.json` records it, and `mask` re-runs itself when that sidecar disagrees with the current flag.

## A4. Registration, and why there is none

MIRTK was wired in, tested on two subjects on 2026-09-01, and removed.
It made a well-aligned subject worse.

| variant | `AJR5d03314` | `AJR5d03338` |
| --- | ---: | ---: |
| baseline, no registration | **1.2 mm / 79.5%** | 15.6 mm / 24.5% |
| `Rigid`, no invert | 7.6 mm / 66.7% | 17.2 mm / 22.8% |
| `Rigid+Affine`, no invert | 49.6 mm / 11.7% | 20.7 mm / 17.3% |
| LV centroid translation | 0.0 mm / 79.0% | 0.0 mm / 53.4% |

CINE and LGE share a prescription — identical direction matrices, both 512×512×12 — so the bodies are already aligned and a full-FOV rigid fit correctly returns near identity.
The real error is heart-only motion inside a static body, which whole-image registration cannot see.

A cohort-wide LV-centroid translation lifts the median containment from 51.3% to 61.4%, but improves only 12 of 18 subjects and worsens 5, worst −12.5 points on `AJR5d0333e`.
The mesh LV spans the whole ventricle while the segmentation labels a dozen thick slices, so the two centroids are not equivalent landmarks.

`align` therefore decides per subject: measure, translate, measure again, keep only if containment improved by `cardioscar.min_align_gain` points.
The part of the shift along the LGE slice normal is capped at `cardioscar.max_align_through_plane_mm` (default 10 mm; 0 turns it off): with a short LGE stack the centroid offset can slide the mesh 2 to 4 cm through-plane, which is an artefact (Stanford 2026-12-14: 0331f, 03337, 03300).
That keeps the 12 and drops the 5 with no cohort-level judgement call.

Containment cannot reach 100%.
Many mesh nodes have no label to land on at any alignment.
The best subject observed is `AJR5d03314` at 79.8%.

## A5. Masking

The myocardium model is biventricular.
VentriScar labels the LV only: `1 LV_BP, 2 LV_MYO, 3 + 4 scar`, with no RV label.
LGE intensity sampled over the RV carries no scar information.

`cardioscar.mask_labels` defaults to `[1, 2, 3, 4]`, blood pool included.
Label 4 is empty in all 18 subjects, so the list selects `{1, 2, 3}` in practice.
Label 4 stays in the default because it is part of the scheme and appears in other cohorts.

Masking bakes VentriScar's errors into the training data.

`AJR5d032e2` has zero label-3 voxels and 4 labelled slices.
Both arms train toward an all-zero field.
Keep it as a negative control; the arm warns and records `scar_voxels: 0`.

After masking, `0.0` means "outside the mask", which is what makes `prepare --exclude-zero-intensity` correct.
The two cannot be separated — never run `prepare` against an unmasked image.

## A6. The per-arm guard

The old stages 10 and 11 guarded on `*_seg_masked.*` while their loop bodies wrote both arms.
The cohort printed `skip AJR5d03297` and never trained `model_weights_lge_masked.pth`, leaving 17 files on disk instead of 18, unnoticed for a day.

Every mode here checks each arm against its own output before running it.
This is the bug the CLI exists to prevent.

## A7. `raw_lge` is the primary field

`cardioscar apply` under 0.3.0 writes `scar_probability`, `scar_uncertainty` and `raw_lge`.
`raw_lge` is the mean prediction denormalised to raw LGE intensity units — the interpolated signal, not a probability — so it is what downstream wall-thickness and scar-mapping consumers should read.

It appears **only** when the checkpoint carries a persisted intensity range, which means it was trained from image input under 0.3.0 or later.

The 36 checkpoints from the first cohort run are legacy.
`training_lge_masked.npz` carries `coordinates, group_ids, group_sizes, intensities, scaler_max, scaler_min` and no `intensity_min`/`intensity_max`; `model_weights_lge_masked.pth` carries `dataset_info, history, hyperparameters, model_state_dict` and no intensity range.
Re-running `apply` on one of those cannot produce `raw_lge`.
Both `prepare` and `train` have to be re-run.

`scar_probability` and `scar_uncertainty` stay available and stay useful as the cross-check on a subject whose `raw_lge` looks wrong.

`--threshold` is not exposed.
`--slice-thickness-padding` is not exposed either: it is a documented no-op at `utilities/io.py:174`.

## A8. `_lvfield`, not `_lvonly`

The output of step 10 is **not** an LV-only mesh.
Every cell survives and the file still carries `elemTag` 1 and 2.
Only the scalar fields are zeroed outside the LV, which is what the name says.

The RV therefore reads as zero, not as absent.
In `inferno`, 0 is black, so on an anterior view the RV is a black mass indistinguishable from LV with no scar.
The posterior view carries the information.

The fields to zero are discovered at run time — every float point array, minus `vtkOriginalPointIds` and any integer array.
The previous hard-coded `("scar_probability", "scar_uncertainty")` silently left `raw_lge` un-zeroed outside the LV, and appending one name would only have deferred the same bug to the next field.

`--lv-tag` defaults to 1.
The myocardium model has a project-wide target registry, `config/anatomy/model_labels.yaml`: `LV_myo: 1, RV_myo: 2`.
Every `<id>_myo.elem` in this cohort carries exactly tags `{1, 2}`.

## A9. Per-subject files

```
<subject>/anatomy/heart_mesh/
    <id>_heart_mesh_world.{pts,elem,vtk}          step 3      <- the ParaView check mesh
<subject>/anatomy/model/refined/
    <id>_myo.{pts,elem,lon,vtk}                   bivbuilder-anatomy model
    <id>_myo_world.{pts,elem,vtk}                 step 3      <- the mesh used from step 7 on
    <id>_myo_world_aligned.vtk                    step 5      <- only when the translation helped
<subject>/lge/
    <id>_lge.nii.gz                               delivered, never modified
    <id>_lge_seg.nii.gz                           VentriScar, never modified
    <id>_lge_flipped.nii.gz                       steps 5-6, under flip_lge
    <id>_lge_seg_flipped.nii.gz                   steps 5-6, under flip_lge
    <id>_lge_myomask.nii.gz                       step 6
    <id>_lge_masked.nii.gz                        step 6
    <id>_lge_seg_masked.nii.gz                    step 6
<subject>/scar/
    <id>_scar_align.json                          step 5
    <id>_scar_mask.json                           step 6
    <id>_scar_run.json                            steps 7-9   provenance
    training_lge_masked.npz                       step 7
    training_seg_masked.npz                       step 7
    model_weights_lge_masked.pth                  step 8
    model_weights_seg_masked.pth                  step 8
    <id>_myo_scar_lge_masked.vtk                  step 9
    <id>_myo_scar_seg_masked.vtk                  step 9
    <id>_myo_scar_lge_masked_lvfield.vtk          step 10
    <id>_myo_scar_seg_masked_lvfield.vtk          step 10
```

`cardioscar apply` saves through `pv.read` then `save` (`cardioscar/utilities/io.py:100`), and PyVista preserves cell data, so `elemTag` survives into step 10.

## A10. Still open

+ **The cohort has not been re-run under this arm.** Nothing here has been executed against real subject data — see §A11.
+ **`render_scar_grid.py` has not been updated.** It builds its paths from `_lvonly`, which step 10 no longer writes. It lives in `cemrg.research-stanford-data/scripts/`, not here. Its `--clim 0.0 1.0` also needs a data-driven range under `raw_lge`.
+ **The per-subject offset is unresolved.** Two candidate routes, neither started: solve one displacement per subject against a heart-cropped image, or match the cardiac phase between the CINE time series and the single LGE frame.
+ **`.lon` is a placeholder.** If fibres arrive they transform as `v' = M v` renormalised, not by a rigid rotation — the mesh-to-world matrix is not orthogonal.
+ **What the training loss reports, and whether there is a held-out split.** Not checked. Worth reading before trusting a convergence curve.

## A11. What has been verified

The arm was exercised end to end on 2026-09-17 against **synthetic** data on a laptop with no CUDA, driving the real `cardioscar` binary in local mode.

Confirmed:

+ all six modes run and chain
+ `raw_lge` is emitted by a 0.3.0-trained checkpoint, and is zeroed by step 10
+ the per-arm guard rebuilds only the deleted arm
+ local mode derives the checkout commit for the run sidecar
+ `mask` preserves spacing and origin, and re-runs when `flip_lge` or the label list changed

Not confirmed, and needing the workstation and real data:

+ the containment numbers in §A4 against the cohort
+ `AJR5d03314` reproducing 34,156 of 66,490 nodes at step 7
+ `AJR5d03338` exercising the revert-if-worse branch
+ Docker-backend parity with local
