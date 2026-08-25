# sandbox/

Scratch space for quick, throwaway scripts. **Nothing here is part of the
package**: no registry keys, no click commands, no contracts to satisfy. Write a
file, run it, delete it.

```bash
python sandbox/poke_labels.py
./sandbox/whatever.sh
```

## No reinstall needed

The package is installed editable (`pip install -e .`), so **edits under `src/`
are live immediately** — you only need to reinstall when `[project.scripts]`
entrypoints change in `pyproject.toml`. Scripts here just import the library:

```python
from cemrg_bivbuilder.config import load_subject_cli
from cemrg_bivbuilder.pipeline import labels

subj = load_subject_cli(root="/data/15_lge_ventricle_interp/02_project_stanford",
                        patient_id="AJR5d03297")
print(labels.label_inventory(subj.paths.seg_whole_heart))
print(labels.resolve_label_registry(subj))
```

## Promoted prototypes

`refine_biv.py`, `smooth_refined.py`, `mesh_biv.py` and `refine_myo.py` have
been promoted into the CLI — run **`bivbuilder-anatomy refine` / `smooth` /
`mesh` / `model`** (handlers in `pipeline/anatomy.py`), not the sandbox
scripts. The scripts are kept as a frozen reference; the CLI is the supported
path and may diverge.

Two differences worth knowing if you compare `mesh_biv.py` to the CLI: the
binaries come from config (`m3d_dir` for meshtools3d, `meshtool_dir` /
`carp_install_dir` for meshtool) instead of required flags, and `out_vtk=0` is
the default rather than something you pass every run.

In the anatomy arm, `smooth` is optional but **recommended in practice**
(near-compulsory for a usable mesh):
`segment -> refine -> smooth -> mesh -> model`.

`mesh` also writes the mesh -> world transform, because the mesh has no world
frame without it (segsmooth drops the rotation and mangles the spacing; the
`.inr` format drops the origin). `bivbuilder-anatomy frame` re-runs and verifies
that on its own, and backfills meshes built before it existed.

## Conventions

- Everything here **is tracked**, this README included. (An older note claimed
  the contents were gitignored; they never were — `.gitignore` has no sandbox
  entry.) So a file you add gets committed like any other: keep it runnable,
  or delete it rather than leaving it to rot.
- If a script here gets used a third time, that is the signal to promote it into
  `pipeline/` with a proper contract (Rule of Three), not to polish it in place.
- `scripts/` is different: it holds the legacy numbered orchestrators (1-6),
  which are being retired as the CLI absorbs them. Don't add scratch work there.
- `scripts/utilities/` is for small standalone tools that are *kept* — no
  `Subject`, no config, minimal imports, so they still run when copied next to
  an exported mesh. `apply_mesh_to_world.py` is the first. A sandbox script that
  needs a `Subject` does not belong there.
