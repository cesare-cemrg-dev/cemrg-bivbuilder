"""Project-wide magic constants.

Label/tag integers used by the scar-to-mesh step. These are a temporary
home: the deferred suite-refactor item D (see ``.claude/master_plan.md``)
migrates them into a ``config/labels.yaml`` consumed by
``pycemrg.data.LabelManager``. Until then, centralise them here so the
values are named in one place instead of inlined in ``5_scar_to_mesh.py``.
"""

# Voxel label of LV myocardium in the scar segmentation NIfTI.
MYO_LABEL = 85
# Voxel label of scar in the scar segmentation NIfTI.
SCAR_LABEL = 255
# Element tag written onto scarred mesh elements in the output .elem files.
SCAR_TAG = 37
