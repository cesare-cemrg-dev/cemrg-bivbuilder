"""click entrypoints for cemrg-bivbuilder.

Thin CLI layer: parse args, build the ``Subject`` / ``Params`` contracts, and
dispatch into ``cemrg_bivbuilder.pipeline``. No science, no I/O beyond wiring.

Entrypoints (wired in pyproject ``[project.scripts]``):
  bivbuilder          cross-cutting: config / status / labels
  bivbuilder-scar     scar arm modes
  bivbuilder-anatomy  anatomy arm modes
"""
