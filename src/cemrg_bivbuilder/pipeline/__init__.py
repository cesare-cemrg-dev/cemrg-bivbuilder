"""Orchestration layer (the "process handlers").

These functions own I/O, path wiring, environment, and sequencing; they take
the ``Subject`` / ``Params`` contracts and call into pycemrg for the science.
The ``cli`` package is a thin dispatcher over this layer, and a future master
driver wires these same functions into the full DAG.

Populated per phase: ``labels`` (Phase 0), ``anatomy`` (Phase 1),
``scar`` (Phase 2).
"""
