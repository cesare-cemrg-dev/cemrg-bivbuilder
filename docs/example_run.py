"""Canonical orchestrator for a pycemrg-suite project.

Demonstrates the suite's wiring pattern:
  - setup_logging configures the root logger once, here in the orchestrator.
  - LabelManager translates anatomical names <-> integer labels.
  - OutputManager owns the output directory and filename prefix.
  - CommandRunner executes external tools safely.

Library code under src/ should accept these objects as dependencies and
remain stateless. The orchestrator is the only place that touches the
filesystem, environment, or process boundary.
"""

import logging
from pathlib import Path

from pycemrg.core.logs import setup_logging
from pycemrg.data import LabelManager
from pycemrg.files import OutputManager
from pycemrg.system import CommandRunner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    setup_logging(log_level=logging.INFO, log_file=OUTPUT_DIR / "run.log")
    log = logging.getLogger(__name__)

    # Generate config/labels.yaml first with: pycemrg init-labels -o config/labels.yaml
    labels = LabelManager(CONFIG_DIR / "labels.yaml")
    log.info("Loaded %d label definitions", len(labels._labels))

    outputs = OutputManager(output_dir=OUTPUT_DIR, output_prefix="case01")
    runner = CommandRunner(logger=log)

    # Replace this block with your real pipeline. The pattern is:
    #   1. Resolve names/groups -> integer tags via labels.
    #   2. Compose output paths via outputs.get_path("_suffix.ext").
    #   3. Hand cmd + expected_outputs to runner.run().
    log.info("Example wiring complete. Output dir: %s", outputs.output_dir)


if __name__ == "__main__":
    main()
