#!/usr/bin/env python3
"""
Prototype: resample + smooth the refined anatomy segmentation via segtools.

    python sandbox/smooth_refined.py -r $ROOT_DIR -p AJR5d03297 -e /path/to/segtools \
        [--force] [--resample-spacing R] [--smooth-resolution S]

Reads  subj.paths.seg_anatomy_refined  (the refine-step output; native/coarse
resolution) and writes  subj.paths.seg_anatomy_smooth  — a distinct file, so
the refined source is never mutated and re-runs are safe. The mesh step
(sandbox/mesh_biv.py) prefers the smooth output when present.

--resample-spacing takes one number: isotropic [R, R, R]. --smooth-resolution
is likewise a single isotropic value handed to segsmooth's -r.

Resample should have a home in pycemrg-image-analysis. The smooth
classes/contracts are prototyped here and will move into the library once stable.

TODO(relabel, Phase 2): remap coarse labels -> mesh target labels here (via
LabelManager/LabelMapper) so the tet mesh inherits the final scheme, ordered
relabel -> smooth -> mesh.
"""
from __future__ import annotations

import argparse
import logging
import subprocess

from dataclasses import dataclass
from pathlib import Path
from typing import Union, Optional, Dict, Sequence

from pycemrg.system import CommandRunner
from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("SmoothSegmentation")

from pycemrg_image_analysis.utilities import (
    PyCemrgInterp,
    load_image,
    save_image,
    resample_to_isotropic,
    get_labels_plain,
    keep_largest_structure,
)

# Kept for Phase 2 relabel stage (see module docstring); not yet wired.
from pycemrg.data.labels import LabelManager, LabelMapper  # noqa: F401

from cemrg_bivbuilder.config import load_subject_cli

# constants 
@dataclass
class SmoothSegmentationParameters:
    resolution: float = 0.15
    fuzz: float = 3.0 
    padding: int = 0 

    
    def _parameter_tokens(self, param, size_vector) -> list[str]:
        """Expand a scalar or length-``size_vector`` value into argv tokens.

        Returns one string per value so each becomes a separate argv element
        (segsmooth runs shell-free: ``-r RES RES RES`` needs three tokens, not
        one ``"RES RES RES"`` string).
        """
        if isinstance(param, (float, int)):
            parameter = [param] * size_vector
        elif len(param) == size_vector:
            parameter = param
        else:
            raise ValueError(
                f"Parameter must be a single value or a list of {size_vector}: {param!r}"
            )

        return [str(p) for p in parameter]

    def parse_resolution(self) -> list[str]:
        return self._parameter_tokens(self.resolution, 3)

    def parse_fuzz(self) -> list[str]:
        return self._parameter_tokens(self.fuzz, 1)

    def parse_padding(self) -> list[str]:
        return self._parameter_tokens(self.padding, 3)

@dataclass
class SmoothSegmentationJob:
    in_image: Path 
    out_image: Path 
    tags: list[int]
    params: SmoothSegmentationParameters

    def tags_to_tokens(self) -> list[str]:
        return [str(tag) for tag in self.tags]

class SegtoolsEnvironmentError(RuntimeError):
    pass

class SegtoolsRunner():
    def __init__(
        self, 
        runner: CommandRunner, 
        env_path: Union[str, Path],
        logger: Optional[logging.Logger] = None
    ) : 
        self.runner = runner 
        self.env_path = Path(env_path).expanduser().resolve()
        self.logger = logger or logging.getLogger(__name__)

        if not self.env_path.exists():
            raise FileNotFoundError(
                f"segtools config file not found: {self.env_path}\n"
                f"This file should be generated during segtools installation.\n"
                f"Expected location: <segtools_installation_dir>/.venv/bin/activate"
            )
        
        self.logger.info(f"SegtoolsRunner initialized with config: {self.env_path}")
        self._segtools_env: Optional[Dict[str, str]] = None
        self._installation_root: Optional[Path] = None

    def _load_environment(self) -> Dict[str, str]:
        self.logger.debug("Loading segtools environment")

        env_cmd =  f'source "{self.env_path}" && env'
        try:
            result = subprocess.run(
                env_cmd,
                shell=True,
                executable='/bin/bash',
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            raise SegtoolsEnvironmentError(
                f"Could not load segtools environment from {self.env_path}.\n"
                f"Stderr: {e.stderr}"
            ) from e

        # Parse environment variables from output 
        env_segtools = {}
        for line in result.stdout.splitlines():
            if '=' in line:
                # Split only on first '=' to handle values containing '='
                key, value = line.split('=', 1)
                env_segtools[key] = value
        
        # Validate that expected segtools variables are present
        expected_vars = [
            'PATH',
            'VIRTUAL_ENV'
        ]
        missing_vars = [var for var in expected_vars if var not in env_segtools]
        
        if missing_vars:
            self.logger.error(
                f"segtools environment is missing required variables: {missing_vars}"
            )
            raise SegtoolsEnvironmentError(
                f"segtools environment incomplete. Missing variables: {missing_vars}\n"
                f"The environment folder/file may be corrupted or incomplete."
            )
        
        # Log optional variables that might be present
        optional_vars = ['PYTHONPATH', 'OPAL_PREFIX']
        present_optional = [var for var in optional_vars if var in env_segtools]
        if present_optional:
            self.logger.debug(
                f"Optional segtools variables found: {present_optional}"
            )
        
        self.logger.info(
            f"segtools environment loaded successfully with {len(env_segtools)} variables"
        )
        return env_segtools

    @property 
    def segtools_env(self) -> Dict[str, str]:
        if self._segtools_env is None:
            self._segtools_env = self._load_environment()
        return self._segtools_env

    def run(
        self, 
        cmd: Sequence[Union[str, Path]],
        expected_outputs: Optional[Sequence[Path]] = None,
        cwd: Optional[Path] = None,
        ignore_errors: Optional[Sequence[str]] = None

    ) -> str:
        self.logger.debug(f'Running segtools command')
        return self.runner.run(
            cmd=cmd,
            expected_outputs=expected_outputs,
            cwd=cwd,
            ignore_errors=ignore_errors,
            env=self.segtools_env
        )

    def _build_command(self, job: SmoothSegmentationJob) -> list[str]:
        # build command
        cmd = [
            "segsmooth",
            "-l", *job.tags_to_tokens(),
            "--fuzz-factor", *job.params.parse_fuzz(),
            "-r", *job.params.parse_resolution(),
            "--padding", *job.params.parse_padding(),
            "--voxel-units",
            job.in_image,
            job.out_image,
        ]

        return cmd 

    def dry_run(self, job: SmoothSegmentationJob) -> None: 
        cmd = self._build_command(job=job)
        self.runner.dry_run(cmd=cmd)

    def segsmooth(self, job: SmoothSegmentationJob) -> str: 
        return self.run(self._build_command(job), expected_outputs=[job.out_image])

def main(args) -> None:
    subj = load_subject_cli(config_override=args.config, root=args.root,
                                patient_id=args.patient_id)

    # seg_anatomy_refined IS the coarse, pre-smoothing source; read it directly
    # (no copy) and write the smoothed result to a distinct file so the source
    # is never mutated.
    in_image_path = subj.paths.seg_anatomy_refined
    
    resampled_path = subj.paths.anatomy_dir / f'{subj.patient_id}_anatomy_resampled.nrrd'
    out = subj.paths.seg_anatomy_smooth

    if not in_image_path.exists():
        raise FileNotFoundError(
            f"Refined segmentation not found: {in_image_path}. "
            f"Run sandbox/refine_biv.py first."
        )

    if out.exists() and not args.force:
        logger.info("smooth skip: %s exists (use --force).", out.name)
        return

    aux_in = resample_to_isotropic(
        image=load_image(in_image_path),
        target_spacing=args.resample_spacing,
        interpolator=PyCemrgInterp.nearest,
    )

    logger.info("Resampled %s -> %s (%.3f mm isotropic).. Saving... ",
                in_image_path.name, resampled_path.name, args.resample_spacing)
    
    save_image(
        keep_largest_structure(aux_in), 
        resampled_path,
    )

    params = SmoothSegmentationParameters(
        resolution=args.smooth_resolution,
        fuzz=args.smooth_fuzz,
        padding=args.smooth_padding,
    )

    job = SmoothSegmentationJob(
        in_image = resampled_path,
        out_image= out,
        tags = get_labels_plain(image=aux_in, remove_bck_label=True, background_label=0),
        params=params,
    )

    runner = SegtoolsRunner(
        runner=CommandRunner(logger=logger),
        env_path=(args.segtools_env / ".venv/bin/activate" )
    )

    if args.dry_run:
        runner.dry_run(job=job)
        return

    runner.segsmooth(job=job)
    logger.info("smooth done: %s", out)

if __name__ == "__main__" : 
    parser = argparse.ArgumentParser(description=__doc__, 
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-r", "--root", default=None,
                   help="Data folder to anchor on (config found inside it).")
    parser.add_argument("-c", "--config", default=None, help="Explicit config path.")
    parser.add_argument("-p", "--patient-id", required=True, help="Subject id.")

    parser.add_argument("--resample-spacing", type=float, default=0.5,
                        help="Isotropic spacing (mm) after resampling the refined image.")
    parser.add_argument("--smooth-resolution", type=float, default=0.25,
                        help="Isotropic resolution (mm) for segsmooth (-r).")
    parser.add_argument("--smooth-fuzz", type=float, default=3.0,
                        help="segsmooth fuzz factor (--fuzz-factor).")
    parser.add_argument("--smooth-padding", type=int, default=0,
                        help="segsmooth padding (0 means no padding, recommended).")

    parser.add_argument("--force", action="store_true",
                       help="Re-run even if the smooth output exists.")
    parser.add_argument("--dry-run", action="store_true", 
                        help="Resamples image and shows the segsmooth command to run")

    parser.add_argument("-e", "--segtools-env", type=Path, required=True,
                        help="segtools installation dir (contains .venv/bin/activate).")
    args = parser.parse_args()

    main(args)