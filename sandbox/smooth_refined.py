#!/usr/bin/env python3
"""
Prototype: Segmentation resampling and smoothing from the refined segmentation. 

    python sandbox/smooth_refined.py -r $ROOT_DIR -p AJR5d03297 [--force] [--resample-spacing R] [--smooth-spacing S]

--resample-spacing takes one number because it assumes isotropis [R, R, R] 
Same for --smooth-spacing.

Resample should have a home in pycemrg-image-analysis. 
The smooth classes/contracts will be created here and moved where appropriate within the library

"""
from __future__ import annotations

import argparse
import logging
import shutil 
import subprocess

from dataclasses import dataclass
from pathlib import Path
from typing import Union, Optional, Dict, Sequence

import numpy as np
import SimpleITK as sitk

from pycemrg.system import CommandRunner
from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("SmoothSegmentation")

from pycemrg_image_analysis.utilities import (
    PyCemrgInterp,
    load_image,
    save_image,
    resample_to_isotropic,
    get_labels_plain
)

from pycemrg.data.labels import LabelManager, LabelMapper

from cemrg_bivbuilder.config import load_anatomy_params, load_subject_cli
from cemrg_bivbuilder.pipeline.labels import expected_scheme, resolve_label_registry
from cemrg_bivbuilder.subject import AnatomyParams, Subject

# constants 
@dataclass
class SmoothSegmentationParameters:
    resolution: float = 0.15
    fuzz: float = 3.0 
    padding: int = 0 

@dataclass
class SmoothSegmentationJob:
    in_image: Path 
    out_image: Path 
    tags: list[int]
    params: SmoothSegmentationParameters

    def tags_to_str(self):
        return " ".join([str(tag) for tag in self.tags])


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

    def _load_environnment(self) -> Dict[str, str]:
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
                f"The config.sh file may be corrupted or incomplete."
            )
        
        # Log optional variables that might be present
        optional_vars = ['PYTHONPATH', 'VIRTUAL_ENV', 'OPAL_PREFIX']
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
            self._segtools_env = self._load_environnment()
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

    def segsmooth(
        self, 
        job: SmoothSegmentationJob,
    ) -> str: 
        # build command
        cmd = [
            "segsmooth", 
            "-l", job.tags_to_str(), 
            "--fuzz-factor", job.params.fuzz,
            "-r", job.params.resolution, 
            "--padding", job.params.padding,
            "--voxel-units", 
            job.in_image, 
            job.out_image,
        ]

        return self.run(cmd, expected_outputs=[job.out_image])

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, 
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-r", "--root", default=None,
                   help="Data folder to anchor on (config found inside it).")
    parser.add_argument("-c", "--config", default=None, help="Explicit config path.")
    parser.add_argument("-p", "--patient-id", required=True, help="Subject id.")

    parser.add_argument("-resample-spacing", "--resample-spacing", type=float, default=0.5,
                        help="Spacing after resampling original image")
    parser.add_argument("-smooth-resolution", "--smooth-resolution", type=float, default=0.25,
                            help="Resolution after smoothing")
    parser.add_argument("-smooth-fuzz", "--smooth-fuzz", type=float, default=3.0,
                                help="Spacing for smoothing")
    parser.add_argument("-smooth-padding", "--smooth-padding", type=int, default=0,
                                help="Padding after smoothing (0 means no padding, recommended)")

    parser.add_argument("--force", action="store_true",
                       help="Re-run even if the refined output exists.")

    parser.add_argument("-env", "--segtools-env", type=Path, required=True)
    args = parser.parse_args()

    subj = load_subject_cli(config_override=args.config, root=args.root,
                                patient_id=args.patient_id)

    in_image_path = subj.paths.seg_anatomy_refined
    coarse_in_path = subj.paths.anatomy_dir / f'{subj.patient_id}_anatomy_refined_coarse.nii.gz'
    resampled_path = subj.paths.anatomy_dir / f'{subj.patient_id}_anatomy_refined_resampled.nii.gz'
    out = subj.paths.seg_anatomy_refined

    shutil.copy2(in_image_path, coarse_in_path)
    logger.info(f'Copied: {in_image_path.name} to {coarse_in_path.name}')
    
    aux_in = resample_to_isotropic(
        image=load_image(coarse_in_path),
        target_spacing=args.resample_spacing,
        interpolator=PyCemrgInterp.nearest,
    )
    save_image(aux_in, resampled_path)

    params = SmoothSegmentationParameters(
        resolution=args.smooth_resolution, 
        fuzz=args.smooth_fuzz, 
        padding=args.smooth_padding,
    )

    job = SmoothSegmentationJob(
        in_image = resampled_path,
        out_image= out,
        tags = get_labels_plain(aux_in),
        params=params,
    )

    runner = SegtoolsRunner(
        runner=CommandRunner(logger=logger),
        env_path=(args.segtools_env / ".venv/bin/activate" )
    )

    out_path = runner.segsmooth(job=job)