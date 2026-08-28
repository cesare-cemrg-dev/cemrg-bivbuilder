"""Shared click options + the folder-anchor subject resolver.

Every arm mode takes the same anchor options (config discovery + patient +
data-root + preview). ``resolve_subject`` turns them into a ``Subject`` via the
folder-anchor discovery in ``config.py``.
"""
from __future__ import annotations

from pathlib import Path

import click
import yaml

from cemrg_bivbuilder.config import (
    SUBJECT_FILE,
    discover_config_path,
    load_subject_cli,
    read_config,
    read_subject_overlay,
)
from cemrg_bivbuilder.subject import Subject


def anchor_options(func):
    """Attach the shared anchor options to an arm-mode command.

    Order (as shown in --help) mirrors the mental model: where the data is,
    who the patient is, how to override.
    """
    func = click.option(
        "--print-config", is_flag=True,
        help="Print the resolved config + key paths before running.",
    )(func)
    func = click.option(
        "-d", "--data-root", "data_root", type=click.Path(path_type=Path),
        default=None,
        help="Override data_root at runtime (highest precedence).",
    )(func)
    func = click.option(
        "-p", "--patient-id", "patient_id", required=True,
        help="Subject id to run this mode on (required; selects the subject "
             "under data_root).",
    )(func)
    func = click.option(
        "-c", "--config", "config_path", type=click.Path(path_type=Path),
        default=None,
        help="Explicit config path (overrides folder discovery).",
    )(func)
    func = click.option(
        "-r", "--root", "root", type=click.Path(path_type=Path), default=None,
        help="Data folder to anchor on; the config is found inside it.",
    )(func)
    return func


def resolve_subject(config_path, root, patient_id, data_root,
                    print_config: bool = False) -> Subject:
    """Discover the config from the folder anchor and build the Subject."""
    subj = load_subject_cli(
        config_override=config_path,
        root=root,
        patient_id=patient_id,
        data_root_override=data_root,
    )
    if print_config:
        print_resolved(subj)
    return subj


def print_resolved(subj: Subject) -> None:
    """Preview: both config scopes + the roots they resolved to.

    The subject overlay must be shown, not just the project config — otherwise
    the preview misreports any subject with e.g. flip_sax set.
    """
    cfg = read_config(subj.config_file)
    click.echo(f"# project config: {subj.config_file}")
    click.echo(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False).rstrip())

    overlay = read_subject_overlay(subj.paths.subject_dir)
    if overlay:
        click.echo(f"# subject overlay: {subj.paths.subject_dir / SUBJECT_FILE}")
        click.echo(
            yaml.safe_dump(overlay, sort_keys=False, default_flow_style=False).rstrip()
        )
    else:
        click.echo("# subject overlay: (none — project defaults apply)")

    click.echo(f"# resolved data_root:   {subj.data_root}")
    click.echo(f"# resolved subject_dir: {subj.paths.subject_dir}")
    click.echo(f"# effective flip_sax:   {subj.flip_sax}")
    click.echo(f"# effective flip_lge:   {subj.flip_lge}")
    click.echo("")


def not_wired(mode: str, phase: str, config_path, root) -> None:
    """Phase-0 placeholder for an arm mode whose handler isn't built yet."""
    found = discover_config_path(config_path, root)
    where = f" (config: {found})" if found else " (no config found yet)"
    click.echo(
        f"[{mode}] not yet wired — lands in {phase}.{where}\n"
        f"See .claude/plan_cli_refactor.md."
    )
