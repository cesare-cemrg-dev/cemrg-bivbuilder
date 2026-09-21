"""``bivbuilder`` — cross-cutting commands: config / status / labels.

Terminal-first config management (so you never open an IDE to complete a
config), plus discoverability tools (what a mode assumes, what your data has).
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.config import (
    SUBJECT_FILE,
    discover_config_path,
    get_config_value,
    load_subject,
    load_subject_cli,
    read_config,
    read_subject_overlay,
    repo_template,
    resolve_config_path,
    set_config_value,
    write_config,
)
from cemrg_bivbuilder.subject import SCAR_ARMS, create_workspace
from cemrg_bivbuilder import registry
from cemrg_bivbuilder.pipeline import anatomy as anatomy_pipeline
from cemrg_bivbuilder.pipeline import lge as lge_pipeline
from cemrg_bivbuilder.pipeline import cardioscar as cardioscar_pipeline
from cemrg_bivbuilder.pipeline import labels as labels_lib


@click.group()
def cli() -> None:
    """cemrg-bivbuilder — cross-cutting config, status, and label tools."""
    setup_logging()


# --------------------------------------------------------------------- #
# config                                                                 #
# --------------------------------------------------------------------- #
@cli.group()
def config() -> None:
    """Manage config.yaml from the terminal (init / show / get / set / validate)."""


def _inject_scalar(text: str, key: str, value) -> str:
    """Set a top-level scalar in rendered scaffold text, keeping its comment.

    Uncomments the line if it was optional/commented. Used by ``config init`` to
    apply -p/-d without losing the inline help comments.
    """
    pattern = re.compile(rf"^(?:#\s*)?{re.escape(key)}:[^#\n]*(#.*)?$", re.M)

    def repl(match: re.Match) -> str:
        comment = match.group(1) or ""
        sep = "   " if comment else ""
        return f"{key}: {registry._scalar(value)}{sep}{comment}".rstrip()

    new_text, n = pattern.subn(repl, text, count=1)
    return new_text if n else text


# Hand-authored project config files: the ones that cannot be generated, so
# `config init` seeds them from the templates shipped in the repo's config/.
# (target filename, template filename, one-line note) — the note is what the
# user sees, and it is the only thing that differs between them.
_SEEDED_TEMPLATES = {
    "anatomy_labels.yaml": (
        "anatomy_labels.example.yaml",
        "CardioForm 0.3.0 labels; edit if yours differ",
    ),
    "mesh_labels.yaml": (
        "mesh_labels.example.yaml",
        "native mesh tag scheme; per-subject override when compacted",
    ),
    "model_labels.yaml": (
        "model_labels.example.yaml",
        "target tag scheme for the myocardium model",
    ),
    "lge_models.yaml": (
        "lge_models.example.yaml",
        "VentriScar weights manifest",
    ),
}


def _seed_template(target: Path, *, overwrite: bool = False,
                   dry_run: bool = False) -> bool:
    """Copy a shipped template to ``target``.

    Default (the `config init` path): never clobbers what is there, on purpose.
    Every file seeded this way holds hand-set facts (a corrected label integer,
    a local weights path) that a re-run of an idempotent `config init` must not
    undo.

    ``overwrite`` is the `config reseed` path — pull the shipped template
    forward on a project scaffolded before that template moved, keeping one
    level of undo in ``<name>.bak``. ``dry_run`` reports what that would do and
    writes nothing. Returns True when the file was (or would be) rewritten,
    so `reseed` can stay quiet about the ones already in step.
    """
    template_name, note = _SEEDED_TEMPLATES[target.name]
    if target.exists() and not (overwrite or dry_run):
        click.echo(f"  {target.name} exists, keeping it: {target}")
        return False

    template = repo_template(template_name)
    if template is None:
        click.echo(f"  {target.name} NOT seeded (no template found); "
                   f"copy config/{template_name} to {target}")
        return False

    if not target.exists():
        if dry_run:
            click.echo(f"  {target.name} missing, would seed: {target}   ({note})")
            return True
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(template, target)
        click.echo(f"  Wrote {target}   ({note})")
        return True

    # Past here the file exists and we are allowed to replace it (reseed only).
    if target.read_bytes() == template.read_bytes():
        click.echo(f"  {target.name} same as template, nothing to do: {target}")
        return False
    if dry_run:
        click.echo(f"  {target.name} DIFFERS from template: {target}")
        click.echo(f"      template: {template}")
        return True

    # One level of undo, not a history: a second reseed overwrites the .bak.
    backup = target.with_suffix(target.suffix + ".bak")
    shutil.copyfile(target, backup)
    shutil.copyfile(template, target)
    click.echo(f"  Rewrote {target}   ({note})")
    click.echo(f"      previous kept at {backup}")
    return True


def _project_seed_targets(probe) -> dict[str, Path]:
    """The four seeded project files, keyed by filename, for a probe Subject.

    One place where a `_SEEDED_TEMPLATES` name is tied to its path, so `init`
    and `reseed` cannot drift apart.
    """
    return {
        path.name: path
        for path in (
            probe.paths.anatomy_labels_project,
            probe.paths.mesh_labels_project,
            probe.paths.model_labels_project,
            probe.paths.lge_models_manifest,
        )
    }


@config.command("init")
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None,
              help="Data folder holding config.yaml + the subject folders "
                   "(default: CWD).")
@click.option("-o", "--output", type=click.Path(path_type=Path), default=None,
              help="Explicit config path (overrides --root/config.yaml).")
@click.option("-p", "--patient-id", default=None,
              help="Scaffold this subject's folder tree (repeatable across runs).")
@click.option("-d", "--data-root", "data_root", default=None,
              help="Point data_root somewhere other than the config's own folder "
                   "(rare; default '.').")
@click.option("-f", "--force", is_flag=True,
              help="Rewrite config.yaml even if it exists.")
def config_init(root, output, patient_id, data_root, force) -> None:
    """Create the shared config.yaml and (with -p) scaffold a subject's folders.

    Safe to run once per subject in a loop: the config is written on the first
    call and left alone afterwards, while -p scaffolds each subject in turn.
    """
    target = Path(output) if output else (Path(root) if root else Path.cwd()) / "config.yaml"
    target = target.expanduser()

    if target.exists() and not force:
        # Idempotent on purpose: looping `config init -p <id>` over a subject
        # list must not fail once the shared config exists.
        click.echo(f"Config exists, keeping it: {target}")
    else:
        text = registry.render_config_yaml()
        # NB: -p is not seeded as patient_id — it selects which subject to
        # scaffold. Baking the first looped id in as the project default would
        # be arbitrary; -p selects the subject at run time instead.
        if data_root is not None:
            text = _inject_scalar(text, "data_root", data_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        click.echo(f"Wrote {target}")
        click.echo("Shared by every subject under data_root; pick one per run "
                   "with -p. Complete keys with `bivbuilder config set KEY VALUE`.")

    # Project-level anatomy + LGE config. config_dir does not depend on the
    # subject, so a placeholder id is fine when -p is absent — we only read
    # paths.anatomy_config_dir / paths.lge_config_dir, and deriving them via
    # Subject keeps the layout logic in one place.
    probe = load_subject(patient_id=patient_id or "_", config_path=target,
                         require_exists=False)
    for seed_target in _project_seed_targets(probe).values():
        _seed_template(seed_target)

    if patient_id is None:
        return

    # Build the Subject without requiring the tree to exist — we're creating it.
    subj = load_subject(patient_id=patient_id, config_path=target,
                        require_exists=False)
    create_workspace(subj)
    click.echo(f"Scaffolded subject tree: {subj.paths.subject_dir}")

    # Per-subject overrides. Never clobbered (not even by --force): it holds
    # hand-set facts like flip_sax that would be painful to lose.
    subject_file = subj.paths.subject_dir / SUBJECT_FILE
    if subject_file.exists():
        click.echo(f"  subject.yaml exists, keeping it: {subject_file}")
    else:
        subject_file.write_text(registry.render_subject_yaml())
        click.echo(f"  Wrote {subject_file}")


@config.command("reseed")
@click.argument("names", nargs=-1,
                type=click.Choice(sorted(_SEEDED_TEMPLATES)))
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None,
              help="Data folder holding config.yaml + the subject folders "
                   "(default: CWD).")
@click.option("-o", "--output", type=click.Path(path_type=Path), default=None,
              help="Explicit config path (overrides --root/config.yaml).")
@click.option("--dry-run", is_flag=True,
              help="Report only, even with --force.")
@click.option("-f", "--force", is_flag=True,
              help="Actually rewrite, keeping the previous file as <name>.bak.")
def config_reseed(names, root, output, dry_run, force) -> None:
    """Pull the shipped templates forward onto an existing project's config.

    `config init` seeds the four hand-authored project files ONCE and never
    touches them again, so a project scaffolded early keeps the templates as
    they were that day. This is the way to refresh them when the templates
    move — e.g. `mesh_labels.yaml`/`model_labels.yaml` gaining the `MODEL`
    group that `anatomy model` extracts.

    Reports by default and writes nothing. With --force it replaces each
    differing file, keeping the previous one as <name>.bak (one level of undo,
    not a history). Name one or more files to limit it; the default is all four.

    It never touches a per-subject override — see `labels override` and
    `labels mesh-override` for those.
    """
    target = Path(output) if output else (Path(root) if root else Path.cwd()) / "config.yaml"
    target = target.expanduser()
    if not target.exists():
        raise click.ClickException(
            f"No config at {target}. Run `bivbuilder config init --root "
            f"<root>` to scaffold the project first."
        )

    # Same placeholder-subject probe as `config init`: the seeded files are
    # project-level, so the id never reaches a path that matters.
    probe = load_subject(patient_id="_", config_path=target,
                         require_exists=False)
    targets = _project_seed_targets(probe)
    selected = list(names) if names else list(targets)

    report_only = dry_run or not force
    click.echo(f"# config: {target}")
    click.echo("# reporting only; pass --force to write"
               if report_only else "# rewriting, previous kept as <name>.bak")
    pending = [name for name in selected
               if _seed_template(targets[name], overwrite=True,
                                 dry_run=report_only)]

    if report_only:
        if pending:
            click.echo("Write them with `bivbuilder config reseed "
                       + " ".join(pending) + " --force`.")
        else:
            click.echo("Everything is already in step with the shipped templates.")
    else:
        click.echo("A per-subject override is NOT reached by this — refresh one "
                   "with `bivbuilder labels mesh-override [--compacted] -f -p <id>`.")


@config.command("show")
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None)
@click.option("-c", "--config", "config_path", type=click.Path(path_type=Path),
              default=None)
@click.option("-p", "--patient-id", default=None,
              help="Also show this subject's subject.yaml overlay.")
def config_show(root, config_path, patient_id) -> None:
    """Print the config file (with its comments) that discovery resolves to.

    With -p, also prints that subject's subject.yaml — the two scopes that
    together decide what a run for that subject actually sees.
    """
    path = resolve_config_path(config_path, root)
    click.echo(f"# project: {path}")
    click.echo(path.read_text().rstrip())

    if not patient_id:
        return
    subject_file = _subject_file(config_path, root, patient_id)
    click.echo("")
    if subject_file.exists():
        click.echo(f"# subject: {subject_file}")
        click.echo(subject_file.read_text().rstrip())
    else:
        click.echo(f"# subject: {subject_file}  (none — project defaults apply)")


def _subject_file(config_path, root, patient_id: str) -> Path:
    """Path to a subject's subject.yaml (tree need not exist yet)."""
    subj = load_subject(patient_id=patient_id,
                        config_path=resolve_config_path(config_path, root),
                        require_exists=False)
    return subj.paths.subject_dir / SUBJECT_FILE


@config.command("get")
@click.argument("key")
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None)
@click.option("-c", "--config", "config_path", type=click.Path(path_type=Path),
              default=None)
@click.option("-p", "--patient-id", default=None,
              help="Read as this subject sees it (subject.yaml over config.yaml).")
def config_get(key, root, config_path, patient_id) -> None:
    """Read one value by dotted key, e.g. `config get anatomy.device`.

    With -p, reports the *effective* value for that subject: the shared config
    with the subject's subject.yaml overlaid.
    """
    cfg = read_config(resolve_config_path(config_path, root))
    if patient_id:
        subject_dir = _subject_file(config_path, root, patient_id).parent
        cfg = {**cfg, **read_subject_overlay(subject_dir)}
    try:
        click.echo(get_config_value(cfg, key))
    except KeyError:
        raise click.ClickException(f"key not set: {key}")


@config.command("set")
@click.argument("key")
@click.argument("value")
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None)
@click.option("-c", "--config", "config_path", type=click.Path(path_type=Path),
              default=None)
@click.option("-p", "--patient-id", default=None,
              help="Write to this subject's subject.yaml instead of the shared config.")
def config_set(key, value, root, config_path, patient_id) -> None:
    """Set one value by dotted key, e.g. `config set anatomy.use_gpu true`.

    Without -p this edits the shared config.yaml. With -p it edits that
    subject's subject.yaml — the right home for per-subject knobs like
    `config set flip_sax true -p <id>`.

    Note: rewrites via YAML dump, so inline scaffold comments are dropped on
    first write (structure/values are preserved).
    """
    if patient_id:
        path = _subject_file(config_path, root, patient_id)
        cfg = read_config(path) if path.exists() else {}
    else:
        path = resolve_config_path(config_path, root)
        cfg = read_config(path)
    set_config_value(cfg, key, value)
    write_config(path, cfg)
    click.echo(f"{key} = {get_config_value(cfg, key)}   ({path})")


@config.command("validate")
@click.option("-m", "--mode", default=None,
              help="Check one mode as 'arm:mode' (e.g. anatomy:segment); "
                   "default checks all modes.")
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None)
@click.option("-c", "--config", "config_path", type=click.Path(path_type=Path),
              default=None)
def config_validate(mode, root, config_path) -> None:
    """Report required config keys missing for a mode (or every mode)."""
    cfg = read_config(resolve_config_path(config_path, root))
    if mode:
        arm, _, name = mode.partition(":")
        targets = [(arm, name)]
    else:
        targets = list(registry.MODE_KEYS)

    problems = False
    for arm, name in targets:
        try:
            missing = registry.missing_required(cfg, arm, name)
        except KeyError:
            raise click.ClickException(f"unknown mode: {arm}:{name}")
        if missing:
            problems = True
            click.echo(f"{arm}:{name}  MISSING {[k.path for k in missing]}")
        else:
            click.echo(f"{arm}:{name}  OK")
    if problems:
        raise SystemExit(1)


# --------------------------------------------------------------------- #
# status                                                                 #
# --------------------------------------------------------------------- #
@cli.command("status")
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None)
@click.option("-c", "--config", "config_path", type=click.Path(path_type=Path),
              default=None)
@click.option("-p", "--patient-id", default=None)
@click.option("-d", "--data-root", "data_root", type=click.Path(path_type=Path),
              default=None)
def status(root, config_path, patient_id, data_root) -> None:
    """Show resolved roots and which pipeline inputs are present vs missing."""
    subj = load_subject_cli(config_override=config_path, root=root,
                            patient_id=patient_id, data_root_override=data_root)
    p = subj.paths
    click.echo(f"patient_id:  {subj.patient_id}")
    click.echo(f"config:      {subj.config_file}")
    click.echo(f"data_root:   {subj.data_root}")
    click.echo(f"subject_dir: {p.subject_dir}")
    overlay = read_subject_overlay(p.subject_dir)
    if overlay:
        click.echo(f"subject.yaml: {overlay}")
    else:
        click.echo(f"subject.yaml: (none — shared config defaults apply)")
    click.echo("artefacts:")
    # Grouped by arm, each group in pipeline order: user-dropped inputs first,
    # then the artefacts a mode writes. A "--" on an output row is not
    # necessarily a failure. Several scar modes are still stubs, so nothing has
    # written them yet; and in the anatomy arm `smooth` is optional, so a
    # subject meshed straight off the refined seg rightly shows "--" against
    # the resampled and smooth rows.
    anatomy_rows = [
        ("cine SAX", p.cine_sax),
        ("cine CH2", p.cine_lax2),
        ("cine CH4", p.cine_lax4),
        ("whole-heart seg", p.seg_whole_heart),
        ("label4-handled seg", p.seg_whole_heart_label4_handled),
        ("refined seg", p.seg_anatomy_refined),
        ("resampled seg", p.seg_anatomy_resampled),
        ("smooth seg", p.seg_anatomy_smooth),
        # Whichever .inr `mesh` would actually build: smooth if present, else
        # refined. Asking the pipeline beats guessing here.
        ("mesh input (.inr)", anatomy_pipeline.inr_path(subj)),
        ("biv mesh (.pts)", p.heart_mesh_base.with_suffix(".pts")),
        ("biv mesh (.vtk)", p.heart_mesh_base.with_suffix(".vtk")),
        ("mesh parfile", p.heart_mesh_parfile),
        ("frame sidecar", p.anatomy_frame_sidecar),
        ("mesh->world", p.mesh_to_world),
        ("myo model (.pts)", p.myo_mesh_base.with_suffix(".pts")),
        ("myo model (.vtk)", p.myo_mesh_base.with_suffix(".vtk")),
        # `anatomy world`'s output. The myo one appears again under
        # cardioscar: below -- same file, listed there as the consumer's view.
        ("world mesh heart (.vtk)", p.heart_mesh_world_base.with_suffix(".vtk")),
        ("world mesh myo (.vtk)", p.myo_mesh_world_base.with_suffix(".vtk")),
    ]
    scar_rows = [
        ("cvi42wsx dir", p.contours_dir),
        ("dicom dir", p.dicom_dir),
        ("pickle dir", p.pickle_dir),
        ("volume nifti", p.volume_nifti),
        ("segmentation nifti", p.segmentation_nifti),
        ("cine stack", p.cine_stack),
        ("LGE volume", p.lge_volume),
        ("scar seg", p.lge_scar_seg),
        ("registered scar", p.output_scar_nifti),
        ("registration viz", p.registration_viz_png),
        ("torso tet (.pts)", p.torso_mesh_base.with_suffix(".pts")),
        ("LV_myo scar elem", p.lv_myo_scar_elem),
        ("torso scar elem", p.torso_scar_elem),
    ]
    # The cardioscar arm. Per-arm files come from the pipeline's path functions,
    # not from SubjectPaths: <subject>/scar/ carries two arms, and the arm is
    # part of every filename. A "--" here is normal until the arm has been run.
    cardioscar_rows = [
        ("world mesh (.vtk)", p.myo_mesh_world_base.with_suffix(".vtk")),
        ("align sidecar", p.scar_align_sidecar),
        # Written only when the translation improved containment, so "--" is a
        # result (no gain), not a missing step. Read the sidecar to tell which.
        ("aligned mesh (.vtk)", p.myo_mesh_aligned_base.with_suffix(".vtk")),
        ("myo mask", p.lge_myomask),
        ("LGE masked", p.lge_masked),
        ("LGE seg masked", p.lge_seg_masked),
    ]
    for arm in SCAR_ARMS:
        cardioscar_rows += [
            (f"training [{arm}]", cardioscar_pipeline.training_npz(subj, arm)),
            (f"weights [{arm}]", cardioscar_pipeline.model_weights(subj, arm)),
            (f"scar mesh [{arm}]", cardioscar_pipeline.scar_mesh(subj, arm)),
            (f"lvfield [{arm}]", cardioscar_pipeline.scar_mesh_lvfield(subj, arm)),
        ]

    # The flipped copies exist only under their flag, and a row for a file that
    # can never appear is noise -- so these two are inserted, not listed.
    if subj.flip_sax:
        anatomy_rows.insert(3, ("flipped SAX", anatomy_pipeline.flipped_sax_path(subj)))
    if subj.flip_lge:
        # Both files are flipped by the cardioscar arm; `segment` flips only the
        # volume. Two rows, so a half-done flip is visible.
        scar_rows.insert(7, ("flipped LGE", lge_pipeline.flipped_lge_path(subj)))
        cardioscar_rows.insert(
            3, ("flipped LGE seg",
                cardioscar_pipeline.flipped_path(p.lge_scar_seg)))

    for arm, checks in (("anatomy", anatomy_rows), ("scar", scar_rows),
                        ("cardioscar", cardioscar_rows)):
        click.echo(f"  {arm}:")
        for label, path in checks:
            mark = "OK" if path.exists() else "--"
            click.echo(f"    [{mark}] {label:<20} {path}")


# --------------------------------------------------------------------- #
# labels                                                                 #
# --------------------------------------------------------------------- #
@cli.group()
def labels() -> None:
    """Inspect label schemes vs actual segmentation inventory."""


def _labels_common(func):
    func = click.option("-c", "--config", "config_path",
                        type=click.Path(path_type=Path), default=None)(func)
    func = click.option("-r", "--root", type=click.Path(path_type=Path),
                        default=None)(func)
    func = click.option("-p", "--patient-id", default=None)(func)
    func = click.option("-d", "--data-root", "data_root",
                        type=click.Path(path_type=Path), default=None)(func)
    return func


@labels.command("segmentation")
@_labels_common
def labels_segmentation(config_path, root, patient_id, data_root) -> None:
    """CardioForm whole-heart seg: actual inventory vs the applicable registry.

    Uses this subject's anatomy_labels.yaml override when present, else the
    project default — and says which, since that's the thing you need to know
    when the labels come out swapped.
    """
    subj = load_subject_cli(config_override=config_path, root=root,
                            patient_id=patient_id, data_root_override=data_root)
    expected = labels_lib.resolve_label_registry(subj)
    if expected is None:
        click.echo(f"# registry: none found "
                   f"({subj.paths.anatomy_labels_project} | "
                   f"{subj.paths.anatomy_labels_subject})")
    else:
        scope = ("subject override"
                 if expected == subj.paths.anatomy_labels_subject
                 else "project default")
        click.echo(f"# registry: {expected}   [{scope}]")
    click.echo(labels_lib.build_report(subj.paths.seg_whole_heart, expected))


@labels.command("override")
@_labels_common
@click.option("-f", "--force", is_flag=True,
              help="Overwrite an existing subject override.")
def labels_override(config_path, root, patient_id, data_root, force) -> None:
    """Create this subject's anatomy_labels.yaml override, ready to edit.

    Copies the project registry to <subject_dir>/anatomy_labels.yaml. Edit the
    integers there when CardioForm emits different labels for this subject
    (e.g. LV_myo/LV_bp swapped); LabelMapper matches BY NAME, so fixing the
    integers here is what corrects the remap.
    """
    subj = load_subject_cli(config_override=config_path, root=root,
                            patient_id=patient_id, data_root_override=data_root)
    target = subj.paths.anatomy_labels_subject
    if target.exists() and not force:
        raise click.ClickException(
            f"{target} exists; edit it, or pass --force to reset from the project default."
        )
    source = subj.paths.anatomy_labels_project
    if not source.exists():
        raise click.ClickException(
            f"No project registry to copy from: {source}. "
            f"Run `bivbuilder config init --root <root>` first."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    click.echo(f"Wrote {target}")
    click.echo("Edit the integers to match this subject's CardioForm output "
               "(`bivbuilder labels segmentation -p <id>` shows what it emitted).")


@labels.command("refined")
@_labels_common
def labels_refined(config_path, root, patient_id, data_root) -> None:
    """Refined biv seg: actual inventory vs the scaffolded labels.yaml."""
    subj = load_subject_cli(config_override=config_path, root=root,
                            patient_id=patient_id, data_root_override=data_root)
    expected = subj.paths.anatomy_config_dir / "labels.yaml"
    click.echo(labels_lib.build_report(subj.paths.seg_anatomy_refined, expected))


@labels.command("mesh")
@_labels_common
def labels_mesh(config_path, root, patient_id, data_root) -> None:
    """Biv mesh element tags: actual counts vs the applicable tag registry.

    The tags are NOT stable across subjects — segsmooth renumbers the sorted
    label set positionally, so some meshes arrive compacted to 1..N instead of
    carrying the native values. This is how you tell which one you have before
    `anatomy model` extracts by tag.
    """
    subj = load_subject_cli(config_override=config_path, root=root,
                            patient_id=patient_id, data_root_override=data_root)
    elem = subj.paths.heart_mesh_base.with_suffix(".elem")
    if not elem.exists():
        raise click.ClickException(
            f"No biv mesh at {elem}. Run `bivbuilder-anatomy mesh -p "
            f"{subj.patient_id}` first."
        )

    expected = anatomy_pipeline.resolve_mesh_registry(subj)
    if expected is None:
        click.echo(f"# registry: none found "
                   f"({subj.paths.mesh_labels_project} | "
                   f"{subj.paths.mesh_labels_subject})")
        scheme: dict[str, int] = {}
    else:
        scope = ("subject override"
                 if expected == subj.paths.mesh_labels_subject
                 else "project default")
        click.echo(f"# registry: {expected}   [{scope}]")
        scheme = labels_lib.expected_scheme(expected)

    click.echo(f"mesh: {elem}")
    click.echo("  actual tags (tag: elements):")
    # Scanning the .elem is the slow part; the report is the same shape as
    # `labels segmentation`, so read the two side by side.
    by_value = {value: name for name, value in scheme.items()}
    counts = anatomy_pipeline.scan_mesh_tags(subj)
    for tag, count in counts.items():
        name = by_value.get(tag, "-- not in registry --")
        click.echo(f"    {tag:>4}: {count:>12,}  {name}")

    absent = [f"{n} ({v})" for n, v in sorted(scheme.items(), key=lambda kv: kv[1])
              if v not in counts]
    if absent:
        click.echo("  in registry but not in mesh: " + ", ".join(absent))
        click.echo("  If the tags above look compacted to 1..N, run "
                   "`bivbuilder labels mesh-override --compacted "
                   f"-p {subj.patient_id}`.")


@labels.command("mesh-override")
@_labels_common
@click.option("--compacted", is_flag=True,
              help="Seed the compacted 1..N scheme instead of copying the "
                   "project default.")
@click.option("-f", "--force", is_flag=True,
              help="Overwrite an existing subject override.")
def labels_mesh_override(config_path, root, patient_id, data_root,
                         compacted, force) -> None:
    """Create this subject's mesh_labels.yaml override, ready to edit.

    Two starting points, because there are two schemes in the wild: the project
    default (native tags) or, with --compacted, the 1..N scheme segsmooth
    produces. Check the result against `bivbuilder labels mesh -p <id>` before
    running `anatomy model` — the integers here are what selects the elements
    to extract.
    """
    subj = load_subject_cli(config_override=config_path, root=root,
                            patient_id=patient_id, data_root_override=data_root)
    target = subj.paths.mesh_labels_subject
    if target.exists() and not force:
        raise click.ClickException(
            f"{target} exists; edit it, or pass --force to reset it."
        )
    if compacted:
        source = repo_template("mesh_labels_compacted.example.yaml")
        if source is None:
            raise click.ClickException(
                "No compacted template found; copy "
                "config/mesh_labels_compacted.example.yaml to " + str(target)
            )
    else:
        source = subj.paths.mesh_labels_project
        if not source.exists():
            raise click.ClickException(
                f"No project registry to copy from: {source}. "
                f"Run `bivbuilder config init --root <root>` first, or pass "
                f"--compacted."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    click.echo(f"Wrote {target}")
    click.echo(f"Check it against `bivbuilder labels mesh -p {subj.patient_id}`, "
               f"then run `bivbuilder-anatomy model -p {subj.patient_id}`.")


if __name__ == "__main__":
    cli()
