#!/usr/bin/env python3
"""Cohort sweep: which subjects are missing a label that actually matters.

`bivbuilder labels refined -p <id>` answers this one subject at a time, and its
report is flat: every label the scheme declares but the image lacks is listed
the same way. Over a cohort that buries the signal, because most of those
absences are not work.

    python sandbox/audit_labels.py -r $ROOT_DIR -o labels_audit.csv
    python sandbox/audit_labels.py -r $ROOT_DIR -p AJR5d03293

`labels.yaml` (what `refine` writes) declares thirteen labels; `mesh_labels.yaml`
(what the mesh carries) declares eight. The five in the first and not the second
-- LA_BP, RA_BP, Ao_BP, PArt_BP, Ao_wall -- never reach the biv mesh at all, so
for a biventricular subject their absence is normal. What does matter is the
`MODEL` group: LV_myo, RV_myo and the four valve planes. Lose a valve plane and
`anatomy model` still succeeds, `surfaces` still succeeds, and the ventricular
base comes out empty -- the whole point of this script is to see that coming.

Three tiers, read off the registries so this cannot drift from them:

    CRITICAL  the MODEL group          blocks `anatomy model` / `uvc_fibres`
    MESH      the rest of mesh_labels  reaches the mesh, not extracted into it
    INFO      labels.yaml only         never reaches the mesh; absence is normal

Reports only. Creating or repairing a missing label is not this script's job.

Not promoted into `pipeline/` -- Rule of Three, this is its first use.
"""
from __future__ import annotations

import csv
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import click
from pycemrg.core.logs import setup_logging

from cemrg_bivbuilder.config import (
    _resolve_data_root,
    load_subject_cli,
    read_config,
    resolve_config_path,
)
from cemrg_bivbuilder.pipeline import labels as labels_lib
from cemrg_bivbuilder.subject import Subject

setup_logging()
logger = logging.getLogger("AuditLabels")

# The critical set when `mesh_labels.yaml` has no MODEL group -- i.e. a registry
# seeded before the group existed. MYOCARDIUM is resolved from the file; the
# valves are named here because that is precisely what the MODEL group adds.
_VALVE_NAMES = ("MV", "TV", "AV", "PV")

CRITICAL, MESH, INFO = "CRITICAL", "MESH", "INFO"


# --------------------------------------------------------------------- #
# Tiers                                                                  #
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class Tiers:
    """Which label values sit in which tier, and what to call each one.

    Keyed by VALUE, not name: `labels.yaml` spells them `LV_BP_label` and
    `mesh_labels.yaml` spells them `LV_BP`, so a name join would match nothing.
    """

    tier_of: dict[int, str]          # value -> CRITICAL | MESH | INFO
    name_of: dict[int, str]          # value -> display name (mesh spelling wins)
    order: list[int] = field(default_factory=list)   # column order, critical first

    def names(self, tier: str) -> list[str]:
        return [self.name_of[v] for v in self.order if self.tier_of[v] == tier]


def _strip_label_suffix(name: str) -> str:
    """`LV_BP_label` -> `LV_BP`, so the two registries' spellings agree."""
    return name[: -len("_label")] if name.endswith("_label") else name


def build_tiers(refine_scheme: dict[str, int],
                mesh_registry: Path | None) -> Tiers:
    """Sort every declared label value into a tier.

    `refine_scheme` is what `labels.yaml` declares -- the universe of labels a
    subject could have. `mesh_registry` narrows it: its MODEL group is critical,
    the rest of its labels are MESH, everything else is INFO.
    """
    name_of = {v: _strip_label_suffix(n) for n, v in refine_scheme.items()}

    mesh_values: set[int] = set()
    critical: set[int] = set()
    if mesh_registry is not None and mesh_registry.exists():
        from pycemrg.data import LabelManager

        manager = LabelManager(mesh_registry)
        mesh_scheme = labels_lib.expected_scheme(mesh_registry)
        mesh_values = set(mesh_scheme.values())
        # The mesh registry's spelling is the one the mesh tooling uses; prefer
        # it wherever the two files disagree.
        name_of.update({v: n for n, v in mesh_scheme.items()})
        try:
            critical = set(manager.get_values_from_names(["MODEL"]))
        except KeyError:
            critical = set(manager.get_values_from_names(["MYOCARDIUM"]))
            critical |= {
                mesh_scheme[n] for n in _VALVE_NAMES if n in mesh_scheme
            }
            logger.warning(
                "%s has no `MODEL` group; treating MYOCARDIUM + %s as critical. "
                "Re-seed it (`bivbuilder config init --force`) to read the "
                "group off the file instead.",
                mesh_registry.name, ", ".join(_VALVE_NAMES),
            )

    tier_of = {
        v: CRITICAL if v in critical else MESH if v in mesh_values else INFO
        for v in name_of
    }
    rank = {CRITICAL: 0, MESH: 1, INFO: 2}
    order = sorted(name_of, key=lambda v: (rank[tier_of[v]], v))
    return Tiers(tier_of=tier_of, name_of=name_of, order=order)


# --------------------------------------------------------------------- #
# Per-subject audit                                                      #
# --------------------------------------------------------------------- #
def audit(subj: Subject, tiers: Tiers) -> dict:
    """One CSV row for one subject: status, what is missing, and the counts."""
    image = subj.paths.seg_anatomy_refined
    row = {"patient_id": subj.patient_id}

    if not image.exists():
        # No image is not "every label is missing": we did not look. Reporting
        # it as thirteen absences would sort these rows in among the subjects
        # that genuinely lost a valve plane, which is the opposite of useful.
        row["status"] = "NO_IMAGE"
        row["n_critical_missing"] = 0
        for key in ("critical_missing", "mesh_missing", "info_missing",
                    "unmapped"):
            row[key] = ""
        for value in tiers.order:
            row[tiers.name_of[value]] = ""
        return row

    actual = labels_lib.label_inventory(image)
    row["status"] = "OK"

    missing = {
        tier: [tiers.name_of[v] for v in tiers.order
               if tiers.tier_of[v] == tier and actual.get(v, 0) == 0]
        for tier in (CRITICAL, MESH, INFO)
    }
    if missing[CRITICAL]:
        row["status"] = CRITICAL

    row["n_critical_missing"] = len(missing[CRITICAL])
    row["critical_missing"] = ";".join(missing[CRITICAL])
    row["mesh_missing"] = ";".join(missing[MESH])
    row["info_missing"] = ";".join(missing[INFO])
    # Background (0) is in every image and in no scheme; it is not a finding.
    row["unmapped"] = ";".join(
        str(v) for v in sorted(set(actual) - set(tiers.tier_of)) if v != 0
    )
    for value in tiers.order:
        row[tiers.name_of[value]] = actual.get(value, 0)
    return row


def columns(tiers: Tiers) -> list[str]:
    return [
        "patient_id", "status", "n_critical_missing",
        "critical_missing", "mesh_missing", "info_missing", "unmapped",
    ] + [tiers.name_of[v] for v in tiers.order]


# --------------------------------------------------------------------- #
# Cohort discovery                                                       #
# --------------------------------------------------------------------- #
def discover_subjects(data_root: Path) -> list[str]:
    """Every directory under `data_root` that looks like a subject.

    A subject has an `anatomy/` subdirectory. So does the project config
    bundle, `<data_root>/config/anatomy/` -- the thing that tells them apart is
    that the bundle holds `labels.yaml` and a subject's `anatomy/` does not.
    """
    def is_subject(child: Path) -> bool:
        anatomy = child / "anatomy"
        return anatomy.is_dir() and not (anatomy / "labels.yaml").exists()

    return sorted(
        child.name for child in data_root.iterdir()
        if child.is_dir() and is_subject(child)
    )


# --------------------------------------------------------------------- #
# Output                                                                 #
# --------------------------------------------------------------------- #
def write_csv(rows: list[dict], header: list[str], out: Path) -> None:
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict], header: list[str]) -> None:
    """Padded columns, so the terminal form is scannable without a spreadsheet."""
    widths = {
        name: max(len(name), *(len(str(row.get(name, ""))) for row in rows))
        for name in header
    }
    click.echo("  ".join(name.ljust(widths[name]) for name in header))
    for row in rows:
        click.echo("  ".join(
            str(row.get(name, "")).ljust(widths[name]) for name in header
        ))


# --------------------------------------------------------------------- #
# CLI                                                                    #
# --------------------------------------------------------------------- #
@click.command()
@click.option("-r", "--root", type=click.Path(path_type=Path), default=None,
              help="Data folder to anchor on; the config is found inside it.")
@click.option("-c", "--config", "config_path", type=click.Path(path_type=Path),
              default=None, help="Explicit config path.")
@click.option("-p", "--patient-id", "patient_ids", multiple=True,
              help="Subject to audit; repeatable. Default: every subject "
                   "under data_root with an anatomy/ directory.")
@click.option("-d", "--data-root", "data_root",
              type=click.Path(path_type=Path), default=None,
              help="Override data_root at runtime.")
@click.option("-o", "--out", type=click.Path(path_type=Path), default=None,
              help="Write CSV here. Without it, a padded table to stdout.")
def main(root, config_path, patient_ids, data_root, out) -> None:
    """Sweep the cohort's refined segmentations for missing labels.

    Rows are sorted worst-first on `n_critical_missing`, so whatever needs
    attention is at the top of the file.
    """
    # data_root is resolved without a Subject: `load_subject` needs a patient_id
    # and this command's whole point is not having one yet. Same precedence as
    # every other entry point, by calling the same resolver rather than
    # restating its rules here.
    found = resolve_config_path(config_path, root)
    resolved_root = _resolve_data_root(read_config(found), found.parent.resolve(),
                                       data_root)
    logger.info("Config: %s", found)
    logger.info("Resolved data_root=%s", resolved_root)

    # The registries are project-wide, so they are read once, off data_root,
    # rather than per subject.
    config_dir = resolved_root / "config" / "anatomy"
    refine_registry = config_dir / "labels.yaml"
    if not refine_registry.exists():
        raise click.ClickException(
            f"No {refine_registry}. That file declares the label scheme this "
            f"audit reports against; run `bivbuilder config init` to seed it."
        )
    tiers = build_tiers(labels_lib.expected_scheme(refine_registry),
                        config_dir / "mesh_labels.yaml")
    logger.info("Scheme: %s", refine_registry)
    logger.info("  critical: %s", ", ".join(tiers.names(CRITICAL)) or "(none)")
    logger.info("  mesh:     %s", ", ".join(tiers.names(MESH)) or "(none)")
    logger.info("  info:     %s", ", ".join(tiers.names(INFO)) or "(none)")

    ids = list(patient_ids) or discover_subjects(resolved_root)
    if not ids:
        raise click.ClickException(
            f"No subjects under {resolved_root} (looking for directories "
            f"with an anatomy/ subdirectory)."
        )

    # 56 subjects x two "Resolved ..." lines each drowns the progress log.
    logging.getLogger("cemrg_bivbuilder.config").setLevel(logging.WARNING)

    rows = []
    for index, patient_id in enumerate(ids, start=1):
        logger.info("[%d/%d] %s", index, len(ids), patient_id)
        try:
            subj = load_subject_cli(config_override=config_path, root=root,
                                    patient_id=patient_id,
                                    data_root_override=data_root)
        except Exception as exc:
            # One unloadable subject must not lose the other fifty-five.
            logger.error("  skipped: %s", exc)
            rows.append({"patient_id": patient_id, "status": "NO_SUBJECT",
                         "n_critical_missing": 0})
            continue
        rows.append(audit(subj, tiers))

    # Rows we could not audit at all come first -- they are a different kind of
    # problem from a missing valve plane, and hiding them below the CRITICAL
    # block would read as "fine".
    rank = {"NO_SUBJECT": 0, "NO_IMAGE": 1}
    rows.sort(key=lambda r: (rank.get(r["status"], 2),
                             -r.get("n_critical_missing", 0),
                             r["patient_id"]))
    header = columns(tiers)

    if out is None:
        print_table(rows, header)
    else:
        write_csv(rows, header, out)
        click.echo(f"Wrote {out}  ({len(rows)} subjects)")

    flagged = [r for r in rows if r["status"] != "OK"]
    if flagged:
        click.echo(f"{len(flagged)} of {len(rows)} need attention:", err=True)
        for row in flagged:
            detail = row["critical_missing"] if row["status"] == CRITICAL \
                else row["status"]
            click.echo(f"  {row['patient_id']}  {detail}", err=True)


if __name__ == "__main__":
    # logs on stderr, the table on stdout, so `-o` is not needed to pipe it
    sys.exit(main())
