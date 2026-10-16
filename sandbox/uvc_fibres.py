#!/usr/bin/env python3
"""UVC + rule-based fibres on the anatomy model mesh.

Four supervised stages behind a required MODE, so a failure stops at the stage
that caused it and you can re-run that stage alone:

    python sandbox/uvc_fibres.py surfaces -r $ROOT_DIR -p $PATIENTID
    python sandbox/uvc_fibres.py split    -r $ROOT_DIR -p $PATIENTID  # only if surfaces finds too few components
    python sandbox/uvc_fibres.py biv      -r $ROOT_DIR -p $PATIENTID
    python sandbox/uvc_fibres.py uvc      -r $ROOT_DIR -p $PATIENTID
    python sandbox/uvc_fibres.py fibres   -r $ROOT_DIR -p $PATIENTID
    python sandbox/uvc_fibres.py scar-dat -r $ROOT_DIR -p $PATIENTID

`biv_submesh` is an alias for `biv`. The degenerate-fibre correction is not
optional: `fibres` always runs it. `scar-dat` needs only `biv` and cardioscar's
`zero`; it does not depend on `uvc` or `fibres`.

Input is `bivbuilder-anatomy model`'s output, `<anatomy>/model/refined/<id>_myo`.
That mesh must carry the valve planes as well as the myocardium -- `SurfaceLogic`
defines the ventricular base as the myocardium/valve interface, and a mesh
without valve elements produces no base surface **without raising**. `surfaces`
checks for them up front so the failure is loud.

Everything lands under `<anatomy>/model/uvc/`.

Scientific logic stays in `pycemrg-model-creation`; this is path wiring,
sequencing and entry guards.

Not promoted into `pipeline/` yet -- Rule of Three, this is its first use.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import click
import numpy as np
from pycemrg.core.logs import setup_logging
from pycemrg.data import LabelManager
from pycemrg.system import CarpRunner, CommandRunner

from cemrg_bivbuilder.cli.options import anchor_options, resolve_subject
from cemrg_bivbuilder.pipeline.anatomy import require_model_registry
from cemrg_bivbuilder.pipeline.meshtool import build_meshtool_wrapper
from cemrg_bivbuilder.subject import Subject

setup_logging()
logger = logging.getLogger("UvcFibres")

# Every name SurfaceLogic hands its LabelManager: LV/RV plus the valves for the
# ventricular base, RA and PArt for the septum exclusion. LabelManager raises
# KeyError on any it cannot resolve, so they are all checked up front -- a
# registry seeded before the valves existed otherwise fails several frames deep.
_SURFACE_NAMES = ("LV", "RV", "MV", "TV", "AV", "PV", "RA", "PArt")

# The valve planes, checked against the mesh's own tags as well: SurfaceLogic
# defines the base as the myocardium/valve interface, so a mesh without them
# yields an empty base surface and nothing raises.
_VALVE_NAMES = ("MV", "TV", "AV", "PV")


# --------------------------------------------------------------------- #
# Shared setup                                                          #
# --------------------------------------------------------------------- #
class _Context:
    """What every mode needs: the subject, the mesh, the labels, the builder.

    Built per invocation. The `build_*` calls on `ModelCreationPathBuilder` are
    pure, so rebuilding the contracts each time costs nothing and keeps the
    stages genuinely independent -- which is the point of having modes at all.
    """

    def __init__(self, subj: Subject):
        from pycemrg_model_creation.meshpaths import CarpMesh

        self.subj = subj
        self.mesh = CarpMesh(subj.paths.myo_mesh_base)
        self.out_root = subj.paths.model_dir / "uvc"

        # The TARGET registry: the model mesh is in target tags, and this file
        # is where the LV/RV/RA/PArt aliases SurfaceLogic asks for live.
        registry = require_model_registry(subj)
        self.labels = LabelManager(registry)
        self.registry = registry
        self._builder = None

    @property
    def builder(self):
        """`ModelCreationPathBuilder`, built on first use.

        Lazy on purpose: its constructor mkdirs LA/, RA/, LA/tmp and RA/tmp
        under `out_root` -- a wart of the un-refactored atrial flow that this
        script cannot avoid without a library change. Deferring it means a run
        that stops at an entry guard leaves no empty directory tree behind.
        """
        if self._builder is None:
            from pycemrg_model_creation.logic import ModelCreationPathBuilder

            self._builder = ModelCreationPathBuilder(output_dir=self.out_root)
        return self._builder

    # -- contracts ----------------------------------------------------- #
    @property
    def ventricular(self):
        return self.builder.build_ventricular_paths(self.mesh)

    @property
    def biv(self):
        return self.builder.build_biv_mesh_paths(self.mesh, self.ventricular)

    @property
    def uvc(self):
        return self.builder.build_ventricular_uvc_paths(
            biv_mesh=self.biv.output_mesh
        )

    @property
    def fibres(self):
        return self.builder.build_ventricular_fibre_paths(self.uvc)

    # -- collaborators, built only where they are needed ---------------- #
    def meshtool(self):
        return build_meshtool_wrapper(self.subj, logger)

    def carp(self):
        """CarpWrapper over the subject's CARPentry install.

        mguvc and GlRuleFibers are not on PATH; sourcing `config.sh` is what
        finds them, which is the same thing `pipeline/meshtool.py` does.
        """
        from pycemrg_model_creation.tools import CarpWrapper

        install = self.subj.carp_install_dir
        if install is None:
            raise click.ClickException(
                "No `carp_install_dir` in the config. mguvc and GlRuleFibers "
                "come from a CARPentry install and are not on PATH; set "
                "`carp_install_dir: /path/to/CARPentry_ICL_latest`."
            )
        config_sh = install / "config.sh"
        if not config_sh.exists():
            raise click.ClickException(
                f"No config.sh at {config_sh}. `carp_install_dir` is the "
                f"directory holding the CARPentry install, not a binary."
            )
        return CarpWrapper(
            CarpRunner(runner=CommandRunner(), carp_config_path=config_sh)
        )


def _context(config_path, root, patient_id, data_root, print_config) -> _Context:
    subj = resolve_subject(config_path, root, patient_id, data_root, print_config)
    return _Context(subj)


# --------------------------------------------------------------------- #
# Entry guards -- each names the mode that produces what it is missing   #
# --------------------------------------------------------------------- #
def _elem_tags(elem_path: Path) -> set[int]:
    """The distinct element tags in a CARP .elem (last column, skipping line 1)."""
    tags: set[int] = set()
    with elem_path.open() as handle:
        next(handle, None)
        for line in handle:
            parts = line.split()
            if parts:
                tags.add(int(parts[-1]))
    return tags


def _require_registry_names(ctx: _Context) -> None:
    """The target registry defines every name SurfaceLogic will ask for."""
    missing = []
    for name in _SURFACE_NAMES:
        try:
            ctx.labels.get_values_from_names([name])
        except KeyError:
            missing.append(name)
    if not missing:
        return
    raise click.ClickException(
        f"{ctx.registry} does not define {', '.join(missing)}.\n"
        f"SurfaceLogic resolves all of {', '.join(_SURFACE_NAMES)} and raises "
        f"on any it cannot find. This registry was seeded before the valve "
        f"planes and the LV/RV/RA/PArt aliases existed -- re-seed it with "
        f"`bivbuilder config init --force`, or copy the `labels:` and "
        f"`groups:` blocks across from config/model_labels.example.yaml."
    )


def _require_model_mesh(ctx: _Context) -> None:
    """The model mesh exists and carries the valve planes."""
    if not ctx.mesh.pts.exists():
        raise click.ClickException(
            f"No model mesh at {ctx.mesh}.*. Run "
            f"`bivbuilder-anatomy model -p {ctx.subj.patient_id}` first."
        )
    _require_registry_names(ctx)
    present = _elem_tags(ctx.mesh.elem)
    logger.info("Model mesh tags: %s", sorted(present))

    missing = [
        name for name in _VALVE_NAMES
        if ctx.labels.get_value(name) not in present
    ]
    if missing:
        raise click.ClickException(
            f"The model mesh has no {', '.join(missing)} elements "
            f"(tags {[ctx.labels.get_value(n) for n in missing]}).\n"
            f"  mesh:     {ctx.mesh}.elem\n"
            f"  tags:     {sorted(present)}\n"
            f"  registry: {ctx.registry}\n"
            f"The ventricular base is the myocardium/valve interface, so "
            f"without these the base surface comes out empty and nothing "
            f"raises. Add a `MODEL` group carrying the valves to the subject's "
            f"mesh_labels.yaml and re-run `bivbuilder-anatomy model -p "
            f"{ctx.subj.patient_id} --force`."
        )


def _require_surfaces(ctx: _Context) -> None:
    """`surfaces` wrote the four-chamber-indexed boundaries into BiV/tmp/."""
    source = ctx.ventricular.source_boundaries
    missing = [
        source.role(role, ".vtx")
        for role in ("base", "lvendo", "rvendo", "rvsept")
        if not source.role(role, ".vtx").exists()
    ]
    if missing:
        raise click.ClickException(
            f"Missing boundary VTX files: {[p.name for p in missing]} in "
            f"{source.directory}. Run `surfaces` first."
        )


def _require_biv_submesh(ctx: _Context) -> None:
    """`biv` cut BiV/BiV and remapped the boundaries onto its node indices."""
    from pycemrg_model_creation.tools import boundary_inputs

    mesh = ctx.uvc.biv_mesh
    if not mesh.pts.exists():
        raise click.ClickException(
            f"No BiV submesh at {mesh}.*. Run `biv` first."
        )
    missing = [p.name for p in boundary_inputs(mesh).values() if not p.exists()]
    if missing:
        raise click.ClickException(
            f"Missing mguvc boundary inputs {missing} beside {mesh}. "
            f"Run `biv` first -- `surfaces` writes these under the "
            f"four-chamber stem, and only `biv` remaps them onto the submesh."
        )


def _require_uvc(ctx: _Context) -> None:
    """`uvc` wrote the four Laplace solutions, and the mesh still has a .lon."""
    from pycemrg_model_creation.tools import outputs_for

    paths = ctx.fibres
    if not paths.biv_mesh.pts.exists():
        raise click.ClickException(
            f"No BiV submesh at {paths.biv_mesh}.*. Run `biv` first."
        )
    if not paths.biv_mesh.lon.exists():
        raise click.ClickException(
            f"No {paths.biv_mesh.lon.name} beside the BiV mesh. GlRuleFibers "
            f"reads the mesh's own .lon as an INPUT, so this is not optional. "
            f"Re-run `biv`, which carries the parent mesh's fibres across."
        )
    solutions = outputs_for(paths.biv_mesh, paths.uvc_output_dir).laplace_solutions
    missing = [p.name for p in solutions if not p.exists()]
    if missing:
        raise click.ClickException(
            f"Missing Laplace solutions {missing} in {paths.uvc_output_dir}. "
            f"Run `uvc` first."
        )


# --------------------------------------------------------------------- #
# CLI                                                                    #
# --------------------------------------------------------------------- #
class _AliasedGroup(click.Group):
    """A click Group with a small alias map; click has no native aliasing."""

    aliases = {"biv_submesh": "biv"}

    def get_command(self, ctx, cmd_name):
        return super().get_command(ctx, self.aliases.get(cmd_name, cmd_name))


@click.group(cls=_AliasedGroup)
def cli() -> None:
    """UVC + rule-based fibres on `bivbuilder-anatomy model`'s output.

    Run the modes in order: surfaces -> biv -> uvc -> fibres. Each checks its
    own inputs and names the mode that produces them.
    """


@cli.command("surfaces")
@anchor_options
def surfaces(root, config_path, patient_id, data_root, print_config) -> None:
    """Cut the ventricular surfaces and boundary VTX out of the model mesh.

    Writes BiV/biv_*.surf and, in BiV/tmp/, the boundaries under the SOURCE
    mesh's stem -- they carry four-chamber node indices at this point and are
    not yet what mguvc reads.
    """
    from pycemrg_model_creation.logic import SurfaceLogic
    from pycemrg_model_creation.logic.surfaces import SurfaceIdentificationError

    ctx = _context(config_path, root, patient_id, data_root, print_config)
    _require_model_mesh(ctx)

    logger.info("Source mesh: %s", ctx.mesh)
    logger.info("Output root: %s", ctx.out_root)
    try:
        SurfaceLogic(ctx.meshtool(), ctx.labels).run_ventricular_extraction(
            paths=ctx.ventricular
        )
    except SurfaceIdentificationError:
        # The library's message gives the mesh_cli command with full paths;
        # this is the same split, resolved from the Subject.
        logger.error(
            "To accept the edge-adjacency split here: "
            "python sandbox/uvc_fibres.py split -r <root> -p %s "
            "(add --surface septum if the failing surface is septum.surf), "
            "then re-run surfaces.",
            ctx.subj.patient_id,
        )
        raise


@cli.command("split")
@anchor_options
@click.option("--surface", "which", type=click.Choice(["epi_endo", "septum"]),
              default="epi_endo", show_default=True,
              help="Which extracted surface to split.")
@click.option("--epi", type=int, default=None,
              help="Part number of the epicardium (e.g. 0 for epi_endo_cc.part0).")
@click.option("--lv-endo", type=int, default=None,
              help="Part number of the LV endocardium.")
@click.option("--rv-endo", type=int, default=None,
              help="Part number of the RV endocardium.")
def split(root, config_path, patient_id, data_root, print_config,
          which, epi, lv_endo, rv_endo) -> None:
    """Accept the edge-adjacency split of an extracted surface.

    Run this after `surfaces` fails with "Expected N connected components",
    and after you have inspected `BiV/tmp/<surface>_topology.vtk`. It writes
    the parts `surfaces` reads, plus `<surface>_cc.split.json`. `surfaces`
    then uses these parts for as long as the surface it extracts matches the
    one split here, and ignores them (with a warning) when it does not.

    `--surface` picks epi_endo (the default; 3 parts needed) or septum
    (2 parts needed).

    `--epi/--lv-endo/--rv-endo` (all three or none, epi_endo only) record
    which part is which in the sidecar, and `surfaces` then uses them instead
    of its geometric test. Use them when that test names the wrong part as
    epicardium.
    """
    from pycemrg_model_creation.utilities.mesh import write_accepted_split
    from pycemrg_model_creation.utilities.topology import SurfaceRoles

    role_args = (epi, lv_endo, rv_endo)
    roles = None
    if any(r is not None for r in role_args):
        if None in role_args:
            raise click.UsageError("Give all of --epi, --lv-endo and --rv-endo, or none.")
        try:
            roles = SurfaceRoles(epi=epi, lv_endo=lv_endo, rv_endo=rv_endo)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        if which != "epi_endo":
            raise click.UsageError("Surface roles apply to --surface epi_endo only.")

    ctx = _context(config_path, root, patient_id, data_root, print_config)
    paths = ctx.ventricular
    # (stem, parts base, parts needed) -- the same pairs SurfaceLogic uses.
    stem, base, expect = {
        "epi_endo": (paths.epi_endo_combined, paths.epi_endo_cc_base, 3),
        "septum": (paths.septum_raw, paths.septum_cc_base, 2),
    }[which]
    surface = Path(f"{stem}.surf")
    neubc = Path(f"{stem}.neubc")
    if not surface.exists():
        raise click.ClickException(
            f"No {surface}. Run `surfaces` first; it extracts the surface "
            f"this mode splits."
        )

    try:
        result = write_accepted_split(
            surface_path=surface,
            pts_path=ctx.mesh.pts,
            base=base,
            neubc_path=neubc,
            expect=expect,
            roles=roles,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    role_of = {}
    if roles is not None:
        role_of = {roles.epi: "EPI", roles.lv_endo: "LV_ENDO", roles.rv_endo: "RV_ENDO"}
    for number, component in enumerate(result.components):
        tags = result.tags[component.triangles]
        counts = {int(t): int((tags == t).sum()) for t in np.unique(tags)}
        logger.info(
            "%s: %d triangles, tags %s%s",
            component.name, component.n_triangles, counts,
            f" -> {role_of[number]}" if number in role_of else "",
        )

    # A node shared by two parts is harmless unless both parts become mguvc
    # boundary inputs (base, lvendo, rvendo, rvsept); epi is derived.
    for component in result.components:
        for other, shared in component.shared_with.items():
            other_name = result.components[other].name
            if component.name < other_name:
                logger.warning(
                    "%s and %s share %d pinch nodes. Check which surfaces "
                    "these become before relying on the UVCs.",
                    component.name, other_name, len(shared),
                )

    logger.info("Accepted split written. Re-run `surfaces`.")


@cli.command("biv")
@anchor_options
def biv(root, config_path, patient_id, data_root, print_config) -> None:
    """Cut the BiV submesh and remap every boundary onto its node indices.

    Not optional and not cosmetic: `surfaces` wrote four-chamber node indices,
    mguvc runs against the submesh, and feeding the un-remapped files across
    reads valid-looking but wrong nodes. Nothing raises.
    """
    from pycemrg_model_creation.logic import SurfaceLogic

    ctx = _context(config_path, root, patient_id, data_root, print_config)
    _require_model_mesh(ctx)
    _require_surfaces(ctx)

    paths = ctx.biv
    logger.info("Submesh: %s", paths.output_mesh)
    SurfaceLogic(ctx.meshtool(), ctx.labels).run_biv_mesh_extraction(paths=paths)


def _write_uvc_vtu(carp, paths) -> None:
    """Write uvc.vtu and laplace.vtu into the UVC output directory.

    For viewing only: `fibres` reads the Laplace .dat files, never these. The
    pairing matches cemrg-heartbuilder (FourChamberModeler.py:159-167).

    Runs GlVTKConvert through the runner rather than
    `CarpWrapper.gl_vtk_convert`: GlVTKConvert appends `.vtu` to `-o`, and the
    wrapper checks for the bare `-o` stem, which never exists.
    """
    from pycemrg_model_creation.tools import outputs_for

    outputs = outputs_for(paths.biv_mesh, paths.output_dir)
    groups = {
        "uvc": (outputs.uvc_phi, outputs.uvc_z, outputs.uvc_ven, outputs.uvc_rho),
        "laplace": (outputs.sol_apba, outputs.sol_rvendo,
                    outputs.sol_endoepi, outputs.sol_lvendo),
    }
    for stem, node_data in groups.items():
        output = paths.output_dir / stem
        cmd = ["GlVTKConvert", "-m", str(paths.biv_mesh), "-o", str(output)]
        for data in node_data:
            cmd.extend(["-n", str(data)])
        cmd.append("--trim-names")
        logger.info("Writing %s.vtu", output)
        carp.runner.run(cmd, expected_outputs=[output.with_suffix(".vtu")])


@cli.command("uvc")
@anchor_options
@click.option("--np", "n_procs", default=1, type=int,
              help="Processors for mguvc.")
@click.option("--vtu", "write_vtu", is_flag=True,
              help="Also write uvc.vtu and laplace.vtu for viewing "
                   "(about 440 MB each; nothing downstream reads them).")
def uvc(root, config_path, patient_id, data_root, print_config, n_procs,
        write_vtu) -> None:
    """Solve the Universal Ventricular Coordinates on the BiV submesh.

    Writes the four UVC fields and the four Laplace solutions into
    <anatomy>/model/uvc/BiV/uvc/. An existing output directory is moved aside
    rather than deleted -- mguvc prompts interactively if it finds one, and
    that prompt would hang an unattended run.

    With --vtu, also writes uvc.vtu and laplace.vtu there for viewing.
    """
    from pycemrg_model_creation.logic import UvcLogic

    ctx = _context(config_path, root, patient_id, data_root, print_config)
    _require_biv_submesh(ctx)

    paths = ctx.uvc
    lv_tag = ctx.labels.get_value("LV_myo")
    rv_tag = ctx.labels.get_value("RV_myo")
    logger.info("Mesh: %s  (LV tag %d, RV tag %d)", paths.biv_mesh, lv_tag, rv_tag)
    logger.info("Output: %s", paths.output_dir)

    carp = ctx.carp()
    UvcLogic(carp).run_ventricular_uvc_calculation(
        paths=paths, lv_tag=lv_tag, rv_tag=rv_tag, np=n_procs,
    )
    if write_vtu:
        _write_uvc_vtu(carp, paths)


@cli.command("fibres")
@anchor_options
@click.option("--alpha-endo", default=60.0, type=float)
@click.option("--alpha-epi", default=-60.0, type=float)
@click.option("--beta-endo", default=-65.0, type=float)
@click.option("--beta-epi", default=25.0, type=float)
@click.option("--fibre-type", default="biv",
              help="GlRuleFibers fibre type (only `biv` is exercised).")
def fibres(root, config_path, patient_id, data_root, print_config,
           alpha_endo, alpha_epi, beta_endo, beta_epi, fibre_type) -> None:
    """Generate rule-based fibres, then repair the degenerate ones.

    The correction pass is always run: it is a separate library call because
    generation is useful without it, but a mesh with degenerate fibres is not
    what this script is for.

    BiV.lon is OVERWRITTEN and not backed up. The angle-stamped file
    GlRuleFibers actually wrote is kept beside it.
    """
    from pycemrg_model_creation.logic import FibreLogic

    ctx = _context(config_path, root, patient_id, data_root, print_config)
    _require_uvc(ctx)

    # All four angles together: the library replaces its defaults wholesale and
    # refuses a partial dict.
    angles = {
        "alpha_endo": alpha_endo, "alpha_epi": alpha_epi,
        "beta_endo": beta_endo, "beta_epi": beta_epi,
    }
    paths = ctx.fibres
    logger.info("Mesh: %s", paths.biv_mesh)
    logger.info("Angles: %s", angles)

    logic = FibreLogic(ctx.carp())
    logic.run_ventricular_fibre_generation(
        paths=paths, angles=angles, fibre_type=fibre_type,
    )
    logic.correct_ventricular_fibres(paths=paths)


# --------------------------------------------------------------------- #
# scar-dat: cardioscar's per-node field onto the BiV submesh             #
# --------------------------------------------------------------------- #
# Legacy VTK BINARY is big-endian. Only float arrays are mapped; elemTag (int)
# is cell data and is never a candidate.
_VTK_FLOAT = {b"float": ">f4", b"double": ">f8"}


def _carp_count(path: Path) -> int:
    """The count on line 1 of a CARP .pts/.elem."""
    with path.open() as handle:
        return int(handle.readline().split()[0])


def _vtk_point_fields(vtk_path: Path) -> tuple[int, dict[str, np.ndarray]]:
    """POINTS count and every float point array of a legacy BINARY VTK.

    Reads both forms cardioscar writes: `SCALARS name type` + `LOOKUP_TABLE`,
    and `FIELD` entries (`name 1 N type`). Multi-component arrays are skipped.
    """
    buf = vtk_path.read_bytes()
    if b"\nBINARY\n" not in buf[:256]:
        raise click.ClickException(f"{vtk_path} is not a legacy BINARY VTK.")
    n_points = int(re.search(rb"\nPOINTS (\d+) ", buf).group(1))

    start = buf.index(b"\nPOINT_DATA ")
    patterns = (
        rb"SCALARS (\w+) (float|double)[^\n]*\nLOOKUP_TABLE \w+\n",
        rb"\n(\w+) 1 %d (float|double)\n" % n_points,
    )
    fields = {}
    for pattern in patterns:
        for m in re.finditer(pattern, buf[start:]):
            fields[m.group(1).decode()] = np.frombuffer(
                buf, _VTK_FLOAT[m.group(2)], n_points, start + m.end()
            )
    return n_points, fields


@cli.command("scar-dat")
@anchor_options
@click.option("--force", is_flag=True,
              help="Overwrite existing .dat files.")
def scar_dat(root, config_path, patient_id, data_root, print_config,
             force) -> None:
    """Write the cardioscar LGE field onto the BiV submesh as per-node .dat.

    Reads `scar/<id>_myo_scar_lge_masked_lvfield.vtk` (the output of `zero`)
    and writes one `<vtk-stem>_<array>.dat` per float point array into
    BiV/scar/, one value per BiV node.

    Maps BY NODE INDEX, `biv_field = myo_field[BiV.nod]`, not by coordinates:
    the scar VTK, `_myo`, `_myo_world` and `_myo_world_aligned` share one node
    order, and BiV.nod indexes into it. The guards below are what make that
    claim safe -- a scar VTK from a previous mesh would map without error.
    """
    from cemrg_bivbuilder.pipeline.cardioscar import scar_mesh_lvfield

    ctx = _context(config_path, root, patient_id, data_root, print_config)
    _require_biv_submesh(ctx)

    scar_vtk = scar_mesh_lvfield(ctx.subj, "lge")
    if not scar_vtk.exists():
        raise click.ClickException(
            f"No scar field at {scar_vtk}. Run `bivbuilder-scar apply` and "
            f"`bivbuilder-scar zero -p {ctx.subj.patient_id}` first."
        )

    biv_mesh = ctx.uvc.biv_mesh
    nod_path = biv_mesh.index.nod
    if not nod_path.exists():
        raise click.ClickException(f"No {nod_path}. Re-run `biv`.")
    nod = np.fromfile(nod_path, dtype=np.int64)

    n_myo = _carp_count(ctx.mesh.pts)
    n_biv = _carp_count(biv_mesh.pts)
    if nod.size != n_biv:
        raise click.ClickException(
            f"{nod_path.name} has {nod.size} entries but {biv_mesh.pts.name} "
            f"has {n_biv} nodes. The index map does not belong to this mesh."
        )
    if nod.min() < 0 or nod.max() >= n_myo:
        raise click.ClickException(
            f"{nod_path.name} indexes {nod.min()}..{nod.max()}, outside the "
            f"{n_myo} nodes of {ctx.mesh.pts.name}."
        )

    n_points, fields = _vtk_point_fields(scar_vtk)
    if n_points != n_myo:
        raise click.ClickException(
            f"{scar_vtk.name} has {n_points} points but {ctx.mesh.pts.name} "
            f"has {n_myo}. The scar field is from a different mesh; re-run "
            f"cardioscar `apply` and `zero` on the current model."
        )
    if not fields:
        raise click.ClickException(f"No float point arrays in {scar_vtk}.")

    out_dir = biv_mesh.pts.parent / "scar"
    outputs = {name: out_dir / f"{scar_vtk.stem}_{name}.dat" for name in fields}
    existing = [p.name for p in outputs.values() if p.exists()]
    if existing and not force:
        raise click.ClickException(
            f"Already written in {out_dir}: {existing}. Use --force to overwrite."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Scar field: %s  (%d points)", scar_vtk, n_points)
    logger.info("Index map:  %s  (%d BiV nodes)", nod_path, n_biv)
    for name, field in fields.items():
        biv_field = field[nod]
        n_nan = int(np.isnan(biv_field).sum())
        if n_nan:
            logger.warning("%s: %d NaN values on the BiV nodes", name, n_nan)
        np.savetxt(outputs[name], biv_field, fmt="%.8g")
        logger.info("Wrote %s  (min %.4g, max %.4g, mean %.4g)",
                    outputs[name], np.nanmin(biv_field),
                    np.nanmax(biv_field), np.nanmean(biv_field))


if __name__ == "__main__":
    cli()
