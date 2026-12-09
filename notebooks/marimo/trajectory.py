import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import warnings

    import marimo as mo
    import MDAnalysis as mda
    import mdtraj as md
    import numpy as np
    from MDAnalysis.tests.datafiles import DCD, DCD2, PSF

    warnings.filterwarnings(
        "ignore", category=DeprecationWarning, module=r"MDAnalysis\.coordinates\.DCD"
    )
    return DCD, DCD2, PSF, md, mda, mo, np


@app.cell(hide_code=True)
def introduction(mo):
    mo.md(r"""
    # Visualizing trajectories with anymol

    Anymol brings [MDAnalysis](https://www.mdanalysis.org) and [MDTraj](https://www.mdtraj.org) trajectories—as well as raw trajectory files—into [Mol*](https://molstar.org) with interactive playback, per-frame contacts, custom property coloring, and linked Plotly plots.

    This tutorial follows **adenylate kinase (AdK)**—a 214-residue enzyme (3,341 atoms)—across 98 frames as it transitions from its closed, substrate-bound state to its open conformation ([Beckstein *et al.*, 2009](https://doi.org/10.1016/j.jmb.2009.09.009)): its **NMP** (nucleoside monophosphate-binding, residues 30–59) and **LID** (ATP-binding lid, residues 122–159) flaps unlatch and swing open from the rigid **CORE** domain.
    """)


@app.cell(hide_code=True)
def play_intro(mo):
    mo.md(r"""
    ## 1. Play a trajectory (`MolView.from_mdanalysis`)

    Pass an MDAnalysis `Universe` or `AtomGroup` to `MolView.from_mdanalysis` to open an interactive trajectory viewer. Frames stream on demand as you play or seek, so trajectories open immediately without loading every frame into memory at once.

    Use the playback bar over the viewport, or control playback from Python with `play(fps=..., loop=...)`, `pause()`, `set_frame(i)`, and `step_frame(delta)`.

    Coloring AdK's **NMP** (orange) and **LID** (red) flaps against the **CORE** (blue) highlights the closed-to-open transition as you press **Play**. We also apply a saved `adk_camera` pose via `set_camera(...)` (captured once with `get_camera()`—see **Section 2** of `notebooks/marimo/structure.py` for camera and reproducible scene snapshots) so the AdK views below open from the same angle:
    """)


@app.cell
def load_universe(DCD, PSF, mda):
    from anymol import MolView

    u = mda.Universe(PSF, DCD)
    print(f"{u.atoms.n_atoms} atoms, {len(u.trajectory)} frames")
    adk_camera = {
        "mode": "perspective",
        "position": [-100.43240968118809, -36.83215430021201, -33.50032378088108],
        "target": [-0.15027787170536733, -0.2185813677034256, -1.1323204535644698],
        "up": [-0.3086669955519632, 0.944538736118528, -0.11212163853843299],
        "fov": 45,
        "radius": 28.44602073277984,
        "fog": 15,
        "clip_far": True,
        "min_near": 1,
        "min_far": 0,
    }
    return MolView, adk_camera, u


@app.cell
def play_domains(MolView, adk_camera, u):
    domain_view = MolView.from_mdanalysis(u)
    domain_view.set_colors(
        [
            {"selection": u.select_atoms("resid 30-59"), "color": "#f58518"},
            {"selection": u.select_atoms("resid 122-159"), "color": "#e45756"},
        ],
        non_selected_color="#4c78a8",
    )
    domain_view.set_camera(adk_camera)
    domain_view


@app.cell(hide_code=True)
def slice_preload_intro(mo):
    mo.md(r"""
    ## 2. Slice frames, `preload`, MDTraj, and native trajectory files

    `start`, `stop`, and `step` select a window or stride of frames just like a Python slice (and a negative `step` plays in reverse):

    - **Frame numbers**: both the playback bar and Python (`view.frame`, `set_frame(i)`, `view.frame_count`) count the sliced frames from `0`, while `view.frame_indices` maps each viewer frame back to its source trajectory frame—so with `start=0, stop=60, step=3`, the viewer shows `20` frames (`0`–`19`) and frame `5` corresponds to trajectory frame `15`.
    - **`preload=True`**: sends all selected frames upfront so playback runs completely in the browser with no further Python reads:
    """)


@app.cell
def sliced_preload(MolView, adk_camera, u):
    sliced_view = MolView.from_mdanalysis(u, start=0, stop=60, step=3, preload=True)
    sliced_view.set_frame(5)
    sliced_view.set_camera(adk_camera)
    print(
        f"Slice holds {sliced_view.frame_count} frames; "
        f"viewer index {sliced_view.frame} -> trajectory frame "
        f"{sliced_view.frame_indices[sliced_view.frame]}"
    )
    sliced_view


@app.cell(hide_code=True)
def mdtraj_and_native_intro(mo):
    mo.md(r"""
    ### MDTraj (`MolView.from_mdtraj`) and direct file pairs

    If you work with **MDTraj**, pass an `mdtraj.Trajectory` to `MolView.from_mdtraj`—coordinates are converted from nanometers to Ångströms automatically, and `traj.top.select(...)` index arrays or `Residue`/`Chain` objects work directly as selections. Or pass topology and trajectory paths directly to `MolView(topology, trajectory=...)`:
    """)


@app.cell
def mdtraj_trajectory(DCD2, MolView, PSF, md):
    traj = md.load(DCD2, top=PSF)
    mdtraj_view = MolView.from_mdtraj(traj)
    mdtraj_view.set_colors(
        [
            {"selection": traj.top.select("resSeq 30 to 59"), "color": "#f58518"},
            {"selection": traj.top.select("resSeq 122 to 159"), "color": "#e45756"},
        ],
        non_selected_color="#4c78a8",
    )
    mdtraj_view


@app.cell
def native_trajectory(DCD2, MolView, PSF):
    native_view = MolView(PSF, trajectory=DCD2)
    native_view.set_representations(
        {
            "selection": {"polymer_only": True},
            "type": "cartoon",
            "color_theme": "secondary-structure",
        }
    )
    native_view


@app.cell(hide_code=True)
def dynamic_contacts_intro(mo):
    mo.md(r"""
    ## 3. Tooltips and dynamic contacts across frames

    Views created with `from_mdanalysis` or `from_mdtraj` accept library selections alongside selection dicts and VMD/PyMOL queries:

    - **Residue tooltips**: surface force-field attributes—such as domain membership, net CHARMM residue charges from the PSF, and binding roles—with `set_tooltips`.
    - **Per-frame partner side chains and contacts**: combining `within` with `whole_residues=True` draws every partner residue entering the cutoff shell on the current frame as `ball-and-stick`, while `set_interactions` updates salt bridges and hydrogen bonds live during playback.

    In closed AdK, `Asp54` and `Lys57` on the **NMP** flap (orange carbons) form salt-bridge latches with `Lys157` (**LID**) and `Arg167` / `Glu170` (**CORE**). Hover any residue to read its domain and net charge, and press **Play** to watch each partner side chain unlatch as the flaps swing open:
    """)


@app.cell
def setup_dynamic_contacts_viewer(MolView, mda, u):
    contacts_view = MolView.from_mdanalysis(u)

    residue_groups = {}
    for res in u.residues:
        domain = (
            "NMP flap"
            if 30 <= res.resid <= 59
            else ("LID flap" if 122 <= res.resid <= 159 else "CORE")
        )
        net_q = round(float(res.atoms.charges.sum()), 1) or 0.0
        residue_groups.setdefault((domain, net_q), []).extend(res.atoms)

    latch_notes = {
        54: "NMP latch — salt bridges to Lys157 (LID) & Arg167 (CORE)",
        57: "NMP latch — salt bridge to Glu170 (CORE)",
        157: "LID partner — unzips from Asp54 first",
        167: "CORE partner — anchors Asp54 in closed state",
        170: "CORE partner — anchors Lys57",
    }
    contacts_view.set_tooltips(
        [
            *[
                {
                    "selection": mda.AtomGroup(atoms),
                    "text": f"{domain} · net CHARMM q = {net_q:+.1f} e",
                }
                for (domain, net_q), atoms in residue_groups.items()
            ],
            *[
                {"selection": u.select_atoms(f"resid {resid}"), "text": note}
                for resid, note in latch_notes.items()
            ],
        ]
    )
    contacts_view.focus(u.select_atoms("resid 54 57 157 167 170"))
    return (contacts_view,)


@app.cell
def dynamic_contacts_scene(
    contacts_view,
    shell_cutoff,
    show_hbonds,
    show_ionic,
    u,
):
    cutoff = shell_cutoff.value
    nmp_latches = u.select_atoms("resid 54 57")
    lid_and_core = u.select_atoms("not resid 30-59")
    dynamic_partners = {
        "within": {
            "distance": cutoff,
            "selection": nmp_latches,
            "include_target": False,
        },
        "whole_residues": True,
        "exclude": {"resid_range": (30, 59)},
    }

    contacts_view.set_representations(
        [
            {
                "selection": "all",
                "type": "cartoon",
                "color": "#8fb3d9",
                "opacity": 0.35,
            },
            {
                "selection": nmp_latches,
                "type": "ball-and-stick",
                "carbon_color": "#f58518",
            },
            {
                "selection": dynamic_partners,
                "type": "ball-and-stick",
                "color_theme": "element-symbol",
            },
        ]
    )

    active_kinds = {}
    if show_hbonds.value:
        active_kinds["hydrogen-bonds"] = {"distance_max": min(3.5, cutoff)}
    if show_ionic.value:
        active_kinds["ionic"] = {"distance_max": cutoff}

    contacts_view.set_interactions(
        [
            {
                "selection": nmp_latches,
                "partner": lid_and_core,
                "kinds": active_kinds,
            }
        ]
        if active_kinds
        else []
    )


@app.cell
def dynamic_controls(mo):
    shell_cutoff = mo.ui.slider(
        start=3.5,
        stop=6.0,
        step=0.5,
        value=4.5,
        debounce=True,
        show_value=True,
        label="Partner cutoff around Asp54 & Lys57 (Å)",
    )
    show_ionic = mo.ui.checkbox(value=True, label="Salt bridges (ionic)")
    show_hbonds = mo.ui.checkbox(value=True, label="Hydrogen bonds")
    mo.hstack(
        [shell_cutoff, show_ionic, show_hbonds],
        justify="start",
        align="center",
        wrap=True,
        gap=1.5,
    )
    return shell_cutoff, show_hbonds, show_ionic


@app.cell
def display_contacts_viewer(contacts_view):
    contacts_view


@app.cell(hide_code=True)
def rmsf_intro(mo):
    mo.md(r"""
    ## 4. Color by per-atom mobility (`RMSF`)

    Color a trajectory by any per-atom quantity computed in Python—such as root-mean-square fluctuation (`RMSF`), order parameters, or conservation scores—by passing `b_factors=...` to `from_mdanalysis` or `from_mdtraj` and selecting `color_theme="uncertainty"`.

    Here we align a copy of the trajectory onto the rigid **CORE** Cα atoms (`AlignTraj`) and pass per-atom `RMSF` as `b_factors`, keeping the aligned **CORE** blue (~0.4–1.5 Å) while saturating the mobile **NMP** and **LID** flaps in red:
    """)


@app.cell
def compute_aligned_rmsf(DCD, MolView, PSF, adk_camera, mda):
    from MDAnalysis.analysis import align, rms

    aligned_u = mda.Universe(PSF, DCD)
    core_ca = "name CA and (resid 1-29 or resid 60-121 or resid 160-214)"
    align.AlignTraj(aligned_u, aligned_u, select=core_ca, in_memory=True).run()

    atom_rmsf = rms.RMSF(aligned_u.atoms).run().results.rmsf
    rmsf_view = MolView.from_mdanalysis(aligned_u, preload=True, b_factors=atom_rmsf)
    rmsf_view.set_camera(adk_camera)
    print(f"Per-atom RMSF spans {atom_rmsf.min():.2f} to {atom_rmsf.max():.2f} Å")
    return rms, rmsf_view


@app.cell
def update_rmsf_scene(rmsf_domain, rmsf_style, rmsf_view):
    rmsf_view.set_representations(
        {
            "selection": "all",
            "type": rmsf_style.value,
            "color_theme": "uncertainty",
            "color_domain": rmsf_domain.value,
        }
    )


@app.cell
def rmsf_controls(mo):
    rmsf_style = mo.ui.radio(
        options=["cartoon", "putty"],
        value="cartoon",
        inline=True,
        label="Representation",
    )
    rmsf_domain = mo.ui.range_slider(
        start=0.0,
        stop=7.5,
        step=0.5,
        value=[0.5, 4.0],
        debounce=True,
        show_value=True,
        label="RMSF range (Å)",
    )
    mo.hstack(
        [rmsf_style, rmsf_domain],
        justify="start",
        align="center",
        wrap=True,
        gap=1.5,
    )
    return rmsf_domain, rmsf_style


@app.cell
def display_rmsf_viewer(rmsf_view):
    rmsf_view


@app.cell(hide_code=True)
def linked_rmsd_intro(mo):
    mo.md(r"""
    ## 5. Linked Plotly plots and camera focus (`LinkedView`)

    `LinkedView` places a Plotly figure beside a trajectory `MolView`:

    - When a curve has one point per viewer frame, `frames` can be omitted; pass `frames` explicitly (a shared sequence or `{trace_index: frame_ids}`) when traces sample a subset of frames.
    - Clicking any point on the plot pauses playback and jumps straight to that conformation, while red rings track the current frame across all curves during playback.
    """)


@app.cell
def domain_rmsd_panel(DCD, MolView, PSF, adk_camera, mda, rms, u):
    import plotly.graph_objects as go

    from anymol import LinkedView

    rmsd_u = mda.Universe(PSF, DCD)
    core_sel = "name CA and (resid 1-29 or resid 60-121 or resid 160-214)"
    rmsd_calc = rms.RMSD(
        rmsd_u,
        select=core_sel,
        groupselections=[
            "name CA and resid 30-59",
            "name CA and resid 122-159",
        ],
    ).run()
    rmsd_table = rmsd_calc.results.rmsd

    rmsd_fig = go.Figure(
        [
            go.Scatter(
                x=rmsd_table[:, 1],
                y=rmsd_table[:, col],
                mode="lines",
                name=label,
                line={"color": color, "width": 2.5},
            )
            for col, label, color in (
                (2, "CORE (aligned)", "#4c78a8"),
                (3, "NMP flap (30–59)", "#f58518"),
                (4, "LID flap (122–159)", "#e45756"),
            )
        ]
    )
    rmsd_fig.update_layout(
        title="Domain Cα RMSD after CORE superposition",
        xaxis_title="Time (ps)",
        yaxis_title="RMSD (Å)",
        legend={"orientation": "h", "y": 1.12},
    )

    rmsd_viewer = MolView.from_mdanalysis(u)
    rmsd_viewer.set_colors(
        [
            {"selection": u.select_atoms("resid 30-59"), "color": "#f58518"},
            {"selection": u.select_atoms("resid 122-159"), "color": "#e45756"},
        ],
        non_selected_color="#4c78a8",
    )
    rmsd_viewer.set_camera(adk_camera)
    LinkedView(rmsd_fig, rmsd_viewer)
    return LinkedView, go


@app.cell(hide_code=True)
def linked_focus_intro(mo):
    mo.md(r"""
    ### Click a curve to focus on its residues

    Adding `focus` to `LinkedView` zooms the camera onto the atoms behind a trace whenever you click a point on it (normal playback and slider scrubbing leave your camera untouched):

    1. **Asp54–Lys157** (*red*, NMP–LID latch): starts at **2.6 Å** and unzips to **24 Å** as the two flaps separate.
    2. **Lys57–Glu170** (*orange*, NMP–CORE latch): holds NMP closed at **2.5 Å** before breaking to **19 Å**.
    3. **Asp118–Lys136** (*green*, LID hinge): stays anchored between **2.5 and 2.8 Å** throughout the transition.
    """)


@app.cell
def salt_bridge_focus_panel(
    DCD,
    LinkedView,
    MolView,
    PSF,
    adk_camera,
    go,
    mda,
    np,
    u,
):
    bridge_u = mda.Universe(PSF, DCD)
    bridge_specs = [
        (
            "Asp54–Lys157 (NMP–LID)",
            "resid 54 and name OD1 OD2",
            "resid 157 and name NZ",
            "#e45756",
        ),
        (
            "Lys57–Glu170 (NMP–CORE)",
            "resid 57 and name NZ",
            "resid 170 and name OE1 OE2",
            "#f58518",
        ),
        (
            "Asp118–Lys136 (LID hinge)",
            "resid 118 and name OD1 OD2",
            "resid 136 and name NZ",
            "#54a24b",
        ),
    ]
    scan_pairs = [
        (bridge_u.select_atoms(sel_a), bridge_u.select_atoms(sel_b))
        for _, sel_a, sel_b, _ in bridge_specs
    ]
    endpoint_pairs = [
        (u.select_atoms(sel_a), u.select_atoms(sel_b))
        for _, sel_a, sel_b, _ in bridge_specs
    ]

    bridge_frames, bridge_times = [], []
    bridge_distances = [[] for _ in bridge_specs]
    for ts in bridge_u.trajectory:
        bridge_frames.append(int(ts.frame))
        bridge_times.append(float(ts.time))
        for idx, (group_a, group_b) in enumerate(scan_pairs):
            deltas = group_a.positions[:, None, :] - group_b.positions[None, :, :]
            min_dist = float(np.linalg.norm(deltas, axis=-1).min())
            bridge_distances[idx].append(min_dist)

    bridge_fig = go.Figure(
        [
            go.Scatter(
                x=bridge_times,
                y=bridge_distances[idx],
                mode="lines+markers",
                marker={"size": 5},
                line={"color": color, "width": 2},
                name=label,
            )
            for idx, (label, _, _, color) in enumerate(bridge_specs)
        ]
    )
    bridge_fig.update_layout(
        title="Salt-bridge distances (click any curve to seek and focus)",
        xaxis_title="Time (ps)",
        yaxis_title="Minimum side-chain distance (Å)",
        legend={"orientation": "h", "y": 1.14},
    )

    bridge_view = MolView.from_mdanalysis(u)
    bridge_residues = [
        u.select_atoms("resid 54 157"),
        u.select_atoms("resid 57 170"),
        u.select_atoms("resid 118 136"),
    ]
    bridge_view.set_representations(
        [
            {
                "selection": "all",
                "type": "cartoon",
                "color": "#8fb3d9",
                "opacity": 0.35,
            },
            {
                "selection": u.select_atoms("resid 54 57 118 136 157 170"),
                "type": "ball-and-stick",
                "color_theme": "element-symbol",
            },
        ]
    )
    bridge_view.set_measurements(
        [
            {
                "type": "distance",
                "selection": list(pair),
                "color": color,
            }
            for pair, (*_, color) in zip(endpoint_pairs, bridge_specs)
        ]
    )

    bridge_view.set_camera(adk_camera)
    LinkedView(
        bridge_fig,
        bridge_view,
        frames=bridge_frames,
        focus={idx: group for idx, group in enumerate(bridge_residues)},
    )


@app.cell(hide_code=True)
def references(mo):
    mo.md(r"""
    ## References and next steps

    - AdK transition trajectory: [Beckstein *et al.*, 2009](https://doi.org/10.1016/j.jmb.2009.09.009).
    - MDAnalysis: [Michaud-Agrawal *et al.*, 2011](https://doi.org/10.1002/jcc.21787) and [Gowers *et al.*, 2016](https://doi.org/10.25080/Majora-629e541a-00e); MDTraj: [McGibbon *et al.*, 2015](https://doi.org/10.1016/j.bpj.2015.08.015).
    - Mol*: [Sehnal *et al.*, 2021](https://doi.org/10.1093/nar/gkab314).
    - `notebooks/marimo/structure.py` tours `MolView` on PDB entry 5G53, and `docs/api-reference.md` lists every option, selection key, and playback method.
    """)


if __name__ == "__main__":
    app.run()
