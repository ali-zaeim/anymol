import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def introduction(mo):
    mo.md(r"""
    # Exploring PDB structures with anymol

    Anymol brings interactive [Mol*](https://molstar.org) molecular visualization to marimo and Jupyter notebooks.

    This tutorial tours `MolView` on PDB entry [5G53](https://www.rcsb.org/structure/5G53): the human adenosine A<sub>2A</sub> receptor bound to the agonist NECA and to mini-G<sub>s</sub>, an engineered G protein ([Carpenter *et al.*, 2016](https://doi.org/10.1038/nature18966)). Several sections pair a viewer with marimo's reactive UI controls (`mo.ui`) so you can adjust styles, color scales, and distance cutoffs live without losing your camera angle.
    """)


@app.cell(hide_code=True)
def structure_notes(mo):
    mo.md(r"""
    ### About the structure

    The crystal holds two copies of the complex; Mol* displays the first biological assembly by default—receptor chain **A**, mini-G<sub>s</sub> chain **C** with its bound `GDP`, one agonist `NEC` (NECA), and two detergent molecules (`SOG`). Residue numbers below follow the authors' numbering (`resid`) used in the paper.
    """)


@app.cell(hide_code=True)
def create_intro(mo):
    mo.md(r"""
    ## 1. Load a structure

    Import `MolView` from `anymol` and choose how to load your structure:

    - **From the PDB**: pass `pdb_id="5g53"` to download an entry directly from PDBe in the browser (works for 4-character IDs like `"5g53"` and extended IDs like `"pdb_00001qyn"`).
    - **Local or in-memory file**: pass a path string or `pathlib.Path` to `MolView(topology)` (`.cif`, `.bcif`, `.pdb`, `.gro`, `.sdf`, `.mol2`, `.xyz`, and others), or pass in-memory `str`/`bytes` via `content=` with `format=`.
    - **Viewport options**: pass `show_panels=True` to start with Mol*'s sequence bar and structure tools open, or `background="transparent"` to customize the backdrop (or call `view.set_background(...)` live).

    Each `MolView` displays the structure it was created with; create a new view whenever you want to load a different structure.
    """)


@app.cell
def load_structure():
    from anymol import MolView

    pdb_id = "5g53"
    structure_view = MolView(pdb_id=pdb_id, show_panels=True, background="transparent")
    structure_view
    return MolView, pdb_id


@app.cell(hide_code=True)
def in_memory_intro(mo):
    mo.md(r"""
    ### Loading in-memory structures (`content=`)

    When a structure already lives in memory—such as coordinates generated in Python, structures built by a library like RDKit or OpenMM, or content fetched over HTTP—pass it straight to `MolView(content=..., format=...)` without writing a temporary file to disk.

    Here we build a `(6, 6)` armchair carbon nanotube in Python as an `.xyz` string and pass it directly to `MolView`:
    """)


@app.cell
def load_in_memory_structure(MolView):
    import math

    def armchair_nanotube_xyz(n: int = 6, rings: int = 8, bond: float = 1.42) -> str:
        radius = 3 * n * bond / (2 * math.pi)
        dz = math.sqrt(3) * bond / 2
        lines = []
        for r in range(2 * rings):
            z = r * dz
            shift = 1.5 if r % 2 else 0.0
            for k in range(n):
                for offset in (0.0, 1.0):
                    angle = 2 * math.pi * (3 * k + shift + offset) / (3 * n)
                    x, y = radius * math.cos(angle), radius * math.sin(angle)
                    lines.append(f"C {x:.4f} {y:.4f} {z:.4f}")
        return f"{len(lines)}\n({n}, {n}) carbon nanotube\n" + "\n".join(lines)

    nanotube_view = MolView(content=armchair_nanotube_xyz(), format="xyz")
    nanotube_view


@app.cell(hide_code=True)
def reproducible_scenes_intro(mo):
    mo.md(r"""
    ## 2. Reproducible scenes and camera

    Once you find a great camera angle or tune Mol*'s visual settings (outlines, shadows, ambient occlusion, fog, clipping, or orthographic projection), you can capture and replay the exact look as plain JSON-serializable Python dictionaries:

    - **`view.get_camera()` / `view.set_camera(camera, *, duration_ms=0)`**: captures and restores camera `mode`, `position`, `target`, `up`, `fov` (degrees), `radius`, `fog`, and clipping (`clip_far`, `min_near`, `min_far`). `set_camera` also accepts partial dicts such as `{"mode": "orthographic"}`.
    - **`view.get_scene()` / `view.set_scene(scene, *, camera=True, frame=True, duration_ms=0)`**: captures and restores the full scene—`camera`, `background`, `representations`, `keep_defaults`, `colors`, `non_selected_color`, `tooltips`, `measurements`, `interactions`, and non-default Mol* `viewport` visual settings—atomically.

    ### Try it interactively

    1. Orbit/zoom the first viewer below or open its viewport settings gear (top-right inside Mol*) to toggle **Outline**, **Orthographic**, **Fog**, or **Background**—or pick a quick style preset.
    2. Click **Capture current scene** to inspect the JSON snapshot and replay it on the second viewer below.
    """)


@app.cell
def apply_scene_preset(scene_source_view, style_preset):
    presets = {
        "Publication outline (orthographic)": {
            "background": "#ffffff",
            "viewport": {
                "postprocessing": {
                    "outline": {
                        "name": "on",
                        "params": {
                            "scale": 1,
                            "threshold": 0.33,
                            "color": 0,
                            "includeTransparent": True,
                        },
                    },
                },
                "camera": {
                    "helper": {"axes": {"name": "off", "params": {}}},
                },
            },
            "camera": {"mode": "orthographic", "fog": 0},
        },
        "Default lighting": {
            "background": None,
            "viewport": {},
            "camera": {"mode": "perspective", "fog": 50},
        },
        "Dark backdrop": {
            "background": "#0f172a",
            "viewport": {
                "postprocessing": {
                    "outline": {"name": "off", "params": {}},
                },
            },
            "camera": {"mode": "perspective", "fog": 35},
        },
    }
    scene_source_view.set_scene(presets[style_preset.value])


@app.cell
def scene_preset_controls(mo):
    style_preset = mo.ui.radio(
        options=[
            "Publication outline (orthographic)",
            "Default lighting",
            "Dark backdrop",
        ],
        value="Publication outline (orthographic)",
        inline=True,
        label="Quick preset on source viewer",
    )
    style_preset
    return (style_preset,)


@app.cell
def reproducible_source_viewer(MolView, pdb_id):
    default_camera = {
        "mode": "orthographic",
        "position": [
            101.39801752347093,
            24.074436923730122,
            113.93410177850681,
        ],
        "target": [
            -0.4802396823564523,
            -18.058269127098544,
            11.066572305364279,
        ],
        "up": [
            0.20966564204972302,
            -0.9600056319145034,
            0.18555189364794486,
        ],
        "fov": 45,
        "radius": 57.45116348533126,
        "fog": 0,
        "clip_far": True,
        "min_near": 1,
        "min_far": 0,
    }
    scene_source_view = MolView(pdb_id=pdb_id, show_panels=False)
    scene_source_view.set_camera(default_camera)
    scene_source_view
    return default_camera, scene_source_view


@app.cell
def capture_controls(mo):
    capture_button = mo.ui.run_button(label="Capture current scene")
    restore_mode = mo.ui.radio(
        options=["Full scene + camera", "Camera only", "Scene without camera"],
        value="Full scene + camera",
        inline=True,
        label="Apply to second viewer",
    )
    animate_camera = mo.ui.checkbox(value=True, label="Animate camera (600 ms)")
    mo.hstack(
        [capture_button, restore_mode, animate_camera],
        justify="start",
        align="center",
        wrap=True,
        gap=1.5,
    )
    return animate_camera, capture_button, restore_mode


@app.cell
def capture_scene_snapshot(capture_button, mo, scene_source_view):
    import json

    clicked = capture_button.value
    captured_scene = scene_source_view.get_scene()
    captured_camera = scene_source_view.get_camera()

    status_note = (
        "Captured from live viewer."
        if clicked
        else "Initial snapshot — rotate/style the viewer above, then click **Capture current scene**."
    )
    cam_summary = (
        f"Camera: `{captured_camera.get('mode', 'perspective')}`, "
        f"position `{[round(v, 2) for v in captured_camera['position']]}`"
        if "position" in captured_camera
        else "Camera: synced automatically once the viewer renders in the browser."
    )
    mo.vstack(
        [
            mo.md(f"{status_note} {cam_summary}"),
            mo.accordion(
                {
                    "Captured scene JSON (paste into another notebook with `view.set_scene(...)`)": mo.md(
                        f"```json\n{json.dumps(captured_scene, indent=2)}\n```"
                    )
                }
            ),
        ]
    )
    return captured_camera, captured_scene


@app.cell
def apply_reproduced_scene(
    animate_camera,
    captured_camera,
    captured_scene,
    reproduced_view,
    restore_mode,
):
    duration = 600 if animate_camera.value else 0
    if restore_mode.value == "Full scene + camera":
        reproduced_view.set_scene(captured_scene, duration_ms=duration)
    elif restore_mode.value == "Camera only":
        if captured_camera:
            reproduced_view.set_camera(captured_camera, duration_ms=duration)
    else:
        reproduced_view.set_scene(captured_scene, camera=False)


@app.cell
def reproduced_viewer(MolView, pdb_id):
    reproduced_view = MolView(pdb_id=pdb_id)
    reproduced_view
    return (reproduced_view,)


@app.cell(hide_code=True)
def selections_intro(mo):
    mo.md(r"""
    ## 3. Select atoms

    Methods that style, label, focus, or measure parts of a structure take **selections**. A selection can be a dict of conditions that must all match (**AND**), a list of dicts that combines multiple selections (**OR**), or the string "all" to select every atom.

    | Key | Matches |
    | --- | --- |
    | `chain` | chain ID or list of chain IDs, such as `"A"` or `["A", "C"]` (MVS alias: `auth_asym_id`) |
    | `resid`, `resid_range` | residue number (or list of numbers), or an inclusive `(start, end)` range (MVS aliases: `auth_seq_id`, `start_auth_seq_id`, `end_auth_seq_id`) |
    | `resname` | residue / ligand name(s), such as `"NEC"` (MVS alias: `label_comp_id`) |
    | `atom_name` | atom name(s), such as `"CA"` or `["N1", "C2"]` |
    | `atom_index` | zero-based atom index (or list of indices) |
    | `polymer_only` | protein and nucleic-acid chains only, excluding ligands, detergent, ions, and water |
    | `within` | `{"distance": ..., "selection": ..., "include_target": True}`: atoms within that distance in Å of another selection (`include_target=False` omits the reference atoms) |
    | `whole_residues` | expand matched atoms to complete residues |
    | `exclude` | subtract another selection from the matched atoms |
    | `vmd`, `pymol`, `jmol`, `molscript` | a selection written in that tool's query language |

    Because selections are plain Python dicts, you can name the regions of your system once and reuse them throughout a notebook:
    """)


@app.cell
def selections():
    receptor = {"chain": "A", "polymer_only": True}
    g_protein = {"chain": "C", "polymer_only": True}
    # C-terminal α5 helix of mini-Gs, which docks into the receptor's intracellular cleft.
    alpha5 = {"chain": "C", "resid_range": (370, 394)}
    neca = {"chain": "A", "resname": "NEC"}
    gdp = {"chain": "C", "resname": "GDP"}
    # Complete receptor residues within 4 Å of NECA (excluding NECA itself).
    pocket = {
        **receptor,
        "within": {"distance": 4.0, "selection": neca, "include_target": False},
        "whole_residues": True,
    }
    return alpha5, g_protein, gdp, neca, pocket, receptor


@app.cell(hide_code=True)
def languages_intro(mo):
    mo.md(r"""
    ### VMD, PyMOL, Jmol, and MolScript queries

    If you already know VMD or PyMOL selection syntax, pass a query string under `vmd`, `pymol`, `jmol`, or `molscript`—on its own or combined with dict keys such as `{"chain": "A", "pymol": "resi 168-169"}`. Syntax errors are flagged directly in the viewport.

    These VMD and PyMOL queries describe the same components defined above; you can toggle between both styles in the next section:
    """)


@app.cell
def language_selections():
    receptor_vmd = {"vmd": "chain A and protein"}
    g_protein_vmd = {"vmd": "chain C and protein"}
    neca_pymol = {"pymol": "chain A and resn NEC"}
    gdp_pymol = {"pymol": "chain C and resn GDP"}
    return g_protein_vmd, gdp_pymol, neca_pymol, receptor_vmd


@app.cell(hide_code=True)
def representations_intro(mo):
    mo.md(r"""
    ## 4. Representations

    `set_representations` controls how each part of the structure is drawn. Each entry pairs a `selection` with a `type` (`cartoon`, `ball-and-stick`, `spacefill`, `putty`, `backbone`, `gaussian-surface`, `molecular-surface`, and others) and optional styling (`color` or `color_theme`, `opacity`, and Mol* `params`). Mol*'s default representations are replaced unless you pass `keep_defaults=True`, so the detergent molecules are hidden below.

    Creating `representation_view` in its own cell and updating it from a reactive cell wired to marimo `mo.ui` controls lets you experiment with visual styles, color themes, and pocket cutoffs live while keeping your camera orientation:
    """)


@app.cell
def representation_scene(
    default_camera,
    g_protein,
    g_protein_vmd,
    gdp,
    gdp_pymol,
    neca,
    neca_pymol,
    pocket_cutoff,
    receptor,
    receptor_style,
    receptor_theme,
    receptor_vmd,
    representation_view,
    selection_syntax,
):
    cutoff = pocket_cutoff.value
    if selection_syntax.value == "Dicts":
        rec_sel, gp_sel, neca_sel = receptor, g_protein, neca
        pocket_and_gdp = [
            gdp,
            {
                **receptor,
                "within": {
                    "distance": cutoff,
                    "selection": neca,
                    "include_target": False,
                },
                "whole_residues": True,
            },
        ]
    else:
        rec_sel, gp_sel, neca_sel = receptor_vmd, g_protein_vmd, neca_pymol
        pocket_and_gdp = [
            gdp_pymol,
            {"pymol": f"chain A and polymer and byres (resn NEC around {cutoff:g})"},
        ]

    representation_view.set_representations(
        [
            {
                "selection": rec_sel,
                "type": receptor_style.value,
                "color_theme": receptor_theme.value,
            },
            {"selection": gp_sel, "type": "cartoon", "color": "#f2b06d"},
            {
                "selection": neca_sel,
                "type": "ball-and-stick",
                "carbon_color": "#54a24b",
            },
            {
                "selection": pocket_and_gdp,
                "type": "ball-and-stick",
                "color_theme": "element-symbol",
            },
        ]
    )
    representation_view.set_camera(default_camera)


@app.cell
def representation_controls(mo):
    selection_syntax = mo.ui.radio(
        options=["Dicts", "VMD / PyMOL"],
        value="Dicts",
        inline=True,
        label="Selection syntax",
    )
    receptor_style = mo.ui.dropdown(
        options=[
            "cartoon",
            "putty",
            "backbone",
            "gaussian-surface",
            "molecular-surface",
        ],
        value="cartoon",
        label="Receptor style",
    )
    receptor_theme = mo.ui.dropdown(
        options=[
            "chain-id",
            "secondary-structure",
            "hydrophobicity",
            "sequence-id",
            "residue-charge",
        ],
        value="secondary-structure",
        label="Color theme",
    )
    pocket_cutoff = mo.ui.slider(
        start=3.0,
        stop=6.0,
        step=0.5,
        value=4.0,
        debounce=True,
        show_value=True,
        label="Pocket cutoff (Å)",
    )
    mo.hstack(
        [selection_syntax, receptor_style, receptor_theme, pocket_cutoff],
        justify="start",
        align="center",
        wrap=True,
        gap=1.5,
    )
    return pocket_cutoff, receptor_style, receptor_theme, selection_syntax


@app.cell
def representation_viewer(MolView, pdb_id):
    representation_view = MolView(pdb_id=pdb_id)
    representation_view
    return (representation_view,)


@app.cell(hide_code=True)
def colors_intro(mo):
    mo.md(r"""
    ## 5. Colors and B-factors

    `set_colors` recolors atoms in the current representations without changing their shapes. Each entry is `{"selection": ..., "color": ...}`, later entries paint over earlier ones, and `non_selected_color` colors everything else. Colors accept CSS names (`"lightgray"`), `"#RRGGBB"`, `"#RGB"`, `"rgb(r, g, b)"`, or `0xRRGGBB` integers.

    Here `color_view` keeps Mol*'s default representations: five NECA-binding residues are highlighted in green, mini-G<sub>s</sub>'s α5 helix is painted red over the orange G protein, and the unselected detergent molecules fade to light gray:
    """)


@app.cell
def colors(
    MolView,
    alpha5,
    default_camera,
    g_protein,
    gdp,
    neca,
    pdb_id,
    receptor,
):
    color_view = MolView(pdb_id=pdb_id)
    color_view.set_colors(
        [
            {"selection": receptor, "color": "#4c78a8"},
            {"selection": g_protein, "color": 0xF58518},
            {"selection": alpha5, "color": "rgb(228, 87, 86)"},
            {
                "selection": {
                    "chain": "A",
                    "resid": [168, 169, 253, 277, 278],
                },
                "color": "#5a4",
            },
            {"selection": [neca, gdp], "color": "#b279a2"},
        ],
        non_selected_color="lightgray",
    )
    color_view.set_camera(default_camera)
    color_view


@app.cell(hide_code=True)
def b_factor_intro(mo):
    mo.md(r"""
    ### Color by crystallographic B-factor

    `color_theme` can also visualize per-atom values from the structure file: `uncertainty` colors by B-factor (blue for well-ordered regions, red for mobile or flexible ones), `occupancy` by occupancy, and `formal-charge` by formal charge. Pairing `uncertainty` with a `putty` cartoon scales tube thickness with the B-factor as well.

    B-factors in chains A and C span roughly 39 to 149 Å². Drag the marimo range slider to adjust `color_domain` and see how the transmembrane core around NECA and the docked α5 helix are more ordered while solvent-exposed loops and the outer mini-G<sub>s</sub> domain are far more flexible:
    """)


@app.cell
def b_factor_scene(b_factor_view, bfactor_domain, g_protein, neca, receptor):
    b_factor_view.set_representations(
        [
            {
                "selection": [receptor, g_protein],
                "type": "cartoon",
                "color_theme": "uncertainty",
                "color_domain": bfactor_domain.value,
            },
            {
                "selection": neca,
                "type": "ball-and-stick",
                "color_theme": "element-symbol",
            },
        ]
    )


@app.cell
def b_factor_controls(mo):
    bfactor_domain = mo.ui.range_slider(
        start=20,
        stop=160,
        step=5,
        value=[40, 140],
        debounce=True,
        show_value=True,
        label="B-factor range (Å²)",
    )
    bfactor_domain
    return (bfactor_domain,)


@app.cell
def b_factor_viewer(MolView, default_camera, pdb_id):
    b_factor_view = MolView(pdb_id=pdb_id)
    b_factor_view.set_camera(default_camera)
    b_factor_view
    return (b_factor_view,)


@app.cell(hide_code=True)
def tooltips_intro(mo):
    mo.md(r"""
    ## 6. Tooltips and focus

    `set_tooltips` adds custom hover annotations to selected atoms or residues, and `focus` zooms and centers the camera on a selection.

    GPCR residues are commonly compared across receptors using Ballesteros–Weinstein / [GPCRdb](https://gpcrdb.org) generic numbers (`helix.position`, with `.50` marking each helix's most conserved residue). Below, key residues lining the NECA binding pocket are annotated with their generic numbers and binding roles—hover over the pocket side chains to read them, and use the marimo selector to jump the camera between sites:
    """)


@app.cell
def pocket_tooltip_data(gdp, neca):
    pocket_roles = {
        88: "Thr88 (3.36) — H-bonds to NECA ethylcarboxamide NH",
        168: "Phe168 (45.52, ECL2) — π-stacks with NECA adenine ring",
        169: "Glu169 (ECL2) — H-bonds to NECA exocyclic N6 amine",
        246: "Trp246 (6.48) — conserved toggle-switch tryptophan",
        250: "His250 (6.52) — H-bonds to NECA carboxamide carbonyl",
        253: "Asn253 (6.55) — bidentate H-bonds to NECA N6 and N7",
        274: "Ile274 (7.39) — hydrophobic cradle against adenine C2",
        277: "Ser277 (7.42) — H-bonds to ribose 3'-OH",
        278: "His278 (7.43) — H-bonds to ribose 2'-OH",
    }
    site_tooltips = [
        {"selection": neca, "text": "NECA — full adenosine A2A agonist"},
        {"selection": gdp, "text": "GDP — nucleotide bound to mini-Gs"},
        *[
            {
                "selection": {
                    "chain": "A",
                    "resid": seq_id,
                    "polymer_only": True,
                },
                "text": label,
            }
            for seq_id, label in pocket_roles.items()
        ],
    ]
    return (site_tooltips,)


@app.cell
def update_tooltip_focus(
    alpha5,
    focus_choice,
    gdp,
    neca,
    pocket,
    tooltip_view,
):
    targets = {
        "NECA binding pocket": [neca, pocket],
        "Mini-Gs α5 helix": alpha5,
        "Bound GDP": gdp,
        "Whole complex": "all",
    }
    tooltip_view.focus(targets[focus_choice.value])


@app.cell(expand_output=True)
def tooltip_viewer(
    MolView,
    alpha5,
    g_protein,
    gdp,
    mo,
    neca,
    pdb_id,
    pocket,
    receptor,
    site_tooltips,
):
    focus_choice = mo.ui.radio(
        options=[
            "NECA binding pocket",
            "Mini-Gs α5 helix",
            "Bound GDP",
            "Whole complex",
        ],
        value="NECA binding pocket",
        inline=True,
        label="Camera focus",
    )
    tooltip_view = MolView(pdb_id=pdb_id)
    tooltip_view.set_representations(
        [
            {
                "selection": receptor,
                "type": "cartoon",
                "color": "#8fb3d9",
                "opacity": 0.4,
            },
            {
                "selection": {**g_protein, "exclude": alpha5},
                "type": "cartoon",
                "color": "red",
                "opacity": 0.4,
            },
            {"selection": alpha5, "type": "cartoon", "color": "#e45756"},
            {
                "selection": neca,
                "type": "ball-and-stick",
                "carbon_color": "magenta",
            },
            {
                "selection": [gdp, pocket],
                "type": "ball-and-stick",
                "color_theme": "element-symbol",
            },
        ]
    )
    tooltip_view.set_tooltips(site_tooltips)
    mo.vstack([focus_choice, tooltip_view])
    return focus_choice, tooltip_view


@app.cell(hide_code=True)
def measurements_intro(mo):
    mo.md(r"""
    ## 7. Measurements

    `set_measurements` draws geometric measurements and 3D annotations:

    - **Point-to-point**: `distance` (2 selections), `angle` (3 selections, vertex second), and `dihedral` (4 selections), measured from the center of each selection when it spans multiple atoms.
    - **Single-selection**: `label` (3D text), `plane` (best-fit plane), and `orientation` (principal-axes box).

    Below, Asn253<sup>6.55</sup> forms two ~3.0 Å hydrogen bonds to NECA's adenine (`OD1`–`N6` and `ND2`–`N7`), while best-fit planes show the parallel π-stacking between NECA's purine ring and Phe168<sup>45.52</sup>:
    """)


@app.cell
def measurements(MolView, neca, pdb_id, receptor):
    asn253 = {"chain": "A", "resid": 253}
    phe168 = {"chain": "A", "resid": 168}
    adenine = {
        **neca,
        "atom_name": ["N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"],
    }
    phenyl = {
        **phe168,
        "atom_name": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    }

    measure_view = MolView(pdb_id=pdb_id)
    measure_view.set_representations(
        [
            {
                "selection": receptor,
                "type": "cartoon",
                "color": "#8fb3d9",
                "opacity": 0.3,
            },
            {
                "selection": [neca, asn253, phe168],
                "type": "ball-and-stick",
                "color_theme": "element-symbol",
            },
        ]
    )
    measure_view.set_measurements(
        [
            {
                "type": "distance",
                "selection": [
                    {**asn253, "atom_name": "OD1"},
                    {**neca, "atom_name": "N6"},
                ],
            },
            {
                "type": "distance",
                "selection": [
                    {**asn253, "atom_name": "ND2"},
                    {**neca, "atom_name": "N7"},
                ],
            },
            {
                "type": "plane",
                "selection": adenine,
                "color": "#54a24b",
                "opacity": 0.6,
            },
            {
                "type": "plane",
                "selection": phenyl,
                "color": "#e45756",
                "opacity": 0.6,
            },
            {"type": "label", "selection": neca, "text": "NECA", "size": 0.1},
        ]
    )
    measure_view.focus([neca, asn253, phe168])
    measure_view


@app.cell(hide_code=True)
def interactions_intro(mo):
    mo.md(r"""
    ## 8. Non-covalent interactions

    `set_interactions` detects non-covalent contacts and draws them as dashed lines colored by interaction kind (pair it with `set_representations` so the contacting residues are shown as sticks):

    - **`selection` and `partner`**: shows contacts between `selection` and `partner` (all atoms by default). Setting `partner` isolates contacts *across* a molecular interface—such as between mini-G<sub>s</sub>'s α5 helix and the receptor—without clutter from intra-helix backbone hydrogen bonds.
    - **`kinds`**: chooses which contact types to detect (`hydrogen-bonds`, `weak-hydrogen-bonds`, `ionic`, `pi-stacking`, `cation-pi`, `halogen-bonds`, `hydrophobic`, `metal-coordination`), and optionally overrides geometric cutoffs such as `distance_max` in Å.

    Use the marimo controls below to switch between ligand recognition in the NECA pocket and protein–protein contacts across the receptor–mini-G<sub>s</sub> interface:
    """)


@app.cell
def interaction_scene(
    alpha5,
    contact_site,
    g_protein,
    hbond_max,
    include_hydrophobic,
    include_ionic,
    interaction_view,
    neca,
    pocket,
    receptor,
):
    kinds = {
        "hydrogen-bonds": {"distance_max": hbond_max.value},
        "pi-stacking": {},
        "cation-pi": {},
    }
    if include_ionic.value:
        kinds["ionic"] = {}
    if include_hydrophobic.value:
        kinds["hydrophobic"] = {}

    if contact_site.value == "NECA binding pocket":
        active_atoms = [neca, pocket]
        interaction_spec = {"selection": neca, "kinds": kinds}
    else:
        helix_side = {
            **alpha5,
            "within": {"distance": 5.0, "selection": receptor},
            "whole_residues": True,
        }
        receptor_side = {
            **receptor,
            "within": {"distance": 5.0, "selection": alpha5},
            "whole_residues": True,
        }
        active_atoms = [helix_side, receptor_side]
        interaction_spec = {
            "selection": alpha5,
            "partner": receptor,
            "kinds": kinds,
        }

    interaction_view.set_representations(
        [
            {
                "selection": receptor,
                "type": "cartoon",
                "color": "#8fb3d9",
                "opacity": 0.35,
            },
            {
                "selection": g_protein,
                "type": "cartoon",
                "color": "#f2b06d",
                "opacity": 0.35,
            },
            {
                "selection": active_atoms,
                "type": "ball-and-stick",
                "color_theme": "element-symbol",
            },
        ]
    )
    interaction_view.set_interactions(interaction_spec)


@app.cell
def update_interaction_focus(alpha5, contact_site, interaction_view, neca):
    interaction_view.focus(
        neca if contact_site.value == "NECA binding pocket" else alpha5
    )


@app.cell
def interaction_controls(mo):
    contact_site = mo.ui.radio(
        options=["NECA binding pocket", "Receptor–mini-Gs α5 interface"],
        value="NECA binding pocket",
        inline=True,
        label="Site",
    )
    hbond_max = mo.ui.slider(
        start=2.8,
        stop=3.8,
        step=0.1,
        value=3.5,
        debounce=True,
        show_value=True,
        label="Max H-bond distance (Å)",
    )
    include_ionic = mo.ui.checkbox(value=True, label="Salt bridges (ionic)")
    include_hydrophobic = mo.ui.checkbox(value=False, label="Hydrophobic")
    mo.hstack(
        [contact_site, hbond_max, include_ionic, include_hydrophobic],
        justify="start",
        align="center",
        wrap=True,
        gap=1.5,
    )
    return contact_site, hbond_max, include_hydrophobic, include_ionic


@app.cell
def interaction_viewer(MolView, pdb_id):
    interaction_view = MolView(pdb_id=pdb_id)
    interaction_view
    return (interaction_view,)


@app.cell(hide_code=True)
def next_steps(mo):
    mo.md(r"""
    ## Next steps

    - Open `notebooks/marimo/conformers.py` to generate, align, and overlay 3D conformer ensembles from RDKit.
    - Open `notebooks/marimo/trajectory.py` to visualize MDAnalysis and MDTraj trajectories with `MolView.from_mdanalysis` and `MolView.from_mdtraj`, color by per-atom RMSF, watch contacts form and break across frames, and link Plotly time series with `LinkedView`.
    - See `docs/api-reference.md` for every option, selection key, representation style, and interaction parameter.
    """)


if __name__ == "__main__":
    app.run()
