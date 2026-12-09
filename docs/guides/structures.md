# Structures & Scenes

[`MolView`][anymol.MolView] embeds a full [Mol*](https://molstar.org) 3D viewport inside marimo and Jupyter notebooks. Every scene method ([`set_representations`][anymol.MolView.set_representations], [`set_colors`][anymol.MolView.set_colors], [`set_tooltips`][anymol.MolView.set_tooltips], [`set_measurements`][anymol.MolView.set_measurements], [`set_interactions`][anymol.MolView.set_interactions], [`focus`][anymol.MolView.focus], [`set_background`][anymol.MolView.set_background], [`set_camera`][anymol.MolView.set_camera], [`set_scene`][anymol.MolView.set_scene]) updates live views in place—preserving your camera orientation unless you explicitly call `focus`, `set_camera`, or `set_scene(..., camera=True)`.

## Loading structures

Choose one primary source when creating a [`MolView`][anymol.MolView]: a local file path (`topology`), in-memory text or bytes (`content`), or a PDB entry (`pdb_id`).

=== "From PDBe"

    ```python
    from anymol import MolView

    # Downloads from PDBe in the browser (4-character or extended IDs like "pdb_00001qyn")
    view = MolView(pdb_id="5g53", show_panels=False, background="transparent")
    view
    ```

=== "Local file"

    ```python
    from anymol import MolView

    # Format is inferred from the file extension (.cif, .bcif, .pdb, .gro, .sdf, .mol, .mol2, .xyz, ...)
    view = MolView("path/to/structure.cif")
    view
    ```

=== "In-memory content"

    ```python
    from anymol import MolView

    xyz = """3
    Water
    O  0.000  0.000  0.000
    H  0.757  0.586  0.000
    H -0.757  0.586  0.000
    """
    view = MolView(content=xyz, format="xyz")
    view
    ```

=== "RDKit molecule"

    ```python
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from anymol import MolView

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)

    view = MolView(content=Chem.MolToMolBlock(mol), format="mol")
    view
    ```

!!! note "Supported structure formats"
    `mmcif` (`.cif`, `.mmcif`, `.mcif`), `bcif` (`.bcif`), `pdb` (`.pdb`, `.ent`), `pdbqt` (`.pdbqt`), `pqr` (`.pqr`), `gro` (`.gro`), `sdf` (`.sdf`, `.sd`), `mol` (`.mol`), `mol2` (`.mol2`), `xyz` (`.xyz`), `cifCore`, `lammps_data`, and `lammps_traj_data`. See [`MolView`][anymol.MolView] for defaults and inference rules.

    Topology-only formats (`psf`, `prmtop`/`.parm7`, `top`) contain no atomic coordinates and must be paired with `trajectory` or `trajectory_content` (see [Trajectories & Linked Views](trajectories.md)).

### Sizing and panels

- `width` / `height`: Any CSS length (defaults `"100%"` and `"auto"`, where `"auto"` maintains a 16:9 aspect ratio).
- `show_panels=True`: Opens Mol*'s sequence bar, state tree, and structure tools panels on startup.
- `background`: Accepts any [`Color`][anymol.types.Color] (`"#0f172a"`, `"white"`, `0xFFFFFF`), `"transparent"`, or `None` for Mol*'s default (`#fcfbf9`). Update live with [`view.set_background(...)`][anymol.MolView.set_background].

## Selecting atoms

Scene methods accept a [`Selection`][anymol.types.Selection]:

- `"all"` — every atom in the structure.
- A [`SelectionDict`][anymol.types.SelectionDict] — matches atoms satisfying **all** specified keys (**AND**).
- A **list/tuple of selections** — matches the union of their atoms (**OR**).
- A **1D integer NumPy array** — zero-based atom indices (e.g. `traj.top.select(...)`).
- **MDAnalysis / MDTraj objects** — `AtomGroup`, `Residue`, `Segment`, `Atom`, `Chain`, or `Topology` on views created with [`from_mdanalysis`][anymol.MolView.from_mdanalysis] / [`from_mdtraj`][anymol.MolView.from_mdtraj].

```python
receptor = {"chain": "A", "polymer_only": True}
neca = {"chain": "A", "resname": "NEC"}
alpha5 = {"chain": "C", "resid_range": (370, 394)}

# Complete receptor residues within 4 Å of NECA, excluding NECA itself
pocket = {
    **receptor,
    "within": {"distance": 4.0, "selection": neca, "include_target": False},
    "whole_residues": True,
}

# Everything on chain C except the α5 helix
g_core = {"chain": "C", "polymer_only": True, "exclude": alpha5}
```

### Selection query languages

You can also pass query strings in **VMD**, **PyMOL**, **Jmol**, or **MolScript** syntax—standalone or combined with [`SelectionDict`][anymol.types.SelectionDict] keys:

```python
receptor_vmd = {"vmd": "chain A and protein"}
pocket_pymol = {"pymol": "chain A and polymer and byres (resn NEC around 4.0)"}
mixed = {"chain": "A", "pymol": "resi 168-169"}
```

Selection syntax or zero-atom match issues are reported on [`view.selection_error`][anymol.MolView.selection_error] (and shown in `repr(view)`).

## Representations and coloring

### `set_representations`

[`set_representations`][anymol.MolView.set_representations] replaces Mol*'s default representations unless you pass `keep_defaults=True`. Pass a single [`Representation`][anymol.types.Representation] dict or a list of dicts, or `[]` to clear custom representations:

```python
view.set_representations(
    [
        {
            "selection": receptor,
            "type": "cartoon",
            "color_theme": "secondary-structure",
            "opacity": 0.85,
        },
        {
            "selection": neca,
            "type": "ball-and-stick",
            "carbon_color": "#54a24b",  # defaults color_theme to "element-symbol"
        },
        {
            "selection": pocket,
            "type": "ball-and-stick",
            "color_theme": "element-symbol",
        },
    ]
)
```

Common representation `type` values include `"cartoon"`, `"ball-and-stick"`, `"spacefill"`, `"backbone"`, `"putty"`, `"line"`, `"point"`, `"molecular-surface"`, `"gaussian-surface"`, and `"carbohydrate"` (see [`RepresentationType`][anymol.types.RepresentationType] for the full list).

Common `color_theme` values include `"chain-id"`, `"element-symbol"`, `"secondary-structure"`, `"hydrophobicity"`, `"residue-charge"`, `"sequence-id"`, `"uncertainty"` (B-factors / custom scalars), `"occupancy"`, and `"formal-charge"`.

For continuous themes such as `"uncertainty"`, control the color scale range with `color_domain=(min_val, max_val)`:

```python
view.set_representations(
    {
        "selection": "all",
        "type": "putty",
        "color_theme": "uncertainty",
        "color_domain": (40.0, 140.0),
    }
)
```

### Overpainting with `set_colors`

[`set_colors`][anymol.MolView.set_colors] paints [`Color`][anymol.types.Color] values over whatever representations are currently displayed without rebuilding their geometry. Later entries override earlier ones, and `non_selected_color` paints all remaining atoms:

```python
view.set_colors(
    [
        {"selection": receptor, "color": "#4c78a8"},
        {"selection": alpha5, "color": "rgb(228, 87, 86)"},
        {"selection": neca, "color": 0x54A24B},
    ],
    non_selected_color="lightgray",
)
```

Pass `view.set_colors([])` to clear all color overpainting.

## Tooltips and camera focus

Attach custom hover text with [`set_tooltips`][anymol.MolView.set_tooltips], and frame any selection in the camera with [`focus`][anymol.MolView.focus]:

```python
view.set_tooltips(
    [
        {"selection": neca, "text": "NECA — adenosine A2A agonist"},
        {"selection": {"chain": "A", "resid": 253}, "text": "Asn253 (6.55) — bidentate H-bond partner"},
    ]
)
view.focus([neca, pocket])
```

## Geometric measurements

[`set_measurements`][anymol.MolView.set_measurements] draws 3D geometric annotations ([`Measurement`][anymol.types.Measurement]). Multi-atom selections use their geometric center:

- **Single selection**: `"label"` (3D text), `"plane"` (best-fit plane), `"orientation"` (principal-axes box).
- **Multiple selections**: `"distance"` (2 points), `"angle"` (3 points, vertex second), `"dihedral"` (4 points).

```python
asn253 = {"chain": "A", "resid": 253}
phe168 = {"chain": "A", "resid": 168}

view.set_measurements(
    [
        {
            "type": "distance",
            "selection": [
                {**asn253, "atom_name": "OD1"},
                {**neca, "atom_name": "N6"},
            ],
            "color": "#f58518",
        },
        {
            "type": "plane",
            "selection": {**phe168, "atom_name": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"]},
            "color": "#e45756",
            "opacity": 0.6,
        },
        {
            "type": "label",
            "selection": neca,
            "text": "NECA",
            "size": 0.1,
        },
    ]
)
```

## Non-covalent interactions

[`set_interactions`][anymol.MolView.set_interactions] detects non-covalent contacts ([`Interaction`][anymol.types.Interaction]) between `selection` and `partner` (default `"all"`) and renders them as dashed lines colored by interaction type. Setting `partner` isolates contacts across an interface without intra-chain clutter:

```python
view.set_interactions(
    {
        "selection": neca,
        "partner": receptor,
        "kinds": {
            "hydrogen-bonds": {"distance_max": 3.5},
            "pi-stacking": {},
            "hydrophobic": {"distance_max": 4.0},
        },
    }
)
```

Pass `kinds` as a list of [`InteractionKind`][anymol.types.InteractionKind] names (e.g. `["hydrogen-bonds", "ionic"]`) to use Mol*'s default geometric cutoffs, or as an [`InteractionKinds`][anymol.types.InteractionKinds] dict mapping each kind to criterion overrides. Omit `kinds` to enable all interaction types with default cutoffs. See [`set_interactions`][anymol.MolView.set_interactions] in the API Reference for every criterion name and Mol* default value.

## Reproducible scenes and camera

Once you position the camera or tune visual settings (outlines, shadows, ambient occlusion, fog, clipping, or orthographic projection) in the Mol* viewport, capture the exact state as plain JSON-serializable dictionaries with [`get_camera`][anymol.MolView.get_camera] and [`get_scene`][anymol.MolView.get_scene]:

```python
# Capture current camera or complete scene
cam = view.get_camera()
scene = view.get_scene()

# Replay on another view (with optional smooth camera transition)
other = MolView(pdb_id="5g53")
other.set_scene(scene, duration_ms=600)
```

Both [`set_camera`][anymol.MolView.set_camera] and [`set_scene`][anymol.MolView.set_scene] accept partial dictionaries as well as full [`CameraState`][anymol.types.CameraState] / [`SceneState`][anymol.types.SceneState] snapshots:

```python
# Switch to orthographic projection with zero fog, keeping current viewpoint
view.set_camera({"mode": "orthographic", "fog": 0}, duration_ms=400)

# Apply a publication outline preset without moving the camera
view.set_scene(
    {
        "background": "#ffffff",
        "viewport": {
            "postprocessing": {
                "outline": {
                    "name": "on",
                    "params": {"scale": 1, "threshold": 0.33, "color": 0, "includeTransparent": True},
                }
            },
            "camera": {"helper": {"axes": {"name": "off", "params": {}}}},
        },
    },
    camera=False,
)
```

## Reactive notebooks & diagnostics

In **marimo**, create [`MolView`][anymol.MolView] in one cell and call scene methods in a downstream reactive cell driven by `mo.ui` controls. Updating representations, colors, cutoffs, or interactions in place preserves the user's camera angle (see [Notebooks](../notebooks.md) for runnable examples):

```python
# Cell 1: create and display the viewer once
view = MolView(pdb_id="5g53")
view

# Cell 2: reactive control
cutoff = mo.ui.slider(start=3.0, stop=6.0, step=0.5, value=4.0, label="Pocket cutoff (Å)")

# Cell 3: update live without recreating the widget
view.set_representations(
    [
        {"selection": "all", "type": "cartoon", "color_theme": "chain-id", "opacity": 0.4},
        {
            "selection": {"within": {"distance": cutoff.value, "selection": {"resname": "NEC"}}, "whole_residues": True},
            "type": "ball-and-stick",
        },
    ]
)
```

### Inspecting status and errors

`MolView` exposes read-only traits that you can inspect directly or observe with `view.observe(callback, names=...)`:

- [`view.status`][anymol.MolView.status]: `"pending"` until the browser applies the latest source/scene update, then `"ready"` or `"error"`.
- [`view.selection_error`][anymol.MolView.selection_error]: Diagnostics for selections that fail compilation or match zero atoms.
- [`view.representation_error`][anymol.MolView.representation_error]: Error message from the most recent representation build.
- [`view.viewer_error`][anymol.MolView.viewer_error]: `{"stage", "error", "timestamp"}` for source or frame-loading failures.
- `repr(view)`: Prints a concise summary including any active selection, representation, or viewer errors.
