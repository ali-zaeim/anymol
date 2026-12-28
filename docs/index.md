# Anymol

[![PyPI](https://img.shields.io/pypi/v/anymol)](https://pypi.org/project/anymol/)
[![Python](https://img.shields.io/pypi/pyversions/anymol)](https://pypi.org/project/anymol/)
[![VS Code Marketplace](https://img.shields.io/visual-studio-marketplace/v/AliZaeim.anymol?label=VS%20Code)](https://marketplace.visualstudio.com/items?itemName=AliZaeim.anymol)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/ali-zaeim/anymol/blob/main/LICENSE)

Interactive 3D molecular structures and trajectories for **marimo**, **Jupyter**, and **VS Code**, powered by [Mol*](https://molstar.org) and [anywidget](https://anywidget.dev).

- **Offline-bundled Mol* widget**: No CDN required—load PDBe entries, local files, or in-memory strings/bytes (such as RDKit MolBlocks or SDFs) with [`MolView`][anymol.MolView].
- **Declarative, camera-preserving scenes**: Style [representations][anymol.MolView.set_representations], overpaint [colors][anymol.MolView.set_colors], add hover [tooltips][anymol.MolView.set_tooltips], measure [geometry][anymol.MolView.set_measurements], detect [non-covalent interactions][anymol.MolView.set_interactions], and capture/replay JSON-serializable [camera][anymol.MolView.get_camera] & [scene][anymol.MolView.get_scene] snapshots.
- **Fast trajectory playback**: Stream or preload trajectories from [**MDAnalysis**][anymol.MolView.from_mdanalysis] or [**MDTraj**][anymol.MolView.from_mdtraj], or stream [local topology + trajectory files][anymol.MolView] out-of-core with per-frame unit cells and live per-frame selections and contacts.
- **Linked Plotly figures**: Pair any Plotly scatter plot with a trajectory `MolView` using [`LinkedView`][anymol.LinkedView] for click-to-seek, live frame tracking, and click-to-focus.
- **VS Code extension**: Click structure and trajectory files to inspect them directly in [VS Code](vscode.md), with disk-streamed multi-GB trajectory playback.

## Installation

Requires Python 3.12+:

=== "pip"

    ```sh
    pip install anymol                # MolView
    pip install "anymol[mdanalysis]"  # MolView.from_mdanalysis
    pip install "anymol[mdtraj]"      # MolView.from_mdtraj
    pip install "anymol[plotly]"      # LinkedView
    pip install "anymol[all]"         # all optional extras
    ```

=== "uv"

    ```sh
    uv add anymol                     # MolView
    uv add "anymol[mdanalysis]"       # MolView.from_mdanalysis
    uv add "anymol[mdtraj]"           # MolView.from_mdtraj
    uv add "anymol[plotly]"           # LinkedView
    uv add "anymol[all]"              # all optional extras
    ```

## Quickstart

### Structures

Load a local structure/topology file (`topology`), pass in-memory contents (`content=` + `format=`), or download an entry from PDBe (`pdb_id`) with [`MolView`][anymol.MolView]:

```python
from anymol import MolView

view = MolView(pdb_id="5g53")  # or MolView("path/to/structure.cif")
neca = {"resname": "NEC"}
view.set_representations(
    [
        {"selection": "all", "type": "cartoon", "color_theme": "chain-id"},
        {"selection": neca, "type": "ball-and-stick", "carbon_color": "#f58518"},
    ]
)
view.focus(neca)
view
```

Scene methods ([`set_representations`][anymol.MolView.set_representations], [`set_colors`][anymol.MolView.set_colors], [`set_tooltips`][anymol.MolView.set_tooltips], [`set_measurements`][anymol.MolView.set_measurements], [`set_interactions`][anymol.MolView.set_interactions], [`focus`][anymol.MolView.focus], [`set_background`][anymol.MolView.set_background], [`set_camera`][anymol.MolView.set_camera], [`set_scene`][anymol.MolView.set_scene]) update live views in place without resetting camera orientation.

### Trajectories

Stream or preload coordinates from **MDAnalysis** ([`from_mdanalysis`][anymol.MolView.from_mdanalysis]) or **MDTraj** ([`from_mdtraj`][anymol.MolView.from_mdtraj]), or stream local topology + trajectory files (`.xtc`, `.dcd`, `.trr`, `.nc`/`.nctraj`, `.lammpstrj`) out-of-core with per-frame unit cells:

=== "MDAnalysis"

    ```python
    import MDAnalysis as mda
    from MDAnalysis.tests.datafiles import DCD, PSF
    from anymol import MolView

    u = mda.Universe(PSF, DCD)
    view = MolView.from_mdanalysis(u)
    view
    ```

=== "MDTraj"

    ```python
    import mdtraj as md
    from MDAnalysis.tests.datafiles import DCD, PSF
    from anymol import MolView

    traj = md.load(DCD, top=PSF)
    view = MolView.from_mdtraj(traj)
    view.focus(traj.top.select("resSeq 30 to 59"))
    view
    ```

=== "Local files"

    ```python
    from MDAnalysis.tests.datafiles import GRO, XTC
    from anymol import MolView

    view = MolView(GRO, trajectory=XTC)
    view
    ```

Use the draggable viewport player or control playback from Python ([`play`][anymol.MolView.play], [`pause`][anymol.MolView.pause], [`set_frame`][anymol.MolView.set_frame], [`step_frame`][anymol.MolView.step_frame]). Set `ANYMOL_INLINE_ESM=1` before creating Jupyter views when exporting notebooks to offline static HTML (`nbconvert`).

### Linked Plotly panels

[`LinkedView`][anymol.LinkedView] pairs a Plotly figure with any trajectory `MolView` in marimo or Jupyter. Clicking a point pauses and seeks to that frame, and red marker rings track the displayed frame during playback:

```python
import MDAnalysis as mda
import plotly.graph_objects as go
from MDAnalysis.tests.datafiles import DCD, PSF
from anymol import LinkedView, MolView

u = mda.Universe(PSF, DCD)
protein = u.select_atoms("protein")
frames = [ts.frame for ts in u.trajectory]
rgyr = [protein.radius_of_gyration() for _ in u.trajectory]

fig = go.Figure(go.Scatter(x=frames, y=rgyr, mode="lines+markers"))
fig.update_layout(xaxis_title="Frame", yaxis_title="Radius of gyration (Å)")

panel = LinkedView(fig, MolView.from_mdanalysis(u))
panel
```

## Where to go next

- **[Structures & Scenes Guide](guides/structures.md)** — step-by-step guide to loading structures, selections, representations, measurements, non-covalent interactions, and reproducible camera/scene snapshots.
- **[Trajectories & Linked Views Guide](guides/trajectories.md)** — step-by-step guide to MDAnalysis, MDTraj, native files, slicing, streaming/preloading, RMSF coloring, and `LinkedView`.
- **[Notebooks](notebooks.md)** — runnable marimo and Jupyter example notebooks for structures, MD trajectories, and RDKit conformers.
- **[API Reference](api-reference.md)** — autogenerated reference for [`MolView`][anymol.MolView], [`LinkedView`][anymol.LinkedView], and [`anymol.types`][anymol.types].
- **[VS Code Extension](vscode.md)** — standalone 3D editor and multi-GB disk-streamed trajectory viewer for VS Code.
