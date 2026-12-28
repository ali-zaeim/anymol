<p align="center">
  <img src="https://raw.githubusercontent.com/ali-zaeim/anymol/main/vscode/icon.png" alt="Anymol logo (PDB 5G53 A2A GPCR)" width="128" height="128">
</p>

# Anymol

[![PyPI](https://img.shields.io/pypi/v/anymol)](https://pypi.org/project/anymol/)
[![Python](https://img.shields.io/pypi/pyversions/anymol)](https://pypi.org/project/anymol/)
[![VS Code Marketplace](https://img.shields.io/visual-studio-marketplace/v/AliZaeim.anymol?label=VS%20Code)](https://marketplace.visualstudio.com/items?itemName=AliZaeim.anymol)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-0d9488)](https://ali-zaeim.github.io/anymol/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/ali-zaeim/anymol/blob/main/LICENSE)

Interactive 3D molecular structures and trajectories for **marimo**, **Jupyter**, and **VS Code**, powered by [Mol*](https://molstar.org) and [anywidget](https://anywidget.dev).

<p align="center">
  <img src="https://raw.githubusercontent.com/ali-zaeim/anymol/main/assets/salt-bridges-click-to-focus.gif" alt="Anymol LinkedView showing live MDAnalysis trajectory playback and click-to-focus salt-bridge distance curves in marimo" width="900">
</p>

## Installation

Requires Python 3.12+:

```sh
pip install anymol                # MolView
pip install "anymol[mdanalysis]"  # MolView.from_mdanalysis
pip install "anymol[mdtraj]"      # MolView.from_mdtraj
pip install "anymol[plotly]"      # LinkedView
pip install "anymol[all]"         # all optional extras
```

With [uv](https://docs.astral.sh/uv/), run the interactive example notebooks directly:

```sh
uv run --group notebooks marimo edit notebooks/marimo/structure.py
uv run --group notebooks jupyter lab notebooks/jupyter/structure.ipynb
```

## Structures

Load a local structure/topology file (`topology`), pass in-memory contents (`content=` + `format=`), or download an entry from PDBe (`pdb_id`):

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

Scene methods (`set_representations`, `set_colors`, `set_tooltips`, `set_measurements`, `set_interactions`, `focus`, `set_background`, `set_camera`, `set_scene`) update live views in place without resetting camera orientation. Capture and replay complete JSON-serializable scenes with `view.get_scene()` and `view.set_scene(...)`.

<p align="center">
  <img src="https://raw.githubusercontent.com/ali-zaeim/anymol/main/assets/structure-interactions.png" alt="PDB 5G53 adenosine A2A receptor and NECA agonist binding pocket with non-covalent interactions and reactive marimo controls" width="820">
</p>

## Trajectories

Stream or preload coordinates from **MDAnalysis** or **MDTraj**, or stream local topology + trajectory files (`.xtc`, `.dcd`, `.trr`, `.nc`/`.nctraj`, `.lammpstrj`) out-of-core with per-frame unit cells:

```python
import MDAnalysis as mda
from MDAnalysis.tests.datafiles import DCD, PSF
from anymol import MolView

u = mda.Universe(PSF, DCD)
view = MolView.from_mdanalysis(u)
view
```

```python
import mdtraj as md
from MDAnalysis.tests.datafiles import DCD, PSF
from anymol import MolView

traj = md.load(DCD, top=PSF)
view = MolView.from_mdtraj(traj)
view.focus(traj.top.select("resSeq 30 to 59"))
view
```

```python
from MDAnalysis.tests.datafiles import GRO, XTC
from anymol import MolView

view = MolView(GRO, trajectory=XTC)
view
```

Use the draggable viewport player or control playback from Python (`view.play()`, `view.pause()`, `view.set_frame(10)`, `view.step_frame(1)`). Set `ANYMOL_INLINE_ESM=1` before creating Jupyter views when exporting notebooks to offline static HTML (`nbconvert`).

## Linked Plotly panels

`LinkedView` pairs a Plotly figure with any trajectory `MolView` in marimo or Jupyter. Clicking a point pauses and seeks to that frame, and red marker rings track the displayed frame during playback:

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

<p align="center">
  <img src="https://raw.githubusercontent.com/ali-zaeim/anymol/main/assets/linked-rmsd.png" alt="LinkedView pairing Plotly domain RMSD curves with live frame-tracking rings beside an adenylate kinase MD trajectory" width="900">
</p>

## Documentation & Notebooks

- [Structures & Scenes Guide](https://ali-zaeim.github.io/anymol/guides/structures/) — loading structures, selections, representations, measurements, non-covalent interactions, and reproducible scenes.
- [Trajectories & Linked Views Guide](https://ali-zaeim.github.io/anymol/guides/trajectories/) — MDAnalysis, MDTraj, native files, slicing, streaming/preloading, RMSF coloring, and `LinkedView`.
- [API Reference](https://ali-zaeim.github.io/anymol/api-reference/) — autogenerated reference for `MolView`, `LinkedView`, and `anymol.types` (built from Python docstrings with Zensical & mkdocstrings).
- [Anymol for VS Code](https://ali-zaeim.github.io/anymol/vscode/) — standalone 3D editor and multi-GB trajectory streamer for VS Code.
- [Example Notebooks](https://ali-zaeim.github.io/anymol/notebooks/) — runnable notebooks in `notebooks/marimo/{structure.py,trajectory.py,conformers.py}` and `notebooks/jupyter/{structure.ipynb,trajectory.ipynb,conformers.ipynb}`.

## Development

Building from a Git checkout requires Python 3.12+ and Node.js (to bundle the offline Mol* frontend):

```sh
npm ci
uv sync --extra mdanalysis --extra mdtraj --extra plotly
npm run typecheck
npm run build
npm run build:vscode
npm test
npm run test:browser
uv run ruff check src tests notebooks
uv run ruff format --check src tests notebooks
uv run ty check src
uv run marimo check notebooks/marimo
uv run pytest -q
uv build --clear && uv run python tests/check_package.py dist
```

Preview or validate the documentation site locally with [Zensical](https://zensical.org):

```sh
uv run --only-group docs zensical serve
uv run --only-group docs zensical build --strict
```

For live frontend hot-reloading while editing `js/`, run `npm run dev` in one terminal and start marimo with `ANYWIDGET_HMR=1 uv run --group notebooks --with watchfiles marimo edit notebooks/marimo/structure.py`.

## License

MIT — see [LICENSE](https://github.com/ali-zaeim/anymol/blob/main/LICENSE) and [THIRD_PARTY_NOTICES.md](https://github.com/ali-zaeim/anymol/blob/main/THIRD_PARTY_NOTICES.md).
