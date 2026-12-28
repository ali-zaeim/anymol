# Trajectories & Linked Views

Anymol streams molecular dynamics trajectories directly from **MDAnalysis** ([`MolView.from_mdanalysis`][anymol.MolView.from_mdanalysis]), **MDTraj** ([`MolView.from_mdtraj`][anymol.MolView.from_mdtraj]), or [native topology + trajectory files][anymol.MolView], and pairs them with interactive Plotly figures via [`LinkedView`][anymol.LinkedView].

## Opening a trajectory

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
    view
    ```

=== "Native files"

    ```python
    from MDAnalysis.tests.datafiles import GRO, XTC
    from anymol import MolView

    view = MolView(GRO, trajectory=XTC)
    view
    ```

=== "In-memory files"

    ```python
    from pathlib import Path
    from anymol import MolView

    view = MolView(
        content=Path("system.psf").read_text(),
        format="psf",
        trajectory_content=Path("traj.dcd").read_bytes(),
        trajectory_format="dcd",
    )
    ```

!!! note "Local file out-of-core streaming & native formats"
    [`MolView(topology, trajectory=...)`][anymol.MolView] supports `xtc` (`.xtc`), `dcd` (`.dcd`), `trr` (`.trr`), `nctraj` (`.nc`, `.nctraj`), and `lammpstrj` (pass `trajectory_format="lammpstrj"` explicitly for LAMMPS dump files).

    Local trajectory files stream out-of-core frame-by-frame—`.xtc` sends raw compressed frame bytes straight to the browser decoder with zero Python decompression, while `.dcd`, `.trr`, `.nc`/`.nctraj`, and `.lammpstrj` stream planar `float32` frames—with per-frame periodic unit cells and immediate [`view.frame_count`][anymol.MolView.frame_count] / [`LinkedView`][anymol.LinkedView] support. Pass `preload=True` (or in-memory `trajectory_content=`) to embed files upfront for Mol*'s in-browser native loader.

    Topology files can be any structure format (`pdb`, `gro`, `mmcif`, ...) or a topology-only format (`psf`, `prmtop`/`.parm7`, `top`).

## Frame slicing and atom subsets

### Slicing frames

[`from_mdanalysis`][anymol.MolView.from_mdanalysis] and [`from_mdtraj`][anymol.MolView.from_mdtraj] accept Python slice arguments `start`, `stop`, and `step` (including negative `step` for reverse playback):

```python
view = MolView.from_mdanalysis(u, start=0, stop=60, step=3)
print(view.frame_count)        # 20 viewer frames (0..19)
print(view.frame_indices[5])   # 15 (corresponding source trajectory frame)
```

Viewer frame indices ([`view.frame`][anymol.MolView.frame], [`view.displayed_frame`][anymol.MolView.displayed_frame], [`view.set_frame(i)`][anymol.MolView.set_frame]) always count from `0` to [`view.frame_count`][anymol.MolView.frame_count] `- 1`. Use [`view.frame_indices`][anymol.MolView.frame_indices] to map viewer frames back to source trajectory frame numbers.

### Subsetting atoms

- **MDAnalysis**: Pass any static `AtomGroup`, `ResidueGroup`, `SegmentGroup`, `Residue`, `Segment`, or `Atom`—for example `MolView.from_mdanalysis(u.select_atoms("protein"))`.
- **MDTraj**: Pass `atom_indices=traj.top.select("protein")` to subset without copying the full coordinate array upfront, or pass `traj.atom_slice(...)`.

[Selections][anymol.types.Selection] passed to [`set_representations`][anymol.MolView.set_representations], [`set_colors`][anymol.MolView.set_colors], [`focus`][anymol.MolView.focus], etc. accept library objects and NumPy index arrays from the full topology and remap them automatically when displaying an atom subset.

!!! tip "Dynamic per-frame selections"
    MDAnalysis `UpdatingAtomGroup` objects cannot be passed to `from_mdanalysis` or scene methods because atom membership changes per frame. Instead, display a static `Universe` or `AtomGroup` and express per-frame selections using [`within`][anymol.types.Within] or a selection query (`vmd`, `pymol`, `jmol`, `molscript`), which Mol* re-evaluates on every frame:

    ```python
    nmp_latches = u.select_atoms("resid 54 57")
    dynamic_partners = {
        "within": {"distance": 4.5, "selection": nmp_latches, "include_target": False},
        "whole_residues": True,
        "exclude": {"resid_range": (30, 59)},
    }
    view.set_representations(
        [
            {"selection": "all", "type": "cartoon", "color": "#8fb3d9", "opacity": 0.35},
            {"selection": dynamic_partners, "type": "ball-and-stick"},
        ]
    )
    ```

## Streaming, preloading, and precision

By default (`preload=False`), local files opened via [`MolView(topology, trajectory=...)`][anymol.MolView] and views created with [`from_mdanalysis`][anymol.MolView.from_mdanalysis] / [`from_mdtraj`][anymol.MolView.from_mdtraj] stream frames on demand so large trajectories open immediately:

- **Local notebooks**: Local trajectory files, untransformed MDAnalysis file readers, and MDTraj trajectories stream frames over a zero-deflate loopback HTTP server for low-latency playback.
- **Remote kernels or on-the-fly transformations**: If the loopback server is unreachable or `u.trajectory.transformations` is active, frames stream over binary widget messages (with automatic fallback for local files).
- **`preload=True`**: Transfers all frames upfront so playback runs entirely in the browser with no further Python round-trips—planar `float32` frames for `from_mdanalysis` / `from_mdtraj`, or inline file bytes loaded natively by Mol* for `MolView(topology, trajectory=..., preload=True)`.
- **`precision`** (`from_mdanalysis` / `from_mdtraj`): Controls coordinate quantization for streamed frames:
    - `"auto"` (default): Streams full `float32` over loopback HTTP; over widget messages, losslessly encodes coordinates lying on a `0.01 Å` grid (such as XTC/GRO) as `uint16` and sends full `float32` otherwise.
    - `None`: Always sends full `float32` over both loopback HTTP and widget messages.
    - Positive `float` (e.g. `0.01`): Quantizes streamed frames to that spacing in Å over both widget messages (`uint16`) and loopback HTTP (`float32` quantized to the requested grid).
- **`include_guessed_bonds`** (`from_mdanalysis` only, default `False`): Set `True` to include bonds flagged as guessed by MDAnalysis.

!!! tip "Static HTML export (`nbconvert`)"
    In Jupyter notebooks, `MolView` deduplicates the Mol* frontend bundle across views using a lightweight shim that fetches the bundle once from the active Python kernel. When exporting notebooks to standalone offline HTML (for example with `jupyter nbconvert --to html`), set `ANYMOL_INLINE_ESM=1` in the environment before creating views so the bundle is embedded inline. (In **marimo**, inline embedding is enabled automatically for `marimo export html`.)

## Coloring by per-atom data (`b_factors`)

Pass any 1D array of finite per-atom values (such as RMSF, SASA, order parameters, or conservation scores) via `b_factors=` and visualize it with `color_theme="uncertainty"` and `color_domain=(min_val, max_val)` in [`set_representations`][anymol.MolView.set_representations]:

```python
import MDAnalysis as mda
from MDAnalysis.analysis import align, rms
from MDAnalysis.tests.datafiles import DCD, PSF
from anymol import MolView

u = mda.Universe(PSF, DCD)
align.AlignTraj(u, u, select="name CA", in_memory=True).run()
rmsf = rms.RMSF(u.atoms).run().results.rmsf

view = MolView.from_mdanalysis(u, preload=True, b_factors=rmsf)
view.set_representations(
    {
        "selection": "all",
        "type": "putty",
        "color_theme": "uncertainty",
        "color_domain": (0.5, 4.0),
    }
)
view
```

## Playback controls

Every trajectory `MolView` includes a draggable playback bar over the viewport (hide it with `show_playback=False`), and can also be controlled from Python with [`play`][anymol.MolView.play], [`pause`][anymol.MolView.pause], [`set_frame`][anymol.MolView.set_frame], and [`step_frame`][anymol.MolView.step_frame]:

```python
view.play(fps=24, loop=True)   # fps defaults to 30; use fps="max" for unpaced playback
view.pause()
view.set_frame(10)             # seek to zero-based viewer frame (clamped to valid range)
view.step_frame(1)             # step forward 1 frame (negative delta steps backward)
view.step_frame(-5, loop=True) # wrap around trajectory ends
```

Observe live playback state in Python via read-only traits:

- [`view.frame`][anymol.MolView.frame]: Target zero-based viewer frame index.
- [`view.displayed_frame`][anymol.MolView.displayed_frame]: Most recently rendered frame index (`-1` before first render).
- [`view.playing`][anymol.MolView.playing]: Whether playback is currently active.

## Linked Plotly views (`LinkedView`)

Install the optional `plotly` extra (`pip install "anymol[plotly]"`) to pair any Plotly `Figure` or `FigureWidget` side-by-side with a trajectory `MolView` in both marimo and Jupyter using [`LinkedView`][anymol.LinkedView]:

```python
import MDAnalysis as mda
import plotly.graph_objects as go
from MDAnalysis.tests.datafiles import DCD, PSF
from anymol import LinkedView, MolView

u = mda.Universe(PSF, DCD)
protein = u.select_atoms("protein")
frames = [ts.frame for ts in u.trajectory]
rgyr = [protein.radius_of_gyration() for _ in u.trajectory]

fig = go.Figure(go.Scatter(x=frames, y=rgyr, mode="lines+markers", name="Rg"))
fig.update_layout(xaxis_title="Frame", yaxis_title="Radius of gyration (Å)")

viewer = MolView.from_mdanalysis(u)
panel = LinkedView(fig, viewer, widths=(1, 1.2))
panel
```

- **Click to seek**: Clicking any point on a linked `scatter` or `scattergl` trace pauses playback and jumps to that frame.
- **Live tracking**: Red open-circle rings track `viewer.displayed_frame` across every linked trace during playback and seeking.
- **Subsampled or multi-trace figures**: When traces have one point per viewer frame, omit `frames`. Otherwise pass a shared sequence of source frame IDs (`frames=sampled_frames`) or a per-trace dict (`frames={0: frames_a, 1: frames_b}`).
- **Click-to-focus**: Pass `focus=selection` (shared across traces) or `focus={0: sel_a, 1: sel_b}` to zoom the camera onto relevant atoms when a point on a trace is clicked. Normal playback and scrubbing preserve your camera.

```python
panel = LinkedView(
    bridge_fig,
    bridge_view,
    frames=bridge_frames,
    focus={
        0: u.select_atoms("resid 54 157"),
        1: u.select_atoms("resid 57 170"),
    },
)
```

## Resource cleanup

- Call [`view.close()`][anymol.MolView.close] when you are done with a viewer in long-running scripts or Jupyter kernels to release loopback-served files, open trajectory readers, and any attached `LinkedView`.
- Call [`panel.close()`][anymol.LinkedView.close] to detach Plotly callbacks and restore `viewer`'s original height without closing `viewer`.
- In **marimo**, cell re-execution and deletion automatically close previously created `MolView` and `LinkedView` instances. See [Notebooks](../notebooks.md) for runnable trajectory notebooks.
