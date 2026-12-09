# Example Notebooks

Anymol ships with runnable example notebooks for both **marimo** and **JupyterLab** that expand on the [Structures & Scenes](guides/structures.md) and [Trajectories & Linked Views](guides/trajectories.md) guides with full interactive workflows.

## Running the notebooks

With [uv](https://docs.astral.sh/uv/), the `notebooks` dependency group installs marimo, JupyterLab, Plotly, MDAnalysis (with test datafiles), MDTraj, and RDKit automatically from a checkout of the repository:

=== "marimo"

    ```sh
    uv run --group notebooks marimo edit notebooks/marimo/structure.py
    uv run --group notebooks marimo edit notebooks/marimo/trajectory.py
    uv run --group notebooks marimo edit notebooks/marimo/conformers.py
    ```

=== "JupyterLab"

    ```sh
    uv run --group notebooks jupyter lab notebooks/jupyter/structure.ipynb
    uv run --group notebooks jupyter lab notebooks/jupyter/trajectory.ipynb
    uv run --group notebooks jupyter lab notebooks/jupyter/conformers.ipynb
    ```

=== "pip"

    ```sh
    pip install "anymol[all]" marimo jupyterlab MDAnalysisTests rdkit
    marimo edit notebooks/marimo/structure.py
    # or: jupyter lab notebooks/jupyter/structure.ipynb
    ```

## Included notebooks

| Topic | marimo | Jupyter | Highlights |
| --- | --- | --- | --- |
| **PDB Structures** | `notebooks/marimo/structure.py` | `notebooks/jupyter/structure.ipynb` | Exploring PDB `5G53` (A₂A receptor–mini-Gₛ complex): [`MolView`][anymol.MolView] PDBe & in-memory loading, [`get_scene`][anymol.MolView.get_scene] / [`set_scene`][anymol.MolView.set_scene] snapshots, dict & VMD/PyMOL [selections][anymol.types.Selection], [`set_representations`][anymol.MolView.set_representations], B-factor coloring, [`set_tooltips`][anymol.MolView.set_tooltips], [`set_measurements`][anymol.MolView.set_measurements], [`set_interactions`][anymol.MolView.set_interactions], and reactive marimo UI controls. |
| **MD Trajectories** | `notebooks/marimo/trajectory.py` | `notebooks/jupyter/trajectory.ipynb` | Following adenylate kinase (AdK) across its closed-to-open transition: [`MolView.from_mdanalysis`][anymol.MolView.from_mdanalysis], [`MolView.from_mdtraj`][anymol.MolView.from_mdtraj], and native file pairs; frame slicing & `preload`; per-frame [`within`][anymol.types.Within] selections and live contacts; RMSF coloring with `b_factors`; and [`LinkedView`][anymol.LinkedView] with Plotly RMSD and click-to-focus salt-bridge traces. |
| **RDKit Conformers** | `notebooks/marimo/conformers.py` | `notebooks/jupyter/conformers.ipynb` | Generating aligned 3D conformer ensembles from SMILES with ETKDGv3 and MMFF94/UFF, rendering in-memory MDL MolBlocks (`format="mol"`) and SDF records (`format="sdf"`), comparing Boltzmann populations, and overlaying aligned conformers in a single [`MolView`][anymol.MolView]. |

!!! tip "Live frontend development"
    While editing TypeScript or CSS under `js/`, run `npm run dev` in one terminal and launch marimo with anywidget hot module reloading:

    ```sh
    ANYWIDGET_HMR=1 uv run --group notebooks --with watchfiles marimo edit notebooks/marimo/structure.py
    ```
