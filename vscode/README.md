# Anymol for VS Code

[![VS Code Marketplace](https://img.shields.io/visual-studio-marketplace/v/AliZaeim.anymol?label=VS%20Code%20Marketplace)](https://marketplace.visualstudio.com/items?itemName=AliZaeim.anymol)
[![Installs](https://img.shields.io/visual-studio-marketplace/i/AliZaeim.anymol)](https://marketplace.visualstudio.com/items?itemName=AliZaeim.anymol)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-0d9488)](https://ali-zaeim.github.io/anymol/vscode/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/ali-zaeim/anymol/blob/main/LICENSE)

Interactive 3D molecular structures and disk-streamed trajectories in VS Code, powered by [Mol*](https://molstar.org).

## Features

- **Click to view structures in 3D:** Opens `.pdb`, `.ent`, `.cif`, `.mmcif`, `.mcif`, `.bcif`, `.gro`, `.tpr`, `.sdf`, `.sd`, `.mol`, `.mol2`, `.xyz`, `.pqr`, and `.pdbqt` files directly in a 3D viewport, with a title-bar button to switch text files to VS Code's text editor and back.
- **Streamed trajectory playback:** Streams `.xtc` (including GROMACS 2023+ 64-bit headers), `.trr`, `.dcd`, `.nc`/`.nctraj`, and `.lammpstrj` trajectories frame-by-frame from disk in a background worker thread without loading whole files into memory.
- **Topology pairing:** Pairs `.psf`, `.prmtop`/`.parm7`, `.top` (with `#include` / `#ifdef` expansion), `.tpr`, `.pdb`, and `.gro` models with trajectory files, ranking stem-matched sibling files automatically.
- **PDBe lookup:** Download and inspect PDB entries (`5g53`, `pdb_00001qyn`) directly from the Command Palette.
- **Theme integration:** Automatically follows VS Code's active light, dark, or high-contrast theme.

## Usage

- **Single structures:** Click any supported structure file in the Explorer to open it in the 3D viewer. Use the editor title-bar **Open as Text** / **Open in 3D Viewer** buttons to toggle between the text editor and 3D view.
- **Trajectories:** Click a trajectory file (`.xtc`, `.trr`, `.dcd`, `.nc`, `.nctraj`) or a topology-only file (`.psf`, `.prmtop`, `.parm7`, `.top`) to be prompted for its matching partner, or right-click any supported structure, topology, or trajectory file (including `.lammpstrj`) in the Explorer and choose **Anymol: Open Topology and Trajectory...**.
- **Switching files in place:** Use the **Load Trajectory...** and **Select Topology / Structure...** title-bar buttons inside an open viewer to attach or swap files without opening a new tab.

## Commands

- **Anymol: Open PDB ID...** (`anymol.openPdb`): Download and open a PDB entry from PDBe.
- **Anymol: Open Topology and Trajectory...** (`anymol.openPair`): Pick and open a topology/structure + trajectory pair (including `.lammpstrj`).
- **Anymol: Load Trajectory...** (`anymol.loadTrajectory`): Attach or switch the trajectory file in the active Anymol viewer.
- **Anymol: Select Topology / Structure...** (`anymol.selectTopology`): Attach or switch the topology/structure file in the active Anymol viewer.
- **Anymol: Open in 3D Viewer** (`anymol.openPreview`): Reopen the active text structure/topology file in the Anymol 3D viewer.
- **Anymol: Open as Text** (`anymol.openAsText`): Reopen the active 3D viewer document in VS Code's default text editor.

## Settings

- `anymol.showPanels` (`false`): Start with Mol*'s sequence, state tree, structure tools, and log panels expanded.
- `anymol.controls` (`true`): Show Anymol's draggable trajectory playback bar.
- `anymol.background` (`"theme"`): Match VS Code's editor background (`"theme"`), use Mol*'s default background (`"molstar"`), or specify any hex/RGB CSS color (e.g. `"#112233"`).
- `anymol.pythonPath` (`""`, machine scope): Optional Python interpreter with `MDAnalysis` installed for reading GROMACS `.tpr` files in trusted workspaces.
- `anymol.gmxPath` (`""`, machine scope): Optional `gmx` executable used as a fallback when opening `.tpr` files in trusted workspaces.

## Workspace Trust

All built-in structure, topology (`.psf`, `.prmtop`, `.top`), and trajectory parsers run without external processes and work in Untrusted Workspaces. GROMACS `.tpr` loading invokes external Python (`MDAnalysis`) or `gmx` binaries and is therefore enabled only in Trusted Workspaces using machine-scoped interpreter settings.

## Development

From the repository root:

```sh
npm ci
npm run build:vscode
code --extensionDevelopmentPath="$PWD/vscode"
```

Use `npm run dev:vscode` to rebuild on change, or package a `.vsix` from `vscode/` with `npm run package` (and install it via `code --install-extension vscode/anymol-<version>.vsix`).
