import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import math

    import marimo as mo
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign, rdMolTransforms

    from anymol import MolView

    return AllChem, Chem, MolView, math, mo, rdMolAlign, rdMolTransforms


@app.cell(hide_code=True)
def introduction(mo):
    mo.md(r"""
    # 3D conformers from RDKit with anymol

    Anymol renders in-memory MDL MolBlocks (`format="mol"`) and SDF records (`format="sdf"`) straight from Python—preserving RDKit bond orders, aromaticity, and stereochemistry without writing temporary files to disk.

    This tutorial walks through:

    1. **Generating an aligned 3D conformer ensemble** from SMILES with **ETKDGv3** and **MMFF94**, and viewing a single conformer in `MolView`.
    2. **Aligning and overlaying conformers to compare** by combining aligned conformers with `Chem.CombineMols` into a single `MolView`.
    """)


@app.cell(hide_code=True)
def generate_intro(mo):
    mo.md(r"""
    ## 1. Generate and align 3D conformers

    Pick a molecule (starting with **NECA**, the adenosine A<sub>2A</sub> agonist from `notebooks/marimo/structure.py`) or enter any SMILES string. RDKit embeds conformers with **ETKDGv3** (`pruneRmsThresh=0.5` Å to drop near-duplicates), minimizes them with **MMFF94** (falling back to **UFF** if needed), and aligns every conformer onto the lowest-energy structure using symmetry-aware heavy-atom RMSD (`rdMolAlign.GetBestAlignmentTransform`):
    """)


@app.cell
def molecule_controls(mo):
    presets = {
        "NECA (5G53 agonist)": "CCNC(=O)[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O",
        "Oseltamivir (Tamiflu)": "CCOC(=O)C1=C[C@@H](OC(CC)CC)[C@H](NC(C)=O)[C@@H](N)C1",
        "(S)-Ibuprofen": "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
        "Melatonin": "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
    }
    preset = mo.ui.dropdown(
        options=list(presets.keys()),
        value="NECA (5G53 agonist)",
        label="Molecule",
    )
    custom_smiles = mo.ui.text(
        value="",
        placeholder="Optional SMILES",
        label="Custom SMILES",
    )
    num_confs = mo.ui.slider(
        start=6,
        stop=20,
        step=2,
        value=12,
        debounce=True,
        show_value=True,
        label="Max conformers",
    )
    return custom_smiles, num_confs, preset, presets


@app.cell(expand_output=True)
def generate_conformers(
    AllChem,
    Chem,
    custom_smiles,
    math,
    mo,
    num_confs,
    preset,
    presets,
    rdMolAlign,
    rdMolTransforms,
):
    molecule_header = mo.hstack(
        [preset, custom_smiles, num_confs],
        justify="start",
        align="center",
        wrap=True,
        gap=1.5,
    ).style(
        {
            "padding": "12px 14px",
            "background": "var(--slate-2, #f1f5f9)",
            "border-bottom": "1px solid var(--slate-6, #d0d7de)",
        }
    )

    def wrap_report_card(body):
        return mo.vstack([molecule_header, body], gap=0).style(
            {
                "border": "1px solid var(--slate-6, #d0d7de)",
                "border-radius": "10px",
                "overflow": "hidden",
                "background": "var(--slate-1, #ffffff)",
            }
        )

    custom = custom_smiles.value.strip()
    smiles = custom or presets[preset.value]
    molecule_label = f"`{smiles}`" if custom else preset.value

    base_mol = Chem.MolFromSmiles(smiles)
    mo.stop(
        base_mol is None,
        wrap_report_card(
            mo.callout(mo.md(f"Could not parse SMILES: `{smiles}`"), kind="warn").style(
                {"margin": "12px 14px"}
            )
        ),
    )

    rdkit_mol = Chem.AddHs(base_mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.pruneRmsThresh = 0.5
    conf_ids = list(
        AllChem.EmbedMultipleConfs(rdkit_mol, numConfs=num_confs.value, params=params)
    )
    mo.stop(
        not conf_ids,
        wrap_report_card(
            mo.callout(
                mo.md(f"RDKit could not embed a 3D conformer for `{smiles}`."),
                kind="warn",
            ).style({"margin": "12px 14px"})
        ),
    )

    if AllChem.MMFFHasAllMoleculeParams(rdkit_mol):
        opt = AllChem.MMFFOptimizeMoleculeConfs(rdkit_mol, numThreads=0)
        force_field = "MMFF94"
    else:
        opt = AllChem.UFFOptimizeMoleculeConfs(rdkit_mol, numThreads=0)
        force_field = "UFF"

    ranked = sorted(
        ((cid, energy) for cid, (_, energy) in zip(conf_ids, opt)),
        key=lambda item: item[1],
    )
    best_cid, min_energy = ranked[0]

    # Symmetry-aware heavy-atom alignment onto the lowest-energy conformer (#1).
    mol_no_h = Chem.RemoveHs(rdkit_mol)
    can_align = mol_no_h.GetNumAtoms() >= 3
    rt_298k = 0.59248  # kcal/mol at 298.15 K
    raw_weights = [math.exp(-(e - min_energy) / rt_298k) for _, e in ranked]
    total_weight = sum(raw_weights)

    conformer_records = []
    for rank_idx, ((cid, energy), weight) in enumerate(
        zip(ranked, raw_weights), start=1
    ):
        if cid != best_cid and can_align:
            rmsd_to_best, transform, _ = rdMolAlign.GetBestAlignmentTransform(
                mol_no_h, mol_no_h, prbCid=cid, refCid=best_cid
            )
            rdMolTransforms.TransformConformer(rdkit_mol.GetConformer(cid), transform)
        else:
            rmsd_to_best = 0.0
        conformer_records.append(
            {
                "rank": rank_idx,
                "cid": cid,
                "delta_e": energy - min_energy,
                "pop_pct": 100.0 * weight / total_weight,
                "rmsd_to_best": rmsd_to_best,
            }
        )

    heavy_indices = [
        atom.GetIdx() for atom in rdkit_mol.GetAtoms() if atom.GetAtomicNum() > 1
    ]

    table_rows = "\n".join(
        f"| #{rec['rank']} | {rec['delta_e']:.2f} | {rec['pop_pct']:.1f}% | {rec['rmsd_to_best']:.2f} |"
        for rec in conformer_records
    )
    ensemble_table = (
        f"| Rank | {force_field} $\\Delta E$ (kcal/mol) | Pop. (298 K) | Heavy RMSD vs #1 (Å) |\n"
        "| ---: | ---: | ---: | ---: |\n"
        f"{table_rows}"
    )
    report_tabs = mo.ui.tabs(
        {
            f"{molecule_label}: {len(conformer_records)} {force_field}-minimized conformers (energies & 298 K Boltzmann weights)": mo.md(
                ensemble_table
            )
        }
    ).style({"padding": "10px 14px 14px"})
    wrap_report_card(report_tabs)
    return (
        conformer_records,
        force_field,
        heavy_indices,
        mol_no_h,
        molecule_label,
        rdkit_mol,
    )


@app.cell(hide_code=True)
def single_conformer_intro(mo):
    mo.md(r"""
    ### Inspecting a single conformer (`format="mol"`)

    For a single RDKit conformer, serialize it with `Chem.MolToMolBlock` and pass the string straight to `MolView(content=..., format="mol")`:
    """)


@app.cell(hide_code=True)
def single_conformer_controls(conformer_records, mo):
    single_conf_options = {
        f"#{r['rank']} ({r['delta_e']:.2f} kcal/mol, {r['pop_pct']:.1f}%)": r["rank"]
        - 1
        for r in conformer_records
    }
    single_conf = mo.ui.dropdown(
        options=single_conf_options,
        value=next(iter(single_conf_options)),
        label="Conformer",
    )
    return (single_conf,)


@app.cell(expand_output=True)
def single_conformer_viewer(
    Chem,
    MolView,
    conformer_records,
    force_field,
    mo,
    molecule_label,
    rdkit_mol,
    single_conf,
):
    selected = conformer_records[single_conf.value]
    single_view = MolView(
        content=Chem.MolToMolBlock(rdkit_mol, confId=selected["cid"]),
        format="mol",
    )

    single_header = mo.vstack(
        [
            mo.md(
                f"**{molecule_label}** — conformer **#{selected['rank']} of {len(conformer_records)}**"
            ),
            single_conf,
        ],
        gap=0.5,
    ).style(
        {
            "padding": "12px 14px",
            "background": "var(--slate-2, #f1f5f9)",
            "border-bottom": "1px solid var(--slate-6, #d0d7de)",
        }
    )
    single_footer = mo.md(
        f"**Conformer #{selected['rank']}:** "
        f"{force_field} $\\Delta E = {selected['delta_e']:.2f}$ kcal/mol · "
        f"298 K population: `{selected['pop_pct']:.1f}%` · "
        f"heavy-atom RMSD vs #1 = `{selected['rmsd_to_best']:.2f}` Å"
    ).style(
        {
            "padding": "10px 14px",
            "font-size": "0.875rem",
            "background": "var(--slate-2, #f1f5f9)",
            "border-top": "1px solid var(--slate-6, #d0d7de)",
        }
    )

    mo.vstack([single_header, single_view, single_footer], gap=0).style(
        {
            "border": "1px solid var(--slate-6, #d0d7de)",
            "border-radius": "10px",
            "overflow": "hidden",
            "background": "var(--slate-1, #ffffff)",
        }
    )


@app.cell(hide_code=True)
def compare_intro(mo):
    mo.md(r"""
    ## 2. Align and overlay conformers to compare

    To compare two (or more) conformers in the same 3D viewport with full bond orders:

    1. **Align conformers** onto a shared reference frame (done above with symmetry-aware `GetBestAlignmentTransform` + `TransformConformer`).
    2. **Merge them into one SDF record** with `Chem.CombineMols` and load it once via `MolView(content=..., format="sdf")` (SDF supports both V2000 and V3000 automatically when large ensembles exceed 999 atoms).
    3. **Style each conformer by `atom_index`** (`[k * n_atoms .. (k + 1) * n_atoms - 1]`) using `set_representations`.

    Because the controls and viewer share a single panel and only `set_representations` / `set_tooltips` re-run downstream, switching Conformer A, Conformer B, opacity, hydrogens, or the background ensemble updates the scene **live without resetting your camera angle**:
    """)


@app.cell(hide_code=True)
def panel_status_widget():
    import anywidget
    import traitlets

    class StatusFooter(anywidget.AnyWidget):
        label = traitlets.Unicode("").tag(sync=True)
        detail = traitlets.Unicode("").tag(sync=True)
        _esm = """
        export function render({ model, el }) {
          const bar = document.createElement("div");
          bar.style.cssText =
            "padding:10px 14px;font-size:0.875rem;border-top:1px solid var(--slate-6,#d0d7de);background:var(--slate-2,#f1f5f9);";
          const strong = document.createElement("strong");
          const span = document.createElement("span");
          bar.append(strong, span);
          const sync = () => {
            strong.textContent = model.get("label");
            span.textContent = model.get("detail");
          };
          sync();
          model.on("change:label", sync);
          model.on("change:detail", sync);
          el.appendChild(bar);
        }
        """

    return (StatusFooter,)


@app.cell(expand_output=True)
def compare_panel(
    Chem,
    MolView,
    StatusFooter,
    conformer_records,
    force_field,
    mo,
    molecule_label,
    rdkit_mol,
):
    combined_mol = None
    for record in conformer_records:
        single = Chem.Mol(rdkit_mol)
        single.RemoveAllConformers()
        single.AddConformer(rdkit_mol.GetConformer(record["cid"]), assignId=True)
        combined_mol = (
            single if combined_mol is None else Chem.CombineMols(combined_mol, single)
        )

    n_atoms_per_conf = rdkit_mol.GetNumAtoms()
    ensemble_sdf = Chem.MolToMolBlock(combined_mol) + "$$$$\n"
    compare_view = MolView(content=ensemble_sdf, format="sdf")
    compare_footer = StatusFooter()

    conf_options = {
        f"#{r['rank']} ({r['delta_e']:.2f} kcal/mol)": r["rank"] - 1
        for r in conformer_records
    }
    option_labels = list(conf_options.keys())
    default_b_label = option_labels[1] if len(option_labels) > 1 else option_labels[0]

    conf_a = mo.ui.dropdown(
        options=conf_options,
        value=option_labels[0],
        label="Conformer A",
    )
    conf_b = mo.ui.dropdown(
        options=conf_options,
        value=default_b_label,
        label="Conformer B",
    )
    opacity_b = mo.ui.slider(
        start=0.2,
        stop=1.0,
        step=0.05,
        value=0.85,
        debounce=True,
        show_value=True,
        label="B opacity",
    )
    show_ensemble = mo.ui.checkbox(value=False, label="Show other conformers")
    show_hydrogens = mo.ui.checkbox(value=False, label="Hydrogens")

    panel_header = mo.vstack(
        [
            mo.md(
                f"**{molecule_label}** ({force_field} aligned ensemble) &nbsp;·&nbsp; "
                "<span style='color:#4c78a8;font-weight:600'>● Conformer A</span> &nbsp; "
                "<span style='color:#f58518;font-weight:600'>● Conformer B</span>"
            ),
            mo.hstack(
                [conf_a, conf_b, opacity_b, show_ensemble, show_hydrogens],
                justify="start",
                align="center",
                wrap=True,
                gap=1.25,
            ),
        ],
        gap=0.5,
    ).style(
        {
            "padding": "12px 14px",
            "background": "var(--slate-2, #f1f5f9)",
            "border-bottom": "1px solid var(--slate-6, #d0d7de)",
        }
    )

    mo.vstack([panel_header, compare_view, compare_footer], gap=0).style(
        {
            "border": "1px solid var(--slate-6, #d0d7de)",
            "border-radius": "10px",
            "overflow": "hidden",
            "background": "var(--slate-1, #ffffff)",
        }
    )
    return (
        compare_footer,
        compare_view,
        conf_a,
        conf_b,
        n_atoms_per_conf,
        opacity_b,
        show_ensemble,
        show_hydrogens,
    )


@app.cell
def update_compare_scene(
    compare_footer,
    compare_view,
    conf_a,
    conf_b,
    conformer_records,
    force_field,
    heavy_indices,
    mol_no_h,
    n_atoms_per_conf,
    opacity_b,
    rdMolAlign,
    show_ensemble,
    show_hydrogens,
):
    idx_a = conf_a.value
    idx_b = conf_b.value
    rec_a = conformer_records[idx_a]
    rec_b = conformer_records[idx_b]

    atom_offsets = range(n_atoms_per_conf) if show_hydrogens.value else heavy_indices

    def conf_atoms(slot: int) -> list[int]:
        base = slot * n_atoms_per_conf
        return [base + i for i in atom_offsets]

    reps = [
        {
            "selection": {"atom_index": conf_atoms(idx_a)},
            "type": "ball-and-stick",
            "carbon_color": "#4c78a8",
        }
    ]
    tooltips = [
        {
            "selection": {"atom_index": conf_atoms(idx_a)},
            "text": f"Conformer #{rec_a['rank']} (A) — ΔE = {rec_a['delta_e']:.2f} kcal/mol",
        }
    ]

    if idx_b != idx_a:
        reps.append(
            {
                "selection": {"atom_index": conf_atoms(idx_b)},
                "type": "ball-and-stick",
                "carbon_color": "#f58518",
                "opacity": opacity_b.value,
            }
        )
        tooltips.append(
            {
                "selection": {"atom_index": conf_atoms(idx_b)},
                "text": f"Conformer #{rec_b['rank']} (B) — ΔE = {rec_b['delta_e']:.2f} kcal/mol",
            }
        )

    if show_ensemble.value:
        other_atoms = [
            atom_idx
            for slot in range(len(conformer_records))
            if slot not in (idx_a, idx_b)
            for atom_idx in conf_atoms(slot)
        ]
        if other_atoms:
            reps.append(
                {
                    "selection": {"atom_index": other_atoms},
                    "type": "ball-and-stick",
                    "color": "#94a3b8",
                    "opacity": 0.2,
                }
            )

    compare_view.set_representations(reps)
    compare_view.set_tooltips(tooltips)

    if idx_a != idx_b and mol_no_h.GetNumAtoms() >= 3:
        pairwise_rmsd = rdMolAlign.GetBestRMS(
            mol_no_h, mol_no_h, prbId=rec_b["cid"], refId=rec_a["cid"]
        )
    else:
        pairwise_rmsd = 0.0
    delta_delta_e = rec_b["delta_e"] - rec_a["delta_e"]

    compare_footer.label = f"Comparing #{rec_a['rank']} (A) vs #{rec_b['rank']} (B): "
    compare_footer.detail = (
        f"{force_field} ΔΔE = {delta_delta_e:+.2f} kcal/mol · "
        f"symmetry-aware heavy-atom RMSD = {pairwise_rmsd:.2f} Å · "
        f"298 K populations: {rec_a['pop_pct']:.1f}% vs {rec_b['pop_pct']:.1f}%"
    )


@app.cell(hide_code=True)
def next_steps(mo):
    mo.md(r"""
    ## Next steps

    - Open `notebooks/marimo/structure.py` for PDB structures, selection languages (VMD / PyMOL), B-factor coloring, non-covalent interactions, and reproducible scene snapshots.
    - Open `notebooks/marimo/trajectory.py` to stream MDAnalysis and MDTraj trajectories and link Plotly time series with `LinkedView`.
    - See `docs/api-reference.md` for every `MolView` option and scene method.
    """)


if __name__ == "__main__":
    app.run()
