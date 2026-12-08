"""Convert a normalized annotated CIF to ESMFold2 input and preserve output topology.

Shared by ESMFold2 and ESMFold2 Fast. No RFD4 or worker imports are required.
"""

from __future__ import annotations

import gzip
import io
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from atomworks.constants import (
    DICT_THREE_TO_ONE,
    STANDARD_AA,
    STANDARD_DNA,
    STANDARD_RNA,
)
from atomworks.io.config import ParseConfig
from atomworks.io.parser import parse
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.ccd import (
    get_available_ccd_codes_in_biotite,
    get_standard_ccd_codes,
)
from atomworks.io.utils.selection import get_residue_starts
from atomworks.io.utils.sequence import aa_chem_comp_3to1, na_chem_comp_3to1
from biotite.structure import AtomArray, BondList, BondType
from biotite.structure.io.pdbx import CIFFile, set_structure

if TYPE_CHECKING:
    from esm.models.esmfold2 import StructurePredictionInput

_STANDARD = {"protein": STANDARD_AA, "dna": STANDARD_DNA, "rna": STANDARD_RNA}


def _validate_components(array: AtomArray) -> None:
    unknown = set(array.res_name) - get_available_ccd_codes_in_biotite()
    if unknown and (unknown := unknown - get_standard_ccd_codes()):
        raise ValueError(
            f"Structure uses a custom CCD definition for {sorted(unknown)}"
        )


def peptide_residue_indices(chain: AtomArray, starts: np.ndarray) -> list[int]:
    """Retain missing-residue spacing while keeping connected residues consecutive."""
    positions = np.repeat(
        np.arange(len(starts)), np.diff(np.append(starts, len(chain)))
    )
    peptide_links = set()
    for a, b, order in chain.bonds.as_array() if chain.bonds is not None else ():
        if positions[a] > positions[b]:
            a, b = b, a
        if (
            positions[b] == positions[a] + 1
            and (chain.atom_name[a], chain.atom_name[b]) == ("C", "N")
        ):
            peptide_links.add(int(positions[a]))
    indices = [0]
    for i, (left, right) in enumerate(zip(starts[:-1], starts[1:])):
        step = 1
        if i not in peptide_links:
            source_gap = int(chain.res_id[right]) - int(chain.res_id[left])
            if source_gap > 1:
                step = source_gap
            elif chain.res_name[left] in STANDARD_AA and chain.res_name[right] in STANDARD_AA:
                raise ValueError(
                    "ESMFold2 cannot represent a standard peptide break without a source residue gap"
                )
        indices.append(indices[-1] + step)
    return indices


def folding_input(array: AtomArray, msas: dict[str, str] | None = None) -> dict:
    """Map chain instances, residue identities and explicit links to native inputs."""
    ensure_annotations(array, "is_protein", "is_rna", "is_dna", "is_polymer")
    _validate_components(array)
    sequences = []
    atom_to_residue = np.empty(len(array), dtype=int)
    chain_ids = array.chain_id
    # Assembly copies may share an author ID. Use the instance IDs for that assembly.
    if "chain_iid" in array.get_annotation_categories() and len(
        set(array.chain_iid)
    ) != len(set(chain_ids)):
        chain_ids = array.chain_iid

    for chain_id in dict.fromkeys(chain_ids):
        indices = np.flatnonzero(chain_ids == chain_id)
        chain = array[indices]
        starts = get_residue_starts(chain)
        codes = chain.res_name[starts].tolist()
        atom_to_residue[indices] = np.repeat(
            np.arange(len(starts)), np.diff(np.append(starts, len(chain)))
        )
        msa = (msas or {}).get(str(chain.chain_id[0]))
        if not np.any(chain.is_polymer):
            if msa:
                raise ValueError(f"An MSA was supplied for ligand chain {chain_id}")
            sequences.append({"type": "ligand", "id": str(chain_id), "ccd": codes})
            continue
        kinds = [
            kind for kind in _STANDARD if np.all(chain.get_annotation(f"is_{kind}"))
        ]
        if len(kinds) != 1:
            raise ValueError(
                f"Unsupported or mixed polymer chemistry in chain {chain_id}"
            )
        kind = kinds[0]
        letters = []
        modifications = []
        for i, code in enumerate(codes):
            if code in _STANDARD[kind]:
                letter = DICT_THREE_TO_ONE[code] if kind == "protein" else code[-1]
            else:
                parents = (
                    aa_chem_comp_3to1() if kind == "protein" else na_chem_comp_3to1()
                )
                letter = parents.get(code, "X" if kind == "protein" else "N")
                modifications.append({"position": i, "ccd": code})
            letters.append(letter)
        sequence = {
            "type": kind,
            "id": str(chain_id),
            "sequence": "".join(letters),
            "modifications": modifications,
        }
        if kind == "protein":
            positions = peptide_residue_indices(chain, starts)
            if positions != list(range(len(starts))):
                sequence["residue_indices"] = positions
        if msa:
            if kind == "dna":
                raise ValueError(f"An MSA was supplied for DNA chain {chain_id}")
            sequence["msa_a3m"] = msa
        sequences.append(sequence)

    bonds = []
    for a, b, order in array.bonds.as_array() if array.bonds is not None else ():
        # Orient same-chain bonds by residue so backbone links are independent of atom order.
        if atom_to_residue[a] > atom_to_residue[b]:
            a, b = b, a
        i, j = int(atom_to_residue[a]), int(atom_to_residue[b])
        x, y = str(array.atom_name[a]), str(array.atom_name[b])
        same_chain = chain_ids[a] == chain_ids[b]
        if same_chain and i == j:
            continue
        if same_chain and array.is_polymer[a]:
            backbone = ("C", "N") if array.is_protein[a] else ("O3'", "P")
            if (
                j == i + 1
                and (x, y) == backbone
                and order in {BondType.ANY, BondType.SINGLE}
                and (
                    array.is_protein[a]
                    or {array.res_name[a], array.res_name[b]}.issubset(
                        STANDARD_DNA + STANDARD_RNA
                    )
                )
            ):
                continue
            if (
                array.is_protein[a]
                and i == 0
                and (x, y) == ("N", "C")
                and j == atom_to_residue[chain_ids == chain_ids[a]].max()
            ):
                raise ValueError(
                    f"Head-to-tail cyclic chain {chain_ids[a]} needs a cyclic predictor runtime"
                )
        if order == BondType.COORDINATION:
            # Ion coordination is predicted from the components, not a covalent model input.
            continue
        if order not in {BondType.ANY, BondType.SINGLE}:
            raise ValueError(
                f"Unsupported inter-residue bond order {BondType(order).name} between {x} and {y}"
            )
        bonds.append(((str(chain_ids[a]), i, x), (str(chain_ids[b]), j, y)))
    return {"sequences": sequences, "covalent_bonds": bonds}


def _structure_input(
    payload: dict[str, Any], seed: int | None
) -> tuple[StructurePredictionInput, tuple]:
    from esm.models.esmfold2 import MSA, CovalentBond, clean_esmfold2_input
    from esm.models.esmfold2.prepare_input import build_chains_from_input
    from esm.utils.structure.input_builder import deserialize_structure_prediction_input

    structure = deserialize_structure_prediction_input(
        {"sequences": payload["sequences"]}
    )
    for chain, item in zip(structure.sequences, payload["sequences"], strict=True):
        if a3m := item.get("msa_a3m"):
            chain.msa = MSA.from_a3m(io.StringIO(a3m), remove_insertions=True)
    endpoints = [
        (tuple(left), tuple(right)) for left, right in payload["covalent_bonds"]
    ]
    # ESM needs to know which chains are linked before it assigns atom ordinals.
    structure.covalent_bonds = [
        CovalentBond(left[0], left[1], 0, right[0], right[1], 0)
        for left, right in endpoints
    ] or None
    chains, tokens, atoms = build_chains_from_input(
        clean_esmfold2_input(structure), seed=seed
    )
    chain_id_by_asym = {chain.asym_id: chain.chain_id for chain in chains}
    # ESM takes an atom ordinal within a residue; the output CIF takes a global index.
    locations = {}
    atom_count = Counter()
    for index, atom in enumerate(atoms):
        token = tokens[atom.token_index]
        residue = (chain_id_by_asym[token.asym_id], token.residue_index)
        locations[(*residue, atom.name)] = (atom_count[residue], index)
        atom_count[residue] += 1

    bonds = []
    cif_bonds = []
    for left, right in endpoints:
        if left not in locations or right not in locations:
            raise ValueError(
                f"Covalent-bond atom missing from ESMFold2 tokenization: {left}, {right}"
            )
        left_local, left_global = locations[left]
        right_local, right_global = locations[right]
        bonds.append(
            CovalentBond(left[0], left[1], left_local, right[0], right[1], right_local)
        )
        cif_bonds.append((left_global, right_global, BondType.SINGLE))
    structure.covalent_bonds = bonds or None
    return structure, (chains, tokens, atoms, cif_bonds)


def prediction_to_mmcif(result: Any, topology: tuple, path: Path) -> None:
    """Write prediction coordinates, residue indices, and explicit covalent bonds."""
    chains, tokens, atoms, cif_bonds = topology
    complex_ = result.complex
    atom_array = AtomArray(len(atoms))
    atom_array.coord = complex_.atom_positions
    chain_by_asym = {chain.asym_id: chain.chain_id for chain in chains}
    positions_by_asym = {chain.asym_id: getattr(chain, "residue_indices", None) for chain in chains}
    atom_array.chain_id = np.asarray(
        [chain_by_asym[tokens[atom.token_index].asym_id] for atom in atoms]
    )
    atom_array.res_id = np.asarray(
        [(positions_by_asym[token.asym_id][token.residue_index]
          if positions_by_asym[token.asym_id] is not None else token.residue_index) + 1
         for atom in atoms for token in [tokens[atom.token_index]]]
    )
    atom_array.res_name = np.asarray(
        [tokens[atom.token_index].residue_name for atom in atoms]
    )
    if not np.array_equal(complex_.atom_names, [atom.name for atom in atoms]):
        raise ValueError(
            "ESMFold2 output atom names do not match the tokenized input order"
        )
    atom_array.atom_name = np.asarray(complex_.atom_names, dtype=str)
    atom_array.element = np.asarray(complex_.atom_elements, dtype=str)
    atom_array.hetero = np.asarray(complex_.atom_hetero, dtype=bool)
    # The native complex averages atom-token scores for each ligand or modified residue.
    # The original per-token scores retain the model's confidence at each predicted atom.
    token_indices = [atom.token_index for atom in atoms]
    atom_array.set_annotation(
        "b_factor", 100.0 * result.plddt.float().numpy()[token_indices]
    )
    atom_array.set_annotation("occupancy", np.ones(len(atoms)))
    if cif_bonds:
        atom_array.bonds = BondList(len(atoms), np.asarray(cif_bonds, dtype=int))

    # Biotite serializes inter-residue entries from AtomArray.bonds to struct_conn.
    cif = CIFFile()
    set_structure(cif, atom_array, data_block=complex_.id)
    cif.write(path)


def annotated_cif_to_input(
    path: str | Path, seed: int | None = None, *, use_msa: bool = True
) -> tuple[StructurePredictionInput, tuple]:
    """Read a materialized assembly; MSA paths are relative to the CIF."""
    path = Path(path)
    parsed = parse(
        path,
        config=ParseConfig.from_preset(
            "minimal",
            keep_cif_block=True,
            return_atom_array_plus=True,
            cif_ccd_on_mismatch="ignore",
            add_bond_types_from_struct_conn=("covale", "disulf", "metalc"),
        ),
    )
    atoms = parsed["asym_unit"][0]
    block = parsed["cif_block"]
    coordinates = block.get("condition_coordinate_1_atom")
    if coordinates is not None:
        indices = coordinates["idx0"].as_array(int)
        values = np.column_stack([coordinates[f"val{i}"].as_array(float) for i in range(3)])
        if (
            block["atom_site"].row_count != len(atoms)
            or (indices < 0).any()
            or (indices >= len(atoms)).any()
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError("Ambiguous atom indices in the coordinate annotation")
        active = np.isfinite(values).all(axis=1)
        if not np.all(active | np.isnan(values).all(axis=1)):
            raise ValueError("Partially defined coordinate annotation")
        if active.any():
            raise ValueError("ESMFold2 does not support coordinate templates")
    groups = block.get("condition_CoordinateGroup_1_atom")
    if groups is not None and (groups["val"].as_array(int) >= 0).any():
        raise ValueError("ESMFold2 does not support coordinate templates")
    if "template_hits_by_chain_id" in block:
        raise ValueError("ESMFold2 does not support template search hits")
    msas = {}
    if "msa_paths_by_chain_id" in block:
        if not use_msa:
            raise ValueError("ESMFold2 Fast has no encoder for supplied MSAs")
        for chain, column in block["msa_paths_by_chain_id"].items():
            if chain not in atoms.chain_id:
                raise ValueError(f"MSA refers to absent chain {chain}")
            ref = path.parent / column.as_item()
            with (gzip.open if ref.suffix == ".gz" else open)(ref, "rt") as handle:
                msas[chain] = handle.read()
    return _structure_input(folding_input(atoms, msas), seed)
