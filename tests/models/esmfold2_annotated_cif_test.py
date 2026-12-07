# ruff: noqa: E402 -- skip optional adapter imports when the extra is absent.
"""Annotated-CIF conversion uses native ESM input and output conventions."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("atomworks")
import torch
from atomworks.io import parse
from atomworks.io.config import ParseConfig
from atomworks.io.utils.io_utils import CIFWriteConfig, to_cif_file
from biotite.structure import AtomArray, BondList, BondType, concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFFile

from esm.models.esmfold2.annotated_cif import (
    annotated_cif_to_input,
    folding_input,
    prediction_to_mmcif,
)


def test_conversion_preserves_residue_identity_and_covalent_endpoints():
    array = AtomArray(4)
    array.chain_id = ["A", "A", "A", "B"]
    array.res_id = [4, 4, 7, 1]
    array.res_name = ["ARG", "ARG", "CYS", "ZN"]
    array.atom_name = ["C", "CA", "N", "ZN"]
    for name in ("is_protein", "is_polymer"):
        array.set_annotation(name, np.array([True, True, True, False]))
    for name in ("is_dna", "is_rna"):
        array.set_annotation(name, np.zeros(4, dtype=bool))
    array.bonds = BondList(4, np.array([[0, 2, 1], [1, 3, 1]]))
    payload = folding_input(array)
    assert payload["sequences"][0]["sequence"] == "RC"
    assert payload["sequences"][1] == {"type": "ligand", "id": "B", "ccd": ["ZN"]}
    assert payload["covalent_bonds"] == [(("A", 0, "CA"), ("B", 0, "ZN"))]


@pytest.mark.parametrize("distinction", ["chain_iid", "ins_code", None])
def test_conversion_rejects_ambiguous_atom_identities(distinction):
    array = AtomArray(2)
    array.chain_id[:] = "A"
    array.res_id[:] = 1
    array.res_name[:] = "ALA"
    array.atom_name[:] = "CA"
    array.element[:] = "C"
    if distinction == "chain_iid":
        array.set_annotation("chain_iid", np.array(["A_1", "A_2"]))
    elif distinction == "ins_code":
        array.ins_code = ["A", "B"]
    if distinction is None:
        with pytest.raises(ValueError, match="ambiguous atom identities"):
            folding_input(array)
    else:
        payload = folding_input(array)
        assert sum(len(item["sequence"]) for item in payload["sequences"]) == 2


@pytest.mark.parametrize("use_msa", [False, True])
def test_cif_reader_rejects_collapsed_author_insertion_residues(tmp_path, use_msa):
    first = residue("NAG")
    first = first[first.element != "H"]
    first.chain_id[:] = "A"
    first.res_id[:] = 1
    second = first.copy()
    second.res_id[:] = 2
    path = tmp_path / "glycan.cif"
    to_cif_file(
        concatenate([first, second]),
        path,
        config=CIFWriteConfig(include_entity_categories=True),
    )
    cif = CIFFile.read(path)
    site = cif.block["atom_site"]
    site["auth_seq_id"] = np.ones(site.row_count, dtype=int)
    site["pdbx_PDB_ins_code"] = np.repeat(["A", "B"], len(first))
    cif.write(path)
    with pytest.raises(ValueError, match="ambiguous atom identities"):
        annotated_cif_to_input(path, seed=1, use_msa=use_msa)


def test_esm_writes_each_atoms_native_confidence(tmp_path):
    # Two atoms of one nonstandard residue have distinct model tokens and confidence.
    tokens = [
        SimpleNamespace(asym_id=0, residue_index=0, residue_name="PTR")
        for _ in range(2)
    ]
    atoms = [
        SimpleNamespace(name=name, token_index=i) for i, name in enumerate(["P", "O1P"])
    ]
    topology = ([SimpleNamespace(asym_id=0, chain_id="A")], tokens, atoms, [])
    native = SimpleNamespace(
        id="confidence",
        atom_names=["P", "O1P"],
        atom_elements=["P", "O"],
        atom_positions=np.zeros((2, 3)),
        atom_hetero=[True, True],
    )
    result = SimpleNamespace(complex=native, plddt=torch.tensor([0.92, 0.47]))
    out = tmp_path / "native.cif"
    prediction_to_mmcif(result, topology, out)
    array = parse(
        out, config=ParseConfig.from_preset("minimal", extra_fields=("b_factor",))
    )["asym_unit"][0]
    np.testing.assert_allclose(array.b_factor, [92, 47])
    native.atom_names.reverse()
    with pytest.raises(ValueError, match="atom names"):
        prediction_to_mmcif(result, topology, out)


def test_ligand_endpoints_named_like_a_peptide_are_explicit():
    array = AtomArray(2)
    array.chain_id = ["A", "A"]
    array.res_id = [1, 2]
    array.res_name = ["ACE", "NH2"]
    array.atom_name = ["C", "N"]
    array.element = ["C", "N"]
    for field in ("is_protein", "is_rna", "is_dna", "is_polymer"):
        array.set_annotation(field, np.zeros(2, dtype=bool))
    array.bonds = BondList(2, np.array([[0, 1, BondType.SINGLE]]))
    (bond,) = folding_input(array)["covalent_bonds"]
    assert bond == (("A", 0, "C"), ("A", 1, "N"))
    array.res_name = ["GLY", "ALA"]
    for field in ("is_protein", "is_polymer"):
        array.set_annotation(field, np.ones(2, dtype=bool))
    array.bonds = BondList(2, np.array([[0, 1, BondType.DOUBLE]]))
    with pytest.raises(ValueError, match="DOUBLE"):
        folding_input(array)


def test_cif_reader_uses_relative_msa_paths(tmp_path):
    atoms = residue("ALA")
    atoms = atoms[atoms.element != "H"]
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 4
    path = tmp_path / "input.cif"
    (tmp_path / "chain.a3m").write_text(">query\nA\n")
    to_cif_file(
        atoms,
        path,
        config=CIFWriteConfig(
            id="input",
            include_entity_categories=True,
            extra_categories={"msa_paths_by_chain_id": {"A": "chain.a3m"}},
        ),
    )
    structure, topology = annotated_cif_to_input(path, seed=7)
    assert structure.sequences[0].sequence == "A"
    assert structure.sequences[0].msa is not None
    assert topology[2]
    with pytest.raises(ValueError, match="Fast"):
        annotated_cif_to_input(path, seed=7, use_msa=False)
