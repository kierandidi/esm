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
from biotite.structure import AtomArray, BondList, BondType
from biotite.structure.info import residue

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


@pytest.mark.parametrize("code", ["A", "DA"])
@pytest.mark.parametrize("include_op3", [False, True])
@pytest.mark.parametrize("use_msa", [False, True])
def test_cif_rejects_requested_terminal_phosphate_loss(
    tmp_path, code, include_op3, use_msa
):
    atoms = residue(code)
    atoms = atoms[atoms.element != "H"]
    assert "OP3" in atoms.atom_name
    if not include_op3:
        atoms = atoms[atoms.atom_name != "OP3"]
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 4
    path = tmp_path / "nucleotide.cif"
    to_cif_file(
        atoms,
        path,
        config=CIFWriteConfig(id="nucleotide", include_entity_categories=True),
    )
    if include_op3:
        with pytest.raises(ValueError, match="cannot retain requested atoms.*OP3"):
            annotated_cif_to_input(path, seed=1, use_msa=use_msa)
    else:
        _, topology = annotated_cif_to_input(path, seed=1, use_msa=use_msa)
        assert set(atoms.atom_name) == {atom.name for atom in topology[2]}


@pytest.mark.parametrize("include_hh2", [False, True])
@pytest.mark.parametrize("use_msa", [False, True])
def test_cif_rejects_unrequested_significant_hydrogen(tmp_path, include_hh2, use_msa):
    atoms = residue("HAR")
    atoms = atoms[(atoms.element != "H") | (include_hh2 & (atoms.atom_name == "HH2"))]
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 78
    path = tmp_path / "hydroxyarginine.cif"
    to_cif_file(
        atoms,
        path,
        config=CIFWriteConfig(id="hydroxyarginine", include_entity_categories=True),
    )
    if not include_hh2:
        with pytest.raises(ValueError, match="would add unrequested atoms.*HH2"):
            annotated_cif_to_input(path, seed=1, use_msa=use_msa)
    else:
        _, topology = annotated_cif_to_input(path, seed=1, use_msa=use_msa)
        assert "HH2" in {atom.name for atom in topology[2]}


@pytest.mark.parametrize("include_op3", [False, True])
@pytest.mark.parametrize("use_msa", [False, True])
def test_cif_rejects_unrequested_modified_phosphate(tmp_path, include_op3, use_msa):
    atoms = residue("8OG")
    atoms = atoms[(atoms.element != "H") & (include_op3 | (atoms.atom_name != "OP3"))]
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 4
    path = tmp_path / "modified.cif"
    to_cif_file(atoms, path, config=CIFWriteConfig(id="modified", include_entity_categories=True))
    if not include_op3:
        with pytest.raises(ValueError, match="would add unrequested atoms.*OP3"):
            annotated_cif_to_input(path, seed=1, use_msa=use_msa)
    else:
        _, topology = annotated_cif_to_input(path, seed=1, use_msa=use_msa)
        assert set(atoms.atom_name) == {atom.name for atom in topology[2]}


@pytest.mark.parametrize("code, omitted", [("ALA", {"CB"}), ("A", {"P", "OP1", "OP2", "OP3"})])
@pytest.mark.parametrize("use_msa", [False, True])
def test_cif_allows_canonical_completion(tmp_path, code, omitted, use_msa):
    atoms = residue(code)
    atoms = atoms[(atoms.element != "H") & ~np.isin(atoms.atom_name, list(omitted))]
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 4
    path = tmp_path / "canonical.cif"
    to_cif_file(atoms, path, config=CIFWriteConfig(id="canonical", include_entity_categories=True))
    _, topology = annotated_cif_to_input(path, seed=1, use_msa=use_msa)
    assert (omitted - {"OP3"}).issubset({atom.name for atom in topology[2]})
