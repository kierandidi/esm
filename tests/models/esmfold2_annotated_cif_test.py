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
    _structure_input,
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


def _standard_peptide_pair(connected, ids=(1, 3)):
    from biotite.structure import concatenate
    parts = []
    for i, number in enumerate(ids):
        part = residue('ALA')
        part = part[part.element != 'H']
        if i == 0:
            part = part[part.atom_name != 'OXT']
        part.chain_id[:] = 'A'
        part.res_id[:] = number
        parts.append(part)
    array = concatenate(parts)
    for name in ('is_protein', 'is_polymer'):
        array.set_annotation(name, np.ones(len(array), bool))
    for name in ('is_dna', 'is_rna'):
        array.set_annotation(name, np.zeros(len(array), bool))
    if connected:
        left = np.flatnonzero((array.res_id == ids[0]) & (array.atom_name == 'C')).item()
        right = np.flatnonzero((array.res_id == ids[1]) & (array.atom_name == 'N')).item()
        array.bonds.add_bond(left, right, BondType.SINGLE)
    return array


def test_standard_peptide_gap_reaches_model_without_changing_dense_features(tmp_path):
    from esm.models.esmfold2.prepare_input import prepare_esmfold2_input
    from esm.models.esmfold2.processor import clean_esmfold2_input
    from esm.utils.structure.input_builder import (
        deserialize_structure_prediction_input, serialize_structure_prediction_input,
    )
    features = {}
    for connected in (True, False):
        payload = folding_input(_standard_peptide_pair(connected), {'A': '>query\nAA\n>homolog\nX-\n'})
        structure, topology = _structure_input(payload, seed=1)
        structure = clean_esmfold2_input(deserialize_structure_prediction_input(
            serialize_structure_prediction_input(structure)))
        features[connected], chains = prepare_esmfold2_input(structure, seed=1)
        np.testing.assert_array_equal(features[connected]['residue_index'], [0, 1 if connected else 2])
        np.testing.assert_array_equal([t.residue_index for t in topology[1]], [0, 1])
        assert chains[0].chain_id == 'A'
        assert structure.covalent_bonds is None
        if not connected:
            atoms = topology[2]
            native = SimpleNamespace(id='gap', atom_names=[a.name for a in atoms],
                atom_elements=[a.element for a in atoms], atom_positions=np.array([a.ref_pos for a in atoms]),
                atom_hetero=[False] * len(atoms))
            path = tmp_path / 'gap.cif'
            prediction_to_mmcif(SimpleNamespace(complex=native, plddt=torch.ones(2)), topology, path)
            loaded = parse(path, config=ParseConfig.from_preset('minimal'))['asym_unit'][0]
            assert sorted(set(loaded.res_id)) == [1, 3]
            assert all(loaded.res_id[a] == loaded.res_id[b] for a,b,_ in loaded.bonds.as_array())
    assert set(features[True]) == set(features[False])
    changed = {k for k in features[True] if not torch.equal(features[True][k], features[False][k])}
    assert changed == {'residue_index'}


def test_connected_gapped_labels_keep_native_positions():
    assert folding_input(_standard_peptide_pair(True, (-3, 70))) == folding_input(_standard_peptide_pair(True, (1, 2)))


def test_standard_break_without_source_gap_rejects():
    with pytest.raises(ValueError, match='peptide break without a source residue gap'):
        folding_input(_standard_peptide_pair(False, (1, 2)))


@pytest.mark.parametrize('indices', [[0], [0,0], [1,0], [0.,1.]])
def test_native_residue_positions_validate(indices):
    from esm.models.esmfold2 import ProteinInput, StructurePredictionInput
    from esm.models.esmfold2.prepare_input import build_chains_from_input
    with pytest.raises(ValueError, match='one increasing integer per residue'):
        build_chains_from_input(StructurePredictionInput([ProteinInput('A','AA',residue_indices=indices)]))


@pytest.mark.parametrize("kind,codes", [("dna", ("DG", "5IU", "DT")), ("rna", ("G", "5MU", "A"))])
@pytest.mark.parametrize("connected", [True, False])
@pytest.mark.parametrize("reverse_atoms", [True, False])
def test_modified_nucleotide_junctions_reach_native_token_bonds(kind, codes, connected, reverse_atoms):
    from esm.models.esmfold2.prepare_input import compute_token_bonds

    array = AtomArray(4)
    array.chain_id[:] = "A"
    array.res_id = [4, 7, 7, 9]
    array.res_name = [codes[0], codes[1], codes[1], codes[2]]
    array.atom_name = ["O3'", "P", "O3'", "P"]
    array.element = ["O", "P", "O", "P"]
    for field in ("protein", "dna", "rna", "polymer"):
        array.set_annotation("is_" + field, np.full(4, field in (kind, "polymer")))
    array.bonds = BondList(4)
    if connected:
        array.bonds.add_bond(0, 1, BondType.SINGLE)
        array.bonds.add_bond(2, 3, BondType.SINGLE)
    if reverse_atoms:
        array = array[[0, 2, 1, 3]]
    payload = folding_input(array)
    expected = [(("A", 0, "O3'"), ("A", 1, "P")), (("A", 1, "O3'"), ("A", 2, "P"))]
    assert set(payload["covalent_bonds"]) == set(expected if connected else [])
    structure, (chains, tokens, atoms, _) = _structure_input(payload, seed=1)
    bonds = compute_token_bonds(tokens, atoms, structure, chains).squeeze(-1)
    lookup = {(tokens[a.token_index].residue_index, a.name): a.token_index for a in atoms}
    for left, right in expected:
        i, j = lookup[left[1:]], lookup[right[1:]]
        assert bonds[i, j].item() == int(connected)
        assert bonds[j, i].item() == int(connected)


@pytest.mark.parametrize("kind,codes", [("dna", ("DG", "DT")), ("rna", ("G", "U"))])
def test_standard_nucleotide_backbone_stays_implicit(kind, codes):
    array = AtomArray(2)
    array.chain_id[:] = "A"
    array.res_id = [1, 2]
    array.res_name = codes
    array.atom_name = ["O3'", "P"]
    array.element = ["O", "P"]
    for field in ("protein", "dna", "rna", "polymer"):
        array.set_annotation("is_" + field, np.full(2, field in (kind, "polymer")))
    array.bonds = BondList(2, np.array([[0, 1, BondType.SINGLE]]))
    assert folding_input(array)["covalent_bonds"] == []


@pytest.mark.parametrize("indices,values,error", [
    ([-1], [[np.nan] * 3], "Ambiguous atom indices"),
    ([999], [[np.nan] * 3], "Ambiguous atom indices"),
    ([0, 0], [[np.nan] * 3] * 2, "Ambiguous atom indices"),
    ([0], [[1.0, np.nan, 3.0]], "Partially defined"),
    ([0], [[np.inf] * 3], "Partially defined"),
    ([0], [[1.0, 2.0, 3.0]], "does not support coordinate templates"),
    ([0], [[np.nan] * 3], None),
])
def test_coordinate_annotations_validate_even_when_unset(tmp_path, indices, values, error):
    from biotite.structure.io.pdbx import CIFCategory, CIFFile

    atoms = residue("ALA")
    atoms = atoms[atoms.element != "H"]
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 1
    path = tmp_path / "input.cif"
    to_cif_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
    cif = CIFFile.read(path)
    cif.block["condition_coordinate_1_atom"] = CIFCategory({
        "idx0": indices, **{f"val{i}": np.array(values)[:, i] for i in range(3)}
    })
    cif.write(path)
    if error:
        with pytest.raises(ValueError, match=error):
            annotated_cif_to_input(path, seed=1)
    else:
        structure, _ = annotated_cif_to_input(path, seed=1)
        assert structure.sequences[0].sequence == "A"
