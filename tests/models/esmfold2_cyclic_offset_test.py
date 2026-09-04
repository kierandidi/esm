import torch

from esm.models.esmfold2.layers import shortest_cyclic_offset


def test_shortest_cyclic_offset_wraps_terminal_residues() -> None:
    residue_index = torch.arange(6).unsqueeze(0)
    offset = residue_index.unsqueeze(2) - residue_index.unsqueeze(1)
    period = torch.full_like(residue_index, 6)
    same_chain = torch.ones_like(offset, dtype=torch.bool)

    result = shortest_cyclic_offset(offset, period, same_chain)

    assert result[0, 0, 5].item() == 1
    assert result[0, 5, 0].item() == -1
    assert result[0, 0, 3].item() == -3  # Preserve even-period ties.


def test_shortest_cyclic_offset_preserves_linear_and_cross_chain_pairs() -> None:
    offset = torch.tensor([[[0, -5], [5, 0]]])
    period = torch.tensor([[6, 6]])

    assert torch.equal(
        shortest_cyclic_offset(offset, None, torch.ones_like(offset, dtype=torch.bool)),
        offset,
    )
    assert torch.equal(
        shortest_cyclic_offset(
            offset, period, torch.zeros_like(offset, dtype=torch.bool)
        ),
        offset,
    )


def test_shortest_cyclic_offset_supports_sharded_rectangular_blocks() -> None:
    offset = torch.tensor([[[-4, -5], [-3, -4]]])
    left_period = torch.tensor([[6, 6]])
    right_period = torch.tensor([[6, 6]])

    result = shortest_cyclic_offset(
        offset, left_period, torch.ones_like(offset, dtype=torch.bool), right_period
    )

    torch.testing.assert_close(result, torch.tensor([[[2, 1], [-3, 2]]]))
