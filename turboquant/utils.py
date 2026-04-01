"""
Utility functions for TurboQuant: bit-packing, norm computation, etc.
"""

import torch


def pack_to_uint8(indices: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Pack low-bit indices into uint8 for storage efficiency.

    Args:
        indices: Integer tensor with values in [0, 2^n_bits - 1].
        n_bits: Bits per value (1, 2, or 4).

    Returns:
        Packed uint8 tensor. The last dimension is reduced by a factor of 8//n_bits.
    """
    assert n_bits in (1, 2, 4), f"Supported bit-widths: 1, 2, 4, got {n_bits}"
    vals_per_byte = 8 // n_bits
    indices = indices.to(torch.uint8)

    # Ensure last dim is divisible by vals_per_byte
    *leading, last_dim = indices.shape
    assert last_dim % vals_per_byte == 0, (
        f"Last dim {last_dim} not divisible by {vals_per_byte}"
    )

    # Reshape to group values that go into one byte
    indices = indices.view(*leading, last_dim // vals_per_byte, vals_per_byte)

    packed = torch.zeros(*leading, last_dim // vals_per_byte, dtype=torch.uint8, device=indices.device)
    for i in range(vals_per_byte):
        packed |= indices[..., i] << (i * n_bits)

    return packed


def unpack_from_uint8(packed: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Unpack uint8 tensor back to integer indices.

    Args:
        packed: Packed uint8 tensor.
        n_bits: Bits per value (1, 2, or 4).

    Returns:
        Unpacked integer tensor with values in [0, 2^n_bits - 1].
    """
    assert n_bits in (1, 2, 4), f"Supported bit-widths: 1, 2, 4, got {n_bits}"
    vals_per_byte = 8 // n_bits
    mask = (1 << n_bits) - 1

    *leading, packed_dim = packed.shape
    unpacked = torch.empty(*leading, packed_dim * vals_per_byte, dtype=torch.uint8, device=packed.device)

    for i in range(vals_per_byte):
        unpacked[..., i::vals_per_byte] = (packed >> (i * n_bits)) & mask

    return unpacked
