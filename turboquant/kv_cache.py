"""
TurboQuant KV Cache integration with HuggingFace transformers.

Key design: chunk-based storage to avoid re-quantization error accumulation.
- First update (prefill): quantize for storage, return originals
- Subsequent updates: accumulate in FP16 residual, quantize ONLY new chunks
  when residual overflows (never re-quantize old data)

Usage:
    cache = TurboQuantCache(model.config, nbits_key=3, nbits_value=2)
    output = model.generate(input_ids, past_key_values=cache)
"""

import torch
from typing import Any, Optional

from transformers.cache_utils import Cache, DynamicLayer

from turboquant.quantizer_mse import TurboQuantMSE, QuantizedTensor


class TurboQuantLayer(DynamicLayer):
    """A single layer's cache using TurboQuant compression.

    Storage: list of quantized chunks + FP16 residual buffer.
    Chunks are never re-quantized to avoid error accumulation.
    """

    def __init__(
        self,
        nbits_key: int = 3,
        nbits_value: int = 2,
        residual_length: int = 128,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.nbits_key = nbits_key
        self.nbits_value = nbits_value
        self.residual_length = residual_length
        self.layer_idx = layer_idx

        self._key_quantizer: TurboQuantMSE | None = None
        self._value_quantizer: TurboQuantMSE | None = None

        # Quantized chunks (never re-quantized)
        self._key_chunks: list[QuantizedTensor] = []
        self._value_chunks: list[QuantizedTensor] = []
        self._quantized_total: int = 0

        self.cumulative_length = 0
        self._first_update = True

    def _ensure_quantizers(self, key_states: torch.Tensor):
        if self._key_quantizer is None:
            head_dim = key_states.shape[-1]
            device = key_states.device
            self._key_quantizer = TurboQuantMSE(
                head_dim=head_dim, n_bits=self.nbits_key,
                layer_idx=self.layer_idx, device=device,
            )
            self._value_quantizer = TurboQuantMSE(
                head_dim=head_dim, n_bits=self.nbits_value,
                layer_idx=self.layer_idx + 10000, device=device,
            )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.cumulative_length += key_states.shape[-2]

        if not self.is_initialized:
            self.lazy_initialization(key_states)

        self._ensure_quantizers(key_states)
        dtype = key_states.dtype

        if self._first_update:
            self._first_update = False
            # Prefill: quantize for storage, return originals
            self._key_chunks.append(self._key_quantizer.quantize(key_states))
            self._value_chunks.append(self._value_quantizer.quantize(value_states))
            self._quantized_total += key_states.shape[-2]
            return key_states, value_states

        # Append to FP16 residual
        if self.keys.numel() == 0:
            self.keys = key_states
            self.values = value_states
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)

        # If residual overflows, quantize ONLY the new residual tokens
        if self.keys.shape[-2] >= self.residual_length:
            self._key_chunks.append(self._key_quantizer.quantize(self.keys))
            self._value_chunks.append(self._value_quantizer.quantize(self.values))
            self._quantized_total += self.keys.shape[-2]
            self.keys = torch.tensor([], dtype=dtype, device=key_states.device)
            self.values = torch.tensor([], dtype=dtype, device=key_states.device)

        # Build return: dequantized chunks + residual
        parts_k = [self._key_quantizer.dequantize(c).to(dtype) for c in self._key_chunks]
        parts_v = [self._value_quantizer.dequantize(c).to(dtype) for c in self._value_chunks]

        if self.keys.numel() > 0:
            parts_k.append(self.keys)
            parts_v.append(self.values)

        return torch.cat(parts_k, dim=-2), torch.cat(parts_v, dim=-2)

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        kv_offset = 0
        query_length = cache_position.shape[0]
        kv_length = self.get_seq_length() + query_length
        return kv_length, kv_offset

    def reset(self):
        super().reset()
        self._key_chunks = []
        self._value_chunks = []
        self._quantized_total = 0
        self.cumulative_length = 0
        self._first_update = True


class TurboQuantCache(Cache):
    """Full TurboQuant KV cache for all layers."""

    def __init__(
        self,
        config,
        nbits_key: int = 3,
        nbits_value: int = 2,
        residual_length: int = 128,
    ):
        layers = []
        for i in range(config.num_hidden_layers):
            layers.append(
                TurboQuantLayer(
                    nbits_key=nbits_key,
                    nbits_value=nbits_value,
                    residual_length=residual_length,
                    layer_idx=i,
                )
            )
        super().__init__(layers=layers)
