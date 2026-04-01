"""
WikiText-2 perplexity evaluation for TurboQuant KV cache compression.

Both baseline and TurboQuant use the same auto-regressive approach:
1. Prefill first chunk
2. Process remaining tokens one-by-one, accumulating in cache
3. Measure cross-entropy loss on each predicted token

Usage:
    python -m eval.perplexity
    python -m eval.perplexity --nbits-key 4 3 --nbits-value 4 2
"""

import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from turboquant.kv_cache import TurboQuantCache


def evaluate_perplexity_autoregressive(
    model,
    input_ids: torch.Tensor,
    max_length: int = 2048,
    prefill_len: int = 256,
    cache_factory=None,
    label: str = "PPL",
) -> float:
    """Evaluate perplexity using auto-regressive token-by-token evaluation with cache.

    Args:
        model: Causal LM model.
        input_ids: Token IDs, shape (1, seq_len).
        max_length: Max tokens to evaluate.
        prefill_len: Tokens to process in initial prefill.
        cache_factory: Returns a Cache object. If None, uses default DynamicCache.
        label: Label for progress bar.
    """
    seq_len = min(input_ids.shape[1], max_length)
    input_ids = input_ids[:, :seq_len]
    prefill_len = min(prefill_len, seq_len // 2)

    cache = cache_factory() if cache_factory else None

    # Prefill
    prefill_ids = input_ids[:, :prefill_len]
    with torch.no_grad():
        if cache is not None:
            outputs = model(prefill_ids, past_key_values=cache)
        else:
            outputs = model(prefill_ids, use_cache=True)
            cache = outputs.past_key_values

    nlls = []
    past_logits = outputs.logits[:, -1:, :]

    # Token-by-token evaluation
    for pos in tqdm(range(prefill_len, seq_len), desc=label):
        target = input_ids[:, pos:pos + 1]

        loss = torch.nn.functional.cross_entropy(
            past_logits.view(-1, past_logits.size(-1)),
            target.view(-1), reduction="mean",
        )
        nlls.append(loss.item())

        with torch.no_grad():
            position_ids = torch.tensor([[pos]], device=input_ids.device)
            cache_position = torch.tensor([pos], device=input_ids.device)
            outputs = model(
                target,
                past_key_values=cache,
                position_ids=position_ids,
                cache_position=cache_position,
            )
        past_logits = outputs.logits

    return np.exp(np.mean(nlls))


def main():
    parser = argparse.ArgumentParser(description="WikiText-2 perplexity evaluation")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--nbits-key", type=int, nargs="+", default=[4, 3])
    parser.add_argument("--nbits-value", type=int, nargs="+", default=[4, 2])
    parser.add_argument("--residual-length", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--prefill-len", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=None)
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="auto",
    )
    model.eval()
    device = model.device  # For input tensors

    print("Loading WikiText-2...")
    from datasets import load_dataset
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in dataset["text"] if t.strip()]
    full_text = "\n\n".join(texts)
    input_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
    if args.max_tokens:
        input_ids = input_ids[:, :args.max_tokens]
    print(f"Total tokens: {input_ids.shape[1]}")

    # FP16 Baseline (same auto-regressive method, DynamicCache)
    print("\n=== FP16 Baseline (DynamicCache) ===")
    ppl_baseline = evaluate_perplexity_autoregressive(
        model, input_ids, max_length=args.max_length,
        prefill_len=args.prefill_len, cache_factory=None,
        label="PPL FP16",
    )
    print(f"  Perplexity: {ppl_baseline:.2f}")

    results = [("FP16", "-", ppl_baseline)]

    for nbk, nbv in zip(args.nbits_key, args.nbits_value):
        print(f"\n=== TurboQuant K{nbk}V{nbv} (residual={args.residual_length}) ===")

        def make_cache(nbk=nbk, nbv=nbv):
            return TurboQuantCache(
                model.config, nbits_key=nbk, nbits_value=nbv,
                residual_length=args.residual_length,
            )

        ppl = evaluate_perplexity_autoregressive(
            model, input_ids, max_length=args.max_length,
            prefill_len=args.prefill_len, cache_factory=make_cache,
            label=f"PPL K{nbk}V{nbv}",
        )
        print(f"  Perplexity: {ppl:.2f} (delta: {ppl - ppl_baseline:+.2f})")
        results.append((f"K{nbk}V{nbv}", f"{args.residual_length}", ppl))

    # Summary
    print("\n" + "=" * 60)
    print(f"{'Config':<15} {'Residual':<12} {'PPL':<10} {'Delta':<10}")
    print("-" * 60)
    for config, res, ppl in results:
        delta = ppl - ppl_baseline
        print(f"{config:<15} {res:<12} {ppl:<10.2f} {delta:+.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
