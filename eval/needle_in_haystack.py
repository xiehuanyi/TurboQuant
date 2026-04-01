"""
Needle-In-A-Haystack evaluation for TurboQuant KV cache compression.

Reproduces the paper's experiment: insert a secret fact into long context
and test retrieval accuracy at various context lengths and positions.

Paper results (Llama-3.1-8B-Instruct, 4x compression):
    Full-Precision: 0.997
    TurboQuant:     0.997
    PolarQuant:     0.995
    KIVI:           0.981
    PyramidKV:      0.895
    SnapKV:         0.858

Usage:
    python -m eval.needle_in_haystack
    python -m eval.needle_in_haystack --model meta-llama/Llama-3.1-8B-Instruct
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from turboquant.kv_cache import TurboQuantCache


NEEDLE = "The special magic number mentioned in the context is 7492."
QUESTION = "What is the special magic number mentioned in the context?"
EXPECTED = "7492"

FILLER_PARAGRAPHS = [
    "The history of artificial intelligence began in antiquity, with myths and stories of artificial beings endowed with intelligence. Classical philosophers attempted to describe human thinking as mechanical manipulation of symbols, laying the foundation for AI.",
    "The development of digital computers in the 1940s led scientists to seriously discuss building electronic brains. Alan Turing proposed the concept of a universal machine and later introduced the famous Turing test.",
    "In 1956, the Dartmouth Conference marked the birth of AI as a field. Researchers were optimistic about creating machines that could reason and learn. Early successes included programs that could play checkers and prove mathematical theorems.",
    "The 1970s brought the first AI winter, as funding dried up due to unfulfilled promises. Expert systems emerged in the 1980s, applying knowledge from specific domains to solve problems.",
    "Machine learning saw rapid advances in the 2000s with the availability of large datasets and increased computational power. Deep learning, particularly convolutional neural networks, achieved breakthroughs in image recognition.",
    "Natural language processing evolved from rule-based systems to statistical methods and eventually to neural approaches. Recurrent neural networks and attention mechanisms transformed the field.",
    "The transformer architecture, introduced in 2017, revolutionized NLP and led to large language models. BERT, GPT, and their successors demonstrated remarkable capabilities in text understanding and generation.",
    "Reinforcement learning achieved notable milestones with systems like AlphaGo defeating world champions in Go. Self-driving cars and robotic systems benefited from advances in perception and decision-making.",
    "Ethical considerations in AI became increasingly important, including fairness, transparency, and the societal impact of automated systems. Researchers and policymakers worked to establish guidelines for responsible AI development.",
    "The integration of AI into healthcare, finance, education, and other sectors transformed how these industries operate. Predictive analytics, personalized medicine, and automated trading are just a few examples.",
]


def build_haystack(n_tokens_target: int, needle_depth: float, tokenizer) -> str:
    """Build a haystack with the needle inserted at the specified depth."""
    filler_block = " ".join(FILLER_PARAGRAPHS)
    filler_tokens = len(tokenizer.encode(filler_block))
    n_repeats = max(1, int(n_tokens_target / filler_tokens) + 2)

    paragraphs = FILLER_PARAGRAPHS * n_repeats
    insert_idx = max(0, int(len(paragraphs) * needle_depth))
    paragraphs.insert(insert_idx, NEEDLE)

    text = " ".join(paragraphs)
    token_ids = tokenizer.encode(text)[:n_tokens_target]
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def run_single_test(
    model, tokenizer, context_length: int, needle_depth: float,
    cache_factory=None, device="cuda",
) -> tuple[bool, str]:
    """Run one needle-in-haystack test. Returns (found, answer)."""
    haystack = build_haystack(context_length, needle_depth, tokenizer)

    messages = [
        {"role": "user", "content": f"{haystack}\n\n{QUESTION}"}
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(device)

    actual_len = input_ids.shape[1]

    kwargs = dict(max_new_tokens=30, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    if cache_factory:
        kwargs["past_key_values"] = cache_factory()

    with torch.no_grad():
        output = model.generate(input_ids, **kwargs)

    answer = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
    found = EXPECTED in answer
    return found, answer.strip()[:100], actual_len


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--needle-depths", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75, 0.9])
    parser.add_argument("--nbits-key", type=int, default=4)
    parser.add_argument("--nbits-value", type=int, default=4)
    parser.add_argument("--residual-length", type=int, default=128)
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="auto",
    )
    model.eval()
    device = model.device

    configs = [
        ("FP16", None),
        (f"K{args.nbits_key}V{args.nbits_value}", lambda: TurboQuantCache(
            model.config, args.nbits_key, args.nbits_value, args.residual_length)),
    ]

    print("\n" + "=" * 80)
    print("Needle-In-A-Haystack Evaluation")
    print(f"Paper results (Llama-3.1-8B, 4x compression): Full=0.997, TurboQuant=0.997")
    print("=" * 80)

    for config_name, cache_factory in configs:
        print(f"\n--- {config_name} ---")
        total, passed = 0, 0
        for ctx_len in args.context_lengths:
            for depth in args.needle_depths:
                found, answer, actual_len = run_single_test(
                    model, tokenizer, ctx_len, depth,
                    cache_factory=cache_factory, device=device,
                )
                total += 1
                passed += int(found)
                status = "PASS" if found else "FAIL"
                print(f"  [{status}] ctx={actual_len:>5} depth={depth:.2f} | {answer[:60]}")

        recall = passed / total if total > 0 else 0
        print(f"\n  Recall: {passed}/{total} = {recall:.3f}")

    # Paper comparison
    print("\n" + "=" * 80)
    print("Comparison with Paper (Table format)")
    print("-" * 80)
    print(f"{'Method':<20} {'Recall':<10} {'Note'}")
    print("-" * 80)
    print(f"{'Full-Precision':<20} {'0.997':<10} Paper (4K-104K)")
    print(f"{'TurboQuant':<20} {'0.997':<10} Paper (4K-104K)")
    print(f"{'KIVI':<20} {'0.981':<10} Paper (4K-104K)")
    print(f"{'SnapKV':<20} {'0.858':<10} Paper (4K-104K)")
    print("=" * 80)


if __name__ == "__main__":
    main()
