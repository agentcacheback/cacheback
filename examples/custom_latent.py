"""Plug a custom latent thought and stop rule into a handoff on CPU.

Run ``python examples/custom_latent.py /path/to/Qwen3-0.6B`` to stay offline; without an
argument it loads ``Qwen/Qwen3-0.6B``, downloading it on first use. The blended thought
is an illustration only: its answer quality is untested.
"""

import asyncio
import sys
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import rclc
from rclc.thoughts import ThoughtContext, norm_match, soft_embedding


def blend(hidden: torch.Tensor, context: ThoughtContext) -> torch.Tensor:
    """Average the paper's norm-matched row with the soft next-token embedding."""
    return (norm_match(hidden, context) + soft_embedding(hidden, context)) / 2


def confident(hidden: torch.Tensor, row: torch.Tensor, context: ThoughtContext) -> bool:
    """End the rollout after a row whose next-token distribution is already confident."""
    return bool(context.logits(hidden).float().softmax(-1).max() > 0.9)


async def handoff(model: Any, tokenizer: Any, steps: int = 4) -> str:
    """Reason with the custom thought before selection, then answer through native HF."""
    document = "Cedar is owned by Maya Chen and launches on October 12. " * 4
    sender = rclc.bind(model, tokenizer, prompt=document, backend="hf")
    receiver = rclc.bind(model, tokenizer, backend="hf", max_new_tokens=24)
    reasoning = rclc.latent_rollout(blend, steps=steps, stop=confident)
    await rclc.transfer(
        sender, receiver, "Who owns Cedar?", reasoning=reasoning, reasoning_budget=steps
    )
    inputs = receiver.pop()
    output = model.generate(**inputs, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return str(tokenizer.decode(output[0], skip_special_tokens=True))


def main() -> None:
    """Load a local or cached Qwen3 checkpoint and print the receiver's answer."""
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, attn_implementation="sdpa").eval()
    print(asyncio.run(handoff(model, tokenizer)))


if __name__ == "__main__":
    main()
