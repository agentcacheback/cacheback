"""Hand off between two existing agents using vLLM 0.11.1 on one CUDA GPU.

The sender's own request is captured in place (zero-copy), which is not yet GPU-validated;
see docs/development.md. Set ZERO_COPY = False for the validated one-token prefill capture.
"""

import asyncio
from typing import Any

import rclc

ZERO_COPY = True
NOTES = "Cedar is owned by Maya Chen and launches October 12. " * 8


def sender_state(llm: Any) -> Any:
    """Serve the sender's normal request and keep its prompt KV in place, with no re-prefill."""
    params = rclc.vllm.capture_params(max_tokens=64, temperature=0)
    (output,) = llm.generate([NOTES], params, use_tqdm=False)
    print("sender replied:", output.outputs[0].text)
    return rclc.vllm.sender(llm, output)


async def handoff(llm: Any) -> str:
    """Transfer notes, generate natively and record the receiver's continuation."""
    if ZERO_COPY:
        sender = sender_state(llm)
    else:
        sender = rclc.bind(llm, backend="vllm", prompt=NOTES)
    receiver = rclc.bind(llm, backend="vllm", max_new_tokens=64)
    await rclc.transfer(sender, receiver, "Who owns Cedar?")
    rclc.vllm.release(sender)
    inputs = receiver.pop()
    inputs["sampling_params"].temperature = 0
    output = llm.generate(**inputs)
    receiver.update(inputs=inputs, generation=output)
    return str(output[0].outputs[0].text)


def main() -> None:
    """Create the caller-owned engine with capture enabled, then run the handoff."""
    setup = rclc.vllm.engine_args(gpu_memory_utilization=0.45)
    from vllm import LLM

    llm = LLM("Qwen/Qwen3-0.6B", **setup)
    print(asyncio.run(handoff(llm)))


if __name__ == "__main__":
    main()
