"""One-call engine arguments and request marking for zero-copy vLLM capture."""

from __future__ import annotations

import importlib
import os
import uuid
from typing import Any, cast

from rclc.capture.connector import require_runtime
from rclc.capture.pinned import CAPTURE_KEY, PINNED_KEY

_RESERVED = ("kv_transfer_config", "enable_prompt_embeds", "enable_prefix_caching")


def _in_process(pin: str) -> None:
    """Select the in-process engine and, on 0.11.1, FlashAttention pages before LLM()."""
    required = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if pin == "0.11.1":
        required["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    for name, value in required.items():
        current = os.environ.setdefault(name, value)
        if current != value:
            raise ValueError(f"rclc vLLM capture needs {name}={value}, found {current!r}")


def engine_args(
    *, allow_unstable: bool = False, prefix_caching: bool = False, **overrides: Any
) -> dict[str, Any]:
    """Return ``LLM(...)`` keyword arguments for capture; also select the in-process engine.

    The connector shares engine pages and weights with rclc, so the engine core must run in
    this process: this sets ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` (and the 0.11.1 attention
    backend) unless already set, and refuses a conflicting value. ``overrides`` replace the
    validated defaults, except the capture settings themselves.
    """
    pin = require_runtime(allow_unstable)
    if prefix_caching and pin != "0.11.1":
        raise ValueError("zero-copy capture with prefix caching is checked on vLLM 0.11.1 only")
    if reserved := sorted(set(overrides) & set(_RESERVED)):
        raise ValueError(f"engine_args sets {reserved}; use its keyword options instead")
    _in_process(pin)
    args: dict[str, Any] = {
        "kv_transfer_config": {
            "kv_connector": "RCCCaptureConnector",
            "kv_connector_module_path": "rclc.capture.connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "allow_unstable": allow_unstable,
                "prefix_caching": prefix_caching,
            },
        },
        "enable_prompt_embeds": True,
        "enable_prefix_caching": prefix_caching,
        "tensor_parallel_size": 1,
        "enforce_eager": True,
    }
    if pin == "0.26.0":
        args["attention_backend"] = "FLASH_ATTN"
    return {**args, **overrides}


def capture_params(
    sampling_params: Any = None, /, *, capture_id: str | None = None, **kwargs: Any
) -> Any:
    """Return ``SamplingParams`` that mark one ordinary request for zero-copy prompt capture.

    Pass an existing ``SamplingParams`` to copy it, or its keyword arguments. Each prompt
    needs its own marked params; read the chosen ID with :func:`capture_id`.
    """
    if sampling_params is None:
        params: Any = importlib.import_module("vllm").SamplingParams(**kwargs)
    elif kwargs:
        raise ValueError("pass SamplingParams or its keyword arguments, not both")
    else:
        params = sampling_params.clone()
    if int(getattr(params, "n", 1) or 1) != 1:
        raise ValueError("zero-copy capture needs n=1; parallel samples share one capture ID")
    extra = dict(cast(dict[str, Any], getattr(params, "extra_args", None) or {}))
    transfer = dict(cast(dict[str, Any], extra.get("kv_transfer_params") or {}))
    transfer[CAPTURE_KEY] = capture_id or f"rclc-{uuid.uuid4().hex}"
    extra["kv_transfer_params"] = transfer
    params.extra_args = extra
    return params


def _transfer_params(value: Any) -> dict[str, Any]:
    """Read rclc's marker from RequestOutput or SamplingParams."""
    params = getattr(value, "kv_transfer_params", None)
    if params is None:
        extra = cast(dict[str, Any], getattr(value, "extra_args", None) or {})
        params = extra.get("kv_transfer_params")
    return cast(dict[str, Any], params) if isinstance(params, dict) else {}


def capture_id(value: Any) -> str:
    """Return the capture ID of marked ``SamplingParams`` or of a finished ``RequestOutput``."""
    if isinstance(value, str):
        return value
    params = _transfer_params(value)
    marker = params.get(CAPTURE_KEY)
    if not isinstance(marker, str):
        raise ValueError("this request was not marked with rclc.vllm.capture_params")
    if params.get(PINNED_KEY) is False:
        raise RuntimeError(
            f"capture {marker!r} was not pinned: the request finished before its prompt "
            "prefill completed, or its capture ID marked more than one request"
        )
    return marker


__all__ = ("capture_id", "capture_params", "engine_args")
