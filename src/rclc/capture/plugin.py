"""vLLM general plugin that registers the capture connector under its bare name.

vLLM loads `vllm.general_plugins` entry points in every engine process, so
``kv_connector="RCCCaptureConnector"`` resolves without a module path. `engine_args` still
passes the module path, which keeps setup working when ``VLLM_PLUGINS`` filters plugins.
"""

from __future__ import annotations

import importlib
from typing import Any

CONNECTOR = "RCCCaptureConnector"
FACTORY = "vllm.distributed.kv_transfer.kv_connector.factory"


def register() -> None:
    """Register the connector with vLLM's factory once; do nothing when vLLM is absent."""
    try:
        factory: Any = importlib.import_module(FACTORY).KVConnectorFactory
    except (ImportError, AttributeError):
        return
    registry = getattr(factory, "_registry", None)
    if isinstance(registry, dict) and CONNECTOR in registry:
        return
    factory.register_connector(CONNECTOR, "rclc.capture.connector", CONNECTOR)


__all__ = ("CONNECTOR", "register")
