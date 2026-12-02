"""Zero-copy capture through a simulated in-process vLLM scheduler and worker connector.

Real tiny Qwen3 KV is written into shuffled page pools in both pinned layouts; the connector,
pin registry, paged view and sender API are the library code that a real engine would call.
"""

import copy
import gc
import os
import random
from types import SimpleNamespace as Namespace
from typing import Any

import pytest
import torch
from tests.conftest import tiny_config
from transformers import DynamicCache, Qwen3ForCausalLM

import rclc
from rclc._cache import cache_kv
from rclc.capture import connector
from rclc.capture.paged import PagedKV
from rclc.capture.pages import ExtractSpec, extract_dense_kv
from rclc.capture.pinned import engine_captures
from rclc.selectors import cacheback

BLOCK = 16
POOL = 24
PINS = ("0.11.1", "0.26.0")


class SamplingParams:
    """The SamplingParams surface capture_params uses: kwargs, ``n``, ``extra_args``."""

    def __init__(self, **kwargs: Any) -> None:
        self.n, self.max_tokens, self.extra_args = 1, 16, None
        vars(self).update(kwargs)

    def clone(self) -> "SamplingParams":
        return copy.deepcopy(self)


class Engine:
    """Drive the connector the way vLLM's scheduler and worker call it, one request at a time."""

    def __init__(self, model: Any, pin: str, config: Any, layer_names: list[str]) -> None:
        cfg = model.config
        self.model, self.legacy, self.unfinished = model, pin == "0.11.1", False
        self.free = list(range(1, POOL))
        random.Random(pin).shuffle(self.free)
        self.held: dict[str, list[int]] = {}
        self.finished: set[str] = set()
        self.count = 0
        group = Namespace(
            layer_names=layer_names,
            kv_cache_spec=Namespace(
                block_size=BLOCK,
                num_kv_heads=cfg.num_key_value_heads,
                head_size=cfg.head_dim,
                dtype=torch.float32,
            ),
        )
        cls = connector._build_connector()
        cache_config = Namespace(kv_cache_groups=[group])
        self.scheduler = cls(config, "scheduler", cache_config)
        self.worker = cls(config, "worker", cache_config)
        shape = (POOL, BLOCK, cfg.num_key_value_heads, 2 * cfg.head_dim)
        self.pages = {}
        for name in layer_names:
            physical = torch.randn(shape)
            self.pages[name] = (
                torch.stack(physical.split(cfg.head_dim, dim=-1)).contiguous()
                if self.legacy
                else physical.transpose(1, 2)
            )
        self.worker.register_kv_caches(self.pages)

    def _write(self, name: str, blocks: list[int], keys: torch.Tensor, values: torch.Tensor):
        pages, dim = self.pages[name], keys.shape[-1]
        for i, block in enumerate(blocks):
            k, v = (
                keys[0, :, i * BLOCK : (i + 1) * BLOCK],
                values[0, :, i * BLOCK : (i + 1) * BLOCK],
            )
            rows = k.shape[1]
            if self.legacy:
                pages[0, block, :rows], pages[1, block, :rows] = (
                    k.transpose(0, 1),
                    v.transpose(0, 1),
                )
            else:
                pages[block, :, :rows, :dim], pages[block, :, :rows, dim:] = k, v

    @torch.inference_mode()
    def generate(self, prompts: list[list[int]], params: list[Any], *, short: int = 0) -> list[Any]:
        outputs = []
        for ids, sampling in zip(prompts, params, strict=True):
            request_id, self.count = str(self.count), self.count + 1
            blocks = [self.free.pop() for _ in range((len(ids) + BLOCK - 1) // BLOCK)]
            past = self.model.model(input_ids=torch.tensor([ids]), use_cache=True).past_key_values
            for name, (keys, values) in zip(self.pages, cache_kv(past), strict=True):
                self._write(name, blocks, keys, values)
            extra = sampling.extra_args
            request = Namespace(
                request_id=request_id,
                kv_transfer_params=None if extra is None else extra.get("kv_transfer_params"),
                num_prompt_tokens=len(ids),
                num_computed_tokens=len(ids) + 3 - short,
            )
            delay, params_out = self.scheduler.request_finished_all_groups(request, (blocks,))
            if delay:
                self.held[request_id] = blocks
            else:
                self.free.extend(blocks)
            self.finished.add(request_id)
            outputs.append(
                Namespace(
                    request_id=request_id,
                    prompt_token_ids=ids,
                    kv_transfer_params=params_out,
                    finished=True,
                    outputs=[Namespace(token_ids=[1, 2, 3])],
                )
            )
        return outputs

    def step(self) -> None:
        finished, self.finished = self.finished, set()
        sending, receiving = self.worker.get_finished(finished)
        assert receiving is None
        for request_id in sending or ():
            self.free.extend(self.held.pop(request_id))


def _fused(model: Any) -> dict[str, torch.Tensor]:
    named = dict(model.named_parameters())
    for i in range(model.config.num_hidden_layers):
        base = f"model.layers.{i}"
        named[f"{base}.self_attn.qkv_proj.weight"] = torch.cat(
            [named.pop(f"{base}.self_attn.{part}_proj.weight") for part in ("q", "k", "v")]
        )
        named[f"{base}.mlp.gate_up_proj.weight"] = torch.cat(
            [named.pop(f"{base}.mlp.{part}_proj.weight") for part in ("gate", "up")]
        )
    return named


def _setup(monkeypatch: Any, pin: str, *, prefix_caching: bool = False) -> tuple[Any, Engine]:
    base_module = Namespace(
        KVConnectorBase_V1=type("Base", (), {"__init__": lambda self, *args: None}),
        SupportsHMA=type("HMA", (), {}),
        KVConnectorMetadata=object,
    )
    real_import = connector.importlib.import_module
    fakes = {
        "vllm.envs": Namespace(VLLM_ENABLE_V1_MULTIPROCESSING=False),
        "vllm": Namespace(SamplingParams=SamplingParams),
        "vllm.distributed.kv_transfer.kv_connector.v1.base": base_module,
    }
    monkeypatch.setattr(
        connector.importlib,
        "import_module",
        lambda name, *args: fakes[name] if name in fakes else real_import(name, *args),
    )
    monkeypatch.setattr(connector, "version", lambda name: pin)
    for name in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_ATTENTION_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    unstable = pin == "0.26.0"
    args = rclc.vllm.engine_args(
        allow_unstable=unstable, prefix_caching=prefix_caching, max_model_len=512
    )
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert (os.environ.get("VLLM_ATTENTION_BACKEND") == "FLASH_ATTN") is not unstable
    assert args["enable_prompt_embeds"] and args["max_model_len"] == 512
    assert args.get("attention_backend") == ("FLASH_ATTN" if unstable else None)
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model = Qwen3ForCausalLM(tiny_config("sdpa")).eval()
    transfer = Namespace(**args["kv_transfer_config"], engine_id=f"engine-{pin}-{prefix_caching}")
    config = Namespace(
        model_config=Namespace(
            hf_config=model.config, max_model_len=512, enable_prompt_embeds=True, quantization=None
        ),
        parallel_config=Namespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=Namespace(enable_prefix_caching=prefix_caching, cache_dtype="auto"),
        kv_transfer_config=transfer,
    )
    names = [f"model.layers.{i}.self_attn.attn" for i in range(model.config.num_hidden_layers)]
    engine = Engine(model, pin, config, names)
    named = _fused(model)
    resident = Namespace(named_parameters=lambda: named.items())
    worker = Namespace(worker=Namespace(model_runner=Namespace(model=resident)))
    llm = Namespace(
        llm_engine=Namespace(
            vllm_config=config,
            engine_core=Namespace(
                engine_core=Namespace(model_executor=Namespace(driver_worker=worker))
            ),
            has_unfinished_requests=lambda: engine.unfinished,
        ),
        get_tokenizer=lambda: None,
    )
    return llm, engine


@pytest.mark.filterwarnings("ignore:vLLM 0.26.0")
@pytest.mark.parametrize("pin", PINS)
def test_marked_request_is_read_in_place_and_selects_like_dense_state(
    monkeypatch: Any, pin: str
) -> None:
    llm, engine = _setup(monkeypatch, pin)
    unstable = pin == "0.26.0"
    ids = list(range(30, 30 + 53))
    params = rclc.vllm.capture_params(max_tokens=3)
    marker = rclc.vllm.capture_id(params)
    assert params.extra_args["kv_transfer_params"] == {"rclc_capture": marker}
    (output,) = engine.generate([ids], [params])
    assert output.kv_transfer_params == {"rclc_capture": marker, "rclc_pinned": True}
    held = engine.held[output.request_id]
    engine.unfinished = True
    sender = rclc.vllm.sender(llm, output, allow_unstable=unstable)
    past = sender.past_key_values
    assert isinstance(past, PagedKV) and past.get_seq_length() == len(ids) and len(past) == 2
    with pytest.raises(RuntimeError, match="already held"):
        rclc.vllm.sender(llm, marker, ids, allow_unstable=unstable)
    engine.generate([list(range(100, 140))] * 3, [SamplingParams()] * 3)
    pages = engine.worker._layers
    spec = ExtractSpec(marker, len(ids), tuple(held))
    dense = extract_dense_kv(pages, spec)
    with torch.inference_mode():
        reference = engine.model.model(input_ids=torch.tensor([ids]), use_cache=True)
    for layer, record, (keys, values) in zip(
        past.layers, dense.layers, cache_kv(reference.past_key_values), strict=True
    ):
        for lazy, copied, expected in (
            (layer.keys, record.keys, keys),
            (layer.values, record.values, values),
        ):
            assert torch.equal(lazy, copied) and torch.equal(lazy, expected)
    cache = DynamicCache()
    for index, record in enumerate(dense.layers):
        cache.update(record.keys, record.values, index)
    baseline = rclc.SenderState(
        sender.model, cache, sender.input_embeds, token_ids=sender.token_ids
    )
    request = torch.tensor([[20, 21, 22, 23]])
    for span in (1, 4, 16):
        for budget in (2, len(ids) // 4, len(ids) // 2):
            found = {
                backend: cacheback(sender, request, budget, span_size=span, backend=backend)
                for backend in ("fast", "reference")
            }
            expected = cacheback(baseline, request, budget, span_size=span, backend="reference")
            assert found["fast"] == found["reference"] == expected
    inbox: list[Any] = []
    rclc.transfer_sync(sender, inbox.append, request, budget=8)
    assert inbox[0].messages[0].positions == 8 and engine.unfinished
    private = copy.deepcopy(past)
    assert isinstance(private, DynamicCache) and private.get_seq_length() == len(ids)
    engine.step()
    assert engine.held == {output.request_id: held}
    rclc.vllm.release(sender)
    assert past.released and engine.held == {output.request_id: held}
    engine.step()
    assert output.request_id not in engine.held and set(held) <= set(engine.free)
    with pytest.raises(ValueError, match="released"):
        cache_kv(past)
    past.release()
    for actual, expected in zip(cache_kv(private), cache_kv(cache), strict=True):
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.filterwarnings("ignore:vLLM 0.26.0")
@pytest.mark.parametrize("pin", PINS)
def test_pin_lifetimes_conflicts_and_legacy_rules(monkeypatch: Any, pin: str) -> None:
    llm, engine = _setup(monkeypatch, pin)
    unstable = pin == "0.26.0"
    captures = engine_captures(llm.llm_engine.vllm_config.kv_transfer_config.engine_id)
    ids = list(range(5, 40))
    (output,) = engine.generate([ids], [rclc.vllm.capture_params()])
    sender = rclc.vllm.sender(llm, output, allow_unstable=unstable)
    del sender
    gc.collect()
    engine.step()
    assert not engine.held and captures.counts() == {"pinned": 0, "held": 0, "releasable": 0}
    shared = rclc.vllm.capture_params(SamplingParams(max_tokens=2), capture_id="twice")
    _, second = engine.generate([ids, ids[:-3]], [shared, shared.clone()])
    assert second.kv_transfer_params["rclc_pinned"] is False
    with pytest.raises(ValueError, match="more than one request"):
        rclc.vllm.sender(llm, "twice", ids, allow_unstable=unstable)
    engine.step()
    assert not engine.held
    rclc.vllm.discard_capture("twice")
    (aborted,) = engine.generate([ids], [rclc.vllm.capture_params()], short=10)
    with pytest.raises(RuntimeError, match="not pinned"):
        rclc.vllm.sender(llm, aborted, allow_unstable=unstable)
    (unused,) = engine.generate([ids], [rclc.vllm.capture_params()])
    with pytest.raises(ValueError, match="length"):
        rclc.vllm.sender(llm, unused, ids[:-1], allow_unstable=unstable)
    engine.step()
    assert not engine.held, "a failed claim must release its pin"
    (held,) = engine.generate([ids], [rclc.vllm.capture_params()])
    state = rclc.vllm.sender(llm, held, allow_unstable=unstable)
    with captures._lock:
        rclc.vllm.release(state)
    (unused,) = engine.generate([ids], [rclc.vllm.capture_params()])
    rclc.vllm.discard_capture(rclc.vllm.capture_id(unused))
    engine.step()
    assert not engine.held
    with pytest.raises(ValueError, match="n=1"):
        rclc.vllm.capture_params(n=2)
    with pytest.raises(ValueError, match="engine_args sets"):
        rclc.vllm.engine_args(allow_unstable=unstable, enable_prefix_caching=True)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with pytest.raises(ValueError, match="MULTIPROCESSING=0"):
        rclc.vllm.engine_args(allow_unstable=unstable)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    (marked,) = engine.generate([ids], [rclc.vllm.capture_params()])
    engine.unfinished = True
    agent = rclc.bind(
        llm,
        backend="vllm",
        prompt=torch.tensor([ids]),
        request_id=rclc.vllm.capture_id(marked),
        allow_unstable=unstable,
    )
    state = agent.sender_state()
    assert isinstance(state.past_key_values, PagedKV) and torch.equal(
        state.token_ids, torch.tensor(ids)
    )
    with pytest.raises(RuntimeError, match="idle"):
        rclc.vllm.prefill_state(llm, state.model, None, torch.tensor(ids))
    engine.unfinished = False
    del agent, state
    gc.collect()
    engine.step()
    assert not engine.held


@pytest.mark.filterwarnings("ignore:vLLM 0.26.0")
@pytest.mark.parametrize("pin", PINS)
def test_prefix_caching_is_zero_copy_only_and_checked_on_the_default_pin(
    monkeypatch: Any, pin: str
) -> None:
    if pin == "0.26.0":
        monkeypatch.setattr(connector, "version", lambda name: pin)
        with pytest.raises(ValueError, match=r"0\.11\.1 only"):
            rclc.vllm.engine_args(allow_unstable=True, prefix_caching=True)
        return
    llm, engine = _setup(monkeypatch, pin, prefix_caching=True)
    assert engine.scheduler.build_connector_meta(Namespace()).specs == []
    ids = list(range(60, 97))
    (output,) = engine.generate([ids], [rclc.vllm.capture_params()])
    sender = rclc.vllm.sender(llm, output)
    assert sender.past_key_values.get_seq_length() == len(ids)
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        rclc.vllm.prefill_state(llm, sender.model, None, torch.tensor(ids))
    llm.llm_engine.vllm_config.kv_transfer_config.kv_connector_extra_config = {}
    with pytest.raises(ValueError, match="prefix_caching"):
        rclc.vllm.binding_model(llm, None, None, False)
    rclc.vllm.release(sender)
    engine.step()
    assert not engine.held


def test_reused_capture_id_keeps_claimed_views_and_registries_die_with_engines() -> None:
    import gc

    from rclc.capture import pinned

    captures = pinned.EngineCaptures()
    assert captures.finish("first", "shared", 4, 4, (1,))
    held = captures.claim("shared")
    assert not captures.finish("second", "shared", 4, 4, (2,))
    assert captures.finished(["first"]) == set()
    with pytest.raises(ValueError, match="more than one request"):
        captures.claim("shared")
    captures.release(held)
    assert captures.finished(["first"]) == {"first"}

    key = "rclc-test-weak-engine"
    registry = pinned.engine_captures(key)
    assert pinned.engine_captures(key) is registry
    del registry
    gc.collect()
    assert key not in pinned._ENGINES


def test_vllm_plugin_registers_the_connector_name_once(monkeypatch: Any) -> None:
    import sys
    import types
    from pathlib import Path
    from typing import ClassVar

    from rclc.capture import plugin

    class Factory:
        _registry: ClassVar[dict[str, Any]] = {}

        @classmethod
        def register_connector(cls, name: str, module_path: str, class_name: str) -> None:
            if name in cls._registry:
                raise ValueError(f"Connector '{name}' is already registered.")
            cls._registry[name] = (module_path, class_name)

    module = types.ModuleType(plugin.FACTORY)
    module.KVConnectorFactory = Factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, plugin.FACTORY, module)
    plugin.register()
    plugin.register()
    assert Factory._registry == {plugin.CONNECTOR: ("rclc.capture.connector", plugin.CONNECTOR)}
    monkeypatch.delitem(sys.modules, plugin.FACTORY)
    monkeypatch.setitem(sys.modules, "vllm", None)
    plugin.register()
    project = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert (
        '[project.entry-points."vllm.general_plugins"]\nrclc = "rclc.capture.plugin:register"'
        in (project)
    )
