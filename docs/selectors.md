# Selectors

`transfer` accepts a selector callable and defaults to CacheBack. Budgeting,
payload encoding and delivery stay in transport; the selector chooses positions.
The public type alias is `rclc.selectors.Selector`.

## Built-in selectors

| Selector | Scores | Options |
| --- | --- | --- |
| `cacheback` (default) | Request attention with the support correction | `span_size=16` |
| `qsnap` | Mean request attention per position (CacheBack without the correction) | `span_size=16` |
| `chunkkv` | ChunkKV: the sender's last rows attend to earlier ones; request-agnostic | `chunk_size=16`, `window_size=32`, `kernel_size=5` |

```python
from functools import partial

from rclc import transfer
from rclc.selectors import chunkkv, qsnap

await transfer(senders, receivers, requests, selector=qsnap)
await transfer(senders, receivers, requests, selector=partial(chunkkv, window_size=64))
```

All three run one attention capture over a private cache copy, leaving the
sender intact; on Hugging Face models load the sender with `sdpa` or `eager`
attention, because FlashAttention backends are not supported during capture.
They score global layers only, keep the first position and
[latent tail](api.md#relative-and-bounded-budgets), and fill the budget with
whole spans. CacheBack and QSnap need the sender state plus request to fit the
model's context limit. ChunkKV averages scores within `chunk_size` chunks,
always keeps its observation window and needs a sender longer than
`window_size`. QSnap and ChunkKV match eager-attention references in the CPU
suite; they carry no GPU validation or quality claim here. The paper's measured
baselines stay on `paper`.

## Custom selection

```python
import torch
from rclc import SenderState, transfer

def recent(sender: SenderState, request_ids: torch.Tensor, budget: int) -> list[int]:
    """Keep the most recent positions within the resolved budget."""
    length = sender.input_embeds.shape[0]
    return list(range(length - budget, length))

await transfer(senders, receivers, requests, selector=recent)
```

The function receives one validated sender, its request IDs shaped `[1, tokens]`
on the sender device, and a positive position budget no larger than its state.
Return a sequence of Python integers or a one-dimensional int32/int64 tensor.
Transport rejects empty, duplicate, noninteger, out-of-range or over-budget
selections, then orders the positions by their original source index.

Custom selectors can return fewer positions and define their own retention
rules; `recent` above does not reserve the first position. RCLC does not run
CacheBack or disable gradients around a custom selector. The callable must leave
the sender's model, cache and input rows unchanged. Exceptions propagate before
any delivery; selection is reused across receivers of the same request.

To compare a method with CacheBack, see [Contributing](../CONTRIBUTING.md).

## Package layout

```text
src/rclc/
|-- __init__.py           # Public API
|-- __main__.py           # `python -m rclc doctor`
|-- transport.py          # Routing, budgets, validation and delivery
|-- message.py            # Payload representations
|-- selection.py          # Opt-in selection records and HTML view
|-- latent.py             # Built-in continuous rollout
|-- reasoning.py          # Callable reasoning and output validation
|-- checkpoint.py         # Safetensors state snapshots
|-- diagnostics.py        # Setup checks behind `rclc.check`
|-- hf.py                 # Hugging Face bindings and Agent
|-- vllm.py               # Existing-agent state adapter
|-- ops.py                # Engine-agnostic support folds, scoring and span selection
|-- _async.py             # Cancellation-safe worker calls
|-- _cache.py             # Cache copying and decoder access
|-- selectors/
|   |-- __init__.py       # Selector type and built-in selectors
|   |-- cacheback.py      # cacheback, cacheback_scores, support_score
|   |-- qsnap.py          # qsnap, qsnap_scores
|   |-- chunkkv.py        # chunkkv, chunkkv_scores
|   |-- fixed_spans.py    # Span schedule and shared protection rules
|   |-- _capture.py       # Private attention capture over a cache copy
|   `-- _support.py       # Request attention statistics for CacheBack and QSnap
|-- fast/                 # Lock-free CacheBack fast path (default for dense Qwen3)
|   |-- runner.py         # Request forward over the read-only sender cache
|   |-- fold.py           # Per-request support statistics, layer by layer
|   |-- triton_fold.py    # Opt-in fused Triton fold, dense and paged (unvalidated on GPU)
|   |-- paged.py          # Key views over the two vLLM page layouts
|   |-- spans.py          # Device span selection without host syncs
|   `-- select.py         # cacheback_many and backend support checks
`-- capture/              # vLLM pages, connector and weight views
```

## CacheBack default

CacheBack uses the paper's `support-p2-a2` setting, with order `p = 2` and dose
`alpha = 2`. Attention from the request supplies three quantities:

- `votes`: attention mass averaged over request rows and query heads, summed
  over layers, and max-pooled with a seven-position kernel.
- `energy`: attention averaged across request rows before pooling and squaring,
  with grouped-query heads averaged within each KV head.
- `row_energy`: attention pooled and squared separately for each request row,
  then averaged, retaining evidence important to individual request tokens.

`support_score` multiplies `votes` by `(row_energy / energy) ** 2`. The ratio is
computed in float32; positions with both energies zero receive a neutral
correction of one. The public adapter supports dense Qwen3. Other model families
remain in the replication snapshot. The capture keeps the arithmetic of the
validated implementation, so CacheBack scores are bit-identical to it.

## Fast path

`cacheback` takes `backend="auto"` (default), `"fast"` or `"reference"`. Auto uses the fast
path for dense Qwen3 senders and the reference capture otherwise; `"fast"` raises for other
models. The fast path runs the request through the sender's decoder layers with the same
Transformers operations, but reads the sender cache in place: it never deep-copies the cache,
never swaps the process-wide attention implementation and takes no lock. Span selection runs on
the sender device with static shapes and returns an int64 tensor.

The fast path is position-exact against the reference: on 132 real Qwen3-0.6B and Qwen3-4B
cache cases (bfloat16 and float32, including latent tails), it selects identical positions in
all 132 cases on both CPU and A100 CUDA. The reference keeps its bit-identical claim.

`rclc.fast.select.cacheback_many(sender, requests, budgets)` selects several requests for one
sender. Its `shared_forward=True` option is experimental: it batches all requests into one
forward, which is position-exact in float32 but not in bfloat16, because rounding depends on the
batch shape.

## Kernels and ops

`rclc.ops.support_scores(model, past, request_ids)` scores every cached position of a dense Qwen3
sender against one request. `past` may be any cache-shaped object, such as a Transformers cache
or the zero-copy `PagedKV` view over pinned vLLM pages; it is read one layer at a time and never
written or copied. Engines that hold their own rotated queries and keys, such as SGLang,
TensorRT-LLM or a custom server, can call the per-layer arithmetic directly:

```python
from rclc import ops

scores = ops.support_scores(model, past, request_ids)

votes, energy, row_energy = ops.support_fold_layer(query, keys, memory, scaling)
paged = ops.paged_support_fold_layer(
    query, key_pages, block_table, memory, request_keys, scaling, layout="packed"
)
scores = ops.support_score(votes_total / (heads * rows), energy_total, row_energy_total)
positions = ops.select_spans(scores, budget, span_size=16, latent_steps=0)
```

`query` is `[1, H, R, D]` and `keys` is `[1, KV, M + R, D]`: the `M` memory keys, then the
request's own keys, which the request rows see causally. Sum the three statistics over scored
layers before `support_score`, as `rclc.fast.fold.Moments` does. The paged fold reads memory keys
through a block table from `layout="legacy"` pages, `[2, blocks, block_size, kv_heads, head_dim]`,
or `layout="packed"` pages, `[blocks, kv_heads, block_size, 2 * head_dim]`, and takes the request
keys densely. `torch_paged_support_fold_layer` gathers the pages and runs the torch fold.

| Backend | Implementation | Status |
| --- | --- | --- |
| `"auto"` (default) | torch on every device, CUDA included | 0/132 mismatches on A100 |
| `"torch"` | `rclc.fast.fold.fold_layer` | Position-exact on CPU and A100 |
| `"triton"` | `rclc.fast.triton_fold`, dense and paged | Opt-in; 0/132 on A100 with `RCLC_SPLIT_KV=0` |

`SupportFold(backend=...)` takes the same names, and `RCLC_FOLD_BACKEND=triton` makes `"auto"`
choose Triton, which also switches `cacheback`'s fast path. Install Triton with the Linux-only
`kernels` extra, `pip install "rclc[kernels]"`; macOS has no Triton wheels.

The Triton fold never materializes `[H, R, M]` weights. Pass one (Split-K over memory and causal
request keys) stores each query row's softmax max and normalizer, and is skipped when Split-KV
attention supplies exact LSE directly (`RCLC_SPLIT_KV=1`). Pass two runs per KV head and memory
tile of 122 positions with a three-position halo, recomputes the logits, and reduces votes, row
sums and pooled row energy in registers; a torch epilogue sums the KV partials and computes energy.
Bfloat16 logits are rounded to nearest even after the dot and after scaling, fp32 dots use IEEE
precision, and FP fusion is off. On A100 CUDA, `RCLC_FOLD_BACKEND=triton RCLC_SPLIT_KV=0` passes
0/132 mismatches against the live reference (`max_abs = 2e-6`). Enabling `RCLC_SPLIT_KV=1` reads
dense and paged caches in place without copying, matching fp32 with 0 mismatches and swapping one
boundary span on 16/132 bfloat16 cases (matching GPU vs CPU `reference_drift` of 16/132).

On CPU the Triton fold runs in Triton's interpreter when `TRITON_INTERPRET=1` is set before
starting Python. See [development.md](development.md#gpu-validation) for the full A100 validation
summary and opt-in CUDA flags (`RCLC_SPLIT_KV`, `RCLC_COMPILE`, `RCLC_FAST_BATCH`).

## Span width and budget

CacheBack ranks fixed spans of `span_size=16` positions (W=16) by mean score.
For W=4:

```python
from functools import partial
from rclc.selectors import cacheback

await transfer(senders, receivers, requests, selector=partial(cacheback, span_size=4))
```

`span_size` must be a positive integer. It changes selection granularity, not
the `ratio` or `budget`. W=4 has CPU coverage; no GPU or quality claim is made.
The last span may contribute a partial window to fill the selected count
exactly, and selected rows keep their original order.

The API guide covers [budgets](api.md#relative-and-bounded-budgets),
[reasoning](api.md#reasoning) and [representations](api.md#representations).
The paper's forty-step reasoning configuration is a replication setting, not an
API default. Baseline selectors, KV transforms, capture-bank replay and
benchmark settings are on `paper`; see [the replication guide](replication.md).
