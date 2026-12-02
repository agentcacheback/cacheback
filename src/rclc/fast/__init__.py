"""Lock-free CacheBack fast path: read-only request forward, batched folds and device spans.

The fast path never copies the sender cache, never swaps the process-wide attention
implementation and returns position-exact selections against the reference selector.
"""
