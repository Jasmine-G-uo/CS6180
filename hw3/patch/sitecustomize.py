"""Put on PYTHONPATH of the vllm server only (see run_job.sh).

On the V100, vllm 0.11 uses its FlexAttention backend, which wraps
flex_attention in torch.compile(fullgraph=True). Every new query shape
(decode = 1 token, prefill chunks of other lengths) triggers a recompile, and
torch's default limit of 8 recompiles raises FailOnRecompileLimitHit, which
kills the engine after about an hour of mixed traffic. Raising the limit only
allows more compiled variants; it does not change any computation."""
import sys

try:
    import torch._dynamo.config as cfg
    cfg.recompile_limit = 64
    cfg.accumulated_recompile_limit = 4096
    print(f"[patch] torch._dynamo recompile_limit={cfg.recompile_limit}", file=sys.stderr)
except Exception as e:  # never stop the interpreter from starting
    print(f"[patch] could not set recompile limit: {e}", file=sys.stderr)
