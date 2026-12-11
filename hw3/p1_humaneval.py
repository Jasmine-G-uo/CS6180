"""Problem 1: all 164 HumanEval problems, one request at a time, temperature 0."""
import json
import sys
import time

from human_eval.data import read_problems, write_jsonl

from common import build_messages, chat, extract_code, to_completion

out_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
problems = read_problems()
samples, raw = [], []
t_start = time.time()
for i, (task_id, p) in enumerate(problems.items()):
    r = chat(build_messages(p["prompt"]), temperature=0.0, max_tokens=1024)
    text = r["choices"][0]["message"]["content"]
    code, how = extract_code(text, p["entry_point"])
    samples.append({"task_id": task_id, "completion": to_completion(code)})
    raw.append({"task_id": task_id, "response": text, "extraction": how,
                "finish_reason": r["choices"][0]["finish_reason"],
                "completion_tokens": r["usage"]["completion_tokens"],
                "prompt_tokens": r["usage"]["prompt_tokens"],
                "latency_s": r["_latency_s"]})
    print(f"{i+1}/164 {task_id} {how} {r['usage']['completion_tokens']} tok "
          f"{r['_latency_s']:.1f}s", flush=True)
wall = time.time() - t_start
write_jsonl(f"{out_dir}/p1_t0_samples.jsonl", samples)
write_jsonl(f"{out_dir}/p1_t0_raw.jsonl", raw)
json.dump({"wall_s": wall, "n": len(samples)}, open(f"{out_dir}/p1_timing.json", "w"))
print(f"done in {wall:.0f}s")
