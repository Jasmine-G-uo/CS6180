"""Problem 2: first 50 HumanEval problems at T = 0.0, 0.2, 0.5, 0.8.
T = 0: one sample per problem. T > 0: n = 5 independent requests per problem.
Requests are sent with 16 client threads (16 requests in flight)."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from human_eval.data import read_problems, write_jsonl

from common import build_messages, chat, extract_code, to_completion

out_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
subset = list(read_problems().values())[:50]
write_jsonl(f"{out_dir}/subset50.jsonl", subset)

N = 5
timing = {}
for T in [0.0, 0.2, 0.5, 0.8]:
    n = 1 if T == 0.0 else N
    jobs = [(p, j) for p in subset for j in range(n)]

    def run(job):
        p, j = job
        r = chat(build_messages(p["prompt"]), temperature=T, max_tokens=1024)
        text = r["choices"][0]["message"]["content"]
        code, how = extract_code(text, p["entry_point"])
        return p, j, text, code, how, r

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(run, jobs))
    timing[str(T)] = time.time() - t0
    samples = [{"task_id": p["task_id"], "completion": to_completion(code)}
               for p, j, text, code, how, r in results]
    raw = [{"task_id": p["task_id"], "sample": j, "response": text, "extraction": how,
            "finish_reason": r["choices"][0]["finish_reason"],
            "completion_tokens": r["usage"]["completion_tokens"]}
           for p, j, text, code, how, r in results]
    write_jsonl(f"{out_dir}/p2_t{T}_samples.jsonl", samples)
    write_jsonl(f"{out_dir}/p2_t{T}_raw.jsonl", raw)
    print(f"T={T}: {len(jobs)} generations in {timing[str(T)]:.0f}s", flush=True)
json.dump(timing, open(f"{out_dir}/p2_timing.json", "w"))
