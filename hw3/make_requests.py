"""Write the fixed request bodies used by the efficiency benchmarks (problems 3-5)."""
import json
import os

from human_eval.data import read_problems

from common import MODEL, build_messages

os.makedirs("reqs", exist_ok=True)

# Problem 3: the request from section 2 of the handout, temperature 0, max_tokens 512.
p3 = {"model": MODEL,
      "messages": [{"role": "user", "content": "Write a python function to check for palindromes."}],
      "temperature": 0.0, "max_tokens": 512}
json.dump(p3, open("reqs/p3.json", "w"))

# Problems 4-5: the first 48 HumanEval prompts, same chat format as problem 1,
# temperature 0, max_tokens 512. The same files are used for every server config.
for i, p in enumerate(list(read_problems().values())[:48]):
    body = {"model": MODEL, "messages": build_messages(p["prompt"]),
            "temperature": 0.0, "max_tokens": 512}
    json.dump(body, open(f"reqs/p4_{i:02d}.json", "w"))
print("wrote reqs/")

# Problem 5: the same request bodies with repetition_penalty=1.0. The model's
# generation_config.json sets repetition_penalty=1.05, which vllm applies as a
# default, and vllm turns speculative decoding off for any request with a
# repetition penalty. Baseline and every technique in problem 5 use these files.
os.makedirs("reqs_rp1", exist_ok=True)
for f in sorted(os.listdir("reqs")):
    body = json.load(open(f"reqs/{f}"))
    body["repetition_penalty"] = 1.0
    json.dump(body, open(f"reqs_rp1/{f}", "w"))
print("wrote reqs_rp1/")
