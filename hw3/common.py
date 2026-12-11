"""Shared helpers: chat request to the local vLLM server and code extraction."""
import json
import os
import re
import time
import urllib.request

PORT = os.environ.get("PORT", "8000")
URL = f"http://localhost:{PORT}/v1/chat/completions"
MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
SYSTEM = "You are a precise coding assistant."

# The cluster sets http_proxy, so bypass it for localhost.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def build_messages(prompt):
    user = ("Complete the following Python function. "
            "Return the complete function in one Python code block.\n\n"
            "```python\n" + prompt + "```")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def chat(messages, temperature=0.0, max_tokens=1024, retries=3):
    body = json.dumps({"model": MODEL, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            with OPENER.open(req, timeout=600) as r:
                out = json.loads(r.read())
            out["_latency_s"] = time.time() - t0
            return out
        except Exception:  # retry on transient errors
            if attempt == retries - 1:
                raise
            time.sleep(5)


FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def extract_code(text, entry_point):
    """Extraction rule used for every sample:
    1. take the first fenced code block that contains `def <entry_point>`;
    2. otherwise the first fenced code block;
    3. otherwise, if a block was opened but never closed (cut off by max_tokens),
       everything after the opening fence;
    4. otherwise the whole response.
    The code is appended to the prompt at column 0 (a full redefinition of the function)."""
    blocks = [m.group(2) for m in FENCE.finditer(text)]
    for b in blocks:
        if re.search(r"^\s*def\s+" + re.escape(entry_point) + r"\s*\(", b, re.M):
            return b, "block_with_def"
    if blocks:
        return blocks[0], "first_block"
    m = re.search(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n", text)
    if m:
        return text[m.end():], "unclosed_block"
    return text, "raw_text"


def to_completion(code):
    return "\n" + code.rstrip() + "\n"
