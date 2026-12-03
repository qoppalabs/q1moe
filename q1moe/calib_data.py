"""Diverse 32-sample ChatML calibration set for generalizable QAT and teacher distillation."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

DEFAULT_CALIB_CONVERSATIONS: List[List[Dict[str, str]]] = [
    [
        {"role": "user", "content": "Explain why Mixture-of-Experts models improve inference efficiency."},
        {"role": "assistant", "content": "Mixture-of-Experts models route each token to a small subset of feed-forward experts rather than activating all parameters. This keeps per-token FLOPs low while preserving large total model capacity."},
    ],
    [
        {"role": "user", "content": "Write a concise Python function for binary search on a sorted list."},
        {"role": "assistant", "content": "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"},
    ],
    [
        {"role": "user", "content": "What is the difference between RAM and CPU cache?"},
        {"role": "assistant", "content": "CPU cache (L1, L2, L3) is tiny, ultra-fast SRAM located directly on the processor die, whereas RAM is much larger DRAM connected over the memory bus with higher latency."},
    ],
    [
        {"role": "user", "content": "Solve step by step: A train travels 180 km in 2.5 hours. What is its average speed?"},
        {"role": "assistant", "content": "Average speed equals total distance divided by total time: 180 km / 2.5 hours = 72 km/h."},
    ],
    [
        {"role": "user", "content": "List three benefits of unit testing in software engineering."},
        {"role": "assistant", "content": "- Catches regressions immediately when refactoring.\n- Documents expected function behavior and edge cases.\n- Encourages modular, decoupled code design."},
    ],
    [
        {"role": "user", "content": "Return a JSON object with keys 'language', 'year', and 'creator' for Python."},
        {"role": "assistant", "content": "{\"language\": \"Python\", \"year\": 1991, \"creator\": \"Guido van Rossum\"}"},
    ],
    [
        {"role": "user", "content": "Briefly explain what an orthogonal Walsh-Hadamard transform does to weight outliers."},
        {"role": "assistant", "content": "A blockwise Walsh-Hadamard transform spreads energy from large coordinate outliers evenly across all elements in the block, making low-bit ternary quantization much more accurate."},
    ],
    [
        {"role": "user", "content": "Why is the sky blue during a clear afternoon?"},
        {"role": "assistant", "content": "Sunlight scatters off nitrogen and oxygen molecules in Earth's atmosphere. Because shorter blue wavelengths undergo stronger Rayleigh scattering than longer red wavelengths, the daytime sky appears blue."},
    ],
    [
        {"role": "user", "content": "Write a C++17 snippet to compute dot product of two float vectors."},
        {"role": "assistant", "content": "```cpp\n#include <vector>\nfloat dot(const std::vector<float>& a, const std::vector<float>& b) {\n    float acc = 0.0f;\n    for (size_t i = 0; i < a.size(); ++i) acc += a[i] * b[i];\n    return acc;\n}\n```"},
    ],
    [
        {"role": "user", "content": "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?"},
        {"role": "assistant", "content": "Yes. By transitivity of set inclusion, if bloops are a subset of razzies and razzies are a subset of lazzies, then all bloops must be lazzies."},
    ],
    [
        {"role": "user", "content": "Summarize the causes of the Industrial Revolution in two sentences."},
        {"role": "assistant", "content": "The Industrial Revolution was driven by agricultural productivity gains, abundant coal and iron resources, and new steam-powered machinery in 18th-century Britain. Expanding trade networks and capital markets further accelerated factory production and urbanization."},
    ],
    [
        {"role": "user", "content": "What HTTP status codes indicate client errors vs server errors?"},
        {"role": "assistant", "content": "4xx status codes (such as 400 Bad Request, 401 Unauthorized, and 404 Not Found) indicate client errors, while 5xx codes (such as 500 Internal Server Error and 503 Service Unavailable) indicate server errors."},
    ],
    [
        {"role": "user", "content": "Convert 42 decimal to binary and hexadecimal."},
        {"role": "assistant", "content": "42 in binary is 101010 (32 + 8 + 2), and in hexadecimal it is 0x2A."},
    ],
    [
        {"role": "user", "content": "Give a two-bullet comparison between TCP and UDP."},
        {"role": "assistant", "content": "- TCP provides reliable, ordered, connection-oriented delivery with congestion control.\n- UDP is connectionless and lightweight with minimal overhead, ideal for real-time audio, video, or DNS."},
    ],
    [
        {"role": "user", "content": "How does a hash table achieve O(1) average lookup time?"},
        {"role": "assistant", "content": "A hash function maps each key directly to a bucket index in an underlying array, allowing constant-time direct addressing when load factor is bounded and collisions are well-distributed."},
    ],
    [
        {"role": "user", "content": "What is the role of mitochondria in eukaryotic cells?"},
        {"role": "assistant", "content": "Mitochondria generate most of a cell's chemical energy in the form of ATP via oxidative phosphorylation, and also participate in metabolic signaling and apoptosis."},
    ],
    [
        {"role": "user", "content": "Write a SQL query to find the top 5 highest-paid employees from an 'employees' table."},
        {"role": "assistant", "content": "```sql\nSELECT name, salary FROM employees ORDER BY salary DESC LIMIT 5;\n```"},
    ],
    [
        {"role": "user", "content": "Explain gradient checkpointing in PyTorch."},
        {"role": "assistant", "content": "Gradient checkpointing reduces GPU activation memory during training by discarding intermediate activations during the forward pass and recomputing them on demand during backpropagation."},
    ],
    [
        {"role": "user", "content": "A rectangle has perimeter 34 cm and width 7 cm. What is its area?"},
        {"role": "assistant", "content": "With perimeter 2*(L + 7) = 34, the length L is 10 cm. The area is 10 * 7 = 70 square cm."},
    ],
    [
        {"role": "user", "content": "Explain the difference between a process and a thread."},
        {"role": "assistant", "content": "A process has its own isolated virtual address space and system resources, whereas threads inside the same process share memory and file descriptors while maintaining separate execution stacks and registers."},
    ],
    [
        {"role": "user", "content": "Translate 'Good morning, how can I help you today?' to Spanish."},
        {"role": "assistant", "content": "Buenos dias, en que puedo ayudarte hoy?"},
    ],
    [
        {"role": "user", "content": "What does 'git rebase' do compared to 'git merge'?"},
        {"role": "assistant", "content": "git merge joins two branch histories with a merge commit, preserving exact branching topology, while git rebase replays commits onto a new base commit to create a linear history."},
    ],
    [
        {"role": "user", "content": "Name three greenhouse gases and one primary source for each."},
        {"role": "assistant", "content": "- Carbon dioxide (CO2): fossil fuel combustion.\n- Methane (CH4): livestock agriculture and natural gas leaks.\n- Nitrous oxide (N2O): agricultural fertilizers."},
    ],
    [
        {"role": "user", "content": "How do you prevent SQL injection in Python?"},
        {"role": "assistant", "content": "Always use parameterized queries (prepared statements) with placeholders instead of string formatting or concatenation when passing user inputs to SQL execution."},
    ],
    [
        {"role": "user", "content": "What is the derivative of f(x) = 3x^4 - 5x + 7?"},
        {"role": "assistant", "content": "Using the power rule, f'(x) = 12x^3 - 5."},
    ],
    [
        {"role": "user", "content": "Write a bash one-liner to count lines in all Python files recursively."},
        {"role": "assistant", "content": "```bash\nfind . -name '*.py' -print0 | xargs -0 wc -l\n```"},
    ],
    [
        {"role": "user", "content": "Explain softmax temperature in one concise paragraph."},
        {"role": "assistant", "content": "Softmax temperature divides logits by a positive scalar T before exponentiation. Lower T (< 1) sharpens the probability distribution toward the highest logit, while higher T (> 1) flattens it, increasing entropy and diversity."},
    ],
    [
        {"role": "user", "content": "Provide a JSON array of three prime numbers greater than 10."},
        {"role": "assistant", "content": "[11, 13, 17]"},
    ],
    [
        {"role": "user", "content": "Why do airplanes fly higher at cruising altitude?"},
        {"role": "assistant", "content": "Air density is much lower at 30,000-40,000 feet, which substantially reduces aerodynamic drag and lets jet engines operate more fuel-efficiently above most weather."},
    ],
    [
        {"role": "user", "content": "What is the time complexity of mergesort in worst, average, and best cases?"},
        {"role": "assistant", "content": "Mergesort runs in O(n log n) time across worst, average, and best cases because it always splits the array in half and performs linear-time merging."},
    ],
    [
        {"role": "user", "content": "Give one quick tip for writing readable Python code."},
        {"role": "assistant", "content": "Prefer small single-purpose functions with descriptive names, type hints, and early returns to keep nesting shallow."},
    ],
    [
        {"role": "user", "content": "Say hello and confirm you are ready."},
        {"role": "assistant", "content": "Hello! I am ready to help with your questions."},
    ],
]


# Held-out prompts for Auto-Feedback generation checks: not in the calibration set above.
HELDOUT_EVAL_PROMPTS: List[str] = [
    "List five countries in South America with their capitals.",
    "Write a haiku about autumn rain.",
    "Explain what a hash table is to a beginner in two sentences.",
    "Give two advantages and two disadvantages of remote work.",
    "Describe the water cycle in three short steps.",
    "Translate 'Good morning, how are you?' into Spanish and French.",
]


def load_chat_jsonl(path: str | Path) -> List[List[Dict[str, str]]]:
    """Read conversations from JSONL: one `{"messages": [{"role": ..., "content": ...}, ...]}` per line."""
    convs: List[List[Dict[str, str]]] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get("messages") if isinstance(row, dict) else row
        if not isinstance(msgs, list) or not msgs or not all(
            isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str) for m in msgs
        ):
            raise ValueError(f'{path}:{line_no}: expected {{"messages": [{{"role": str, "content": str}}, ...]}}')
        if msgs[-1]["role"] != "assistant":
            # Distillation learns from the teacher's logits on the reply; without one there is nothing to match.
            raise ValueError(f"{path}:{line_no}: conversation must end with an assistant message")
        convs.append([{"role": m["role"], "content": m["content"]} for m in msgs])
    return convs


def build_chatml_calibration_batches(
    model_id: str,
    batch_size: int = 2,
    seq_len: int = 128,
    max_samples: Optional[int] = None,
    extra_conversations: Optional[List[List[Dict[str, str]]]] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Format and tokenize the built-in set plus any extra conversations with the model's chat template."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    extra = list(extra_conversations or [])
    convs = DEFAULT_CALIB_CONVERSATIONS + extra
    if max_samples is not None:
        # User-supplied conversations first; the built-in set only fills what is left.
        convs = (extra + DEFAULT_CALIB_CONVERSATIONS)[:max_samples]
    texts: List[str] = []
    for conv in convs:
        if getattr(tokenizer, "chat_template", None):
            texts.append(tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False))
        else:
            texts.append("\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in conv))

    n_long = sum(len(x) > seq_len for x in tokenizer(texts)["input_ids"])
    if n_long:
        warnings.warn(
            f"{n_long}/{len(texts)} calibration conversations exceed seq_len={seq_len} tokens and are cut from "
            "the end (assistant reply first); raise retro_train.seq_len to keep them whole.",
            stacklevel=2,
        )

    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=seq_len,
    )
    ids = encoded["input_ids"]
    masks = encoded["attention_mask"]
    id_batches = [ids[i : i + batch_size] for i in range(0, ids.shape[0], batch_size)]
    mask_batches = [masks[i : i + batch_size] for i in range(0, masks.shape[0], batch_size)]
    return id_batches, mask_batches
