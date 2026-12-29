"""Bundled permissive general coding instruction replay bank preventing catastrophic forgetting."""

from __future__ import annotations

import random

GENERAL_CODING_REPLAY_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Write a Python function `binary_search(nums, target)` returning the index of `target` in a sorted list or `-1`.",
        "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    ),
    (
        "Implement an LRU cache in Python using `collections.OrderedDict` with O(1) `get` and `put`.",
        "```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity: int) -> None:\n        self.cap = capacity\n        self.od: OrderedDict[int, int] = OrderedDict()\n\n    def get(self, key: int) -> int:\n        if key not in self.od:\n            return -1\n        self.od.move_to_end(key)\n        return self.od[key]\n\n    def put(self, key: int, value: int) -> None:\n        if key in self.od:\n            self.od.move_to_end(key)\n        self.od[key] = value\n        if len(self.od) > self.cap:\n            self.od.popitem(last=False)\n```",
    ),
    (
        "Write a Rust function `first_word(s: &str) -> &str` returning the slice up to the first ASCII space.",
        "```rust\npub fn first_word(s: &str) -> &str {\n    match s.as_bytes().iter().position(|&b| b == b' ') {\n        Some(idx) => &s[..idx],\n        None => s,\n    }\n}\n```",
    ),
    (
        "Write a Python function `topological_sort(graph: dict[str, list[str]]) -> list[str]` that raises `ValueError` on cycles.",
        "```python\nfrom collections import deque\n\ndef topological_sort(graph: dict[str, list[str]]) -> list[str]:\n    indeg = {u: 0 for u in graph}\n    for u, nbrs in graph.items():\n        for v in nbrs:\n            indeg[v] = indeg.get(v, 0) + 1\n    q = deque([u for u, d in indeg.items() if d == 0])\n    order: list[str] = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in graph.get(u, ()):\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    if len(order) != len(indeg):\n        raise ValueError('Cycle detected')\n    return order\n```",
    ),
    (
        "Write a Rust generic function `dedup_preserve_order<T: Eq + std::hash::Hash + Clone>(items: &[T]) -> Vec<T>`.",
        "```rust\nuse std::collections::HashSet;\nuse std::hash::Hash;\n\npub fn dedup_preserve_order<T: Eq + Hash + Clone>(items: &[T]) -> Vec<T> {\n    let mut seen = HashSet::new();\n    let mut out = Vec::new();\n    for item in items {\n        if seen.insert(item.clone()) {\n            out.push(item.clone());\n        }\n    }\n    out\n}\n```",
    ),
    (
        "Implement `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` in Python.",
        "```python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not intervals:\n        return []\n    ordered = sorted(intervals)\n    merged = [ordered[0]]\n    for start, end in ordered[1:]:\n        prev_start, prev_end = merged[-1]\n        if start <= prev_end:\n            merged[-1] = (prev_start, max(prev_end, end))\n        else:\n            merged.append((start, end))\n    return merged\n```",
    ),
    (
        "Write a Python context manager `atomic_write(path)` that writes to a sibling temporary file and atomically replaces `path`.",
        "```python\nimport os\nimport tempfile\nfrom contextlib import contextmanager\nfrom pathlib import Path\n\n@contextmanager\ndef atomic_write(path: Path):\n    path.parent.mkdir(parents=True, exist_ok=True)\n    fd, tmp_name = tempfile.mkstemp(dir=path.parent)\n    try:\n        with os.fdopen(fd, 'w', encoding='utf-8') as fh:\n            yield fh\n        os.replace(tmp_name, path)\n    except BaseException:\n        if os.path.exists(tmp_name):\n            os.unlink(tmp_name)\n        raise\n```",
    ),
    (
        "Write a Rust function `parse_port(input: &str) -> Result<u16, String>` rejecting port 0.",
        '```rust\npub fn parse_port(input: &str) -> Result<u16, String> {\n    let port: u16 = input.trim().parse().map_err(|e| format!("invalid u16: {e}"))?;\n    if port == 0 {\n        return Err("port must be non-zero".to_string());\n    }\n    Ok(port)\n}\n```',
    ),
    (
        "Implement Dijkstra's shortest-path algorithm in Python returning `dict[str, float]` distances from `source`.",
        "```python\nimport heapq\n\ndef dijkstra(adj: dict[str, list[tuple[str, float]]], source: str) -> dict[str, float]:\n    dist: dict[str, float] = {source: 0.0}\n    pq: list[tuple[float, str]] = [(0.0, source)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in adj.get(u, ()):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    ),
    (
        "Write a Python function `chunked(iterable, size)` yielding lists of up to `size` elements.",
        "```python\nfrom collections.abc import Iterable, Iterator\nfrom typing import TypeVar\n\nT = TypeVar('T')\n\ndef chunked(iterable: Iterable[T], size: int) -> Iterator[list[T]]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    buf: list[T] = []\n    for item in iterable:\n        buf.append(item)\n        if len(buf) == size:\n            yield buf\n            buf = []\n    if buf:\n        yield buf\n```",
    ),
    (
        "Write a Rust function `is_balanced_brackets(s: &str) -> bool` checking `()`, `[]`, and `{}`.",
        "```rust\npub fn is_balanced_brackets(s: &str) -> bool {\n    let mut stack = Vec::new();\n    for ch in s.chars() {\n        match ch {\n            '(' => stack.push(')'),\n            '[' => stack.push(']'),\n            '{' => stack.push('}'),\n            ')' | ']' | '}' => {\n                if stack.pop() != Some(ch) {\n                    return false;\n                }\n            }\n            _ => {}\n        }\n    }\n    stack.is_empty()\n}\n```",
    ),
    (
        "Implement a thread-safe token bucket rate limiter `allow() -> bool` in Python using `threading.Lock` and `time.monotonic`.",
        "```python\nimport threading\nimport time\n\nclass TokenBucket:\n    def __init__(self, rate: float, capacity: float) -> None:\n        self.rate = rate\n        self.capacity = capacity\n        self.tokens = capacity\n        self.updated = time.monotonic()\n        self._lock = threading.Lock()\n\n    def allow(self, cost: float = 1.0) -> bool:\n        with self._lock:\n            now = time.monotonic()\n            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)\n            self.updated = now\n            if self.tokens >= cost:\n                self.tokens -= cost\n                return True\n            return False\n```",
    ),
    (
        "Write a Python function `levenshtein(a: str, b: str) -> int` using O(min(len(a), len(b))) memory.",
        "```python\ndef levenshtein(a: str, b: str) -> int:\n    if len(a) < len(b):\n        a, b = b, a\n    prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, start=1):\n        curr = [i] + [0] * len(b)\n        for j, cb in enumerate(b, start=1):\n            cost = 0 if ca == cb else 1\n            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)\n        prev = curr\n    return prev[-1]\n```",
    ),
    (
        "Write a Rust `RingCounter` struct wrapping an index modulo a non-zero capacity.",
        '```rust\npub struct RingCounter {\n    pos: usize,\n    cap: usize,\n}\n\nimpl RingCounter {\n    pub fn new(cap: usize) -> Self {\n        assert!(cap > 0, "capacity must be > 0");\n        Self { pos: 0, cap }\n    }\n    pub fn advance(&mut self) -> usize {\n        let cur = self.pos;\n        self.pos = (self.pos + 1) % self.cap;\n        cur\n    }\n}\n```',
    ),
    (
        "Write a Python function `flatten_json(nested: dict, sep='.') -> dict[str, object]` for nested string-keyed dicts.",
        "```python\nfrom typing import Any\n\ndef flatten_json(nested: dict[str, Any], sep: str = '.') -> dict[str, Any]:\n    out: dict[str, Any] = {}\n    def _walk(prefix: str, obj: Any) -> None:\n        if isinstance(obj, dict) and obj:\n            for k, v in obj.items():\n                key = f'{prefix}{sep}{k}' if prefix else k\n                _walk(key, v)\n        else:\n            out[prefix] = obj\n    _walk('', nested)\n    return out\n```",
    ),
    (
        "Write a Python function `retry_backoff_delays(base: float, factor: float, cap: float, attempts: int) -> list[float]`.",
        "```python\ndef retry_backoff_delays(base: float, factor: float, cap: float, attempts: int) -> list[float]:\n    return [min(cap, base * (factor ** i)) for i in range(max(0, attempts))]\n```",
    ),
)


def sample_coding_replay_messages(
    count: int,
    *,
    seed: int = 42,
) -> list[list[dict[str, str]]]:
    """Sample `count` general coding chat instruction pairs deterministically."""
    if count <= 0:
        return []
    rng = random.Random(seed)  # noqa: S311
    pool = list(GENERAL_CODING_REPLAY_PAIRS)
    rng.shuffle(pool)
    out: list[list[dict[str, str]]] = []
    for idx in range(count):
        prompt, response = pool[idx % len(pool)]
        out.append(
            [
                {
                    "role": "system",
                    "content": "You are a helpful software and systems engineering coding assistant.",
                },
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
        )
    return out
