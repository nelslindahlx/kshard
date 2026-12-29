# `.kshard` v0.1 — Portable Knowledge Graph Shard Standard & MVP Implementation Spec

> **Handoff Target:** Antigravity (Autonomous Coding Agent)  
> **Project Goal:** Build an open, model-agnostic portable knowledge graph shard standard (`.kshard`) and an end-to-end local MVP pipeline that extracts coding & systems engineering knowledge from multiple open-weight models, packs it into validated `.kshard` bundles, and proves portability by picking up those shards via **both** zero-training GraphRAG and LoRA weight injection on a lean 3B target model.

---

## 1. System Architecture & Design Principles

1. **Model-Agnostic Portability:** A `.kshard` bundle must contain everything required to inspect, retrieve from, train on, and evaluate a unit of knowledge without depending on any specific model family, vector database, or training framework.
2. **Flat, Diffable, Streamable Storage:** All graph and evaluation payloads use newline-delimited JSON (`.jsonl`) plus a `manifest.json`, optionally archived as `.kshard.tar.zst`.
3. **Local-First Execution:** Designed to run end-to-end on a single consumer machine (Apple Silicon Mac with 16–64GB unified memory, or a single NVIDIA GPU with 12–24GB VRAM).
4. **Built-In Verification:** Every shard ships with its own `eval.jsonl` (single-hop, multi-hop, and reverse-direction probes) so any target model can self-test retention immediately after pickup.

### MVP Model Defaults (Configurable via YAML)
* **Source Model A:** `qwen2.5-coder:14b` (via Ollama or OpenAI-compatible local server)
* **Source Model B:** `deepseek-coder-v2:16b` (or `llama3.1:8b` if RAM-constrained)
* **Target Model (Destination):** `Qwen/Qwen2.5-3B-Instruct` (or `mlx-community/Qwen2.5-3B-Instruct-4bit` on Apple Silicon)
* **Embedding Model:** `nomic-embed-text` (Ollama) or `BAAI/bge-small-en-v1.5` (`sentence-transformers`)

---

## 2. Repository Structure

Scaffold the project as a clean Python 3.11+ package managed with `uv` (or `pip` via `pyproject.toml`):

```text
kshard/
├── pyproject.toml
├── README.md
├── configs/
│   ├── mvp_local.yaml              # Model endpoints, hardware backend, hyperparameters
│   └── seeds/
│       ├── rust_async.yaml         # Seed concepts for Shard 1
│       └── linux_ebpf.yaml         # Seed concepts for Shard 2
├── schemas/
│   ├── manifest.schema.json
│   ├── node.schema.json
│   ├── edge.schema.json
│   └── eval.schema.json
├── src/kshard/
│   ├── __init__.py
│   ├── cli.py                      # Typer CLI entrypoint (`kshard ...`)
│   ├── ontology.py                 # Core systems ontology (`core-systems-v1`)
│   ├── models.py                   # Pydantic v2 data models & schema validation
│   ├── container.py                # Pack, unpack, checksum, inspect `.kshard`
│   ├── llm_client.py               # Unified local OpenAI-compatible / Ollama client
│   ├── extract/
│   │   ├── prober.py               # Seeded BFS multi-model triple extractor
│   │   ├── canonicalizer.py        # Embedding clustering + LLM-judge deduplication
│   │   ├── consensus.py            # Cross-model agreement & confidence scoring
│   │   └── eval_gen.py             # Holdout multi-hop & reverse-direction eval generator
│   ├── pickup/
│   │   ├── graphrag.py             # Mode A: In-memory NetworkX + vector 2-hop retriever
│   │   ├── verbalizer.py           # Random-walk subgraph -> diverse synthetic training data
│   │   ├── lora_mlx.py             # Mode B (Apple Silicon): mlx-lm LoRA training & inference
│   │   └── lora_peft.py            # Mode B (CUDA/CPU): transformers + peft + trl LoRA
│   └── eval/
│       ├── runner.py               # Runs eval.jsonl + coding sanity suite across all modes
│       └── report.py               # Generates Markdown & JSON benchmark comparison tables
└── tests/
    ├── test_container.py
    ├── test_ontology.py
    ├── test_canonicalizer.py
    └── test_graphrag.py
```

---

## 3. The `.kshard` v0.1 Portable Standard

A `.kshard` is either an uncompressed directory (`<shard_id>.kshard/`) or a Zstandard-compressed tarball (`<shard_id>.kshard.tar.zst`) containing exactly four required files at its root:

1. `manifest.json`
2. `nodes.jsonl`
3. `edges.jsonl`
4. `eval.jsonl`

### 3.1 `manifest.json` Schema
```json
{
  "spec_version": "0.1.0",
  "shard_id": "systems.linux-ebpf",
  "version": "1.0.0",
  "title": "Linux Networking & eBPF",
  "domain": "coding-systems",
  "ontology": "core-systems-v1",
  "created_at": "2026-12-28T18:30:00Z",
  "license": "Apache-2.0",
  "sources": [
    {
      "model_id": "qwen2.5-coder:14b",
      "quantization": "Q4_K_M",
      "role": "extractor"
    },
    {
      "model_id": "deepseek-coder-v2:16b",
      "quantization": "Q4_K_M",
      "role": "extractor"
    }
  ],
  "stats": {
    "nodes": 420,
    "edges": 1350,
    "eval_probes": 100
  },
  "checksums": {
    "nodes.jsonl": "sha256:...",
    "edges.jsonl": "sha256:...",
    "eval.jsonl": "sha256:..."
  }
}
```

### 3.2 `nodes.jsonl` (One JSON object per line)
```json
{
  "id": "ebpf_verifier",
  "type": "Mechanism",
  "label": "eBPF Verifier",
  "aliases": ["BPF Verifier", "Linux BPF Verifier"],
  "summary": "In-kernel static analyzer that validates eBPF bytecode for memory safety, termination, and valid helper calls before JIT compilation."
}
```
* **Constraints:** `id` must be lowercase snake_case and unique across `nodes.jsonl`. `type` must be a valid member of the declared `ontology`.

### 3.3 `edges.jsonl` (One JSON object per line)
```json
{
  "id": "edge_0001",
  "src": "ebpf_verifier",
  "rel": "PREVENTS",
  "dst": "unbounded_loop",
  "confidence": 0.95,
  "consensus_count": 2,
  "sources": ["qwen2.5-coder:14b", "deepseek-coder-v2:16b"],
  "evidence": "The eBPF verifier performs DAG and bounded-loop checks to prevent unbounded loops from hanging the kernel."
}
```
* **Constraints:** `src` and `dst` must exist in `nodes.jsonl`. `rel` must be a valid predicate in `ontology`. `confidence` $\in [0.0, 1.0]$.

### 3.4 `eval.jsonl` (One JSON object per line)
```json
{
  "id": "eval_0001",
  "probe_type": "multi_hop",
  "hops": 2,
  "path": ["xdp", "EXECUTES_IN", "nic_driver", "BYPASSES", "sk_buff_allocation"],
  "question": "Why does XDP achieve lower packet-processing latency than standard Linux tc hooks?",
  "reference_answer": "XDP executes directly in the NIC driver before the kernel allocates an sk_buff structure, bypassing standard network stack allocation overhead.",
  "required_concepts": ["NIC driver", "sk_buff"]
}
```
* **Valid `probe_type` values:** `single_hop`, `multi_hop`, `reverse_direction`.

---

## 4. Core Systems Ontology (`core-systems-v1`)

Enforce this fixed schema in `src/kshard/ontology.py` so independently extracted shards can snap together without predicate drift.

### Allowed Entity Types (`NodeType`)
`Concept`, `Tool`, `Protocol`, `Mechanism`, `DataStructure`, `Runtime`, `ErrorMode`, `API`

### Allowed Relation Predicates (`RelationType`)
| Predicate | Directionality (`src` $\rightarrow$ `dst`) | Meaning |
| :--- | :--- | :--- |
| `DEPENDS_ON` | A $\rightarrow$ B | A requires B to function |
| `PART_OF` | A $\rightarrow$ B | A is a component or subsystem of B |
| `IMPLEMENTS` | A $\rightarrow$ B | A is a concrete implementation of spec/trait B |
| `REPLACES` | A $\rightarrow$ B | A supersedes or is a drop-in alternative to B |
| `PREVENTS` | A $\rightarrow$ B | A guards against or eliminates error/hazard B |
| `CAUSES` | A $\rightarrow$ B | A triggers or results in state/error B |
| `EXECUTES_IN` | A $\rightarrow$ B | A runs within execution context/layer B |
| `ALLOCATES` | A $\rightarrow$ B | A creates or manages memory/resource B |
| `BYPASSES` | A $\rightarrow$ B | A skips overhead or layer B |
| `USES` | A $\rightarrow$ B | A invokes or utilizes B |
| `GUARANTEES` | A $\rightarrow$ B | A enforces invariant or safety property B |
| `CONTRASTS_WITH` | A $\rightarrow$ B | A is a key design alternative to B |
| `EXTENDS` | A $\rightarrow$ B | A builds additional capabilities on top of B |
| `CONSTRAINS` | A $\rightarrow$ B | A imposes limits or rules on B |
| `OUTPUTS` | A $\rightarrow$ B | A produces artifact or data structure B |
| `TRANSFORMS` | A $\rightarrow$ B | A converts or compiles B |

---

## 5. Detailed Pipeline Specifications

### 5.1 CLI Interface (`src/kshard/cli.py`)
Implement using `typer` + `rich`:
* `kshard extract --config configs/mvp_local.yaml --seeds configs/seeds/rust_async.yaml --out work/raw_rust/`
* `kshard build --raw work/raw_rust/ --shard-id systems.rust-async --out shards/systems.rust-async.kshard`
* `kshard validate shards/systems.rust-async.kshard`
* `kshard pack shards/systems.rust-async.kshard --out shards/systems.rust-async.kshard.tar.zst`
* `kshard inspect shards/systems.rust-async.kshard`
* `kshard query --shard shards/systems.rust-async.kshard --model Qwen/Qwen2.5-3B-Instruct --prompt "..."`
* `kshard compile-lora --shards shards/systems.rust-async.kshard --base-model ... --out adapters/rust_async_lora`
* `kshard eval --shards shards/systems.rust-async.kshard --config configs/mvp_local.yaml --out reports/mvp_eval.md`

### 5.2 Stage 1: Multi-Model Seeded BFS Extraction (`extract/prober.py`)
1. Load seed concepts (20–30 per shard).
2. For each configured source model independently:
   * Run Breadth-First Search up to `max_depth = 2` (configurable) with a cap of `max_nodes = 500` per model to keep local runtimes under ~15–25 minutes.
   * Prompt the model with strict JSON output mode (`response_format={"type": "json_object"}`) asking for 5–10 high-signal technical relationships for the current concept, constrained strictly to `NodeType` and `RelationType`.
   * Parse and validate with Pydantic. On malformed JSON or invalid predicate, retry once with a repair prompt; otherwise log and skip.
   * Save raw extractions per source model to `work/raw_<shard>/<model_slug>.jsonl` so extraction is resumable and cacheable.

### 5.3 Stage 2: Canonicalization & Consensus (`extract/canonicalizer.py`, `extract/consensus.py`)
1. **Embedding Deduplication:**
   * Compute normalized embeddings for `"<label>: <summary>"` of every raw node.
   * Cluster nodes whose cosine similarity exceeds $\tau = 0.88$ (or whose normalized lowercase labels match).
   * For ambiguous clusters ($0.82 \le \text{sim} < 0.88$), optionally run a fast LLM-as-a-judge binary check ("Are these two technical concepts identical?").
   * Merge each cluster into a single canonical node, combining `aliases` and keeping the clearest `summary`.
2. **Edge Remapping & Consensus Scoring:**
   * Remap all raw edge `src` and `dst` IDs to canonical node IDs. Drop self-loops (`src == dst`).
   * Group identical `(src, rel, dst)` triples across source models.
   * Compute `consensus_count = len(unique_sources)`.
   * **MVP Promotion Rule:** Keep edges where `consensus_count >= 2` (both source models agreed). If running in single-model debug mode, fall back to 3x paraphrased self-consistency.
   * Prune orphan nodes (degree 0) after edge filtering.

### 5.4 Stage 3: Bundled Eval Generation (`extract/eval_gen.py`)
1. Load the canonicalized graph into `networkx.DiGraph`.
2. Sample evaluation paths (target: 80–100 probes per shard):
   * **30% `single_hop`:** Direct edge recall.
   * **40% `multi_hop`:** 2-hop and 3-hop directed paths `(A -> B -> C)`.
   * **30% `reverse_direction`:** Questions framed from `dst` back to `src` to explicitly test against the reversal curse.
3. Use Source Model A to verbalize each sampled path into `(question, reference_answer, required_concepts)` and write to `eval.jsonl`.
4. **Data Leakage Prevention:** Record the exact edge IDs used for `eval.jsonl` in a temporary build metadata file (or tag them) if you want strict holdout testing, OR ensure the LoRA verbalizer uses distinct paraphrases and never sees `eval.jsonl`.

### 5.5 Stage 4: Pickup Mode A — Zero-Training GraphRAG (`pickup/graphrag.py`)
1. Load `nodes.jsonl` and `edges.jsonl` into a `networkx.DiGraph`.
2. Build an in-memory embedding matrix (`numpy` float32) over all node labels + summaries.
3. On `query(user_prompt, top_k=5, hops=2)`:
   * Embed `user_prompt` and retrieve `top_k` seed nodes by cosine similarity.
   * Expand up to `hops=2` neighbors (both incoming and outgoing edges) sorted by edge `confidence`, capping total context at ~1,500 tokens.
   * Serialize the subgraph into a clean, compact text block:
     ```text
     [KNOWLEDGE SHARD: systems.linux-ebpf]
     - eBPF Verifier (Mechanism): In-kernel static analyzer...
     - eBPF Verifier --[PREVENTS]--> Unbounded Loop (evidence: ...)
     ```
   * Inject this block into the target 3B model's system prompt and generate the answer.

### 5.6 Stage 5: Pickup Mode B — LoRA Weight-Injection Compiler (`pickup/verbalizer.py`, `lora_mlx.py`, `lora_peft.py`)
1. **Subgraph Sampling & Verbalization (`verbalizer.py`):**
   * Perform random walks of length 2 to 4 across the `.kshard` graph (covering every edge at least 3 times).
   * Convert each walk into **4 diverse training formats** (saved as standard chat `messages` JSONL):
     1. *Encyclopedic Explanation:* Technical paragraph explaining how the concepts in the walk interact.
     2. *Forward Q&A:* Direct and multi-hop technical question + concise answer.
     3. *Reverse Q&A:* Question framed from the target/effect back to the cause/mechanism.
     4. *Debugging / Architecture Scenario:* Short practical systems scenario applying the subgraph.
   * **Replay Mixing:** Mix the synthetic shard dataset with **20% general coding replay data** (e.g., a bundled 200-example clean coding instruction slice from a permissive open dataset) to prevent catastrophic forgetting.
2. **Backend Abstraction:**
   * Auto-detect hardware (`platform.system() == "Darwin"` and `platform.machine() == "arm64"` $\rightarrow$ `lora_mlx.py`; CUDA available $\rightarrow$ `lora_peft.py`).
   * **Default LoRA Hyperparameters (3B Target):**
     * Rank $r = 16$, $\alpha = 32$, dropout $= 0.05$
     * Target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
     * Learning rate: $1 \times 10^{-4}$ (cosine schedule), 2–3 epochs, batch size 2–4 with gradient accumulation.
   * **Multi-Shard Stacking:** Support passing multiple `--shards` paths to `compile-lora` to either (a) compile a joint multi-shard dataset into one adapter, or (b) merge two trained LoRA adapters via linear/TIES weighting.

### 5.7 Stage 6: Evaluation Harness (`eval/runner.py`, `eval/report.py`)
Evaluate the target 3B model across **4 configurations**:
1. `baseline`: Raw 3B target model.
2. `graphrag`: 3B target model + `.kshard` Mode A pickup.
3. `lora_single`: 3B target model + single-shard LoRA (tested per shard).
4. `lora_stacked`: 3B target model + Shard 1 & Shard 2 combined.

**Metrics to Compute:**
* **Shard Retention Score (from `eval.jsonl`):** Breakdown by `single_hop`, `multi_hop`, and `reverse_direction`. Score each response using both (a) `required_concepts` recall and (b) an LLM-as-a-judge rubric (0 = incorrect/hallucinated, 1 = partially correct, 2 = accurate and complete) run by Source Model A.
* **General Coding Sanity Check:** Run a lightweight 30-problem Python/Rust unit-test sanity suite (bundled in `eval/sanity_coding.jsonl`) to verify general coding ability drops by $< 2\%$.
* Output a clean Markdown summary table to `reports/mvp_eval.md`.

---

## 6. MVP Seed Lists

### `configs/seeds/rust_async.yaml`
```yaml
shard_id: systems.rust-async
title: "Rust Async, Ownership & Concurrency"
seeds:
  - Ownership
  - Borrow Checker
  - Lifetimes
  - Send Trait
  - Sync Trait
  - Pin and Unpin
  - Future Trait
  - Poll Enum
  - Waker
  - Tokio Runtime
  - Work-Stealing Scheduler
  - Async/Await State Machine
  - Arc and Mutex
  - RwLock
  - mpsc Channel
  - Structured Concurrency
  - Cancellation Safety
  - Zero-Cost Abstractions
  - Drop Trait
  - Interior Mutability (RefCell)
```

### `configs/seeds/linux_ebpf.yaml`
```yaml
shard_id: systems.linux-ebpf
title: "Linux Networking & eBPF"
seeds:
  - eBPF
  - eBPF Verifier
  - eBPF Maps
  - XDP (eXpress Data Path)
  - tc (Traffic Control)
  - sk_buff
  - epoll
  - io_uring
  - Netfilter
  - Linux Network Namespace
  - veth Pair
  - Ring Buffer (BPF_MAP_TYPE_RINGBUF)
  - kprobes and uprobes
  - Tracepoints
  - BPF Type Format (BTF)
  - CO-RE (Compile Once - Run Everywhere)
  - NIC Driver RX Ring
  - Zero-Copy Networking
  - Socket Filter
  - cgroup BPF Hooks
```

---

## 7. Implementation Milestones & Acceptance Tests

Antigravity should execute and verify these milestones sequentially:

1. **Milestone 1 — Spec, Ontology & Container (`tests/test_container.py`, `tests/test_ontology.py`)**
   * Implement Pydantic models, JSON schemas, `core-systems-v1` ontology, and `pack`/`unpack`/`validate`/`inspect` commands.
   * *Acceptance:* `pytest` passes on a synthetic 10-node fixture shard; corrupting a byte in `edges.jsonl` causes `kshard validate` to fail checksum verification.
2. **Milestone 2 — Extraction & Canonicalization (`tests/test_canonicalizer.py`)**
   * Implement `llm_client.py`, `prober.py`, `canonicalizer.py`, `consensus.py`, and `eval_gen.py`.
   * *Acceptance:* Running `kshard extract` + `kshard build` on a 3-seed smoke test produces a valid `.kshard` that passes `kshard validate` with zero orphan nodes and valid `eval.jsonl` probes.
3. **Milestone 3 — Mode A GraphRAG Pickup (`tests/test_graphrag.py`)**
   * Implement `pickup/graphrag.py` and `kshard query`.
   * *Acceptance:* Unit test confirms 2-hop traversal returns expected subgraph; live query against the 3B model injects the formatted shard context.
4. **Milestone 4 — Mode B LoRA Compiler**
   * Implement `pickup/verbalizer.py`, `pickup/lora_mlx.py`, and `pickup/lora_peft.py`.
   * *Acceptance:* `kshard compile-lora` generates a balanced synthetic + replay dataset and completes a 1-epoch smoke train on the 3B model without OOM.
5. **Milestone 5 — Full MVP Run & Report**
   * Build both `systems.rust-async.kshard` and `systems.linux-ebpf.kshard`.
   * Run `kshard eval` and generate `reports/mvp_eval.md` comparing Baseline, GraphRAG, Single LoRA, and Stacked LoRA.