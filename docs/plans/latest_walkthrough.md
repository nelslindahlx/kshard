# Latest Verification Walkthrough — `kshard` v0.3.0

## Verified Scope (`PR #4` – `PR #5`)
1. **Pure-NumPy `.safetensors` TIES/Linear Adapter Merger & Single-Load HF 4-Bit Evaluator (`PR #4`)**:
   - Added `src/kshard/pickup/safetensors_io.py` (`BF16`, `F16`, `F32`) and `kshard merge-lora --method ties|linear` merging real 504-tensor `Qwen/Qwen2.5-3B-Instruct` PEFT adapters on disk without `torch` in core CI.
   - Added `scripts/eval_hf_local.py` and `src/kshard/eval/hf_local.py` (`kshard eval --hf-local`) evaluating `baseline`, `graphrag`, `lora_single`, and `lora_stacked` against one persistent in-VRAM 4-bit NF4 checkpoint.
2. **Live Two-Shard RTX 3070 Ti Training, TIES Merge & 4-Mode Benchmark**:
   - Trained `systems.rust-async` (`35.93s`, `3,316.5 MiB` peak VRAM) and `systems.linux-ebpf` (`35.85s`, `3,317.5 MiB` peak VRAM) in 4-bit NF4 QLoRA on `Qwen/Qwen2.5-3B-Instruct`.
   - Merged all `504` `BF16` tensors via `kshard merge-lora --method ties --density 0.5`.
   - Evaluated all 4 modes on `Qwen/Qwen2.5-3B-Instruct`: Mode A 2-hop GraphRAG lifted concept retention from **`55.0%` $\rightarrow$ `80.0%` (`+25.0%`)**, and general coding sanity achieved **`100.0%` (`+0.0%` drop — PASS)** across all 4 modes.
3. **Zero-Dependency Workspace-Sandboxed `stdio` MCP Server & Stratified Probe Sampling (`PR #5`, `v0.3.0`)**:
   - Added `src/kshard/mcp/server.py` (`kshard mcp --workspace-root .`, `docs/mcp_antigravity.md`, `tests/unit/test_mcp_server.py`) with 8 `ensure_within_base`-sandboxed tools, 3 JSON resources, and 2 prompts while keeping `mcp` out of core dependencies.
   - Added `_select_stratified_probes` in `src/kshard/eval/runner.py` so `--max-probes` subset benchmarks sample proportionally across `single_hop`, `multi_hop`, and `reverse_direction`.
