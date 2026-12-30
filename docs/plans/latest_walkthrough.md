# Latest Verification Walkthrough — `kshard` v0.2.0

## Verified Scope (`PR #1` – `PR #3`)
1. **Bidirectional KnowledgeReduce `v1.6.1` & `BeliefAudit` Interoperability (`PR #1`)**:
   - Exact 25-key `KRClaim` parity (`EXPECTED_KR_CLAIM_FIELDS`), single-file `schema_version="1.0"` JSON and zero-padded sharded JSONL (`manifest.json` + `*_00001.jsonl`) import/export, `validate_kr_layer_integrity`, default `needs_review=True` skew filtering, `kshard export-kr` / `kshard import-kr`, and `benchmarks/kr_interop_contract_benchmark.py`.
2. **4-Bit NF4 QLoRA 8 GB VRAM Hardening & Windows CUDA Verification (`PR #2`, `PR #3`)**:
   - Added `peft.prepare_model_for_kbit_training`, chat-template `"text"` pre-rendering, `--max-train-samples`, `--python-bin` (with automatic `/.venv-gpu/` discovery), `training_metrics.json`, and automatic `use_kernels=False` fallback when `triton` is unavailable on Windows CUDA (`transformers >= 5.x`).
   - **Live GPU Smoke Train Telemetry (`NVIDIA GeForce RTX 3070 Ti`, 8 GB VRAM)**:
     - Base Model: `Qwen/Qwen2.5-3B-Instruct` (`load_in_4bit=true`, `nf4` double-quant, `bf16` compute)
     - Shard: `systems.rust-async.kshard.tar.zst` (`48` train / `12` valid slice, `1` epoch)
     - Peak Allocated VRAM: **`3,316.5 MiB`** (`~3.24 GiB`, zero OOM)
     - Wall-Clock Duration: **`35.93s`** (`train_loss=3.2521`)
     - Post-Train Adapter Verification: `LivePEFTAdapterResponder` loaded `adapter_model.safetensors` on `cuda:0` and passed both shard domain reasoning (`Future::poll` / `Waker`) and Python coding sanity (`binary_search`).
