# QwenTrading: local Qwen4 model setup (handoff notes)

## Goal
Run the local LookAtMyQuant build of Qwen4-35B-A3B on this Windows PC's GPU and prompt it from Python.

## Machine
- Windows, NVIDIA RTX 3080 Ti (12 GB), driver 621.47, 24 GB RAM
- Python 3.11.9 (Microsoft Store build; packages install to the user site-packages under
  %LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages)
- C: drive is low on space (about 15 GB free); E: (NVMe) has room. Keep big temp files on E:.
- Installed: lookatmyquant 0.7.0 (runtime_cuda / runtime_mlx), torch 2.14.0+cu130,
  triton-windows 3.8.0.post29, ninja, Visual Studio Build Tools 2026 (cl 19.52),
  CUDA Toolkit 13.5 (CUDA_PATH) plus an old CUDA 12.0 still on PATH.

## Files here
- `qwen4-35b-a3b-3.5gb/`: model from HF `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`
  (140 files, 18.56 GB, sizes verified). Format `qwen4-packed-1-split`.
- `q35-1.2gb/`: an older, smaller model the user set up before.
- `run_lamq_windows.py`: launcher. Wraps `runtime_cuda.cli.main` with Windows fixes:
  1. `os.pread` shim (Windows has none).
  2. Forces `os.O_BINARY` on `os.open` (text mode corrupted weight reads: "cannot reshape array of size 1049 into shape (16,66)").
  3. Sets `CC` to triton-windows' bundled `tcc.exe` (Store Python hides it from triton's lookup).
  4. Loads the VS Build Tools environment via vswhere + vcvars64.bat if `cl` isn't on PATH.
  5. Adds `/Zc:preprocessor` to the `CL` env var (CUDA 13 CCCL headers require it).
  6. Patches `runtime_cuda.inkling.rht._CUDA_FWHT_SRC` in memory to `#undef OUT` / `#undef IN`
     (Windows headers define them as empty macros, breaking `if constexpr (!OUT)`).
  7. Installs `lamq_split_fast` (below). `LAMQ_SPLIT_FAST=0` disables it.
  The final CLI call is under `if __name__ == "__main__"`, so `import run_lamq_windows` applies
  all fixes without starting the CLI.
- `lamq_split_fast.py`: in-memory runtime patch (installed package untouched) that makes split
  Qwen4 models use the fused expert kernel + CUDA graphs (1.2 -> ~43 tok/s at max VRAM).
  - Hooks `PackedQwen4MoE.__init__` (moves each layer's pack-"hot" slabs to CPU as it loads, so no
    allocator holes), `Qwen4CUDAModel.__init__` (runs `convert`), `PackedQwen4MoE.__call__`
    (prompt-chunk staging, below), `set_router_mode` (in-place copy, graph-safe).
  - `convert`: treats all 10,240 experts alike, ranks them by measured routes per byte
    (`expert_usage/<model>__<router>.json` from `calibrate_experts.py`; fallback: pack hot set +
    id order), fills ONE exact-size VRAM arena with the busiest and ONE cudaHostRegister'ed RAM
    arena (GPU reads via UVA zero-copy) with the rest, builds `MoESideGEMV` for all experts, sets
    `_fast_moe`, `_graph_safe_experts`, `model.is_split=False`. Per-expert +/-1 sign tables stored
    int8 (`_Int8Signs`, exact). Reads cold files layer-at-once on 3 threads (~9 s).
  - Prompt chunks (>=48 tokens): copies the layer's RAM experts into a shared VRAM buffer (one
    layer's worth, 0.1-0.3 GiB, counted in the budget) and runs from there; decode reads RAM
    directly. 2000-token prompt: 76 s -> 8.6 s at the 2.5 GiB setting.
  - Prompt-time weight decode in row blocks: the runtime dequantizes whole dense matrices
    (`decode_lm` / `decode_trellis` in qwen4/model.py) for prompt chunks; the 8192x2048 ones made
    3 x 128 MiB int64 temporaries. Wrapped to decode 2M elements at a time into one float32 output:
    bit-identical (torch.equal on all 426 calls of a real prompt), peak allocated -0.26 GiB, prompt
    speed unchanged. `LAMQ_BLOCK_DECODE=0` turns it off.
  - Also: n-gram (PLE) table rows read on the calling thread, not a 16-thread pool (3.7 -> 0.8
    ms/token CPU on Windows); single-token embedding rows memoized.
  - Env: `LAMQ_VRAM_GB` (whole-process peak VRAM target, default 4, `max` = no limit),
    `LAMQ_SPLIT_RESERVE_GB` (default 2.0 GiB kept free when no target), `LAMQ_SPLIT_GPU_GB` (expert
    cap), `LAMQ_SPLIT_USAGE`, `LAMQ_PREFILL_STAGE=0`, `LAMQ_PREFILL_STAGE_MIN`, `LAMQ_PLE_THREADS=1`,
    `LAMQ_SPLIT_FAST=0` (all off).
  - Verified: MoE outputs vs original slow path over all 40 layers (T=1,5,70, incl. RAM experts and
    prompt staging): rel. error 0.00575 (bf16 level, unchanged by every later change).
  - `LAMQ_VRAM_GB` is a PEAK target (overhead estimate 1.0 GiB = CUDA context ~0.3 + per-turn
    transient ~0.4 (prompt chunks, weight decode, CUDA-graph capture) + KV + margin). run_lamq_windows.py
    and chat_qwen.py default to 4 (user's choice, 2026-12-12). `chat_qwen_2.5gb.bat` = LAMQ_VRAM_GB=2.5,
    the minimum (all experts in RAM). Measured with a 5,300-token prompt (torch peak reserved + context;
    nvidia-smi deltas drift +-0.3 GiB from other apps on this desktop):
    | setting           | peak VRAM | answers                  | prompt    | pinned RAM |
    | max               | ~9.6      | 43 tok/s                 | ~320 tok/s| ~2.1 GB    |
    | 4 (default)       | 3.8       | 24 (20 at 5k ctx) tok/s  | ~190 tok/s| ~8.0 GB    |
    | 2.5 (minimum)     | 2.7       | 17 tok/s                 | ~185 tok/s| ~9.1 GB    |
    | 2.5 + PREFILL_STAGE=0 | ~2.4  | 17 tok/s                 | ~25 tok/s | ~9.1 GB    |
    KV cache: 20 KiB/token (10 full-attention layers) = ~0.2 GiB per 10k tokens, not capped by the target;
    the chat's context limit is 1,048,576 tokens.
    Expert-cap sweep (LAMQ_SPLIT_GPU_GB 0..5, steady VRAM -> decode): 2.3->19, 3.4->24, 4.3->28,
    5.4->33, 6.2->37, 7.5->39 tok/s. Floor: ~2.3 GiB steady + 0.29 GiB prompt buffer.
    KV for 8k context fit inside the same total.
- `calibrate_experts.py`: generates answers to 16 varied prompts, replays them counting router
  picks, writes `expert_usage/`. Rerun after changing router mode; add your own typical prompts.
  Leave-one-out check: held-out PCIe traffic 96.8 -> 20.7 MiB/token vs id-order placement.
- `tuning/rtx3080ti.json`: kernel settings from `runtime_cuda/tune.py` on this card. Not enabled:
  no faster end to end (tuner uses another model's shapes). Opt in with `LAMQ_TUNING=<path>`.
- `chat_qwen.py` / `chat_qwen.bat`: interactive chat. The .bat runs `chat_qwen.py --menu`, which asks for the
  runtime (1 Balanced = 4, 2 Low VRAM = 2.5, 3 Fastest = max, 4 Custom) before importing anything and sets
  LAMQ_VRAM_GB (`RUNTIMES` list at the top). `chat_qwen_2.5gb.bat`: no menu, minimum VRAM. Loads the model once (~20 s incl. the
  split-fast conversion), keeps conversation history, settings at top (incl. `VRAM_GB`). Reuses
  the processed conversation between turns (`CudaPromptCache`), so only new tokens are processed. Commands: /help /reset /system /temp
  /tokens /think /exit; `"""` starts/ends a multi-line paste; Ctrl+C stops an answer. Built on
  `runtime_cuda.open_model` + `stream_tokens` directly (not the private `runtime_mlx.cli._cuda_session`)
  so it can see the `</think>` token (id 248069, a special token the decoder drops): reasoning is
  shown as [thinking] and kept out of history. Trims oldest exchanges if context would overflow.
  Appends each exchange to `chat_history.txt`.
- `run_test_prompt.bat`: runs the test prompt (17 x 23) and writes everything to `test_run.log`.
- `prompt_qwen.py`: simple script to prompt the model (settings at top, `ask()` function, saves to `answers.txt`).
- Helper .bat/.log files (check_version, gpu_check, torch_check, install_*) and `_piptmp/` can be deleted.

## Command
    python run_lamq_windows.py generate "E:\QwenTrading\qwen4-35b-a3b-3.5gb" --no-mtp --max-tokens 400 -p "..."
Set HF_HUB_OFFLINE=1 so nothing extra downloads.

## Status (2026-12-12)
- The model runs on the GPU and answers correctly (391). Generation works using the Triton fallback.
- DONE: the faster CUDA FWHT kernel (`lamq_cuda_fwht_v2`) now builds and is used (fix 6 confirmed
  working; no "[rht] CUDA FWHT unavailable" line, answer still 391). Built extension is cached at
  %LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\Local\
  torch_extensions\torch_extensions\Cache\py311_cu130\lamq_cuda_fwht_v2\ (later runs reuse it).
  If that line ever reappears, delete that cache folder and rerun to force a clean rebuild.
- DONE: chat script `chat_qwen.py` (tested: multi-turn memory, thinking mode, commands, paste).
- DONE: speed + VRAM (see lamq_split_fast above). Speed limit proof: >=1.49 GB of weights must be
  read per token (attention 845 MiB, head 182, shared experts 103, router 40, 8 smallest routed
  experts/layer 254; residual-mixing 241 MiB excluded to be conservative), at most ~36 MiB can stay
  on-chip (80 SMs x 384 KiB + 6 MiB L2), DRAM peak 912 GB/s (measured 791) -> >=1.60 ms/token,
  i.e. <=~630 tok/s single-stream on this card. Remaining gap is the runtime's trellis-decode GEMV
  kernels (compute-bound) and ~3 ms/token CPU prep.

## Cautions
- Don't install large packages to C: without checking free space first.
- The `transformers` "model of type qwen4_moe" warning on startup is harmless.
- The torch "Error checking compiler version for cl ... exit status 2" warning is harmless too
  (torch runs bare `cl`, which exits 2 with no input files); the build still succeeds.
- `run_test_prompt.bat` ends with `pause`, so run the python command directly when automating.
