# qwen_windows_2.7-4.0gb_vram

Run the [LookAtMyQuant](https://lookatmyquant.com) build of **Qwen4-35B-A3B** (a 35-billion-parameter
mixture-of-experts language model, compressed to 3.5 bits) locally on a Windows PC with an NVIDIA GPU,
and talk to it from a chat window or from Python.

This repo has the scripts only. The model itself (about 18.6 GB) is downloaded separately from Hugging Face.

What's in it:

- **`run_lamq_windows.py`**: makes the LookAtMyQuant runtime work on Windows. The runtime is written for Linux and
  macOS; this file patches around the differences without changing the installed package.
- **`lamq_split_fast.py`**: a speed and memory patch for the split model, loaded automatically by the
  launcher. It takes answers from about 1 to about 17–43 tokens per second and caps GPU memory use (4 GiB by
  default, as low as ~2.7 GiB).
- **`chat_qwen.py`**: an interactive chat that keeps the model loaded between messages.
- **`prompt_qwen.py`**: send one prompt from a script and get the answer back.
- **`calibrate_experts.py`**: measures which parts of the model get used most, so those stay on the GPU.

Tested on Windows 10 Pro with an RTX 3080 Ti (12 GB), Python 3.11.9, torch 2.14.0+cu130 and
triton-windows 3.8.0.post29.

---

## 1. Requirements

| | Minimum | Tested |
|---|---|---|
| OS | Windows 10 or 11, 64-bit | Windows 10 Pro 22H2 |
| GPU | NVIDIA GPU with CUDA support and 6 GB or more of memory (4 GB may work at the lowest setting; untested) | RTX 3080 Ti, 12 GB |
| NVIDIA driver | 580 or newer (needed by the CUDA 13 build of PyTorch) | 621.47 |
| System RAM | 16 GB; 24 GB or more for the 4 GiB and 2.5 GiB GPU settings | 24 GB |
| Disk | about 19 GB for the model plus about 5 GB for Python packages; an SSD is strongly recommended | NVMe |
| Python | 3.11 (64-bit) | 3.11.9 |

How RAM and GPU memory relate: the parts of the model that don't fit in the GPU budget sit in system RAM, locked in
place so the GPU can read them directly. A smaller GPU budget therefore needs more RAM. See
[GPU memory vs. speed](#6-gpu-memory-vs-speed).

Check your driver version:

```powershell
nvidia-smi
```

The version is printed at the top ("Driver Version: ..."). If it is below 580, update it from
https://www.nvidia.com/drivers first.

---

## 2. Install the software

Open **PowerShell** or **Command Prompt** for all the commands below.

### 2.1 Python 3.11

Install Python 3.11 from https://www.python.org/downloads/ (tick **"Add python.exe to PATH"**) or from the
Microsoft Store. Check it:

```powershell
python --version
```

It should print `Python 3.11.x`.

### 2.2 Get this repo

```powershell
git clone https://github.com/cookiemonters/qwen_windows_2.7-4.0gb_vram.git
cd qwen_windows_2.7-4.0gb_vram
```

Use a drive with enough free space, because the model goes into this folder too. All later commands are run from
inside this folder.

### 2.3 PyTorch with CUDA (about 2.5 GB download)

```powershell
python -m pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu130
```

Check that PyTorch can see the GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It should print something like `2.14.0+cu130 True NVIDIA GeForce RTX 3080 Ti`. If it prints `False`, the
driver is too old or the CPU-only build of torch got installed; rerun the install command with `--force-reinstall`.

If C: is low on space, point pip's temporary folder at a bigger drive first. The install needs about 7 GB of
temporary space:

```powershell
$env:TEMP = "E:\piptmp"; $env:TMP = "E:\piptmp"; mkdir E:\piptmp -Force
```

### 2.4 Triton for Windows

The runtime's GPU kernels are written in Triton. Install the Windows build that matches torch 2.14:

```powershell
python -m pip install "triton-windows==3.8.0.post29"
```

### 2.5 The LookAtMyQuant runtime and tokenizer libraries

```powershell
python -m pip install "git+https://github.com/ShinMegamiBoson/lookatmyquant.git@42cd33945fe88e9908b16f2dfe5f41d025f16cb0"
python -m pip install tokenizers transformers huggingface_hub
```

The commit hash pins the exact runtime version (0.7.0) that these scripts were written and tested against. The
speed patch hooks into the runtime's internals, so a newer runtime may need changes. If the patch can't apply,
it says so and the model still runs, just slowly.

Check it:

```powershell
python -c "import runtime_cuda, runtime_mlx; print('runtime OK')"
```

### 2.6 Optional: faster kernel build tools

These are **optional**. Without them everything works; with them the runtime compiles one extra CUDA kernel
(the "FWHT" kernel) that is a little faster.

1. **Visual Studio Build Tools** (free): https://visualstudio.microsoft.com/visual-cpp-build-tools/.
   In the installer, choose **"Desktop development with C++"**.
2. **CUDA Toolkit 13.x**: https://developer.nvidia.com/cuda-downloads.

You don't need to open a special "developer prompt". `run_lamq_windows.py` finds Visual Studio and sets it up
automatically. The first run with these installed spends a minute or two compiling; later runs reuse the result.

---

## 3. Download the model (about 18.6 GB)

From inside the repo folder:

```powershell
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB --local-dir qwen4-35b-a3b-3.5gb
```

`hf` is installed with `huggingface_hub` (step 2.5). If the command isn't found, Python's `Scripts` folder isn't
on PATH; either add it, or use the full path to `hf.exe` printed by
`python -c "import sysconfig; print(sysconfig.get_path('scripts'))"`.

**Keep the folder name `qwen4-35b-a3b-3.5gb`** and keep it inside this repo folder. The scripts look for it there,
and the expert-usage file in `expert_usage/` is matched to the model by that name.

When the download is done, the folder should contain 140 files. To check:

```powershell
(Get-ChildItem qwen4-35b-a3b-3.5gb).Count
```

---

## 4. Test it

```powershell
$env:HF_HUB_OFFLINE = "1"
python run_lamq_windows.py generate qwen4-35b-a3b-3.5gb --no-mtp --max-tokens 400 -p "What is 17 times 23? Show your working briefly."
```

Expected:

- **Loading:** the first run takes longer. Triton compiles its kernels, and with the optional tools from 2.6
  installed, the FWHT kernel too. After that, loading takes about 20 seconds.
- **Log lines:** three lines starting with `[split-fast]` report how many experts went into GPU memory and how
  many into RAM, e.g. `1133/10240 experts in VRAM (0.98 GiB), 9107 in RAM (8.13 GiB) ...`.
- **Answer:** the model shows its working and ends with **391**.

Or double-click **`run_test_prompt.bat`**, which runs the same test and saves everything (versions, GPU info,
output) to `test_run.log`.

Two warnings are harmless and can be ignored:

- `... model of type qwen4_moe ...` from transformers.
- `Error checking compiler version for cl ... exit status 2`, with a short traceback, from torch (only with the
  optional build tools; the kernel still builds).

`HF_HUB_OFFLINE=1` stops the runtime from contacting Hugging Face. The model is already on disk.

---

## 5. Use it

### 5.1 Chat (recommended)

Double-click **`chat_qwen.bat`**. It first asks which runtime (GPU-memory setting) to use:

```
 GPU: NVIDIA GeForce RTX 3080 Ti, 12288 MiB total, 10767 MiB free now

 Which runtime do you want to use?

   1  Balanced   4 GB GPU memory (peak 3.8 GiB)   ~24 tok/s   ~8 GB RAM locked   [default]
   2  Low VRAM   2.5 GB setting  (peak 2.7 GiB)   ~17 tok/s   ~9 GB RAM locked
   3  Fastest    all that fits   (~9.6 GiB)       ~43 tok/s   ~2 GB RAM locked
   4  Custom     type your own GPU-memory budget in GB

Choose 1-4 and press Enter (just Enter = 1):
```

Type a number and press Enter, or just press Enter for the default. Option 4 asks for a number of GB (e.g. `3`
or `5.5`) or `max`. Section 6 explains the trade-off.

From a terminal, `python chat_qwen.py --menu` does the same. `python chat_qwen.py` skips the menu and uses the
`VRAM_GB` setting at the top of `chat_qwen.py`. **`chat_qwen_2.5gb.bat`** skips the menu and starts the
low-VRAM runtime directly.

The model loads once (about 20 seconds) and then stays loaded. Type a message and press Enter. Earlier messages
are remembered, and each new turn only processes the new text, so replies start quickly even in long
conversations.

| Command | What it does |
|---|---|
| `/help` | list the commands |
| `/reset` | forget the conversation (keeps the system prompt) |
| `/system <text>` | set a system prompt, e.g. `/system You are a concise stock-market analyst.` (`/system` alone clears it) |
| `/temp <n>` | randomness: `0` = same answer every time, `0.6`–`1.0` = more varied |
| `/tokens <n>` | longest answer allowed, in tokens (about ¾ of a word each; thinking counts toward it) |
| `/think` | turn step-by-step thinking mode on/off (slower, better on hard problems) |
| `/exit` | quit (Ctrl+C at the prompt also quits) |

- **Pasting long or multi-line text** (an article, a table): type `"""` on its own line, paste, then type `"""`
  again on its own line.
- **Stopping an answer:** press Ctrl+C while the model is writing. This stops that answer, not the chat.
- **In thinking mode** the reasoning is shown under `[thinking]` and the reply under `[answer]`. Only the reply is
  kept in the conversation history.
- **When the context window fills up**, the oldest exchanges are dropped automatically and a note says so.
- **Saved history:** every exchange is appended to `chat_history.txt`, which is not committed to git.

The defaults are set at the top of `chat_qwen.py`:

```python
SYSTEM = None          # default system prompt
MAX_TOKENS = 1024      # longest answer
TEMPERATURE = 0.0
THINKING = False
ROUTER_MODE = "stock"  # "stock" = more accurate, "fast" = quicker
SHOW_STATS = True      # print tokens/second after each answer
HISTORY_FILE = ...     # None = don't save
VRAM_GB = 4            # GPU memory budget in GiB; None = use as much as fits (fastest)
```

### 5.2 From your own Python code

```python
from prompt_qwen import ask

answer = ask("Here is a headline: 'Chipmaker shares slide 6% after weak guidance.' Bullish or bearish?")
print(answer)
```

You can also run `python prompt_qwen.py "your question"`. `ask()` accepts `system=`, `max_tokens=`,
`temperature=`, `thinking=` and `router_mode=`. Each answer is also appended to `answers.txt`.

`ask()` starts a fresh process and reloads the model on **every call** (about 20 seconds each). For many prompts,
load the model once instead, the way `chat_qwen.py` does:

```python
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import run_lamq_windows  # applies the Windows fixes and the speed patch; must come first
from runtime_cuda import eos_ids, open_model, stream_tokens
from runtime_mlx.runtime import encode_messages

with open_model("qwen4-35b-a3b-3.5gb", device="cuda", drafter=False, router_mode="stock") as (model, tok):
    stop = eos_ids(model, tok)
    for question in ["What is 12 * 34?", "Name three stock exchanges."]:
        ids = encode_messages(tok, [{"role": "user", "content": question}], thinking=False)
        out = [t for t in stream_tokens(model, ids, max_tokens=300, eos_ids=stop,
                                        drafter=None, temperature=0.0) if t not in stop]
        print(question, "->", tok.decode(out, skip_special_tokens=True).strip())
```

### 5.3 Command line

`run_lamq_windows.py` takes all the runtime's normal commands. For example:

```powershell
python run_lamq_windows.py generate qwen4-35b-a3b-3.5gb --no-mtp --max-tokens 800 --thinking --system "You are a careful analyst." -p "..."
python run_lamq_windows.py generate --help
```

Pass `--no-mtp`. Everything here was set up and measured without the runtime's optional draft model
("MTP"), and the chat and prompt scripts also run without it.

---

## 6. GPU memory vs. speed

By default the model uses at most **4 GiB of GPU memory**, leaving the rest of the card free for other programs.
The parts of the model that don't fit are kept in system RAM, where the GPU reads them directly. Less GPU memory
means more RAM locked and slower answers.

Measured on the RTX 3080 Ti:

| Setting | GPU memory (peak) | Answer speed | Prompt processing | System RAM locked |
|---|---|---|---|---|
| `max` | ~9.6 GiB | ~43 tokens/s | ~320 tokens/s | ~2.1 GB |
| `4` (default) | 3.8 GiB | ~24 tokens/s (~20 in a 5,000-token conversation) | ~190 tokens/s | ~8.0 GB |
| `2.5` (lowest; `chat_qwen_2.5gb.bat`) | 2.7 GiB | ~17 tokens/s | ~185 tokens/s | ~9.1 GB |
| `2.5` with `LAMQ_PREFILL_STAGE=0` | ~2.4 GiB | ~17 tokens/s | ~25 tokens/s | ~9.1 GB |

The peaks were measured with a 5,300-token prompt.

- **Peak** is the most the whole process uses at any moment, including the brief extra memory needed while a new
  message is being processed.
- **Long conversations add memory:** about 0.2 GiB per 10,000 tokens of conversation. The budget includes room
  for roughly 5,000–10,000 tokens; much longer chats go over it by that amount.
- **The lowest setting is about 2.5:** at that point every expert is in RAM, so any value up to about 2.6 behaves
  the same.

The last row turns off the GPU buffer that long prompts are copied through. That saves about 0.3 GiB but makes
long prompts about 7× slower, so it's only worth it if 2.7 GiB is too much.

To change it:

- **Chat:** pick it in the menu that `chat_qwen.bat` shows at startup. Without the menu, `VRAM_GB` at the top of
  `chat_qwen.py` sets the default (`None` = as much as fits); `chat_qwen_2.5gb.bat` starts the lowest setting
  directly.
- **Everything else:** set the `LAMQ_VRAM_GB` environment variable before starting. For example, in PowerShell:
  ```powershell
  $env:LAMQ_VRAM_GB = "2.5"   # or "max", "6", "3.5", ...
  python run_lamq_windows.py generate qwen4-35b-a3b-3.5gb --no-mtp -p "..."
  ```

On a smaller GPU (e.g. 8 GB), the default 4 is fine. On a 6 GB card, use `2.5` to `3`. With `max`, the patch
leaves 2 GiB of the card free for Windows and other programs.

Why there is a speed ceiling: every generated token has to read at least about 1.5 GB of model weights from GPU
memory. On this card that caps a single conversation at roughly 630 tokens/s, however well the software is tuned.
`CLAUDE.md` has the full calculation.

---

## 7. Tuning which parts stay on the GPU (optional)

The model has 10,240 "experts" and uses only 8 per layer for each token. `expert_usage/qwen4-35b-a3b-3.5gb__stock.json`
records which experts were used most on a mix of 16 prompts (finance, code, math, general questions, translation).
The busiest experts are kept in GPU memory, which makes a big difference at low GPU budgets.

To recalibrate on prompts closer to how you use the model, add them to the `PROMPTS` list in
`calibrate_experts.py` and run:

```powershell
python calibrate_experts.py                 # for router mode "stock" (the default)
python calibrate_experts.py --router fast   # if you use ROUTER_MODE = "fast"
```

This takes a few minutes and overwrites the file in `expert_usage/`. The next model load uses it automatically.
If no usage file exists for the router mode you're running, the patch falls back to a reasonable default order.

---

## 8. Settings reference (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `HF_HUB_OFFLINE` | (set to `1` by the chat/prompt scripts) | never contact Hugging Face |
| `LAMQ_VRAM_GB` | `4` | peak GPU memory budget in GiB for the whole process; `max` = no limit |
| `LAMQ_SPLIT_FAST` | on | `0` turns the speed/memory patch off (very slow, about 1 token/s) |
| `LAMQ_SPLIT_RESERVE_GB` | `2.0` | with `LAMQ_VRAM_GB=max`: GPU memory left free for other programs |
| `LAMQ_SPLIT_GPU_GB` | none | hard cap on the GPU memory used for experts only |
| `LAMQ_SPLIT_USAGE` | `expert_usage/...` | path to a different expert-usage file |
| `LAMQ_PREFILL_STAGE` | on | `0` turns off copying experts to the GPU for long prompts (makes long prompts much slower at low budgets) |
| `LAMQ_PREFILL_STAGE_MIN` | `48` | shortest prompt chunk, in tokens, that gets that copy |
| `LAMQ_BLOCK_DECODE` | on | `0` turns off unpacking weights in row blocks during prompts (raises peak GPU memory by ~0.3 GiB; same results) |
| `LAMQ_PLE_THREADS` | off | `1` keeps the runtime's thread pool for n-gram table reads (slower on Windows) |
| `LAMQ_TUNING` | none | path to a kernel-tuning file, e.g. `tuning\rtx3080ti.json` (tested: no faster) |

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | Update the NVIDIA driver to 580+, then reinstall torch with the `cu130` command from 2.3 (add `--force-reinstall`). |
| `cannot reshape array of size ... into shape ...` | The weights were read in text mode. Always start through `run_lamq_windows.py` (or `import run_lamq_windows` first in your own code), which fixes this. |
| `[run_lamq_windows] split-fast patch not installed` or `[split-fast] not used (...)` | The runtime version differs from the tested one. Reinstall the pinned version from 2.5. |
| Triton complains about a missing C compiler | Reinstall `triton-windows==3.8.0.post29`. The launcher points Triton at its bundled compiler automatically. |
| `[rht] CUDA FWHT unavailable` | Harmless; a slightly slower fallback is used. To get the fast kernel, install the optional tools from 2.6. If they're already installed, delete the `lamq_cuda_fwht_v2` folder under your `torch_extensions` cache and run again. |
| Out of GPU memory | Lower `LAMQ_VRAM_GB` / `VRAM_GB` (e.g. `3`), or close other programs using the GPU. |
| Windows becomes sluggish or the model fails to load with a memory error | Not enough free RAM for the locked part of the model. Raise the GPU budget (less RAM needed) or close programs. |
| Very slow first run | Normal: Triton and the optional CUDA kernel compile once and are cached. |
| Model not found | The model must be in a folder named `qwen4-35b-a3b-3.5gb` inside the repo folder (see 3). |

---

## 10. Files

| File | Purpose |
|---|---|
| `run_lamq_windows.py` | launcher with the Windows fixes; `import run_lamq_windows` applies them without starting the CLI |
| `lamq_split_fast.py` | speed + GPU-memory patch for the split model (loaded by the launcher) |
| `chat_qwen.py` / `chat_qwen.bat` | interactive chat; the `.bat` asks which runtime (GPU-memory setting) to use first |
| `chat_qwen_2.5gb.bat` | the same chat at the lowest GPU-memory setting (~2.7 GiB peak) |
| `prompt_qwen.py` | one-shot prompts from the command line or Python (`ask()`) |
| `calibrate_experts.py` | measures expert usage, writes `expert_usage/` |
| `expert_usage/` | expert-usage counts used to decide what stays on the GPU |
| `tuning/` | kernel-tuning results for the RTX 3080 Ti (not used by default; see `LAMQ_TUNING`) |
| `run_test_prompt.bat` | runs the 17 × 23 test and writes `test_run.log` |
| `install_cuda_torch.bat`, `install_cuda_torch_retry.bat`, `install_triton.bat` | the install steps from section 2 as batch files (they log to `*.log` and then run the test) |
| `check_version.bat`, `torch_check.bat`, `gpu_check.bat` | write diagnostic info to `*.log` files |
| `test.py` | the runtime's generic example (macOS/MLX; not used on Windows) |
| `CLAUDE.md` | detailed technical notes: every fix, measurements, design of the speed patch |
| `CONTRIBUTING.md` | how to propose changes: ground rules, code style, how to test and measure, AI-drafted code |

## License

The scripts in this repository are released under the [MIT License](LICENSE). Copyright (c) 2026
cookiemonters.

The model weights and the LookAtMyQuant runtime are not part of this repository and are not covered by
that license. You download them separately, and each comes with its own license: see the model page on
Hugging Face and the runtime's repository for their terms.
