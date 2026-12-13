# Contributing

Thanks for helping. This repo runs a compressed Qwen4-35B-A3B model on Windows with NVIDIA GPUs, by
patching the LookAtMyQuant runtime at load time. Most changes touch speed, GPU memory or correctness, so
the main rule is: **measure before and after, and show the numbers.**

## Before you start

- Get a working setup first: follow [README.md](README.md) sections 2–4, until the test prompt answers 391.
- For anything bigger than a typo or small fix, open an issue first and describe the problem and your plan.
  A change to the speed patch can cost hours of measuring, so agree on the approach before that work.
- [CLAUDE.md](CLAUDE.md) has the detailed technical notes: every Windows fix, how the speed patch works, and
  all past measurements. Read the relevant part before changing that area.

## Ground rules

- **Never commit model weights, chat transcripts or logs.** `.gitignore` already covers the model folders,
  `chat_history.txt`, `answers.txt` and `*.log`. Check `git status` before every commit; nothing should be
  bigger than a few MB.
- **Never commit secrets or personal paths.** No API keys or tokens. Use paths relative to the repo
  (`Path(__file__).parent`), not `C:\Users\<name>\...`.
- **Don't modify the installed runtime package.** All runtime changes are in-memory patches, in
  `run_lamq_windows.py` (Windows fixes) or `lamq_split_fast.py` (speed and memory). Anyone can then
  reproduce your setup by installing the pinned runtime version from README section 2.5.
- **Patches must fail safe.** If a patch can't apply (for example on a different runtime version), it
  prints one clear line to stderr and the model still runs the original way. Look at how
  `run_lamq_windows.py` wraps each fix in `try`/`except` and keeps going.
- **No new dependencies without discussion.** The scripts use the Python standard library plus what the
  runtime already installs (torch, triton, numpy, tokenizers, transformers, huggingface_hub).

## Code style

- Python 3.11. Follow the style of the file you're editing. Keep lines under about 110 characters.
- Every new setting is an environment variable with a `LAMQ_` prefix and a safe default. Document it in
  three places: the module docstring, README section 8, and CLAUDE.md.
- Write comments that explain *why*, including any measurement that led to a choice (for example
  "1.0 GiB: measured peak overhead 0.75 GiB with a 5,300-token prompt").
- Batch files (`.bat`): Windows line endings (CRLF), start with `cd /d "%~dp0"`, set
  `HF_HUB_OFFLINE=1` and `PYTHONIOENCODING=utf-8`, and end with `pause` so the window stays open.
- Keep `import run_lamq_windows` free of side effects beyond applying the fixes. Other scripts import it.

## Testing your change

There is no automated test suite yet, because almost everything needs the GPU and the 18.6 GB model.
Run the checks that fit your change and paste the results into the pull request.

**Every change:**

```bash
python run_lamq_windows.py generate qwen4-35b-a3b-3.5gb --no-mtp --max-tokens 400 -p "What is 17 times 23? Show your working briefly."
```

The answer must end with 391, and the `[split-fast]` lines must show the patch loaded.

**Changes to model maths or weights** (decoding, kernels, expert placement):
- If the change should give *exactly* the same numbers, prove it: compare old and new outputs with
  `torch.equal` on real inputs from a real prompt, not random ones. The blockwise weight decoding was
  checked this way on all 426 calls of a prompt.
- If small differences are expected, compare against the original path (`LAMQ_SPLIT_FAST=0`) and report
  the relative error. Bfloat16-level differences (about 0.006) are fine.

**Changes to speed or GPU memory:**
- Run with a long prompt (about 5,000 tokens), not just a short one. The memory peak happens while a
  prompt is being processed.
- Measure the peak with PyTorch's counters (`torch.cuda.max_memory_reserved()`), plus about 0.3 GiB for
  the CUDA context. `nvidia-smi` numbers include other programs and drift by ±0.3 GiB on a desktop.
- Report answer speed (tokens/s), prompt speed (tokens/s), peak GPU memory and locked RAM, for at least
  the default `LAMQ_VRAM_GB=4` and the setting you changed. Include your GPU, driver and RAM.
- If the numbers in README section 6 or CLAUDE.md change, update them in the same pull request.

**Chat or scripts:** run them through their `.bat` launcher too, not only from a terminal. Input that is
piped in behaves differently from typed input, so check interactive features by hand.

## Code drafted by AI models

You may use the local Qwen model (`qwen_draft.py`) or other AI tools to draft code. The same review rules
apply as for your own code, plus:

- Never commit a draft unreviewed. Read it, run it and test it. Drafts from this heavily compressed model
  often look right but aren't: one sort-and-search draft passed a quick read and failed 12 of 23 tests.
- Keep the drafts, tests and notes in `qwen_tests/<task>/` (see the Qwen guide in CLAUDE.md).
- Say in the pull request which parts came from a model and what you fixed.

## Commits and pull requests

- One logical change per commit. Keep runtime changes separate from documentation tweaks.
- Commit messages: a short summary line in the imperative, optionally starting with the area
  (`README: update repo name`, `chat_qwen.bat: ask which runtime to use at startup`). Add a body that
  explains why and includes the key measurements.
- Work on a branch and open a pull request against `main`. In the description, say what changed, why,
  and paste the test results from the section above.

## Reporting a problem

Open an issue with:

- your GPU, NVIDIA driver version, system RAM and Windows version;
- the command you ran and the `LAMQ_VRAM_GB` setting (or chat menu choice);
- the full output, especially the `[split-fast]` and `[run_lamq_windows]` lines. `run_test_prompt.bat`
  collects versions and GPU details into `test_run.log`; attach that file.

Check the README troubleshooting table (section 9) first; many common problems are listed there.

## Model weights and licences

The model weights come from Hugging Face under their own licence. Don't upload them to this repo or
elsewhere. The LookAtMyQuant runtime is a separate project; report problems in the runtime itself to its
authors, and keep the fixes for running it on Windows here.
