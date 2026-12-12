"""Send a prompt to the local Qwen4-35B-A3B (3.5 GB) model and print the answer.

Usage:
    python prompt_qwen.py                       -> uses PROMPT below
    python prompt_qwen.py "What is 12 * 34?"    -> uses the prompt you type

Or import it from another script:
    from prompt_qwen import ask
    answer = ask("Summarize this headline: ...")
"""
import os
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------- settings --
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "qwen4-35b-a3b-3.5gb"   # the downloaded model folder
LAUNCHER = HERE / "run_lamq_windows.py"   # Windows fixes + CUDA runtime

PROMPT = "What is 17 times 23? Show your working briefly."
SYSTEM = None          # e.g. "You are a concise stock-market analyst."
MAX_TOKENS = 512       # longest answer allowed, in tokens (about 3/4 of a word each)
TEMPERATURE = 0.0      # 0 = same answer every time; 0.6-1.0 = more varied
THINKING = False       # True = let the model reason step by step before answering
ROUTER_MODE = "stock"  # "stock" = more accurate, "fast" = quicker
SAVE_TO = HERE / "answers.txt"   # set to None to skip saving
# ---------------------------------------------------------------------------


def ask(prompt, *, system=SYSTEM, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
        thinking=THINKING, router_mode=ROUTER_MODE, show=True):
    """Run one prompt through the model and return the answer text."""
    cmd = [sys.executable, str(LAUNCHER), "generate", str(MODEL_DIR),
           "--no-mtp", "--router-mode", router_mode,
           "--max-tokens", str(max_tokens), "--temp", str(temperature),
           "-p", prompt]
    if system:
        cmd += ["--system", system]
    if thinking:
        cmd.append("--thinking")

    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, cwd=HERE)
    chunks = []
    while True:                       # stream the answer as it is written
        piece = proc.stdout.read1(256) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
        if not piece:
            break
        text = piece.decode("utf-8", errors="replace")
        chunks.append(text)
        if show:
            print(text, end="", flush=True)
    errors = proc.stderr.read().decode("utf-8", errors="replace")
    proc.wait()
    if show:
        print()
    if proc.returncode != 0:
        raise RuntimeError(f"model run failed (exit {proc.returncode}):\n{errors[-3000:]}")
    return "".join(chunks).strip()


if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or PROMPT
    print(f">>> {prompt}\n")
    answer = ask(prompt)
    if SAVE_TO:
        with open(SAVE_TO, "a", encoding="utf-8") as f:
            f.write(f">>> {prompt}\n{answer}\n\n")
