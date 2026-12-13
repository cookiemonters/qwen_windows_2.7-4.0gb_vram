"""Chat with the local Qwen4-35B-A3B model. The model loads once and stays on the GPU.

Usage:
    python chat_qwen.py --menu     ask which runtime (GPU-memory setting) to use, then chat
                                   (this is what chat_qwen.bat does)
    python chat_qwen.py            chat with the VRAM_GB setting below (or LAMQ_VRAM_GB if set)

Type a message and press Enter. Commands:
    /help            show this list
    /reset           forget the conversation (keeps the system prompt)
    /system <text>   set a new system prompt and reset ("/system" alone clears it)
    /temp <n>        sampling temperature, 0 = deterministic, 0.6-1.0 = more varied
    /tokens <n>      longest answer allowed, in tokens (thinking counts toward it)
    /think           toggle step-by-step thinking mode
    /exit            quit (Ctrl+C at the prompt also quits)

Paste multi-line text (e.g. a news article) by typing \"\"\" on its own line,
pasting, then typing \"\"\" again. Ctrl+C while the model is writing stops that answer.
Every exchange is appended to chat_history.txt.
"""
import os
import sys
import time
from contextlib import closing
from pathlib import Path

# ---------------------------------------------------------------- settings --
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "qwen4-35b-a3b-3.5gb"
SYSTEM = None          # e.g. "You are a concise stock-market analyst."
MAX_TOKENS = 1024      # longest answer allowed, in tokens (about 3/4 of a word each)
TEMPERATURE = 0.0      # 0 = same answer every time; 0.6-1.0 = more varied
THINKING = False       # True = let the model reason step by step before answering
ROUTER_MODE = "stock"  # "stock" = more accurate, "fast" = quicker
SHOW_STATS = True      # print speed (tokens/second) after each answer
HISTORY_FILE = HERE / "chat_history.txt"   # set to None to skip saving
# Peak GPU memory the model may use, in GiB (None = as much as fits, fastest). Measured on the
# RTX 3080 Ti (answer speed, prompt speed, locked system RAM; peaks with a 5,300-token prompt):
#   None -> ~9.6 GiB:      43 tok/s, ~320 tok/s, ~2.1 GB RAM
#   4    -> peak 3.8 GiB:  24 tok/s, ~190 tok/s, ~8.0 GB RAM
#   2.5  -> peak 2.7 GiB:  17 tok/s, ~185 tok/s, ~9.1 GB RAM  (the lowest; chat_qwen_2.5gb.bat)
# Long conversations add ~0.2 GiB per 10,000 tokens. The LAMQ_VRAM_GB environment variable overrides this.
VRAM_GB = 4
# ---------------------------------------------------------------------------

RUNTIMES = [   # (menu label, LAMQ_VRAM_GB value, description)
    ("Balanced", "4", "4 GB GPU memory (peak 3.8 GiB)   ~24 tok/s   ~8 GB RAM locked"),
    ("Low VRAM", "2.5", "2.5 GB setting  (peak 2.7 GiB)   ~17 tok/s   ~9 GB RAM locked"),
    ("Fastest", "max", "all that fits   (~9.6 GiB)       ~43 tok/s   ~2 GB RAM locked"),
]


def _gpu_line():
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        name, total, free = (x.strip() for x in out.splitlines()[0].split(","))
        return f"GPU: {name}, {total} total, {free} free now"
    except Exception:
        return None


def _valid_budget(text):
    text = text.strip().lower()
    if text == "max":
        return text
    try:
        return text if float(text) > 0 else None
    except ValueError:
        return None


def choose_runtime():
    """Ask which GPU-memory setting to use (chat_qwen.bat starts the chat with --menu)."""
    default = next((i for i, r in enumerate(RUNTIMES, 1)
                    if r[1] == ("max" if VRAM_GB is None else str(VRAM_GB))), 1)
    gpu = _gpu_line()
    print(f"\n {gpu}\n" if gpu else "")
    print(" Which runtime do you want to use?\n")
    for i, (label, _, desc) in enumerate(RUNTIMES, 1):
        print(f"   {i}  {label:<10} {desc}" + ("   [default]" if i == default else ""))
    print(f"   {len(RUNTIMES) + 1}  {'Custom':<10} type your own GPU-memory budget in GB\n")
    while True:
        pick = input(f"Choose 1-{len(RUNTIMES) + 1} and press Enter (just Enter = {default}): ").strip()
        pick = pick or str(default)
        if pick in [str(i) for i in range(1, len(RUNTIMES) + 1)]:
            return RUNTIMES[int(pick) - 1][1]
        if pick == str(len(RUNTIMES) + 1):
            while True:
                value = _valid_budget(input("GPU-memory budget in GB (e.g. 3, 5.5, or max): "))
                if value:
                    return value
                print("Please type a number greater than 0, or max.")
        print(f"Please type a number from 1 to {len(RUNTIMES) + 1}.")


for _stream in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never download anything
if "--menu" in sys.argv[1:] and __name__ == "__main__":
    try:
        os.environ["LAMQ_VRAM_GB"] = choose_runtime()
    except (EOFError, KeyboardInterrupt):
        print("\nBye.")
        sys.exit(0)
    print(f"\nUsing LAMQ_VRAM_GB={os.environ['LAMQ_VRAM_GB']}")
os.environ.setdefault("LAMQ_VRAM_GB", "max" if VRAM_GB is None else str(VRAM_GB))

import run_lamq_windows  # noqa: E402,F401  (applies the Windows fixes; does not start the CLI)
from runtime_cuda import eos_ids, open_model, stream_tokens  # noqa: E402
from runtime_mlx.prompt_cache_disk import CudaPromptCache  # noqa: E402
from runtime_mlx.runtime import encode_messages  # noqa: E402
from tokenizers.decoders import DecodeStream  # noqa: E402


class Settings:
    temp = TEMPERATURE
    max_tokens = MAX_TOKENS
    thinking = THINKING
    system = SYSTEM


def read_message():
    """Read one user message; supports multi-line paste between \"\"\" lines."""
    line = input("\nYou> ").lstrip("﻿")   # piped input may start with a byte-order mark
    if line.strip() != '"""':
        return line.strip()
    print('(multi-line mode: paste your text, then type """ on its own line)')
    lines = []
    while True:
        line = input()
        if line.strip() == '"""':
            return "\n".join(lines).strip()
        lines.append(line)


def log(text):
    if HISTORY_FILE:
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(text)


def handle_command(text, s, history):
    """Run a /command. Returns False when the user wants to quit."""
    cmd, _, rest = text.partition(" ")
    cmd, rest = cmd.lower(), rest.strip()
    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        print(__doc__.split("Type a message", 1)[1].split("Every exchange", 1)[0].rstrip())
    elif cmd == "/reset":
        history.clear()
        print("Conversation cleared.")
        log("[reset]\n")
    elif cmd == "/system":
        s.system = rest or None
        history.clear()
        print(f"System prompt {'set' if s.system else 'cleared'}; conversation cleared.")
        log(f"[system] {s.system}\n" if s.system else "[system cleared]\n")
    elif cmd == "/temp":
        try:
            value = float(rest)
            if not 0 <= value <= 2:
                raise ValueError
            s.temp = value
            print(f"Temperature = {value}")
        except ValueError:
            print("Usage: /temp <number from 0 to 2>")
    elif cmd == "/tokens":
        try:
            value = int(rest)
            if value < 1:
                raise ValueError
            s.max_tokens = value
            print(f"Max answer length = {value} tokens")
        except ValueError:
            print("Usage: /tokens <positive whole number>")
    elif cmd == "/think":
        s.thinking = not s.thinking
        print(f"Thinking mode {'on' if s.thinking else 'off'}")
    else:
        print("Unknown command. Type /help.")
    return True


def build_prompt(tokenizer, s, history, limit):
    """Encode the conversation, dropping the oldest exchanges if it won't fit.
    Returns (token ids or None if even the newest message alone is too long, exchanges dropped)."""
    dropped = 0
    while True:
        messages = ([{"role": "system", "content": s.system}] if s.system else []) + history
        ids = encode_messages(tokenizer, messages, thinking=s.thinking)
        if len(ids) + s.max_tokens - 1 <= limit:
            return ids, dropped
        if len(history) <= 1:
            return None, dropped
        del history[:2]
        dropped += 1


def generate(model, tokenizer, ids, s, stop_ids, think_end_id, prompt_cache=None):
    """Stream one reply to the screen. Returns (answer, reasoning, info dict)."""
    decoder = DecodeStream(skip_special_tokens=True)
    stats = {}
    reasoning, answer = [], []
    in_reasoning = s.thinking      # with thinking on, the prompt already opens <think>
    count, finish = 0, "length"
    print("\nQwen> " + ("[thinking]\n" if in_reasoning else ""), end="", flush=True)
    try:
        with closing(stream_tokens(model, ids, max_tokens=s.max_tokens, eos_ids=stop_ids, drafter=None,
                                   prompt_cache=prompt_cache,
                                   temperature=s.temp, stats_out=stats)) as tokens:
            for tid in tokens:
                if tid in stop_ids:
                    finish = "stop"
                    break
                count += 1
                if tid == think_end_id:
                    if in_reasoning:
                        in_reasoning = False
                        print("\n[answer]\n", end="", flush=True)
                    continue
                piece = decoder.step(tokenizer.backend_tokenizer, tid) or ""
                if not piece:
                    continue
                if not in_reasoning and not answer:
                    piece = piece.lstrip()     # drop the blank lines after </think>
                    if not piece:
                        continue
                (reasoning if in_reasoning else answer).append(piece)
                print(piece, end="", flush=True)
    except KeyboardInterrupt:
        finish = "stopped"
        print("\n[stopped]", end="")
    print()
    if in_reasoning and not answer:    # ran out of tokens (or stopped) while still thinking
        print("[note: the model was still thinking when it stopped; raise /tokens for a full answer]")
    info = {"tokens": count, "finish": finish, "prompt": len(ids),
            "tps": stats.get("decode_tokens_per_second") or 0.0,
            "cached": stats.get("prompt_cached_tokens") or 0, "prompt_s": stats.get("prompt_s") or 0.0}
    return "".join(answer).strip(), "".join(reasoning).strip(), info


def main():
    s = Settings()
    print(f"Loading {MODEL_DIR.name} on the GPU (about 20 seconds)...", flush=True)
    t0 = time.time()
    with open_model(str(MODEL_DIR), device="cuda", drafter=False, router_mode=ROUTER_MODE) as (model, tokenizer):
        stop_ids = eos_ids(model, tokenizer)
        think_end_id = tokenizer.convert_tokens_to_ids("</think>")
        limit = model.context_limit
        print(f"Ready in {time.time() - t0:.0f}s (context window {limit} tokens). Type /help for commands.",
              flush=True)
        history = []          # alternating user/assistant messages (answers only, no reasoning)
        # Keeps the processed state of the last prompts (in RAM) so the next turn only processes
        # the new tokens instead of the whole conversation again.
        prompt_cache = CudaPromptCache(max_entries=2, min_tokens=32)
        log(f"\n===== chat started {time.strftime('%Y-%m-%d %H:%M')} =====\n")
        if s.system:
            log(f"[system] {s.system}\n")

        while True:
            try:
                user = read_message()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user:
                continue
            if user.startswith("/"):
                if not handle_command(user, s, history):
                    break
                continue

            history.append({"role": "user", "content": user})
            ids, dropped = build_prompt(tokenizer, s, history, limit)
            if dropped:
                print(f"[note: dropped {dropped} oldest exchange(s) to fit the context window]")
            if ids is None:
                print("[error] That message is too long for the context window. "
                      "Shorten it or lower /tokens.")
                history.pop()
                continue

            answer, reasoning, info = generate(model, tokenizer, ids, s, stop_ids, think_end_id, prompt_cache)
            if SHOW_STATS and info["tokens"]:
                print(f"[{info['tokens']} tokens, {info['tps']:.1f} tok/s, "
                      f"prompt {info['prompt']} tokens ({info['cached']} reused, {info['prompt_s']:.2f}s), "
                      f"stop={info['finish']}]")
            if not answer:        # nothing usable came back: forget this exchange
                history.pop()
                continue
            history.append({"role": "assistant", "content": answer})
            log(f"\nYou> {user}\n"
                + (f"\n[thinking] {reasoning}\n" if reasoning else "")
                + f"\nQwen> {answer}\n")

    print("Bye.")


if __name__ == "__main__":
    main()
