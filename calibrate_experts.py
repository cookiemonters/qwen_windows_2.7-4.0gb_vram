"""Measure how often each expert is used, so lamq_split_fast can keep the busiest ones in VRAM.

Run once per model / router mode (takes a few minutes):
    python calibrate_experts.py                  -> stock router
    python calibrate_experts.py --router fast

It lets the model answer a varied set of prompts, then replays prompt + answer through the model
while counting which experts the router picks in every layer. The counts are written to
expert_usage/<model folder>__<router>.json, which lamq_split_fast.py reads at load time.
Add your own typical prompts to PROMPTS for a placement tuned to how you use the model.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_lamq_windows  # noqa: E402,F401
import lamq_split_fast  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from runtime_cuda import eos_ids, open_model, stream_tokens  # noqa: E402
from runtime_cuda.qwen4 import model as qm  # noqa: E402
from runtime_mlx.runtime import encode_messages  # noqa: E402

PROMPTS = [
    "Explain how a covered call options strategy works and when it loses money.",
    "Write a Python function that computes the maximum drawdown of a price series, with comments.",
    "Summarize the causes of the 2008 financial crisis in a few paragraphs.",
    "What is 1234 * 5678? Show the long multiplication step by step.",
    "Give me a recipe for a quick vegetarian pasta dinner.",
    "Compare index funds and actively managed funds for a beginner investor.",
    "Translate into German and French: 'The market closed higher today on strong earnings.'",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Here is a headline: 'Chipmaker shares slide 6% after weak guidance.' Is this bullish or bearish, and why?",
    "Explain the difference between RSI and MACD indicators and how traders use them.",
    "Write a SQL query that finds the top 5 customers by total order value in 2025.",
    "What are the main risks of using leverage when trading futures?",
    "Solve for x: 3x^2 - 12x + 9 = 0. Explain each step.",
    "Draft a polite email asking a colleague to review a quarterly report by Friday.",
    "Describe how a central bank raising interest rates usually affects bond prices and stocks.",
    "List pros and cons of dollar-cost averaging versus lump-sum investing.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "qwen4-35b-a3b-3.5gb"))
    ap.add_argument("--router", default=None, help="router mode (default: the model's default)")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--per-prompt", action="store_true", help="also store per-prompt counts (for validation)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    with open_model(args.model, device="cuda", drafter=False, router_mode=args.router) as (m, tok):
        t = m.target
        router = t.active_router_mode or "stock"
        stop = eos_ids(m, tok)
        seqs = []
        for i, p in enumerate(PROMPTS):
            ids = encode_messages(tok, [{"role": "user", "content": p}])
            out = [x for x in stream_tokens(m, ids, max_tokens=args.max_tokens, eos_ids=stop, drafter=None) if x not in stop]
            seqs.append(ids + out)
            print(f"[{i + 1}/{len(PROMPTS)}] {len(out)} tokens: {p[:60]}", flush=True)

        counts = torch.zeros(len(t.layers), t.layers[0].mlp.E, device=t.device)
        orig = qm.PackedQwen4MoE.__call__

        def counting_call(self, hidden_states):
            x = hidden_states.reshape(-1, hidden_states.shape[-1])
            probs = F.softmax(F.linear(x.float(), self.router_w), dim=-1)
            idx = torch.topk(probs, self.cfg.num_experts_per_tok, dim=-1)[1].reshape(-1)
            counts[self.layer_idx].index_add_(0, idx, torch.ones(idx.numel(), device=idx.device))
            return orig(self, hidden_states)

        per_prompt = []
        qm.PackedQwen4MoE.__call__ = counting_call
        try:
            for seq in seqs:
                before = counts.clone()
                cache = t.make_cache(max_seq=len(seq) + 64, max_needed=len(seq) + 64)
                for s in range(0, len(seq), 256):
                    t.forward(torch.tensor([seq[s:s + 256]]), cache=cache, use_cuda_graph=False, logits_mode="none")
                if args.per_prompt:
                    per_prompt.append((counts - before).cpu().tolist())
        finally:
            qm.PackedQwen4MoE.__call__ = orig

    model_dir = Path(args.model)
    out = Path(args.out) if args.out else lamq_split_fast.usage_path(model_dir, router)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"model": model_dir.name, "router_mode": router, "tokens": int(sum(len(s) for s in seqs)),
            "prompts": len(seqs), "created": time.strftime("%Y-%m-%d %H:%M"), "counts": counts.cpu().tolist()}
    if per_prompt:
        data["per_prompt"] = per_prompt
    out.write_text(json.dumps(data))
    print(f"wrote {out} ({data['tokens']} tokens, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
