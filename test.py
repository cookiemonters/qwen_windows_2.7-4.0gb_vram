from runtime_mlx import Runtime

rt = Runtime.load(
    "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
    router_mode="stock",  # or "fast"
)
for chunk in rt.stream("Solve 3x + 4y = 31 and 5x - 2y = 17.", max_tokens=512, thinking=True):
    print(chunk.text, end="", flush=True)