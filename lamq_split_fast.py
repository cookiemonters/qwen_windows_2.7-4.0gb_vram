"""Fast decode for LookAtMyQuant Qwen4 *split* checkpoints on CUDA (in-memory patch).

Why: for `qwen4-packed-1-split` models the runtime keeps "cold" experts on disk and runs every
token through a per-expert Python loop (CPU sync per layer, small host->GPU copies per expert,
no CUDA graphs). Whole-model packs instead use one fused `MoESideGEMV` kernel per side and a
full-step CUDA graph, but this machine's VRAM is too small for a whole-model pack.

What this does, once at load time (after `Qwen4CUDAModel.__init__`):
  * treats all experts alike (the pack's "hot" set and the on-disk "cold" set) and ranks them by
    measured routing frequency per byte (expert_usage/*.json from calibrate_experts.py);
  * puts the busiest experts into ONE exact-size VRAM arena (no allocator fragmentation) and the
    rest into ONE pinned, CUDA-registered RAM buffer that the GPU reads directly (UVA zero-copy);
  * builds the fused `MoESideGEMV` routing for all 256 experts per layer, enables `_fast_moe`,
    and lets the runtime use its full-step CUDA-graph decode.
Model weights and math are unchanged; only where expert weights live and which kernel runs.

Settings (environment variables):
  LAMQ_SPLIT_FAST=0           disable this patch (original slow path)
  LAMQ_SPLIT_RESERVE_GB=2.0   VRAM kept free for KV cache, activations, CUDA graphs and other apps.
                              Measured on the RTX 3080 Ti: 1.5-3.0 GiB all decode at ~39-42 tok/s
                              (usage placement keeps 97-99.7% of expert traffic in VRAM either way);
                              1.5 was slowest (card nearly full). The runtime switches the KV cache
                              to q8/q4 by itself if a long context needs more than is free.
  LAMQ_VRAM_GB=<n>|max        PEAK VRAM target for the whole process (CUDA context, weights, KV,
                              experts, per-turn transients). run_lamq_windows.py defaults it to 4;
                              'max' = use what fits (fastest). RTX 3080 Ti, 5.3k-token prompt:
                              4 -> peak 3.8 GiB, 24 tok/s answers, ~190 tok/s prompts, ~8.0 GB
                              pinned RAM; 2.5 (minimum, all experts in RAM) -> 2.7 GiB, 17 tok/s,
                              ~185 tok/s, ~9.1 GB; 'max' -> ~9.6 GiB, 43 tok/s, ~2.1 GB RAM.
  LAMQ_SPLIT_GPU_GB=<n>       cap on VRAM used for experts alone (default: as much as fits)
  LAMQ_SPLIT_USAGE=<path>     expert usage file to use instead of the default location
  LAMQ_PREFILL_STAGE=0        no VRAM buffer for prompt chunks (-0.3 GiB, ~7x slower long prompts)
  LAMQ_BLOCK_DECODE=0         decode dense weights for prompt chunks in one piece (+0.26 GiB peak)

The installed package is not modified. `install()` is called by run_lamq_windows.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

_GIB = 1 << 30
_MIB = 1 << 20
_ALIGN = 256
_HERE = Path(__file__).resolve().parent
_SIDES = ("gu", "dn")
_NP_DTYPES = {"uint8": np.uint8, "int8": np.int8, "int32": np.int32, "uint32": np.uint32,
              "float16": np.float16, "float32": np.float32}


def _log(msg: str) -> None:
    print(f"[split-fast] {msg}", file=sys.stderr, flush=True)


class _Unsupported(Exception):
    pass


def _aligned(n: int) -> int:
    return (int(n) + _ALIGN - 1) // _ALIGN * _ALIGN


def _nbytes(shape, dtype: torch.dtype) -> int:
    return int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size()


class _Arena:
    """One flat byte buffer handed out in aligned, typed pieces."""

    def __init__(self, buf: torch.Tensor):
        self.buf, self.nbytes, self.used = buf, buf.numel(), 0

    def take(self, shape, dtype: torch.dtype) -> torch.Tensor:
        start, n = _aligned(self.used), _nbytes(shape, dtype)
        if start + n > self.nbytes:
            raise _Unsupported("arena too small")
        self.used = start + n
        return self.buf[start:start + n].view(dtype).view(tuple(shape))


class _HostArena(_Arena):
    """Pinned host memory registered with CUDA (GPU-readable via UVA), exactly sized."""

    def __init__(self, nbytes: int):
        super().__init__(torch.empty(max(int(nbytes), _ALIGN), dtype=torch.uint8))
        rc = torch.cuda.cudart().cudaHostRegister(self.buf.data_ptr(), self.nbytes, 3)  # portable | mapped
        if int(rc) != 0:
            raise _Unsupported(f"cudaHostRegister failed ({rc})")
        self._finalizer = weakref.finalize(self, _HostArena._unregister, self.buf)

    @staticmethod
    def _unregister(buf: torch.Tensor) -> None:
        try:
            torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())
        except Exception:
            pass


class _Staging:
    """Reusable registered host buffer for fast host->GPU uploads during conversion."""

    def __init__(self):
        self.arena: _HostArena | None = None

    def get(self, nbytes: int) -> _HostArena:
        if self.arena is None or self.arena.nbytes < nbytes:
            self.close()
            self.arena = _HostArena(max(nbytes, 64 * _MIB))
        self.arena.used = 0
        return self.arena

    def close(self) -> None:
        if self.arena is not None:
            self.arena._finalizer()
            self.arena = None


def _probe_registered_uva(arena: _HostArena, device: torch.device) -> bool:
    """Check that a Triton kernel can read and write the registered host buffer."""
    from runtime_cuda.qwen4.triton_kernels import _probe_cuda_uva_kernel

    host = arena.buf[:16].view(torch.int8)
    host.zero_()
    readback = torch.empty(16, dtype=torch.int8, device=device)
    with torch.cuda.device(device):
        _probe_cuda_uva_kernel[(1,)](host, readback, num_warps=1)
        torch.cuda.synchronize(device)
    expected = torch.arange(1, 17, dtype=torch.int8)
    return torch.equal(host, expected) and torch.equal(readback.cpu(), expected)


# ----------------------------------------------------------------------------- usage data --

def usage_path(model_dir, router_mode: str | None) -> Path:
    """Where calibrate_experts.py stores expert usage counts for a model + router mode."""
    return _HERE / "expert_usage" / f"{Path(model_dir).name}__{router_mode or 'stock'}.json"


def _load_usage(model) -> np.ndarray | None:
    """[layers, experts] routed counts from calibrate_experts.py, or None if not calibrated."""
    path = Path(os.environ.get("LAMQ_SPLIT_USAGE") or usage_path(model.packed_dir, model.active_router_mode))
    try:
        data = json.loads(path.read_text())
        counts = np.asarray(data["counts"], dtype=np.float64)
        if counts.shape != (len(model.layers), model.layers[0].mlp.E):
            raise ValueError(f"shape {counts.shape} does not match this model")
    except FileNotFoundError:
        _log(f"no expert usage file ({path.name}); using the pack's hot set + id order. "
             "Run calibrate_experts.py once for usage-based placement (much less PCIe traffic).")
        return None
    except Exception as exc:
        _log(f"ignoring expert usage file {path}: {exc}")
        return None
    _log(f"expert placement by measured usage ({path.name}, {data.get('tokens', '?')} tokens)")
    return counts


# ------------------------------------------------------------------------------ helpers --

def _side_info(mlp, side):
    """(format ids, hot slots, slab dict, luts, m, n) for one side of an MoE layer."""
    I, H = mlp.I, mlp.H
    if side == "gu":
        return mlp.gu_fmt, mlp.gu_slot, mlp.gu_slabs, mlp.gu_luts, 2 * I, H
    return mlp.dn_fmt, mlp.dn_slot, mlp.dn_slabs, mlp.dn_luts, H, I


def _signs(bits, width: int) -> np.ndarray:
    from runtime_cuda.qwen4.codec import unpack_signs_np

    return unpack_signs_np(bits, width).astype(np.float32)


def _torch_dtype(np_dtype) -> torch.dtype:
    return torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype


def _check_layer(model, li: int) -> None:
    """Raise _Unsupported if this layer can't use the fused kernel (nothing is modified)."""
    from runtime_cuda.inkling.gemv import MoESideGEMV
    from runtime_cuda.qwen4.codec import ID_TO_FMT
    from runtime_cuda.qwen4.model import _can_use_dense_stage

    mlp = model.layers[li].mlp
    for side in _SIDES:
        fmt_ids, slots, slabs_dict, _, _, n_dim = _side_info(mlp, side)
        formats = {ID_TO_FMT[int(f)] for f in fmt_ids}
        for f in formats:
            if f == "nvfp4r" or not _can_use_dense_stage(f, n_dim, model.device):
                raise _Unsupported(f"layer {li} {side}: format {f} has no fused kernel")
        hot_formats = {ID_TO_FMT[int(fmt_ids[e])] for e in range(mlp.E) if int(slots[e]) >= 0}
        if not hot_formats <= set(slabs_dict):
            raise _Unsupported(f"layer {li} {side}: hot experts without a slab")
        if 2 * len(formats) > MoESideGEMV.NV_SLAB:   # one VRAM + one RAM slab per format
            raise _Unsupported(f"layer {li} {side}: too many formats for the fused kernel")


def _row_specs(model) -> dict:
    """{(layer, side, fmt): (codes row shape, codes dtype, scales row shape, scales dtype)}."""
    from runtime_cuda.qwen4.codec import ID_TO_FMT

    specs = {}
    cs = model.cold_store
    for li, L in enumerate(model.layers):
        mlp = L.mlp
        for side in _SIDES:
            fmt_ids, _, slabs_dict, _, _, _ = _side_info(mlp, side)
            for f, d in slabs_dict.items():
                specs[(li, side, f)] = (tuple(d["codes"].shape[1:]), d["codes"].dtype,
                                        tuple(d["scales"].shape[1:]), d["scales"].dtype)
            for e, ent in cs._index.get(li, {}).items():
                f = ent["gu_fmt"] if side == "gu" else ent["dn_fmt"]
                parts = {p["name"]: p for p in ent["parts"] if p["side"] == side}
                spec = (tuple(parts["codes"]["shape"]), _torch_dtype(_NP_DTYPES[parts["codes"]["dtype"]]),
                        tuple(parts["scales"]["shape"]), _torch_dtype(_NP_DTYPES[parts["scales"]["dtype"]]))
                old = specs.setdefault((li, side, f), spec)
                if (_nbytes(old[0], old[1]), _nbytes(old[2], old[3])) != (_nbytes(spec[0], spec[1]), _nbytes(spec[2], spec[3])):
                    raise _Unsupported(f"layer {li} {side} {f}: hot and cold expert layouts differ")
            for e in range(mlp.E):
                if (li, side, ID_TO_FMT[int(fmt_ids[e])]) not in specs:
                    raise _Unsupported(f"layer {li} {side}: no layout for expert {e}")
    return specs


def _row_bytes(spec) -> int:
    return _nbytes(spec[0], spec[1]) + _nbytes(spec[2], spec[3])


def _read_layer_cold(cs, li: int) -> dict:
    """Read a layer's whole cold-expert file in one go; return zero-copy numpy views per expert
    (same layout `ColdExpertBlobStore._get` parses, without its per-expert reads and copies).
    Safe to run for different layers in parallel threads: each layer has its own fd, nothing else
    reads these files during conversion, and FileIO.readinto releases the GIL."""
    idx = cs._index.get(li, {})
    if not idx:
        return {}
    end = max(ent["offset"] + ent["nbytes"] for ent in idx.values())
    raw = bytearray(end)
    view = memoryview(raw)
    with open(cs._fds[li], "rb", buffering=0, closefd=False) as f:
        f.seek(0)
        pos = 0
        while pos < end:
            n = f.readinto(view[pos:])
            if not n:
                raise OSError(f"short read in cold file of layer {li}")
            pos += n
    out = {}
    for e, ent in idx.items():
        pos, d = ent["offset"], {"gu": {}, "dn": {}}
        for part in ent["parts"]:
            dt = np.dtype(_NP_DTYPES[part["dtype"]])
            d[part["side"]][part["name"]] = np.frombuffer(
                raw, dtype=dt, count=part["nbytes"] // dt.itemsize, offset=pos).reshape(part["shape"])
            pos += part["nbytes"]
        out[e] = d
    return out


class _Int8Signs:
    """Per-expert +/-1 sign table stored as int8 (4x smaller than fp32, exact).

    The fused MoE path only ever calls `.index_select(0, expert_ids)` on these tables and feeds the
    result to the FWHT kernels, which need fp32, so the gathered rows are converted on the fly."""

    def __init__(self, table: torch.Tensor):
        self.table = table

    def index_select(self, dim: int, index: torch.Tensor) -> torch.Tensor:
        return self.table.index_select(dim, index).float()


def _hot_slabs_to_cpu(mlp) -> None:
    """Move one MoE layer's pack-'hot' expert slabs to the CPU right after the layer is built, so
    the next layers reuse that VRAM instead of it becoming allocator holes later."""
    for slabs in (mlp.gu_slabs, mlp.dn_slabs):
        for d in slabs.values():
            for k in list(d):
                d[k] = d[k].cpu()
    mlp._lamq_hot_on_cpu = True


def _hot_slabs_to_gpu(model) -> None:
    """Undo _hot_slabs_to_cpu (used if the conversion turns out not to be possible)."""
    for L in model.layers:
        if getattr(L.mlp, "_lamq_hot_on_cpu", False):
            for slabs in (L.mlp.gu_slabs, L.mlp.dn_slabs):
                for d in slabs.values():
                    for k in list(d):
                        d[k] = d[k].to(model.device)
            L.mlp._lamq_hot_on_cpu = False


def _fill(dst: torch.Tensor, rows: list) -> None:
    """Write numpy rows into a CPU tensor row by row (no intermediate stack)."""
    view = dst.numpy()
    for k, r in enumerate(rows):
        view[k] = r


# ----------------------------------------------------------------------------- planning --

def _plan(model, specs: dict, usage: np.ndarray | None, budget: int):
    """Choose VRAM or RAM for every expert. Returns (placement {(li,e): bool on_gpu}, sizes).

    With usage counts, experts are ranked by routes per byte and VRAM is filled from the top
    across all layers (fractional-knapsack greedy: minimizes expected PCIe bytes per token)."""
    from runtime_cuda.qwen4.codec import ID_TO_FMT

    sizes = {}
    for li, L in enumerate(model.layers):
        mlp = L.mlp
        for e in range(mlp.E):
            sizes[(li, e)] = (_row_bytes(specs[(li, "gu", ID_TO_FMT[int(mlp.gu_fmt[e])])])
                              + _row_bytes(specs[(li, "dn", ID_TO_FMT[int(mlp.dn_fmt[e])])]))
    if usage is not None:
        order = sorted(sizes, key=lambda k: -(usage[k] + 0.5) / sizes[k])
    else:   # no measurements: the pack's hot experts first, then cold ones spread evenly over layers
        rank = {}
        for li, L in enumerate(model.layers):
            cold = [e for e in range(L.mlp.E) if int(L.mlp.gu_slot[e]) < 0]
            rank.update({(li, e): r for r, e in enumerate(cold)})
        order = sorted(sizes, key=lambda k: (k in rank, rank.get(k, 0), k[0]))
    placement, used = {}, 0
    for key in order:
        on_gpu = used + sizes[key] <= budget
        placement[key] = on_gpu
        used += sizes[key] if on_gpu else 0
    return placement, sizes


def _layout(model, specs, placement):
    """Per (layer, side, fmt): (VRAM expert list, RAM expert list); plus total arena bytes."""
    from runtime_cuda.qwen4.codec import ID_TO_FMT

    groups, gpu_bytes, host_bytes, host_per_layer = {}, 0, 0, {}
    for li, L in enumerate(model.layers):
        mlp = L.mlp
        for side in _SIDES:
            fmt_ids = mlp.gu_fmt if side == "gu" else mlp.dn_fmt
            for e in range(mlp.E):
                g = groups.setdefault((li, side, ID_TO_FMT[int(fmt_ids[e])]), ([], []))
                g[0 if placement[(li, e)] else 1].append(e)
    for key, (g_es, h_es) in groups.items():
        sc, dc, ss, ds = specs[key]
        for es, is_gpu in ((g_es, True), (h_es, False)):
            if es:
                n = _aligned(_nbytes((len(es), *sc), dc)) + _aligned(_nbytes((len(es), *ss), ds))
                if is_gpu:
                    gpu_bytes += n
                else:
                    host_bytes += n
                    host_per_layer[key[0]] = host_per_layer.get(key[0], 0) + n
    # Prompt processing copies one layer's RAM experts at a time into a shared VRAM buffer.
    stage_bytes = max(host_per_layer.values(), default=0)
    return groups, gpu_bytes, host_bytes, stage_bytes


def _table_bytes(model) -> int:
    mlp = model.layers[0].mlp
    E, H, I = mlp.E, mlp.H, mlp.I
    return len(model.layers) * (_aligned(E * 2 * I) + _aligned(E * H) + _aligned(E * I))   # int8 signs


# ------------------------------------------------------------------------------ building --

def _build_layer(model, li, cold, hot, groups, specs, vram: _Arena, host: _Arena | None, staging: _Staging,
                 pf_stage: _Arena | None = None):
    """Build the fused routing for one layer from its hot (CPU numpy) and cold (numpy) experts.

    If the layer has RAM-resident experts and `pf_stage` (a VRAM buffer shared by all layers) is
    given, also build a prompt-processing variant whose RAM slabs point into that buffer, plus the
    list of (RAM slab, buffer view) copies to make before using it."""
    from runtime_cuda.inkling.gemv import MoESideGEMV
    from runtime_cuda.qwen4.codec import ID_TO_FMT

    mlp = model.layers[li].mlp
    dev, E, I = model.device, mlp.E, mlp.I
    built, pf_sides, copies = {}, {}, []
    if pf_stage is not None:
        pf_stage.used = 0
    for side in _SIDES:
        fmt_ids, slots, _, luts, m_dim, n_dim = _side_info(mlp, side)

        def row(e, key, f):
            s = int(slots[e])
            return hot[(side, f)][key][s] if s >= 0 else cold[e][side][key]

        slabs_list, pf_list = [], []
        slab_of = np.zeros(E, dtype=np.int32)
        loc_of = np.zeros(E, dtype=np.int32)
        for f in sorted({ID_TO_FMT[int(x)] for x in fmt_ids}):
            row_c, dt_c, row_s, dt_s = specs[(li, side, f)]
            g_es, h_es = groups[(li, side, f)]
            for es, arena in ((g_es, vram), (h_es, host)):
                if not es:
                    continue
                n = len(es)
                codes, scales = arena.take((n, *row_c), dt_c), arena.take((n, *row_s), dt_s)
                if arena is vram:      # assemble in pinned staging, then one fast upload
                    st = staging.get(_aligned(_nbytes((n, *row_c), dt_c)) + _nbytes((n, *row_s), dt_s) + _ALIGN)
                    sc, ss = st.take((n, *row_c), dt_c), st.take((n, *row_s), dt_s)
                    _fill(sc, [row(e, "codes", f) for e in es])
                    _fill(ss, [row(e, "scales", f) for e in es])
                    codes.copy_(sc)
                    scales.copy_(ss)
                else:                  # RAM arena is host memory: write in place
                    _fill(codes, [row(e, "codes", f) for e in es])
                    _fill(scales, [row(e, "scales", f) for e in es])
                idx = len(slabs_list)
                as_i32 = (lambda t: t.view(torch.int32) if t.dtype == torch.uint8 else t)
                slabs_list.append((f, as_i32(codes), scales, luts[f]))
                if arena is host and pf_stage is not None:
                    st_c, st_s = pf_stage.take((n, *row_c), dt_c), pf_stage.take((n, *row_s), dt_s)
                    copies += [(codes, st_c), (scales, st_s)]
                    pf_list.append((f, as_i32(st_c), st_s, luts[f]))
                else:
                    pf_list.append(slabs_list[-1])
                for k, e in enumerate(es):
                    slab_of[e], loc_of[e] = idx, k

        # Per-expert sign tables, indexed by expert id (hot from the old slab, cold from the payload).
        rotated = np.zeros(E, dtype=bool)
        s_out = np.ones((E, m_dim), dtype=np.float32)
        s_in = np.ones((E, n_dim), dtype=np.float32) if side == "dn" else None
        disabled = mlp._disabled_out_rot.get(side, set())
        for e in range(E):
            f = ID_TO_FMT[int(fmt_ids[e])]
            if int(slots[e]) >= 0:
                hs = hot[(side, f)]
                if hs.get("s_out") is not None:
                    rotated[e] = True
                    s_out[e] = hs["s_out"][int(slots[e])]
                if s_in is not None:
                    s_in[e] = hs["s_in"][int(slots[e])]
            else:
                payload = cold[e][side]
                bits = payload.get("s_out_bits")
                if bits is not None and f not in disabled:
                    rotated[e] = True
                    s_out[e] = _signs(bits, m_dim)
                if s_in is not None:
                    s_in[e] = _signs(payload["s_in_bits"], I)
        s_out_all = None
        if rotated.any():
            t = vram.take((E, m_dim), torch.int8)
            t.copy_(torch.from_numpy(s_out.astype(np.int8)))
            s_out_all = _Int8Signs(t)
        out_mask = torch.from_numpy(rotated).to(dev) if s_out_all is not None and not rotated.all() else None
        s_in_all = None
        if s_in is not None:
            t = vram.take((E, n_dim), torch.int8)
            t.copy_(torch.from_numpy(s_in.astype(np.int8)))
            s_in_all = _Int8Signs(t)
        gemv = MoESideGEMV(slabs_list, torch.from_numpy(slab_of).to(dev), torch.from_numpy(loc_of).to(dev),
                           m_dim, n_dim, nvfp4=None)
        built[side] = (gemv, s_out_all, s_in_all, out_mask)
        pf_sides[side] = gemv if all(a is b for a, b in zip(pf_list, slabs_list)) else MoESideGEMV(
            pf_list, torch.from_numpy(slab_of).to(dev), torch.from_numpy(loc_of).to(dev), m_dim, n_dim, nvfp4=None)

    mlp._lamq_prefill = {"gu": pf_sides["gu"], "dn": pf_sides["dn"], "copies": copies} if copies else None
    gu, dn = built["gu"], built["dn"]
    mlp._gu_side, mlp._gu_s_out_all, mlp._gu_s_blk_all, mlp._gu_out_mask, mlp._gu_has_nv = gu[0], gu[1], None, gu[3], False
    mlp._dn_side, mlp._dn_s_out_all, mlp._dn_s_in_all, mlp._dn_s_blk_all, mlp._dn_out_mask, mlp._dn_has_nv = (
        dn[0], dn[1], dn[2], None, dn[3], False)
    mlp.gu_slabs, mlp.dn_slabs = {}, {}   # old per-format slabs: only the (now unused) slow path read them
    mlp._lamq_cold_resident = True
    mlp._fast_moe = True


def convert(model) -> bool:
    """Make every expert of a split Qwen4 CUDA model GPU-addressable and enable the fused path."""
    if not getattr(model, "is_split", False) or model.device.type != "cuda" or model.cold_store is None:
        return False
    t0 = time.time()
    dev = model.device
    for li in range(len(model.layers)):       # validate everything before changing anything
        _check_layer(model, li)
    specs = _row_specs(model)
    usage = _load_usage(model)
    reserve = int(float(os.environ.get("LAMQ_SPLIT_RESERVE_GB", "2.0")) * _GIB)
    cap = os.environ.get("LAMQ_SPLIT_GPU_GB")
    probe = _HostArena(4096)
    try:
        if not _probe_registered_uva(probe, dev):
            raise _Unsupported("GPU cannot read registered host memory (UVA)")
    finally:
        probe._finalizer()
        del probe

    # Nothing has been changed up to here; from now on any failure leaves the model unusable.
    try:
        # 1. Take the pack's hot experts off the GPU (kept as CPU numpy until rebuilt).
        hot_all = []
        for L in model.layers:
            hot = {}
            for side in _SIDES:
                _, _, slabs_dict, _, _, _ = _side_info(L.mlp, side)
                for f, d in slabs_dict.items():
                    hot[(side, f)] = {k: (v.float() if k in ("s_out", "s_in") else v).cpu().numpy()
                                      for k, v in d.items() if k in ("codes", "scales", "s_out", "s_in")}
                slabs_dict.clear()
            hot_all.append(hot)
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()

        # 2. Budget: free VRAM minus sign tables minus the reserve. Cached-but-free allocator blocks
        #    (left where the hot slabs were) count toward the reserve: KV/activations reuse them.
        free, _ = torch.cuda.mem_get_info(dev)
        holes = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        tables = _table_bytes(model)
        budget = free - tables - max(0, reserve - holes) - 64 * _MIB
        if cap:
            budget = min(budget, int(float(cap) * _GIB))
        target = os.environ.get("LAMQ_VRAM_GB", "").strip()
        if target and target.lower() not in ("max", "none", "0"):
            # Whole-process PEAK target: what is allocated now (non-expert weights) + sign tables + CUDA
            # context, decode workspace and the per-turn transient (prompt-chunk activations and weight
            # decode, CUDA-graph capture, KV cache): measured 0.75 GiB with a 5.3k-token prompt on this
            # card (with the blockwise decoders); 1.0 leaves ~0.15 GiB margin (KV cache: ~0.2 GiB per 10k tokens).
            base = torch.cuda.memory_allocated(dev) + tables + int(1.0 * _GIB)
            budget = min(budget, int(float(target) * _GIB) - base)
            _log(f"LAMQ_VRAM_GB={target}: ~{base / _GIB:.2f} GiB for the rest of the model, "
                 f"{max(budget, 0) / _GIB:.2f} GiB for experts")
            if budget <= 0:
                _log(f"LAMQ_VRAM_GB={target} is at or below this model's minimum: all experts go to RAM "
                     "(lowest-memory setting; peak ~2.7 GiB, or ~2.4 GiB with LAMQ_PREFILL_STAGE=0)")
        # The prompt-processing buffer (one layer's RAM experts) also comes out of the budget; its size
        # depends on the placement, so shrink the expert budget until both fit (converges in 1-3 steps).
        use_pf = os.environ.get("LAMQ_PREFILL_STAGE", "1") != "0"
        expert_budget = max(budget, 0)
        for _ in range(6):
            placement, sizes = _plan(model, specs, usage, expert_budget)
            groups, gpu_bytes, host_bytes, stage_bytes = _layout(model, specs, placement)
            stage_bytes = stage_bytes if use_pf else 0
            if gpu_bytes + stage_bytes <= max(budget, 0) + 32 * _MIB or expert_budget == 0:
                break
            expert_budget = max(0, max(budget, 0) - stage_bytes)

        # 3. Exactly sized arenas: one VRAM block, one registered RAM block.
        vram = _Arena(torch.empty(gpu_bytes + tables + stage_bytes + _ALIGN * 64, dtype=torch.uint8, device=dev))
        pf_stage = _Arena(vram.take((stage_bytes,), torch.uint8)) if stage_bytes else None
        host = None
        if host_bytes:
            host = _HostArena(host_bytes + _ALIGN)
            model._lamq_host_arena = host
        model._lamq_vram_arena = vram

        # 4. Fill, layer by layer, reading the next layers' cold files in the background.
        staging = _Staging()
        n_layers = len(model.layers)
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="split-fast-read") as pool:
            pending = {li: pool.submit(_read_layer_cold, model.cold_store, li) for li in range(min(3, n_layers))}
            try:
                for li in range(n_layers):
                    cold = pending.pop(li).result()
                    if li + 3 < n_layers:
                        pending[li + 3] = pool.submit(_read_layer_cold, model.cold_store, li + 3)
                    _build_layer(model, li, cold, hot_all[li], groups, specs, vram, host, staging, pf_stage)
                    hot_all[li] = None
                    del cold
            finally:
                for fut in pending.values():
                    fut.cancel()
                staging.close()
    except Exception as exc:
        raise RuntimeError("split-fast conversion failed part-way; the model is unusable. "
                           "Run with LAMQ_SPLIT_FAST=0 or a larger LAMQ_SPLIT_RESERVE_GB.") from exc
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    model._graph_safe_experts = all(L.mlp._fast_moe for L in model.layers)
    model._lamq_split_fast = True
    model.is_split = False     # lets the runtime use its full-step CUDA-graph decode

    n_gpu = sum(placement.values())
    msg = (f"{n_gpu}/{len(placement)} experts in VRAM ({gpu_bytes / _GIB:.2f} GiB), "
           f"{len(placement) - n_gpu} in RAM ({host_bytes / _GIB:.2f} GiB)")
    if stage_bytes:
        msg += f", prompt buffer {stage_bytes / _MIB:.0f} MiB"
    if usage is not None:
        traffic = sum(usage[k] * sizes[k] for k, g in placement.items())
        in_vram = sum(usage[k] * sizes[k] for k, g in placement.items() if g)
        msg += f"; {in_vram / max(traffic, 1):.1%} of measured expert traffic served from VRAM"
    free, _ = torch.cuda.mem_get_info(dev)
    _log(f"{msg}. Ready in {time.time() - t0:.1f}s, free VRAM {free / _GIB:.2f} GiB "
         f"(+{(torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)) / _GIB:.2f} GiB reusable cache)")
    return True


def _serial_ple_reads(model) -> None:
    """Read the n-gram (PLE) table rows on the calling thread instead of a 16-thread pool.

    The rows (16 per token) come from the OS file cache, and on Windows `os.pread` is a shim that
    serializes on one lock, so the pool only adds hand-off cost: measured 3.73 -> 0.79 ms/token of
    CPU time that the GPU otherwise waits for. Disable with LAMQ_PLE_THREADS=1."""
    reader = getattr(model, "ple_reader", None)
    if os.name != "nt" or reader is None or os.environ.get("LAMQ_PLE_THREADS") == "1":
        return
    pool = getattr(reader, "_io_pool", None)
    if pool is not None:
        reader._io_pool = None
        pool.shutdown(wait=False)


def _memo_embeddings(model, cap: int = 16384) -> None:
    """Memoize single-token input-embedding rows (decoded on the CPU every step: ~0.6 ms).

    Decoding is deterministic, so a cached row is bit-identical. 4 KiB per token, cleared at `cap`."""
    emb = getattr(model, "embed", None)
    if emb is None or not hasattr(emb, "lookup_cpu") or getattr(emb, "_lamq_memo", False):
        return
    orig, memo = emb.lookup_cpu, {}

    def lookup_cpu(ids_np):
        a = np.asarray(ids_np)
        if a.size != 1:
            return orig(ids_np)
        tid = int(a.reshape(-1)[0])
        row = memo.get(tid)
        if row is None:
            row = orig(a.reshape(1, 1)).reshape(-1).clone()
            if len(memo) >= cap:
                memo.clear()
            memo[tid] = row
        return row.clone().reshape(*a.shape, -1)

    emb.lookup_cpu = lookup_cpu
    emb._lamq_memo = True


def _blockwise_decode_lm(orig, block_elems: int = 1 << 21):
    """`decode_lm` that unpacks a big matrix a few rows at a time into one float32 output.

    The runtime decodes each dense weight in full before a prompt-chunk matmul. For the largest
    (8192 x 2048, 5-bit) its int64 index temporaries alone are 3 x 128 MiB, the biggest part of the
    per-prompt VRAM peak. Row blocks give bit-identical output (same elementwise ops per row) with
    ~16 MiB temporaries; the 64 MiB float32 result is unchanged."""
    def decode_lm(codes, scales, levels, m, n, k):
        if m * n <= block_elems or codes.numel() % m:
            return orig(codes, scales, levels, m, n, k)
        rows = codes.reshape(m, -1)
        if k == 5 and (rows.shape[1] * rows.element_size()) % 4:
            return orig(codes, scales, levels, m, n, k)
        step = max(1, block_elems // n)
        out = torch.empty((m, n), dtype=torch.float32, device=codes.device)
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            out[r0:r1] = orig(rows[r0:r1], scales[r0:r1], levels, r1 - r0, n, k)
        return out

    decode_lm._lamq_blockwise = True
    return decode_lm


def _blockwise_decode_trellis(orig, block_elems: int = 1 << 21):
    """Same as `_blockwise_decode_lm` for trellis formats (rows decode independently: each row's
    bit stream is zero-extended on its own). Only 2-D `[m, words]` codes are split."""
    def decode_trellis(codes, scales, lut, n, fmt):
        if codes.dim() != 2 or scales.dim() != 1 or codes.shape[0] * n <= block_elems:
            return orig(codes, scales, lut, n, fmt)
        m = codes.shape[0]
        step = max(1, block_elems // n)
        out = torch.empty((m, n), dtype=torch.float32, device=codes.device)
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            out[r0:r1] = orig(codes[r0:r1], scales[r0:r1], lut, n, fmt)
        return out

    decode_trellis._lamq_blockwise = True
    return decode_trellis


def install() -> None:
    """Patch `Qwen4CUDAModel` so split checkpoints are converted right after loading."""
    if os.environ.get("LAMQ_SPLIT_FAST", "1") == "0":
        return
    from runtime_cuda.qwen4 import model as qm

    # Prompt chunks decode whole weight matrices; do it in row blocks to cut the VRAM peak.
    if os.environ.get("LAMQ_BLOCK_DECODE", "1") != "0":
        for name, wrap in (("decode_lm", _blockwise_decode_lm), ("decode_trellis", _blockwise_decode_trellis)):
            fn = getattr(qm, name, None)
            if fn is not None and not getattr(fn, "_lamq_blockwise", False):
                setattr(qm, name, wrap(fn))

    cls = qm.Qwen4CUDAModel
    if getattr(cls.__init__, "_lamq_split_fast", False):
        return
    orig_init, orig_set = cls.__init__, cls.set_router_mode
    moe_cls = qm.PackedQwen4MoE
    orig_moe_init = moe_cls.__init__

    def moe_init(self, *args, **kwargs):
        orig_moe_init(self, *args, **kwargs)
        if self.is_split and self.device.type == "cuda":
            _hot_slabs_to_cpu(self)

    orig_moe_call = moe_cls.__call__
    prefill_min = int(os.environ.get("LAMQ_PREFILL_STAGE_MIN", "48"))

    def moe_call(self, hidden_states):
        """For prompt chunks (>= prefill_min tokens), copy this layer's RAM experts into the shared
        VRAM buffer once (bulk DMA) and run from there, instead of every (token, expert) pair
        re-reading its expert over PCIe. Single-token decode keeps reading RAM directly."""
        pf = getattr(self, "_lamq_prefill", None)
        if pf is None or hidden_states.numel() // hidden_states.shape[-1] < prefill_min:
            return orig_moe_call(self, hidden_states)
        for src, dst in pf["copies"]:   # same stream: ordered after the previous layer's kernels
            dst.copy_(src, non_blocking=True)
        gu, dn = self._gu_side, self._dn_side
        self._gu_side, self._dn_side = pf["gu"], pf["dn"]
        try:
            return orig_moe_call(self, hidden_states)
        finally:
            self._gu_side, self._dn_side = gu, dn

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _serial_ple_reads(self)
        _memo_embeddings(self)
        if getattr(self, "is_split", False) and self.device.type == "cuda":
            try:
                convert(self)
            except _Unsupported as exc:
                _hot_slabs_to_gpu(self)
                _log(f"not used ({exc}); continuing with the standard split path")
            except torch.cuda.OutOfMemoryError:
                _log("out of GPU memory; raise LAMQ_SPLIT_RESERVE_GB or lower LAMQ_SPLIT_GPU_GB")
                raise

    def set_router_mode(self, mode):
        if not getattr(self, "_lamq_split_fast", False):
            return orig_set(self, mode)
        # Copy in place so tensors captured by CUDA graphs see the new router.
        for layer, weight in zip(self.layers, self._split_routers.for_mode(mode)):
            layer.mlp.router_w.copy_(weight.to(device=self.device, dtype=torch.float32))
        self.active_router_mode = mode

    __init__._lamq_split_fast = True
    cls.__init__ = __init__
    moe_cls.__init__ = moe_init
    moe_cls.__call__ = moe_call
    cls.set_router_mode = set_router_mode
