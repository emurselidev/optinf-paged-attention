"""PagedAttention KV cache model — paging vs contiguous preallocation."""

from __future__ import annotations

import numpy as np

N_LAYERS = 32
N_KV_HEADS = 8
HEAD_DIM = 128
DTYPE_BYTES = 2
BYTES_PER_TOKEN = 2 * N_LAYERS * N_KV_HEADS * HEAD_DIM * DTYPE_BYTES
MAX_CONTEXT = 2048
PAGE_TOKENS = 16
PAGE_BYTES = PAGE_TOKENS * BYTES_PER_TOKEN


def contiguous_bytes(lengths: list[int], reserve: int = MAX_CONTEXT) -> tuple[int, int]:
    used = sum(lengths) * BYTES_PER_TOKEN
    reserved = len(lengths) * reserve * BYTES_PER_TOKEN
    return used, reserved


def paged_bytes(lengths: list[int], page_tokens: int = PAGE_TOKENS) -> tuple[int, int]:
    used = sum(lengths) * BYTES_PER_TOKEN
    pages = sum((L + page_tokens - 1) // page_tokens for L in lengths)
    reserved = pages * PAGE_BYTES
    return used, reserved


def fit_count(
    pool: list[int], budget: int, reserve_fn, max_context: int = MAX_CONTEXT
) -> int:
    spent = 0
    fit = 0
    for L in pool:
        if reserve_fn is contiguous_bytes:
            need = max_context * BYTES_PER_TOKEN
        else:
            need = ((L + PAGE_TOKENS - 1) // PAGE_TOKENS) * PAGE_BYTES
        if spent + need > budget:
            break
        spent += need
        fit += 1
    return fit


def run_discovery(n_seq: int = 64, budget: int = 1 << 30, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(8, 512, size=n_seq).tolist()
    pool = rng.integers(8, 512, size=4096).tolist()

    used_c, resv_c = contiguous_bytes(lengths)
    used_p, resv_p = paged_bytes(lengths)

    util_c = used_c / resv_c
    util_p = used_p / resv_p
    waste_c = resv_c - used_c
    waste_p = resv_p - used_p

    fit_c = fit_count(pool, budget, contiguous_bytes)
    fit_p = fit_count(pool, budget, paged_bytes)

    assert used_c == used_p

    return {
        "n_seq": n_seq,
        "mean_len": sum(lengths) / n_seq,
        "used_bytes": used_c,
        "resv_contiguous": resv_c,
        "resv_paged": resv_p,
        "util_contiguous": util_c,
        "util_paged": util_p,
        "waste_ratio": waste_c / max(waste_p, 1),
        "resv_ratio": resv_c / resv_p,
        "fit_contiguous": fit_c,
        "fit_paged": fit_p,
        "fit_speedup": fit_p / max(fit_c, 1),
        "budget": budget,
    }


if __name__ == "__main__":
    s = run_discovery()
    print(f"Utilization: contiguous {s['util_contiguous']:.1%} vs paged {s['util_paged']:.1%}")
    print(f"Fit speedup: {s['fit_speedup']:.0f}x more sequences in 1 GiB budget")
