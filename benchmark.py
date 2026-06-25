"""Benchmark KV paging vs contiguous preallocation."""

from paged_attention import (
    BYTES_PER_TOKEN,
    MAX_CONTEXT,
    PAGE_TOKENS,
    run_discovery,
)


def _human_bytes(n: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> None:
    s = run_discovery()
    print("=" * 72)
    print("PagedAttention — KV paging vs contiguous preallocation")
    print("=" * 72)
    print(f"KV bytes/token     : {_human_bytes(BYTES_PER_TOKEN)}")
    print(f"Max context        : {MAX_CONTEXT} tokens")
    print(f"Page size          : {PAGE_TOKENS} tokens")
    print(f"Concurrent seqs    : {s['n_seq']} (mean len {s['mean_len']:.0f})")
    print(f"Live KV data       : {_human_bytes(s['used_bytes'])}")
    print("-" * 72)
    print(f"{'method':<14}{'reserved':>14}{'utilization':>14}")
    print(
        f"{'contiguous':<14}{_human_bytes(s['resv_contiguous']):>14}"
        f"{s['util_contiguous']:>13.1%}"
    )
    print(
        f"{'paged':<14}{_human_bytes(s['resv_paged']):>14}"
        f"{s['util_paged']:>13.1%}"
    )
    print("-" * 72)
    print(f"Waste ratio (contig/paged): {s['waste_ratio']:.0f}x")
    print(f"Reserve ratio             : {s['resv_ratio']:.1f}x")
    print(f"In {_human_bytes(s['budget'])} budget:")
    print(f"  contiguous fits {s['fit_contiguous']} seqs")
    print(f"  paged fits      {s['fit_paged']} seqs  ({s['fit_speedup']:.0f}x more)")
    print("=" * 72)

    assert s["util_paged"] > 0.9, "paged utilization should be near 100%"
    assert s["fit_speedup"] >= 5, "paging should fit many more sequences"
    print("PASS: paged allocation dominates contiguous for mixed workloads")


if __name__ == "__main__":
    main()
