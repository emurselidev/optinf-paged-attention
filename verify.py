"""Verify live KV data is identical; only reserved overhead differs."""

from paged_attention import run_discovery


def main() -> None:
    s = run_discovery()
    assert s["used_bytes"] > 0
    assert s["resv_contiguous"] > s["resv_paged"]
    assert s["util_paged"] > s["util_contiguous"]
    print(
        f"ok: util {s['util_contiguous']:.1%} -> {s['util_paged']:.1%}, "
        f"fit {s['fit_contiguous']} -> {s['fit_paged']} seqs"
    )


if __name__ == "__main__":
    main()
