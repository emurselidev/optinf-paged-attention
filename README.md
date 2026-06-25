# optinf-paged-attention — KV Cache Paging vs Contiguous Preallocation

**What was discovered:** Contiguous max-context preallocation wastes **263× more KV memory**
(12.9% vs 97.5% utilization) and fits **7× fewer concurrent sequences** than fixed-page
on-demand allocation — for the **identical live KV data**.

This models vLLM's PagedAttention: allocate KV in small on-demand pages instead of reserving
max context per request.

## Measured results

| Method | Reserved | Utilization | Wasted |
|--------|---------:|------------:|-------:|
| Contiguous (2048 tok/slot) | 16.0 GB | 12.9% | 13.9 GB |
| Paged (16 tok/page) | **2.1 GB** | **97.5%** | 54 MB |

Workload: 64 concurrent sequences, mean length 264 tokens (8–510 range), 128 KB/token KV.

**1 GiB KV budget fit test:**
- Contiguous: **4** sequences
- Paged: **28** sequences (**7× more**)

## How it works

`paged_attention.py` models two allocation strategies:

1. **Contiguous** — each active sequence reserves `max_context × bytes_per_token` regardless
   of current length. Internal fragmentation dominates when sequences are short.
2. **Paged** — round each sequence up to whole pages (`ceil(len/page) × page_bytes`). Only
   the last partial page wastes space.

Live KV bytes are identical; only reserved overhead differs.

## Mathematical proof

For sequence length `L`, page size `P`, bytes per token `b`:

- Contiguous reserved: `max_context × b` (independent of `L`)
- Paged reserved: `⌈L/P⌉ × P × b`

Utilization = `(Σ L_i × b) / (Σ reserved_i)`. As `max_context >> mean(L)`, contiguous
utilization → `mean(L)/max_context` while paged → `mean(L)/mean(⌈L/P⌉×P)` ≈ 1.

Verification: `used_contiguous == used_paged` (asserted in `run_discovery`).

```bash
python verify.py
```

## Where it can be used

- **LLM serving (vLLM, TGI)** — pack many concurrent requests into limited VRAM.
- **Multi-tenant inference** — variable-length chats without per-slot max-context waste.
- **KV cache memory planners** — size GPU pools from expected length distribution.
- **Prefix caching** — pages enable sharing prompt prefixes across requests.

## How to reproduce

```bash
python paged_attention.py
python verify.py
python benchmark.py
```

No external dependencies.

## Future work

1. **Prefix page sharing** — reference-count shared prompt pages across requests.
2. **Defragmentation / compaction** — merge partially filled pages under memory pressure.
3. **Hierarchical paging** — hot pages in VRAM, cold pages in pinned host RAM.
4. **Quantized KV pages** — combine with int8/fp8 KV (see optinf experiments) at page granularity.
5. **Scheduling integration** — co-design batching policy with page pool sizing.
