# MI100 (gfx908) optimization-parity backlog

This fork builds the ROCm backend for AMD Instinct MI100 (gfx908, CDNA1) only.
This file lists kernel paths where a modern NVIDIA GPU gets a faster path than gfx908.

Status: backlog only. Work starts after the pruned tree passes the verification gate (tag `mi100-pruned-verified`).
Each item also needs a profile (rocprofv3) that shows the kernel is below ~60% of its roofline and takes at least 15% of decode or verify time.

Line numbers refer to the upstream base `83209c3d2` and can drift after the gfx908 cleanup.

MI100 peak rates: f16 MFMA ~185 TFLOPS, i8 MFMA ~185 TOPS, bf16 ~92 TFLOPS, f32 MFMA ~46 TFLOPS, 1.23 TB/s HBM2, 120 CUs, 64 KB LDS per CU, wave64.
Because i8 and f16 run at the same rate, MMQ helps by saving dequantization work and memory traffic, not by a higher peak rate.

## Baseline (2026-10-03, srv2, before any optimization)

Model facts (GGUF metadata): arch `qwen35`, 65 layers, full attention every 4th layer (about 16 attention layers, the rest gated DeltaNet), 24 Q heads, 4 KV heads (GQA 6), head dim 256, DeltaNet state 128, inner size 6144.

llama-bench, Qwen3.8-27B UD-Q5_K_S (17.37 GiB), `-ngl 99 -fa 1`, HIP_VISIBLE_DEVICES=0:

| test | t/s |
|---|---:|
| pp2 | 44.6 |
| pp4 | 69.2 |
| pp8 | 119.4 |
| pp16 | 228.3 |
| pp512 | 630.7 |
| tg128 | 28.4 |

- Decode reads about 18.65 GB per token, so tg128 is about 530 GB/s, or 43% of peak (48% of the ~1.1 TB/s that tuned GEMV kernels reach on MI100).
- A verify step at 16 tokens costs about 2.0x a decode step (1.56x the 2-token step).
- With head dim 256, the MFMA FA kernel runs only when ne1 * 6 > 64 (verify width >= 11). Decode and most verify steps use the tile kernel.
- Throughput drifts down about 1% per few minutes of sustained load. Interleave A/B runs.

### Kernel time profile (rocprofv3 --kernel-trace, llama-bench `-r 1`, tag mi100-pruned-verified)

Share of GPU kernel time by kernel family. "decode" = `-p 0 -n 32`, "batch 16" = `-p 16 -n 0`.

| profile | quantized matmul | rms_norm | quantize_q8_1 | flash attn | other notable |
|---|---|---:|---:|---:|---|
| Qwen3.8-27B decode | MMVQ 74.4% | 6.0% | 6.5% | 1.6% | glu 2.5%, GDN 1.7% |
| Qwen3.8-27B batch 16 | MMQ 74.2% | 2.8% | 3.8% | 1.4% | GDN 5.5% |
| Gemma 4 31B decode | MMVQ 78.0% | 9.5% | 4.4% | 5.4% | |
| Gemma 4 31B batch 16 | MMQ 78.2% | 5.3% | 3.0% | 7.4% | |
| Gemma 4 26B-A4B decode | MMVQ 46.0% | 17.6% | 10.3% | 7.4% | top-k 3.5%, binbcast 3.5% |
| Gemma 4 26B-A4B batch 16 | MMQ 62.7% | 4.8% | 2.9% | 4.5% | MMF 13.9% (200 us per call) |

- Qwen decode runs ~1,900 kernels per token. Small kernels take ~4.5 us each regardless of size, about 7.8 ms per token in total.
- MMVQ alone reaches ~785 GB/s on Qwen decode (64% of peak). The rest of the gap to the 43% end-to-end figure is small-kernel time.

### Kernel time profile at HEAD (2026-10-04, after the item 4/5 work)

Same method, commit 9e510ec. "MMQ" includes `mul_mat_q_stream_k_fixup` (Qwen batch 16: 13% of kernel time, 31B: 7%, 26B-A4B: 6%).

| profile | quantized matmul | rms_norm | quantize_q8_1 | flash attn | other notable | kernels per token (24f5984 -> now) |
|---|---|---:|---:|---:|---|---:|
| Qwen3.8-27B decode | MMVQ 76.4% | 5.5% | 4.1% | 1.6% | glu 2.8%, get_rows 2.0%, GDN 1.7% | 1,905 -> 1,709 |
| Qwen3.8-27B batch 16 | MMQ 72.7% | 2.9% | 4.0% | 1.0% | GDN 6.1% | |
| Gemma 4 31B decode | MMVQ 79.2% | 8.8% | 3.4% | 6.5% | cpy 1.6% | 1,450 -> 1,280 |
| Gemma 4 31B batch 16 | MMQ 79.2% | 5.3% | 3.5% | 6.0% | | |
| Gemma 4 26B-A4B decode | MMVQ 49.7% | 16.5% | 7.8% | 9.7% | top-k 3.3%, glu 2.6%, cpy 2.5%, router MMVF 2.4% | 1,285 -> 1,140 |
| Gemma 4 26B-A4B batch 16 | MMQ 70.3% | 6.1% | 3.6% | 4.0% | router MMVF 3.0% (was MMF 15.1%), D2D copies 3.8% | |

- Most small kernels still take 4.2-4.5 us in a HIP graph whatever they do, so the number of launches matters more than the work inside them.
- One-block kernels (rms_norm of a single row) seem to pay for cold instruction cache misses: more code costs time even when it is not executed often (likely cause, not measured with counters). Unrolled epilogues (e.g. a q8_1 output in rms_norm) made the kernel 3-6 us slower in the graph, but not in a microbenchmark.

## Progress (2026-10-04): tag mi100-pruned-verified -> 2b2b4f8

Interleaved llama-bench (2 rounds, `-ngl 99 -fa 1 -r 3`, f16 KV unless noted), Nix flake build vs pre-optimization libs:

| model | pp2 | pp4 | pp8 | pp16 | pp512 | tg128 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B Q5_K_S | +3.6% | +6.2% | +14.0% | +8.4% | -0.7% | 28.2 -> 30.9 (+9.6%) |
| Gemma 4 31B Q5_K_XL | +5.9% | +9.2% | +7.4% | +8.8% | -0.2% | 22.7 -> 25.8 (+13.7%) |
| Gemma 4 26B-A4B Q5_K_XL | +0.2% | +2.4% | +3.5% | +9.2% | +11.4% | 94.5 -> 96.8 (+2.4%) |
| Gemma 4 26B-A4B QAT Q4_K_XL | +3.3% | +4.6% | +3.0% | +9.3% | +17.4% | 110.3 -> 116.4 (+5.5%) |

Qwen3.8-27B, KV q8_0/q8_0 at 64k depth: tg64 18.0 -> 26.5 (+47%), pp16 134.8 -> 192.1 (+42%). FA compute buffer at 262k context: 1360 -> 505 MiB.

Small kernels and MoE (items 4/5), 24f5984 -> 9e510ec, same method:

| model | pp2 | pp4 | pp8 | pp16 | pp512 | tg128 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B Q5_K_S | +1.5% | +0.7% | +0.6% | +0.4% | +0.4% | 31.0 -> 31.4 (+1.3%) |
| Gemma 4 31B Q5_K_XL | +2.2% | +0.8% | +0.5% | +0.4% | +0.7% | 25.9 -> 26.3 (+1.9%) |
| Gemma 4 26B-A4B Q5_K_XL | +7.3% | +32.1% | +17.5% | +13.7% | +1.5..6% | 96.9 -> 104.4 (+7.8%) |
| Gemma 4 26B-A4B QAT Q4_K_XL | +7.1% | +36.0% | +20.2% | +16.0% | +1.8% | 116.1 -> 125.6 (+8.2%) |

## Priority: generic parity first

Goal: bring the gfx908 backend to parity with the CUDA backend across model types before any model-specific tuning.
An item is generic if it helps a whole op family (all quant types, all head sizes) and not one model's shapes.
Every change is measured on the whole benchmark suite below, not on one model.

1. [ ] Decode GEMV bandwidth for all quant types (A12): weight repack at load and a load-first MMVQ (P1, P2). Target ~1.0 TB/s. Done: weight repack on by default (`GGML_HIP_REPACK=0` to disable), repacked GEMV for 2-8 columns at 3+ waves per SIMD (see the verify step status below). Open: dense pp16 and QAT pp512 (MMQ), 4-column GEMV at ~755 vs ~870 GB/s at 1 column.
2. [ ] Small-batch quantized matmul, 2-16 columns, all types (A12, A4, A6): multi-row MMVQ, then MFMA MMQ with wider J and 32x32 i8 tiles (P1, P5, P8).
3. [x] Flash attention for 1-16 query rows, all head sizes and GQA ratios (A1, A2): split-KV MFMA with 4x4x4 / 16x16x16 shapes, including D=512 (P4). Done for D = 64/128/256/512, see the status below.
3a. [x] Quantized KV cache in the tile and MMA FA kernels (A14): dequantize K/V tiles while loading them into LDS instead of converting the whole cache to f16 first. Done for the MMA kernel; the tile kernel only gets quantized K/V for D % 64 != 0.
3b. [ ] More KV cache types (A15): IQ4_NL and a rotation-aware 3-4 bit codebook type (TurboQuant-style), with FA readers.
4. [x] MoE MUL_MAT_ID without the host-synchronizing hipBLAS fallback (A3). Done: always MMQ, see the status below.
5. [ ] Wave64-aware small kernels with DPP reductions (A11, P2). Partly done (rms_norm, topk-moe, q8_1 reuse, rms_norm fusions), see the status below.
6. [x] Flash attention load pipelining (A5). Tried for the MMA kernel, see the long-prefill status below: not enough registers with in-kernel dequantization. Done in a new kernel for head size 256 (CDNA FA kernel, 2026-10-07): global loads one phase ahead, barriers that do not wait for them.
7. [ ] Gated DeltaNet / linear-attention decode and verify kernel (P1, P3). Prefill (>= 64 tokens) uses the chunked delta rule since 83089a4, see below.
8. [ ] Remaining gaps A7-A10, A13.

Model-specific tuning (for example Qwen3.8-27B verify shapes) comes after this list.

### Item 1 design: weight repack at load (2026-10-04)

Goal: every wave load instruction reads 64 x 16 contiguous bytes that the wave uses fully, with one copy of the weights.

Layout "S64" (same size as the GGUF layout, so row offsets, views at stripe boundaries and MoE expert slices keep their byte offsets):
- Each 2D matrix (each expert of a MUL_MAT_ID stack) is cut into stripes of 64 rows; the last stripe has `ne1 % 64` rows if that is not 0. A stripe starts at the same byte offset as its first row in the GGUF layout and has the same size.
- A block (K-quant superblock) is split into 16-byte chunks plus a small rest. Inside a stripe of `r` rows and `nkb` blocks per row, chunk `c` of block `kb` of row `i` is at `((c*nkb + kb)*r + i)*16` (plane-major). The rest bytes (Q6_K `d`) follow the planes as `[kb/8][row][8]` groups, so one lane reads the rests of 8 blocks with one 16-byte load.
- Per type: Q4_K 144 B = 9 chunks (chunk 0 = d, dmin, packed scales); Q5_K 176 B = 11 chunks (chunk 0 = d, dmin, scales, then 2 qh, 8 qs); Q6_K 210 B = 13 chunks (8 ql, 4 qh, 1 scales) + 2 B d. The bytes inside a chunk are not changed, so the existing dequantization code works on a chunk after the load. Q8_0 / Q4_0 / IQ4_XS: the same with a unit of 8 / 8 / 2 blocks so that the d values fill whole chunks (later).
- get_tensor runs the inverse transform, so the CPU fallback, `llama-quantize`-style reads and the round-trip tests see the GGUF layout.

GEMV reader (MMVQ-R, 1-8 columns): one lane = one row, a wave = one stripe, the waves of a block (and, for small matrices, several blocks) split K. Each lane loads the 11/13 chunks of its block (all loads 1 KB contiguous per wave), so a lane holds a whole superblock and needs no cross-lane reduction. The q8_1 activation is the same for all lanes, so it is read with scalar loads (SGPRs) from the normal q8_1 buffer; no new activation layout is needed. Split-K partial sums are added in a fixed order (LDS inside a block, last-block fixup across blocks), so the result does not depend on timing.

Other readers (all needed before the switch can be default ON, because a refused large-batch MUL_MAT would fall back to the CPU):
- MMQ: `load_tiles` for the repacked types read whole 16-byte chunks with lane = row (64-row MMQ tile = one stripe, one superblock per iteration = 11/13 KB contiguous) and write the usual LDS tile, so `vec_dot` and the MFMA part do not change. Also for MUL_MAT_ID.
- Dequantize to f16/f32 (hipBLAS path for large dense batches), GET_ROWS (one row = gather of its chunks).
- MMVQ fusions (gate + GLU, bias) in MMVQ-R.

Plumbing: a ROCm "extra" buffer type per device (`ROCm0_Repack`), returned by `ggml_backend_dev_get_extra_bufts` unless `GGML_HIP_REPACK=0`. Device memory and allocation as the normal buffer; `set_tensor` uploads to a device scratch and runs a repack kernel per chunk of stripes (partial writes: read-modify-write of the touched stripes), `get_tensor` runs the inverse, `memset_tensor` of whole stripes is a plain memset, `cpy_tensor` only between two repack buffers. A tensor is repacked if it is in this buffer type, not a view, contiguous, and its type has a layout (and `ne0 % 256 == 0` for K-quants); other tensors in the buffer stay in the GGUF layout. `supports_op` refuses any op that reads a repacked tensor without a reader (MUL_MAT / MUL_MAT_ID src0, GET_ROWS src0). The model loader lists the extra GPU buffer types before the default one, so weights that the repack type accepts go there.

Microbenchmark (standalone HIP, 1000-2000 back-to-back launches over 4+ copies of the weights so that they never sit in L2; the baseline is the real `mul_mat_vec_q` from mmvq.cu in the same harness):

| matrix (rows x K) | Q5_K MMVQ | Q5_K S64 | Q6_K MMVQ | Q6_K S64 |
|---|---:|---:|---:|---:|
| 17408 x 5120, 1 col | 93.7 us (654 GB/s) | 69.0 us (888 GB/s) | 106.7 us (685) | 84.4 us (866) |
| 5120 x 17408, 1 col | 94.1 us (651) | 70.3 us (871) | 115.7 us (632) | 85.2 us (859) |
| 21504 x 5376, 1 col | 117.7 us (675) | 88.9 us (894) | 139.4 us (680) | 108.7 us (872) |
| 6144 x 5120, 1 col | 37.8 us (572) | 27.4 us (788) | 39.7 us (650) | 35.0 us (737) |
| 1024 x 5120, 1 col | 11.1 us | 10.0 us | 11.9 us | 12.5 us |
| 17408 x 5120, 2 / 4 / 8 cols | 116.6 / 169.0 / 301.3 us | 74.6 / 86.2 / 192.4 us | 125.8 / 182.0 / 329.0 us | 101.4 / 104.8 / 206.8 us |

- 1 column: +26..37% on the large matrices. A pure read of the same layout (no math) reaches ~950 GB/s and a plain streaming read of a 61 MB buffer ~1000 GB/s per launch on this card, so the S64 GEMV is at ~93% of the access-pattern ceiling.
- 8 columns are VALU/scalar-load bound in this kernel (but still faster than MMVQ); MMQ-R (or the skinny MFMA kernel from item 2, which this layout also serves) takes over from ~5 columns.
- Small matrices need the cross-block split: 1024 x 5120 Q5_K is 14.1 us with 4 waves per stripe and 10.0 us with 4 blocks of 4 waves.

### Item 1 status (2026-10-05)

Done, on by default since this change (`GGML_HIP_REPACK=0` restores the GGUF layout): the `ROCm0_Repack` buffer type with the S64 layout for Q4_0, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS (matrices with >= 256 rows), and readers for every op that can read such a weight:
- MMVQ-R (`mmvq-repack.cu`): MUL_MAT up to 8 columns (Q4_K, Q5_K, Q6_K, Q8_0), 7 (IQ4_XS) or 6 (Q4_0, and all types below 16M weights), all columns up to 8 for matrices with < 1024 rows, MUL_MAT_ID up to 8 tokens, gate + GLU (1 column) and bias fusions. Q4_0/Q8_0 step over groups of 4/8 blocks (their d values are 8/16 bytes of one rest chunk); the full groups have no per-block branches (with them the loads waited: Q4_0 68 -> 57 us). Since bd5810a (see the verify status below): buffer loads, 3+ waves per SIMD, blocks of 4 waves, split K over blocks for few tiles (last-block fixup in a fixed order).
- MMQ (`mmq-repack.cuh`): tile loaders with lane = row, same shared memory tile as before; MUL_MAT up to the MMQ limit and MUL_MAT_ID above 8 tokens.
- hipBLAS path: dequantize into f16 through shared memory (lane = row decode, 256-byte row stores). This is 14-22% faster than the to_fp16 kernels of the GGUF layout for the K-quants (Q5_K 17408x5120 at 512 columns 1949 -> 1655 us).
- GET_ROWS of 2D weights; stripe-aligned views (start on a stripe, end on a stripe or at the end of the matrix).
- get_tensor returns the GGUF layout (CPU fallback, tests); test-backend-repack checks set -> get bit-exact incl. partial and unaligned writes, views and memset.

test-backend-ops perf, us/run, same case on the default buffer -> repack (17408 x 5120, 1 column): Q5_K 113.6 -> 71.0, Q6_K 109.3 -> 92.8, Q4_K 87.8 -> 58.9, Q8_0 120.9 -> 104.6, Q4_0 71.4 -> 56.9, IQ4_XS 72.2 -> 68.2. MUL_MAT_ID (128 experts, 8 used, 1 token): Q5_K 704 x 2816 21.4 -> 15.1, Q4_0 2816 x 704 22.8 -> 11.8.

llama-bench, interleaved OFF/ON, 2 rounds, `-ngl 99 -fa 1 -r 3`, commit d33d8f8:

| model | pp2 | pp4 | pp8 | pp16 | pp512 | tg128 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B Q5_K_S | +20.7% | +29.4% | -1.7% | -1.5% | +8.9% | 31.63 -> 35.52 (+12.3%) |
| Gemma 4 31B Q5_K_XL | +37.4% | +46.7% | -2.1% | -1.8% | +13.6% | 26.42 -> 31.18 (+18.0%) |
| Gemma 4 26B-A4B Q5_K_XL | +4.2% | +8.3% | +15.5% | +3.4% | +2.9% | 103.51 -> 107.52 (+3.9%) |
| Gemma 4 26B-A4B QAT Q4_K_XL | +8.9% | +15.1% | +27.6% | +3.0% | -1.0% | 124.83 -> 132.44 (+6.1%) |

- Correctness: KLD vs OFF (base ub 512, -c 2048, 16 chunks): Qwen3.8-27B ON ub 512 0.000000 (identical f16 weights in hipBLAS), ON ub 4 0.00218 vs OFF ub 4 0.00196 (other summation order); Gemma 4 31B ON ub 512 0.000000, ON ub 4 0.265 vs OFF ub 4 0.270 (the instruct model is far from wikitext, PPL 225). Greedy outputs diverge after 15-45 tokens at low-margin tokens.
- Load time (mmap, page cache warm): Qwen 1.9-2.3 -> 2.4 s, Gemma 4 31B 2.3 -> 2.9 s, 26B-A4B 1.8 -> 2.2 s, QAT 1.2 -> 1.4 s (upload through a device scratch and the repack kernel, one cudaMalloc per tensor). VRAM: same model buffer size, plus 256 KB of fixup counters per context and a <= 32 MB scratch during set_tensor.
- MoE decode gains less than the op times suggest: the expert GEMVs are 25-35% of the kernel time and the dense K = 2816 matrices of 26B-A4B are as fast as before.

Remaining gaps:
- pp8/pp16 of the dense models are 1.5-2% slower: Q5_K/Q4_K MMQ with the repacked tile loader is 3-4% slower than on the GGUF layout (each warp loads the d/scales and qh chunks again; sharing them through shared memory with an extra barrier was 30% slower). 26B-A4B QAT pp512 -1.0% (Q4_0 MMQ, worst on 2816 x 2112).
- MMVQ-R is 5-20% slower than MMVQ for small matrices that stay in L2 in test-backend-ops (1024 x 5120); not visible end to end.
- Not repacked: Q3_K, IQ4_NL (1.5% of Qwen3.8-27B), other IQ types, matrices with < 256 rows.
- Default on (decided 2026-10-04). Known cost: pp8/pp16 of the Q5_K dense models and QAT pp512 are 1-2% slower than with `GGML_HIP_REPACK=0`; follow-up: extend the repacked GEMV past 8 columns or retune the crossover, and avoid per-warp scale reloads in the repacked MMQ loader.

### Item 2 status (2026-10-04)

Done: MMVQ/MMQ crossover per type and matrix size (`mmvq_max_ncols`), MMQ register prefetch of the next x tile (two-phase `load_tiles`), MMQ J=16/32 with 4 warps, I=64, 2 blocks per CU.
MMQ at J=16 now reaches ~370-400 GB/s for K-quants and ~550-580 GB/s for Q8_0 on 17408x5120 / 5120x17408. On matrices with >= 4096 rows MMVQ still wins up to 2 columns for Q4_K/Q5_K, 4 for Q6_K/Q8_0 and 5 for Q4_0.

Tried without gain:
- MMVQ for MUL_MAT_ID up to 16 tokens: microbench with random routing favors MMVQ, but real routing reuses experts and MMQ wins (26B-A4B pp16 -11%).
- MMQ I=32 (128 threads, occupancy 4): slower, up to 1.4x for Q8_0.
- L2 prefetch of the next x tile with throwaway loads: slower; the duplicate requests compete with the real loads.
- `sched_group_barrier` to issue all tile loads first: no gain without overlap across iterations.

Design note, needs a weight repack (deferred): a skinny MFMA kernel without LDS for x. Each wave owns 16 rows and loads them straight into the B operand of `v_mfma_i32_16x16x16i8` (y as A, so each lane keeps its own row scale), with y shared through L1. A prototype for Q8_0 reached only ~360 GB/s: with the row-major block layout one load instruction touches 16 rows x 32 bytes, and even x alone stays below ~490 GB/s. A repack that stores, per 16-row group and 32-value block, the 16 rows' bytes in MFMA operand order would turn this into 512-byte contiguous loads per wave. Combined with per-row scales next to the data, this could serve 1-16 columns with one kernel at MMVQ-like bandwidth and MFMA compute.

### Item 3/3a status (2026-10-04)

Done:
- Vector kernel (`fattn-vec.cuh`) rewritten with MFMA. A CUDA block works on one K/V head and 16 Q columns (Q rows x the Q heads that share the K/V head), so K/V is read once per pass instead of once per Q head. Each wave owns tiles of 16 KV rows: KQ and VKQ are `v_mfma_f32_16x16x16f16` with the Q columns as N; K is dequantized into the A operand, V^T is gathered from 4 rows per lane into the A operand, and the KQ accumulator is already the B operand of VKQ. The loads of the next tile are issued before the current tile is processed (register double buffer). All K/V types and pairs, D = 64/128/256/512.
- The vector kernel is used for quantized K/V up to 16 Q rows and for f16 K/V if it needs at most 2 passes over K/V (or instead of the tile kernel up to 16 rows). Short f16 K/V (<= 2048) with a power of 2 GQA ratio and 1-2 Q rows stays on the tile kernel (lower fixed cost, e.g. Gemma 4 SWA layers).
- MMA kernel reads q4_0/q4_1/q5_0/q5_1/q8_0/bf16 K/V directly (3a): each thread dequantizes whole 32-value blocks into the LDS tile. The f16-only instances are unchanged (template flag), so f16 K/V keeps its speed. No f16 copy of K/V: the compute buffer for Qwen3.8-27B with q8_0 KV at 262144 context drops from 1360 to 505 MiB and no longer grows with the context.

FA op time (test-backend-ops perf, base -> new), Qwen3.8-27B shape (D=256, 4 KV heads, GQA 6), q8_0 K/V, 64k KV: 1 row 1067 -> 206 us (~700 GB/s), 4 rows 2102 -> 342 us, 16 rows 3473 -> 849 us; prefill 512 rows at 16k KV 7676 -> 7592 us (q4_0: 7677 -> 6724 us).
llama-bench, interleaved: Qwen3.8-27B q8_0 KV tg64 at depth 65536 18.0 -> 27.3 t/s (30.2 at depth 0), pp16 142.6 -> 194.2 t/s; Gemma 4 31B q8_0 KV at depth 16384 tg64 +7%, pp16 +23%.

Remaining gaps:
- Decode reaches ~700 GB/s on long quantized K/V: one wave per SIMD (~210 VGPRs for D=256), so the per-tile latency is only hidden by the prefetch of one tile. Two waves per SIMD would need < 128 VGPRs.
- The vector kernel has ~20 us fixed cost per call (prologue, LDS combine of 4 warps, partial results and `flash_attn_combine_results`); f16 K/V without GQA at 1.5-2k context is ~5-8% slower than the old scalar kernel.
- D=512 f16 decode stays on the tile kernel (equal speed); the MMA kernel still loads tiles synchronously (A5).

Design note for 3b (new KV types): both kernels convert in the load step only. A new type needs a raw load + unpack to 4-value groups (vector kernel: `ggml_cuda_fattn_vec_load_q`/`unpack_q`, the values become f16 by `v_perm` with 0x64 bytes) and a block loader for the MMA tiles (`flash_attn_ext_f16_load_tile_q`). A codebook type (Lloyd-Max levels for Hadamard-rotated K/V) would replace the `v_perm` + scale step with a 16-entry f16 lookup (per-lane table in registers or LDS), the rest of both kernels stays the same.

### Items 4/5 status (2026-10-04)

Done (each bit-identical to the code before, except where noted):
- Small f32 matrices (MoE router, 2816x128) with 4-16 columns use MMVF (in chunks of 8 columns above 8) instead of MMF, which ran as 2 blocks: 100-200 us -> 11-33 us per call. 26B-A4B pp4 +26-30%, pp16 +12-14%.
- `rms_norm_f32_vec`: wave64 rms_norm with float4 loads, the row and the weights in registers, 64/256 threads and the reduction of the old kernel mapped to DPP/ds_swizzle steps (same order, same bits). Covers rms_norm, +mul, +mul+add, +scale for ncols % 4 == 0 up to 8192. 5376 columns mul+add 11.7 -> 7.0 us.
- MMVQ keeps the q8_1 copy of src1 during the graph evaluation (up to 4 entries, dropped when a node writes the src1 memory), so Q/K/V, gate/up and the GDN in_proj/z/alpha/beta matmuls quantize once. Decode quantize_q8_1 launches: Qwen 453 -> 257 per token, 26B-A4B 266 -> 181.
- MUL_MAT_ID always uses MMQ (A3): no host sync and HIP graphs stay on for MoE models with <= 64 experts at > 128 tokens. MUL_MAT_ID 32 experts at 256-512 tokens 1.4-2.7x faster than the sorted hipBLAS path.
- topk-moe: DPP/ds_swizzle shuffles, 13.2 -> 11.4 us per call.
- Fusions rms_norm -> scale -> mul (router input) and rms_norm -> mul -> add -> mul by one value (layer output scale): -2 launches per 26B-A4B layer, -1 per 31B layer.

Tried without gain:
- rms_norm (+mul) and GLU writing the q8_1 copy for the next MMVQ directly (bit-identical to quantize_q8_1): removed 2-3 quantize launches per layer, but the one-block rms_norm got 3-6 us slower in the graph (cold I-cache, more code; LDS staging and a non-unrolled loop halved the cost but it stayed slower than norm + quantize). The GLU variant was neutral.
- A 4-values-per-thread quantize_q8_1 (with DPP sums): same kernel time, not kept.
- Stream-k fixup inside `mul_mat_q` (last block of a tile adds the partial sums, counters reset by the kernel): the separate fixup kernels went away, but `mul_mat_q` got slower by the same amount or more (microbenchmark 130 -> 147 us for Q5_K 17408x5120 at 16 columns). The fixup kernel is still 6-13% of batch-16 time and the next target for small batches.

Remaining:
- Launch count: decode still runs 1,140-1,710 kernels per token at ~4.3 us each. Candidates: the three rms_norms of the same input in Gemma 4 MoE layers (not adjacent in the graph, needs a memory-safety check for out-of-order writes), get_rows + moe_weighted_reduction + binbcast in the MoE output, set_rows/cpy pairs, the D2D copies in MoE batch 16 (3.8%).
- The stream-k fixup kernel (above).
- softmax, norm/l2_norm/group_norm and other kernels with 32-lane logical warps (A11).

### Long-context prefill status (2026-10-05)

Workload: Qwen3.8-27B UD-Q5_K_S, llama-server `-ub 1024 -b 2048`, KV q8_0/q4_0. A 75k-token request spent ~80% of its wall time in prefill.

Kernel time profile, llama-bench `-p 2048 -d 32768 -ub 1024 -b 2048`, KV q8_0/q4_0 (rocprofv3 `--kernel-trace`; `--stats` crashes during model load with this build), 16e14ce -> 6c09cd7:

| kernel family | before: share, ms/call | after: share, ms/call |
|---|---|---|
| hipBLAS GEMM | 48.3%, 1.53 | 62.1%, 1.54 |
| gated_delta_net | 17.7%, 5.80 | 3.1%, 0.79 (prep 0.30 + scan 0.49) |
| fattn-mma | 17.1%, 16.86 | 16.9%, 12.91 |
| k_dequant_repack_f16 | 6.0%, 0.24 | 7.5%, 0.23 |
| concat | 3.6%, 1.19 | 0.8%, 0.21 |
| total kernel busy time | 56.7 s | 44.1 s |

Done:
- GATED_DELTA_NET (scalar gate, head size 64/128, >= 64 tokens): chunked delta rule with chunks of 64 tokens, all fp32 with `v_mfma_f32_16x16x4f32`. `gdn_chunk_prep` (all chunks in parallel) computes the cumulative gate, T = (I + A)^-1 by 16x16 blocks, W = T diag(beta exp(G)) K, U = T diag(beta) V and the masked Q K^T; `gdn_chunk_scan` walks the chunks with the state in registers, one block per head and group of 16-64 state columns, and loads the operands of the next chunk during the current one. Rollback snapshots (K > 1) and the fused cache write are supported. NMSE vs CPU <= 1e-9. KDA (vector gate) and smaller batches use the token-by-token kernel. Qwen3.8-27B shape, 1024 tokens: 5505 -> 752 us.
- CONCAT with a transposed source (the conv state `concat(conv_states, transpose(x))` of Qwen3.5/3.8 and Mamba): 64x64 tiles through LDS, 628 -> 141 us.
- FA MMA kernel: for a GQA ratio that is not a power of 2, ncols2 is the largest power of 2 that divides it (GQA 6: 2 instead of 8, no padded Q heads, 32 Q rows per block): +45% f16, +22% q8_0/q4_0 at nb=1024. An extra kernel instance for K/V in {q8_0, q4_0} without the generic dequantization code: +8% (D=256) and +15% (D=512) for these types.

FA op time, test-backend-ops perf, nb=1024, kv=16384 (16e14ce -> 6c09cd7): D=256 GQA 6 f16 15.30 -> 10.66 ms (27 -> 39 TFLOP/s), q8_0/q4_0 15.20 -> 11.59 ms (27 -> 36 TFLOP/s); D=256 GQA 2 q8_0/q4_0 15.88 -> 14.74 ms (35 -> 37 TFLOP/s); D=512 GQA 8 q8_0/q4_0 49.15 -> 42.71 ms (22 -> 26 TFLOP/s); f16 unchanged for power-of-2 GQA.

llama-bench, interleaved 2 rounds, 16e14ce -> 6c09cd7:

| model, KV | test | before | after | |
|---|---|---:|---:|---:|
| Qwen3.8-27B, q8_0/q4_0, `-ub 1024 -b 2048` | pp2048 | 775.8 | 961.7 | +24.0% |
| | pp2048 @ d16384 | 649.8 | 812.7 | +25.1% |
| | pp2048 @ d49152 | 491.6 | 622.8 | +26.7% |
| Gemma 4 31B, f16, `-ub 1024 -b 2048` | pp2048 / @ d16384 | 921.0 / 588.6 | 917.7 / 587.0 | -0.4% / -0.3% |
| Qwen3.8-27B, f16, default | pp512 | 681.5 | 814.2 | +19.5% |

pp2..pp16 and tg128 of all four models within -1.0..+1.5% (noise). llama-server (the production command above, port 8011), 58,593-token prompt: prefill 563 -> 710 t/s (104.0 -> 82.5 s), same output.
KLD (Qwen3.8-27B, KV q8_0/q4_0, -c 4096, 5 chunks, ub 1024) vs before: 0.000333 (base ub 512 vs ub 1024: 0.000318). The FA changes are bit-identical.

Tried without gain:
- FA MMA kernel, register prefetch of the next K tile during VKQ and of the V tile during KQ (A5): f16 +2..5%, but with in-kernel dequantization the kernel (128 VGPR + 128 AGPR at 2 waves/SIMD) spills inside the KV loop and q8_0/q4_0 got 60% slower; V-only prefetch still 14% slower. Not kept.
- FA MMA D=256 with 256 threads (1 wave/SIMD, no spills) or with 2 blocks of 4 waves per CU and nbatch_fa=32: 20-35% slower; the kernel needs 2 waves/SIMD of the same block to hide LDS and global latency.
- FA D=512 with nbatch_fa=32 and the whole row per K/V load (half the barriers): +-2%.
- Skipping the VKQ rescale when no KQ max changed (wave vote): +8% for quantized K/V, -4% for f16 (register allocation), not kept.

Remaining gaps (FA is now ~17% of long prefill, at ~36 of ~185 TFLOP/s):
- Per KV step of 64 rows the D=256 kernel issues per wave 64 MFMAs but ~830 other instructions: 128 `ds_read_u16` + 64 `v_perm` for the V^T operand, ~180 AGPR moves, 4 barriers with synchronous global loads. A V tile stored transposed in LDS (V^T rows contiguous in KV) would turn the V^T reads into `ds_read_b64`.
- Load pipelining needs a register budget that the current kernel does not have: e.g. Q in LDS, a smaller VKQ tile per wave or a kernel built for CDNA (32x32 MFMA for VKQ, P in registers). This is a new kernel, not a tuning step.
- Causal-mask tile skipping matters only at small depth (< 2% of the tiles at 16k).
- gdn_chunk_scan is latency bound (1 block of 4 waves per CU, ~24 us per chunk vs ~9 us of MFMA work); gdn_chunk_prep is latency bound in its K K^T phase.
- Done since (decided for speed): K/V conversion to f16 per call for large batches, see below.
- Done since: a new kernel for head size 256, see the CDNA FA kernel status (2026-10-07).

### FA f16 K/V conversion for large batches (2026-10-05)

For head size 256 and a quantized K/V cache (K not q4_0), the MMA path converts the visible K and V to f16 once per FA call and runs the f16 kernel: from 256 Q rows if the GQA ratio is not a power of 2 (Qwen3.8-27B: 6), from 1024 rows for GQA 2 or 4. The conversion kernel reads one 32-value q8_0/q4_0 block per thread with the row strides of the cache view (the generic `to_fp16_nc` path reached ~60 GB/s on these views and cost ~0.5 ms at 16k). Small batches, the vector kernel and all other shapes keep the in-kernel dequantization.

Since 2026-10-07 the CDNA FA kernel (below) handles head size 256 with an even GQA ratio without a converted copy; the conversion is only left for the other cases (e.g. GQA 1/3, K/V types other than f16/q8_0/q4_0 pairs). `GGML_HIP_FA_KV_F16=0` turns it off. Cost: the f16 copy of K and V in the compute buffer, Qwen3.8-27B (production server command, `-c 262144 -ub 1024`, KV q8_0/q4_0): ROCm0 compute buffer 756.3 MiB (off) -> 1696.3 MiB (on).

Where it was measured not to help (test-backend-ops perf, f16 path incl. conversion vs in-kernel): D=64/128 (+6..+80%), D=512 GQA 8 (+12..+52%, the f16 D=512 kernel is slower than the q8_0/q4_0 instance), D=256 GQA 8/16 (+4..+20%), q4_0 K (+0..+20%), D=256 GQA 2/4 below 1024 rows.

FA op time, D=256 GQA 6 (Qwen3.8-27B shape), in-kernel -> converted: q8_0/q4_0 nb=1024 kv=16384 11.61 -> 10.86 ms (-6.4%), kv=49152 34.35 -> 31.92 ms (-7.1%); nb=512 kv=16384 5.86 -> 5.54 ms; q8_0/q8_0 nb=512 kv=16384 6.21 -> 5.54 ms (-10.7%). GQA 2, q8_0/q4_0, nb=1024: kv=16384 -3.5%, kv=49152 -4.5%.

llama-bench Qwen3.8-27B, KV q8_0/q4_0, `-ub 1024 -b 2048`, interleaved 2 rounds vs 5f34383 (KLD vs off, -c 2048, 3 chunks: 0.000000, same top p 100%): pp2048 974.6 -> 964.2 (-1.1%, noise: the first base run was 988), @ d16384 820.5 -> 827.7 (+0.9%), @ d49152 624.8 -> 646.9 (+3.5%).

### CDNA FA kernel for head size 256 (2026-10-07, A14/A5)

New kernel `fattn-cdna.cu(h)` for gfx908, used for head size 256 with K/V f16/f16, q8_0/q8_0, q8_0/q4_0 or q4_0/q4_0, an even GQA ratio, a mask, no ALiBi/softcap/sinks, K/V length a multiple of 256 and more than 16 Q rows (for a power of 2 GQA ratio only from 2048 K/V rows, for GQA 8 from 32 Q rows: there the MMA kernel packs more Q heads into a block). Everything else keeps the old kernels. `GGML_HIP_FA_CDNA=0` turns it off.

Design:
- A block of 8 warps (2 per SIMD) works on 128 Q columns (64 Q rows x 2 Q heads for GQA 6) and steps over K/V in tiles of 64 rows. Warp w owns 16 Q columns and all 64 KV rows of a tile; no combination across warps.
- Shared memory (exactly 64 KB) holds one K tile row-major and one V tile transposed (V^T, KV rows contiguous), both f16 with an XOR swizzle of 16 byte granules. All MFMA A operands are `ds_read_b128` (one read feeds 2 MFMAs, the k order inside a granule is matched by the Q layout); V^T needs no `ds_read_u16`/`v_perm` any more.
- KQ C tiles are laid out so that they are directly the B operand (P) of VKQ: the K rows read by lane i are chosen to match the KV order of the V^T granules.
- Two phases per tile, one barrier each: KQ reads K while V is converted and written; VKQ reads V while the next K is written. The global loads (buffer loads of the raw q8_0/q4_0/f16 data, the mask) are issued one phase before the data is needed. The barrier is `s_waitcnt lgkmcnt(0); s_barrier` in inline asm: LLVM puts a full `s_waitcnt` (incl. vmcnt) before every `s_barrier` on gfx908, which would wait for the prefetch.
- Conversion to f16 is done once per tile for all 128 columns, exact like the f16 copy (`(0x64XX + offset)*d`, one rounding), and the V transpose is a byte interleave with `v_perm`.
- The softmax max. is only raised when it grows by more than 2^10 (log2 domain, accumulators are f32), so the 64 VKQ accumulators are almost never rescaled. Q is pre-scaled by log2(e), the exponentials are `v_exp_f32`.

FA op time, test-backend-ops perf, D=256 GQA 6 (Qwen3.8-27B shape), us (base: in-kernel dequantization `GGML_HIP_FA_KV_F16=0` / f16 copy per call (default before)):

| K/V | nb | kv | base in-kernel | base f16 copy | new | new vs copy |
|---|---:|---:|---:|---:|---:|---:|
| q8_0/q4_0 | 512 | 16384 | 5817 | 5464 | 2756 | -49.6% |
| q8_0/q4_0 | 1024 | 16384 | 11703 | 10727 | 5483 | -48.9% |
| q8_0/q4_0 | 2048 | 16384 | 21327 | 19421 | 11081 | -42.9% |
| q8_0/q4_0 | 1024 | 49152 | 34607 | 31564 | 15815 | -49.9% |
| q8_0/q4_0 | 2048 | 49152 | 62743 | 56713 | 31940 | -43.7% |
| q8_0/q4_0 | 512 | 131072 | 45463 | 42334 | 20335 | -52.0% |
| q8_0/q4_0 | 2048 | 131072 | 170643 | 150082 | 84365 | -43.8% |
| q8_0/q8_0 | 1024 | 16384 | 12410 | 10761 | 5648 | -47.5% |
| q8_0/q8_0 | 2048 | 49152 | 66425 | 56778 | 32835 | -42.2% |
| f16/f16 | 1024 | 16384 | 10558 | 10495 | 5299 | -49.5% |
| f16/f16 | 2048 | 131072 | 148864 | 148715 | 81682 | -45.1% |

nb=1024 kv=16384 q8_0/q4_0 is now 75 TFLOP/s (was 38). Verify-sized batches (MMA kernel -> new, kv=16384, q8_0/q4_0): 17 rows 388 -> 337 us, 64 rows 725 -> 386 us, 256 rows 2887 -> 1401 us. GQA 2 (Gemma 4 SWA shape) nb=1024 kv=16384 f16: 13.4 -> 7.5 ms. Short K/V with a power of 2 GQA ratio is left to the MMA kernel (GQA 4 at kv=1024 was 12-24% slower).

llama-bench Qwen3.8-27B UD-Q5_K_S, KV q8_0/q4_0, interleaved 2 rounds, 4c55ee56a -> fb2889b80, t/s (two values = two rounds):

| test | base | new | |
|---|---:|---:|---:|
| pp2048, `-ub 1024 -b 2048` | 980.3 / 959.4 | 966.1 / 964.4 | -0.4% (noise) |
| pp2048 @ d16384, `-ub 1024` | 836.0 / 828.2 | 894.6 / 895.4 | +7.6% |
| pp2048 @ d49152, `-ub 1024` | 648.3 / 646.7 | 780.0 / 779.2 | +20.4% |
| pp2048 @ d16384, `-ub 2048 -b 2048` | 899.9 / 900.1 | 958.7 / 960.5 | +6.6% |
| pp2048 @ d49152, `-ub 2048 -b 2048` | 706.9 / 706.2 | 823.6 / 822.6 | +16.5% |
| pp64 @ d16384 / d49152 | 466.5 / 404.2 | 484.6 / 447.6 | +3.9% / +10.7% |
| pp24, pp32 @ d16384 / d49152 | | | +0.9..+1.3% |
| pp2..pp64, tg128 at depth 0 | | | within +-0.5% |

- Correctness: test-backend-ops FLASH_ATTN_EXT passes (new cases for 17/40/65 rows and large logits, which exercise the lazy rescaling). KLD vs base (-c 4096, 5 chunks, KV q8_0/q4_0): ub 1024 0.000333 (same top p 99.3%), ub 64 0.00358 vs 0.00366 for base ub 64 against the same reference (summation order).
- VRAM (production `-c 262144`, KV q8_0/q4_0): ROCm0 compute buffer at `-ub 2048` 2368.3 -> 2020.0 MiB, at `-ub 1024` 1696.3 -> 1010.0 MiB (no f16 copy of K/V; at ub 2048 other buffers set the peak).

Profile notes (experiments with parts of the kernel removed, nb=1024 kv=16384 q8_0/q4_0, 5.43 ms): without the MFMAs 4.59 ms, without the shared memory reads 3.61 ms, without both and without conversion/exp 0.88 ms; without conversion 5.40 ms, without exp 5.25 ms. So the LDS reads (64 x `ds_read_b128` per warp and tile) and their poor overlap with the MFMAs dominate, not the dequantization. A standalone test reaches 113 B/clk/CU for `ds_read_b128` alone, 97% MFMA alone, and 73% MFMA utilization when 1 KB is read per 2 MFMAs (our ratio), 80% at 1 KB per 4 MFMAs. The kernel reaches ~41% MFMA utilization: with 127/128 VGPRs (Q 32, prefetched raw K/V and mask, LDS read buffers) the compiler keeps only 1-2 LDS reads in flight per warp.

Tried without gain:
- 64 Q columns per block with 2 warps per column group (each half the KV rows, combined at the end): 7.05 ms vs 5.44 ms for 128 columns.
- 4 warps (1 per SIMD) with 256 VGPRs: 16 columns per warp 8.6 ms; 32 columns per warp (half the LDS reads per MFMA, 128 AGPR accumulators) 6.8 ms. One warp per SIMD cannot hide the LDS/barrier latency.
- Q in AGPRs (copied to VGPRs before each MFMA pair) through inline asm: no speed-up, and wrong results (the hazard recognizer does not see the AGPR copies in inline asm).
- Store addresses recomputed every iteration (opaque copies of the indices) to free VGPRs: 5.74 ms. Swizzle layouts with consecutive store addresses (K granules loaded in a permuted order, V^T tiles with stride 16): 5.62-5.72 ms. Loading the mask in the KQ phase instead of one phase earlier: slower.
- `sched_group_barrier` interleaving of the V conversion with the KQ MFMAs, and the conversion placed between the MFMAs in the source: no gain. `amdgpu-sched-strategy=max-ilp/max-memory-clause`: spills.
- Two `ds_read_b64` instead of `ds_read_b128`: slower.

Remaining gaps / next steps:
- The kernel is at ~75 of ~185 TFLOP/s. The lever is LDS read overlap: more reads in flight needs VGPRs (e.g. keep the raw K/V prefetch in AGPRs via MFMA-free moves the compiler understands, or a hand-scheduled inner loop), or fewer reads per MFMA (32 columns per warp needs 128 accumulator AGPRs, which only fits with 1 warp per SIMD).
- nb=2048 gains less than nb=1024 (-43% vs -49%): check the parallel_blocks choice / tail effects of launch_fattn for 128-column blocks.
- Head sizes 128 and 512 (Gemma 4 global layers) could reuse the structure (LDS limits: D=512 needs nbatch=32).
- With the kernel the f16 copy (`GGML_HIP_FA_KV_F16`) is only left for D=256 cases the new kernel does not take; it can be removed once those are covered.

### CDNA FA kernel: tuning and power limit (2026-10-07, A16)

Landed (after fb2889b80):
- 5fef34b8c: Q (the KQ B operand) in AGPRs, read by the MFMAs directly. The 32 freed VGPRs hold 8 K/V LDS reads in flight (was 1-2). Bit-identical results (KLD 0 vs base, Qwen3.8-27B, -c 4096, 5 chunks, ub 1024; base ub 512 vs base ub 1024: 0.000330, same for the new code).
- 470ed91b2: the column max. (2 ds_bpermute and their latency at the end of the KQ phase) is only computed when some lane needs a rescale. Same results.

FA op time, test-backend-ops perf, D=256 GQA 6, us, interleaved 2 rounds (fb2889b80 / 5fef34b8c / 470ed91b2):

| K/V | nb | kv | base | Q in AGPRs | + lazy column max | |
|---|---:|---:|---:|---:|---:|---:|
| q8_0/q4_0 | 512 | 16384 | 2746 | 2683 | 2657 | -3.2% |
| q8_0/q4_0 | 1024 | 16384 | 5465 | 5314 | 5261 | -3.7% |
| q8_0/q4_0 | 2048 | 16384 | 11030 | 10694 | 10613 | -3.8% |
| q8_0/q4_0 | 512 | 49152 | 7745 | 7513 | 7440 | -3.9% |
| q8_0/q4_0 | 1024 | 49152 | 15745 | 15245 | 15084 | -4.2% |
| q8_0/q4_0 | 2048 | 49152 | 31805 | 30722 | 30554 | -3.9% |
| q8_0/q8_0 | 1024 | 16384 | 5652 | | 5311 | -6.0% |
| f16/f16 | 1024 | 16384 | 5311 | | 4912 | -7.5% |
| f16/f16 | 2048 | 16384 | 10691 | | 9908 | -7.3% |

llama-bench Qwen3.8-27B UD-Q5_K_S, KV q8_0/q4_0, interleaved 2 rounds, t/s, fb2889b80 -> 470ed91b2: pp2048 @ d49152 (`-ub 2048 -b 2048`) 826.0 / 818.5 -> 828.2 / 826.1 (+0.6%), pp64 @ d49152 444.4 / 442.2 -> 445.2 / 444.8 (+0.3%), pp64 @ d16384, pp2048 @ d0, tg128 @ d0/d16384 within noise. Only 16 of the 65 layers use attention, so -4% FA time is <1% end-to-end.

Findings:
- Power limit: during the kernel the GPU runs at its 200 W power cap (hwmon `power1_cap` 200 W, `power1_cap_max` 290 W) with sclk 1029-1087 MHz instead of 1502 MHz. At ~1.05 GHz the MFMA peak is ~129 TFLOP/s, so the main kernel (5.03 ms = 82 TFLOP/s at nb=1024 kv=16384) is at ~64% of the reachable peak, not ~44%. A microbenchmark of the KQ loop (8 warps, same LDS layout, 8 reads in flight) reaches 87% MFMA utilization (at 1502 MHz nominal) with zero data and 65% with random data, same code; without the LDS reads 83% with random data. So the kernel is limited by energy, and after the MFMAs the LDS reads cost the most. The 200 W cap is deliberate (srv2's cooling is not adequate for the card's 290 W default) and stays: compute-bound kernels on this machine should be optimized for energy per unit of work and benchmarked under the cap.
- Kernel trace (nb=1024 kv=16384): main kernel 5032 us, `flash_attn_combine_results` 121 us (parallel_blocks 3), `flash_attn_mask_to_KV_max` 46 us.
- Ablations (5fef34b8c, nb=1024 kv=16384, 5.27 ms, results not valid): no barriers 5.07, no global loads 5.04, both 4.68, no K/V conversion and stores 4.93, none of these three 4.16, also no softmax 3.84 ms.
- KV split for nb=2048 (target from the section above): parallel_blocks 3 (chosen by launch_fattn) is the best of 1..6 for nb=1024/2048 and kv=16384/49152 (1: +6..10%, 2: +1..11%, 4: +1..6%, 5: +1..3%, 6: +4..8%). nb=2048 takes 2.01x the time of nb=1024, so the smaller gain at nb=2048 against the old path came from the old path scaling better, not from the split.

Tried without gain:
- The two warps of a SIMD do conversion and MFMAs of a phase in opposite order (one converts while the other uses the MFMA unit): one loop with a branch spills 40-80 VGPRs; one loop per order: 6.0 ms vs 5.30 (warps w/w+4) and 6.1 ms (w/w+1); conversion first for all warps 5.61 ms. Conversion after the MFMAs hides the MFMA latency before the softmax.
- MFMAs of two LDS reads interleaved (no back-to-back MFMAs on the same accumulator): +1.6%.
- `s_setprio` raised for the MFMA loops: +35%.
- 6, 10, 12 LDS reads in flight instead of 8: +1.2%, +0.9%, +3%.
- -KQ_max as initial KQ accumulator (saves 16 `v_sub` per tile): -0.2%, noise, not landed.
- Upper bound for skipping all-zero mask tiles (mask loads always from the same L1-hot tile): -0.4%, not pursued.

Next steps:
- Not an option on srv2: a higher power cap (the 200 W cap is deliberate, see above). Instead, less energy per tile: fewer LDS bytes per MFMA (more Q columns per warp), less VALU work.
- Less energy per tile means fewer LDS bytes per MFMA, i.e. more Q columns per warp (32 columns need 128 accumulator AGPRs plus KQ accumulators, only with 1 warp per SIMD, which was slower so far), or a cheaper partial result combine (fused into the kernel, 2.3%).

### Speculative decoding cycle (2026-10-05, 415f9e2)

Setup: the production llama-server command (Qwen3.8-27B UD-Q5_K_S, `-np 2 -c 262144 --kv-unified`, KV q8_0/q4_0, `-b 2048 -ub 1024`, temp 1.0 / top-p 0.95 / top-k 20, reasoning effort medium), port 8011. Prompts: five ggml-cuda source files plus an instruction to refactor one function (76,540 tokens), and a short version of the same task (2,608 tokens). Per setting: one warm-up request (prefill), then 3 requests with `max_tokens` 1024 on the cached prompt. "Cycle" = one verify step of the target model; ms per cycle = eval time / cycles. MTP draft time from the `draft-mtp` statistics (`dur g`).

Long prompt (76.5k depth), sums over the 3 requests:

| setting | t/s | tokens per cycle | ms per cycle | MTP accept per position | MTP draft ms per cycle |
|---|---:|---:|---:|---|---:|
| `--spec-type none` | 30.8 | 1.00 | 32.4 | | |
| draft-mtp n-max 1 | 48.3 | 1.94 | 40.3 | 0.94 | 2.7 |
| draft-mtp n-max 2 | 59.1 | 2.83 | 47.8 | 0.94, 0.88 | 5.2 |
| draft-mtp n-max 3 | 64.1 | 3.63 | 56.6 | 0.93, 0.87, 0.82 | 7.4 |
| draft-mtp n-max 1 + ngram-mod | 53.9 | 3.04 | 56.5 | 0.94 | 2.7 |
| draft-mtp n-max 2 + ngram-mod | 71.5 | 4.88 | 68.2 | 0.94, 0.87 | 5.2 |
| draft-mtp n-max 3 + ngram-mod (production) | 77.0 | 5.86 | 76.1 | 0.91, 0.82, 0.71 | 7.5 |

Short prompt (2.6k): none 33.8 t/s (29.6 ms per token); MTP only n-max 1/2/3: 53.2 / 67.7 / 70.9 t/s at 36.6 / 41.3 / 49.6 ms per cycle (MTP draft 2.1 / 4.0 / 6.0 ms); with ngram-mod n-max 1/2/3: 63.8 / 74.0 / 72.2 t/s.

- The request-to-request spread is large with ngram-mod (44-166 t/s): this prompt makes the model copy code, ngram-mod drafts up to 64 tokens and those verify steps take 100+ ms. Without ngram-mod the 3 requests agree within 2%.
- The MTP-only cycle at 76k depth is 56.6 ms with 3 drafted tokens, the same as the user's real run before the prefill work (57.6 ms at ~75k). The acceptance of this prompt is higher (mean length 3.6 vs 2.68). At the user's 2.68 the cycle gives 2.68 / 56.6 ms = 47 t/s; 60 t/s needs <= 44.7 ms.
- Cost of one cycle at 76k: verify of 4 tokens ~46 ms + host ~3 ms (vs 32.4 ms for a single-token decode), MTP drafting 2.5 ms per drafted token.

Kernel profile of the production setting at 76.5k depth (rocprofv3 `--kernel-trace`, 6 s window in the middle of a 2048-token generation, 44 regular MTP cycles; the profiler splits the HIP graph launches, so only kernel times are used, the host part comes from the unprofiled cycle time):

| part of a cycle (3 drafted tokens) | ms | kernels |
|---|---:|---:|
| target verify forward (4 tokens), GPU busy | 45.8 | 2,119 |
| - MMVQ-R (repacked GEMV, 4 columns) + MMVQ (non-repacked types) + MMQ | 29.5 + 1.3 + 0.3 | 395 + 100 + 4 |
| - FA vector kernel (16 attention layers, 76k KV) + combine | 5.1 + 0.1 | 32 |
| - gated_delta_net (48 layers) | 1.6 | 48 |
| - small kernels (rms_norm 1.5, cpy/set_rows 1.4, quantize_q8_1 1.2, glu 1.0, binbcast 1.0, get_rows 0.6, concat 0.4, rope 0.3, ssm_conv 0.3, other 0.3) | 8.0 | ~1,620 |
| MTP draft forwards (3 steps + MTP update with the accepted tokens), GPU busy | 7.7 | 192 |
| - MMVQ-R (MTP layer and the 248k-vocab output matrix) | 4.9 | 32 |
| - FA vector kernel (MTP layer, 76k KV) | 1.5 | 4 |
| - top-k / argsort (draft sampling) | 0.5 | 33 |
| - other small kernels and copies | 0.8 | ~120 |
| host and gaps (sampling, synchronization, recurrent-state rollback): 56.6 - 53.5 | ~3.1 | |

- The 4-column verify GEMV moves the 17.1 GB of weights at ~580 GB/s (the 1-column MMVQ-R reaches ~870 GB/s in the microbenchmark above): MMVQ-R at 4 columns is 64% of the cycle and the largest lever. A 4-column GEMV at the 1-column speed would save ~10 ms per cycle (56.6 -> ~46 ms).
- Small kernels still cost ~8 ms per verify (~1,620 launches at ~4.5 us).
- FA at 76k: 5.1 ms per verify (16 layers, 320 us each) plus 1.5 ms in the MTP layer.
- MTP drafting (7.7 ms) is dominated by the output matrix GEMV, once per drafted token.
- Reaching 44.7 ms per cycle at 3 drafted tokens needs ~12 ms less: e.g. the 4-column GEMV at near 1-column bandwidth (~10 ms) plus fewer small kernels, or 2 drafted tokens (47.8 ms now) with a faster verify.

### Speculative decoding verify step (2026-10-05, bd5810a and 8733206)

Why the 4-column repacked GEMV ran at ~580 GB/s (in the model and in test-backend-ops; the 86 us of the design microbenchmark was a different kernel variant): the kernel is latency bound. Inside a wave the weight loads of a unit and its math do not overlap, so the kernel only reaches the memory rate with many waves per SIMD (with the math removed it moves ~880-940 GB/s at the same occupancy, with it the time was close to load time + math time). At 2-4 columns it had:
- ~100 VGPRs (2 waves per SIMD, one 8-wave block per CU): ~22 VGPRs for 64-bit per-chunk addresses, the loop counter and addresses in VGPRs (the split of K into waves uses a division that runs on the VALU), and SGPR spills of the y pointers into VGPR lanes.
- Loads split by the scheduler into 4+ groups that each waited (vs all 11-13 loads first at 1 column), and ~15 scalar-load waits for y per unit.
- 272 blocks for 17408 rows on 120 CUs (3 rounds), 80 blocks for 5120 rows (80 CUs busy); Q5_K went to MMQ from 5 columns at half the GEMV speed.

Changes (bd5810a): buffer loads (one lane offset, chunk offset in an SGPR), readfirstlane for the loop bounds, math per q8_1 sub-block with y loaded one sub-block ahead, kernels built for 3 waves per SIMD (Q5_K 4 columns: 101 -> 57 VGPRs), blocks of 4 waves (8 for fewer tiles than CUs), split K over blocks for few tiles (target ~320 waves for 1-2 columns, ~960 for 3+), Q4_0 steps over 4 blocks for 2+ columns; crossover to MMQ at 8 columns (Q4_K/Q5_K/Q6_K/Q8_0), 7 (IQ4_XS), 6 (Q4_0, and all types below 16M weights). 8733206 fuses add + softplus + mul of the DeltaNet gate (-96 launches per forward).

REPACK_MUL_MAT perf, 17408 x 5120, GB/s (before -> after):

| type | 1 col | 2 cols | 4 cols | 5 cols | 8 cols |
|---|---:|---:|---:|---:|---:|
| Q5_K | 825 -> 869 | 703 -> 826 | 578 -> 778 | 395 (MMQ) -> 709 | 392 (MMQ) -> 478 |
| Q6_K | 791 -> 835 | 742 -> 810 | 562 -> 719 | 481 -> 655 | 350 (MMQ) -> 476 |
| Q4_K | 862 -> 878 | 695 -> 829 | 546 -> 758 | 443 -> 668 | 358 (MMQ) -> 462 |
| IQ4_XS | 683 -> 715 | 568 -> 717 | 416 -> 573 | 363 -> 499 | 356 (MMQ) |
| Q4_0 | 879 -> 876 | 787 -> 834 | 542 -> 719 | 362 -> 638 | 393 (MMQ) |
| Q8_0 | 907 -> 924 | 874 -> 904 | 768 -> 852 | 758 -> 828 | 622 (MMQ) -> 703 |

5120 x 17408 at 4 columns: Q5_K 657 -> 751, Q6_K 617 -> 705 GB/s. Small matrices that stay in L2 (K = 2816) and Q8_0 at 3-4 columns on 6144 x 5120 are up to ~10% slower than before; not visible end to end. MUL_MAT_ID (128 experts, 8 used): within -2..+11%.

llama-bench `-fa 1`, interleaved 2-3 rounds per commit, 36c7034 -> 8733206 (t/s):

| model | pp2 | pp3 | pp4 | pp5 | pp8 | pp16 | pp512 | tg128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B Q5_K_S | 58.6 -> 63.5 | 84.6 -> 91.2 | 97.9 -> 114.2 | 93.9 -> 126.8 | 135.7 -> 150.6 | +-1% | +-1% | 35.6 -> 37.1 |
| Gemma 4 31B Q5_K_XL | 56.8 -> 59.4 | 81.2 -> 83.0 | 96.6 -> 106.2 | 85.6 -> 119.6 | 123.3 -> 139.0 | +-1% | +-1% | 31.3 -> 32.1 |

26B-A4B and QAT: pp2/pp4/pp8/tg128 within +-2% (noise). KLD (Qwen, -ub 4, -c 1024, 4 chunks) vs before: 0.00162 (before ub 4 vs ub 512: 0.00185).

MTP cycle at 76.5k depth (production command with MTP only, ms per cycle, interleaved runs): 3 drafted tokens 57.2 -> 50.1, 2: 48.1 -> 45.4, 1: 40.3 -> 37.7. At the user's mean accepted length of 2.68 the 3-token cycle gives ~53.5 t/s (was ~47).

Kernel profile of a 3-drafted-token cycle at 76.5k depth (52 cycles, kernel times): verify forward 38.9 ms GPU busy (was 45.8) = repacked GEMV 22.4 ms (387 kernels, ~755 GB/s, was 29.5 ms), FA vector 5.0, other MMVQ (non-repacked 48-row DeltaNet alpha/beta Q8_0 at 13.9 us each, Q3_K/IQ4_NL) 1.4, gated_delta_net 1.6, rms_norm 1.6, cpy/set_rows 1.3, quantize_q8_1 1.1, unary/glu 1.0, get_rows 0.7, binbcast 0.6 (was 1.0), concat 0.4, rope/ssm_conv/other 0.9 (~1,980 kernels); MTP drafting 7.6 ms (repacked GEMV 4.8 ms, FA 1.5, top-k 0.5); host and gaps ~3.6 ms.

Tried without gain:
- Software pipelining of units (loads of the next unit before the math of the current one): needs ~2x the data VGPRs, 2 waves per SIMD with spills; 15-50% slower.
- y in LDS (copied with the weight loads, broadcast reads): the scheduler hoists all LDS reads (up to 256 VGPRs); with 2 waves per SIMD neutral. y spread over the lanes with v_readlane into SGPRs: 9 us slower than scalar loads at 4 columns.
- Gate + GLU fusion of the repacked GEMV for 2-8 columns (both matrices in one kernel): 5-13% slower at pp4-pp8 (twice the work per wave, fewer waves; also with x and gate units one after the other).

Remaining gap to 44.7 ms per cycle (3 drafted tokens): ~5.4 ms. Candidates: the 4-column GEMV (22.4 ms, ~755 GB/s vs ~870 at 1 column; a kernel with loads and math overlapped inside the wave needs fewer VGPRs per unit, e.g. half-block units), the 48-row Q8_0 GEMVs (96 x 14 us; split K or one launch for alpha and beta), concat + ssm_conv + conv-state copy in one kernel (~0.6 ms), quantize_q8_1 inside the producers (1.1 ms), the MTP draft (7.6 ms) and host gaps (~3.6 ms).

### Speculative decoding: draft pass, host gaps, small kernels (2026-10-05, adf2910..157fc91)

Where the time of a cycle goes (production command, MTP only, 3 drafted tokens, 76.5k depth, at 04dcaad). Host timestamps in the server loop (temporary instrumentation, steady state, 150-cycle windows) plus kernel traces:

| part of a cycle | ms | notes |
|---|---:|---|
| verify: graph launch and input copies (host) | 0.45 | the GPU starts while the host still launches |
| verify: wait for the GPU | 41.2 | 39.1 ms kernel time + ~2.1 ms between ~2,020 kernels (~1 us each in the HIP graph) |
| MTP update with the verified tokens (host launch) | 0.24 | its 1.1 ms of GPU work runs while the host samples |
| target sampling and accept | 0.64 | 0.42 in `common_sampler_sample_and_accept_n` |
| MTP draft, 3 steps | 7.5 | per step 0.32 launch + 2.18 wait and sampling; GPU 2.19 ms per step |
| server queue between cycles | 0.002 | |

- Host gaps (~3.6 ms = cycle - kernel time) are mostly launch gaps inside the verify graph (~2.1 ms, proportional to the kernel count), then the draft steps (~0.3 ms per step: the next step needs the token sampled on the host, so its launch and input copies are not overlapped), then the MTP update and sampling (~0.2 ms not hidden). The server queue (`yield_to_queue`) costs nothing measurable.
- One draft step (50 kernels, 2.19 ms GPU): output GEMV 248320 x 5120 1.05 ms (bandwidth bound), FA of the MTP layer (f16 K/V, 76.5k) 0.35 ms (~890 GB/s), the MTP layer GEMVs 0.43 ms, top-k 10 with the radix select 0.17 ms in 11 kernels, 4 input copies with a sync round trip each (~0.1 ms before the first kernel).
- The 4 user inputs of each graph were copied with a backend sync and a blocking copy each (`ggml_backend_sched_compute_splits`), 5 graphs per cycle.

Changes (each measured interleaved against the commit before; llama-bench Qwen3.8-27B, t/s):

| commit | change | launches per verify | effect |
|---|---|---:|---|
| adf2910 | concat + the n_rs_seq+1 conv state copies in one kernel | -144 | pp4 +1.2%, tg128 +1.5%; cycle -0.5 ms |
| 7a9c0c3 | MMVQ for matrices with fewer row blocks than CUs: 8 warps split K (48-row alpha/beta: 4 columns 10.1 -> 5.9 us) | 0 | pp4 +1.0%, pp8 +1.4% |
| d7e9db6 | alpha and beta mat-vecs and their epilogues in one kernel (up to 4 columns) | -144 | tg128 +2.4%, pp2 +1.2% |
| 5191b11 | top-k for k <= 16: per-thread lists and warp merges, 2 kernels (k=10 over 200k: 133 -> 33 us) | | draft 7.52 -> 7.14 ms |
| 3e4c4c3 | residual add fused into the repacked GEMV for 2-8 columns | -128 | pp2 +3.6%, pp4 +0.8% |
| 7f8734f | SWIGLU and silu*x write the q8_1 copy for the next repacked GEMV | -111 | pp4 +0.7% |
| 157fc91 | user inputs copied async in stream order, one event wait after the launch | | launch per graph -0.03..-0.1 ms |

All bit-exact except 7a9c0c3 (other K split, KLD 0.0013 at -ub 4). Gemma 4 31B unchanged by all.

MTP cycle at 76.5k depth, 04dcaad -> 157fc91 (production command with MTP only, 2 interleaved rounds of 2 requests): 3 drafted tokens 50.5 -> 48.6 ms, 2: 45.3 -> 43.8, 1: 37.9 -> 36.3. At the user's mean accepted length of 2.68 the 3-token cycle gives ~55 t/s (was ~53). Per cycle now: verify launch 0.36 + wait 39.8 ms, draft 7.08 ms (0.27 launch + 2.09 per step), sampling 0.67 ms; the verify graph has ~1,500 kernels (was ~2,020), the draft 155 per cycle (was 192).

Tried without gain:
- concat + conv state copies + ssm_conv in one kernel: the ssm_conv output may get the buffer of the conv state input (it is dead after the concat), so blocks would overwrite the state other blocks still read. The ssm_conv stays a separate kernel.
- add + rms_norm (+mul) in one kernel (the residual add before the next norm): at 1 row one block does both and is slower than the many-block add (tg128 -0.5%), at 4 rows +0.7%; replaced by the add in the GEMV epilogue (3e4c4c3), which covers the same adds.
- The alpha/beta kernel for 5-8 columns: the compiler serializes the loads per column (one wait per column, ~2.5 us per column), slower than two launches. The narrow MMVQ kernel with the same loop keeps all loads in flight; restrict, unsigned indices and waves-per-eu attributes did not change the schedule.
- Top-k with block-level merges or lists of 32: the per-element insert is VALU bound (wave64, 4 cycles per instruction); k > 16 keeps the radix select.
- MTP KV cache q8_0/q4_0 (`-ctkd q8_0 -ctvd q4_0`, an option, no code change): draft -0.35 ms per cycle at the same acceptance; the f16 FA of the MTP layer is already near bandwidth.
- Merging the MTP update of the verified tokens with the first draft step (one graph instead of two): estimated ~0.25 ms, since the update already overlaps the host sampling.

Remaining gap to 44.7 ms (3 drafted tokens): ~3.9 ms. Largest levers:
- FA vector kernel for 4 tokens: 4 Q rows x GQA 6 = 24 columns need 2 passes over K/V (blocks of 16 columns), 330 us per layer at 76.5k vs ~200 us for 1 row; one pass with 32 columns (two MFMA N tiles, VKQ in AGPRs) would save ~1.5-2 ms per verify.
- The 4-column repacked GEMV (22.5 ms per verify, ~755 GB/s vs ~870 at 1 column).
- The draft loop on the device (sampled token and embedding feed the next step without the host): ~0.9 ms of launches and round trips.
- ~1,500 kernels per verify: per GDN layer still get_rows (conv state) + concat/copies + get_rows (ssm state) + ssm_conv + 2 l2 norms, and the attention output gate (strided 3D, not covered by 7f8734f).

### Benchmark suite

All under `~/.cache/huggingface/hub/`, run with `HIP_VISIBLE_DEVICES=0 llama-bench -ngl 99 -fa 1 -p 2,4,8,16,512 -n 128`:

| model | file | type | attention | exercises |
|---|---|---|---|---|
| Qwen3.8-27B | UD-Q5_K_S (17.4 GiB) | dense hybrid, 65 layers, GDN + full attention every 4th layer | D=256, GQA 6 | MMVQ/MMQ, GDN, FA D=256 |
| Gemma 4 31B | UD-Q5_K_XL (20.4 GiB) | dense, 60 layers | SWA D=256 GQA 2; global D=512 GQA 8 | MMVQ/MMQ, FA D=256 and D=512 |
| Gemma 4 26B-A4B | UD-Q5_K_XL (19.8 GiB) | MoE | as Gemma 4 | MUL_MAT_ID, MoE fusions |
| Gemma 4 26B-A4B QAT | UD-Q4_K_XL (13.3 GiB) | MoE | as Gemma 4 | MUL_MAT_ID at Q4 |

Each model also has an MTP draft GGUF (`mtp-*.gguf`) for speculative-decoding tests.

## All gaps

| # | Kernel / path | NVIDIA gets | gfx908 gets | MI100 approach |
|---|---|---|---|---|
| A1 | FA decode and small batch (`fattn.cu:684-697`, `fattn-mma-f16.cuh:1880-1885`) | MMA kernel at ncols=8 for GQA decode | tile kernel (v_dot2) when ne1*gqa <= 16 at D=128 | Allow ncols 8 and 16 on CDNA: `v_mfma_f32_16x16x16f16` with GQA heads on N, or `v_mfma_f32_4x4x4f16` for ncols <= 4. Then re-tune the thresholds. |
| A2 | FA for MLA and large heads 576/512, 512, 320 (`fattn.cu:184-185,694`, `fattn-mma-f16.cuh:1881`) | ncols2 16/32 variants per arch | tile kernel unless ne1*gqa > 128. CDNA configs for ncols 8/16 exist but are not compiled. | Enable ncols=16 for DKQ > 256. Keep nbatch_K2/V2 inside 64 KB LDS. |
| A3 | MoE MUL_MAT_ID prompt processing (`mmq.cu:396-405`, `ggml-cuda.cu:1942-2003,2577-2585`) | always MMQ | sorted hipBLAS path with host syncs, which also disables HIP graphs | Always use MMQ for MUL_MAT_ID on CDNA1, then tune. Done 2026-10-04 (always MMQ). |
| A4 | MMQ tile shapes (`mmq-config-cdna.cuh`, `mmq.cuh:181-185`, `mma.cuh:1401-1409`) | J up to 128, 256 threads, occupancy 2 | one config: 512 threads, J <= 64, 16x16 i8 tiles; dense ne11 > 128 goes to rocBLAS | J=96/128 configs with `v_mfma_i32_32x32x8i8`, then widen the `ggml_cuda_should_use_mmq` window. |
| A5 | FA load pipelining (`fattn-mma-f16.cuh:377-442,504-525`) | multi-stage cp.async prefetch | nstages=0, so loads and MFMA run in series | Software double buffer (global -> VGPR -> LDS), or `buffer_load ... lds`. Done for D=256 in the CDNA FA kernel (2026-10-07): loads one phase ahead, LDS-only barriers. |
| A6 | MMF dense f16/bf16 at batch 3-16 (`mmf.cu:174-175`, `mmvf.cu:847,865`) | MMF up to 16 columns | rocBLAS | Tune the MFMA MMF path (`16x16x16f16`, `16x16x8bf16`) and remove the CDNA1 exclusion. |
| A7 | Sparse-mask FA (`fattn.cu:8-151`, `fattn-mma-f16.cuh:2069-2093`) | mask compaction and gather | not available on HIP | Port with 64-bit ballot and popcount. Needs A1/A2 first. |
| A8 | Mamba-2 SSD prefill (`ssm-scan.cu:361-781,840-848`) | chunked SSD with cuBLAS batched GEMM | sequential scan | Use hipBLAS strided-batched GEMM. |
| A9 | Lightning indexer (`lightning-indexer.cu:450-511`) | nvcuda::wmma kernel | vector kernel that assumes 32 lanes | MFMA `16x16x16f16` port, wave64-aware. |
| A10 | ARGSORT on large rows (`common.cuh:114-116`, `ggml-cuda.cu:5577-5586`) | CUB segmented sort | bitonic only; rows above 16384 columns fall back to CPU | hipCUB / rocPRIM segmented radix sort. |
| A11 | 32-lane logical warps on wave64 (`softmax.cu:308,377`, `topk-moe.cu:91,115`) | full warps | half of each wave is idle | Template on `ggml_cuda_get_physical_warp_size()`. rms_norm rewritten for wave64 and topk-moe shuffles moved to DPP (2026-10-04); softmax and the other norms remain. |
| A12 | MMVQ/MMVF tuning (`mmvq.cu:105-145,468-598`) | per-arch tables | shares the GCN table | Sweep nwarps 4/8 at ncols=1 for CDNA1. |
| A14 | Quantized KV in tile/MMA FA (`fattn.cu` need_f16_K/V, `fattn-common.cuh` f16 extra data) | same as gfx908 (converts to f16) | Prefill and verify convert the whole visible K and V to f16 in a scratch buffer (`nelements*2` bytes each; ~1 GiB at 262k ctx for Qwen3.8-27B) on every call | Dequantize K/V tiles to f16 in LDS inside the tile and MMA kernels. Saves the scratch memory and the conversion traffic. Beyond CUDA parity. Done for D=256 with an even GQA ratio by the CDNA FA kernel (2026-10-07, 2x faster than the f16 copy, no copy); other D still use the MMA kernel's in-kernel path or the copy. |
| A15 | KV cache types | same set | FA reads only Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 in-kernel | Add IQ4_NL and a 3-4 bit Lloyd-Max codebook type for Hadamard-rotated K/V (llama.cpp already rotates quantized KV, `attn_rot_k/v`); optional QJL residual later. Needs a ggml type, CPU reference, SET_ROWS quantize kernel and FA readers. |
| A13 | Multi-GPU | NCCL on by default | RCCL off by default; internal allreduce | Turn on `GGML_HIP_RCCL` for multi-MI100 nodes. |

## Prior art

Collected 2026-10-03. Most numbers are self-reported by the authors.

| # | Source | What it shows | Informs |
|---|---|---|---|
| P1 | [sixvolts/llama-gfx908-rune](https://github.com/sixvolts/llama-gfx908-rune) (llama.cpp fork for MI100, ROCm 6.4.3) | Q8_0 GEMV with compile-time K unroll, all loads issued first, 8-byte loads, 4 rows per block for 2-4 columns (bit-exact). MMQ column loop as straight-line 1/2/4/full variants (runtime bounds spill accumulators), and load/LDS-store split around `sched_barrier`. GDN: 16 lanes per state column, DPP sums, float4 k/q ring, `__launch_bounds__(64,1)` (2 waves/SIMD spills to AGPR and forces `vmcnt(0)`). Decode 34.5 -> 45.6 t/s on a GDN MoE. | 1, 2, 3, 5 |
| P2 | [sixvolts/llamacpp-gfx906-furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace), [reinstinct](https://github.com/sixvolts/reinstinct) (MI50) | Three-plane Q4_K/Q5_K/Q6_K repack at load: matvec goes from ~58% to ~89% of HBM with dp4a. Qwen3.8 27B at 35.3 t/s decode on a 1 TB/s MI50 (vs 26.0 for llama.cpp). DPP/ds_swizzle reductions instead of ds_bpermute. | 1, 2, 5 |
| P3 | [btbtyler09/vllm-gfx908](https://github.com/btbtyler09/vllm-gfx908) docs/mi100_decode_opt, [mi100-llm-testing](https://github.com/btbtyler09/mi100-llm-testing) | Measured GEMV ceiling 1.10-1.17 TB/s (wvSplitK bf16). Graph node floor 1.3-1.8 us. W4 GEMV design rules (10-20 KB in flight per CU, lanes along K, dot4 with Q8_1, DPP, no split-K). Fused HIP GDN decode 5.6 us vs 11.8 us for the FLA Triton kernel. gfx908 has `v_dot4c_i32_i8`, `v_dot2c_f32_f16`, `v_dot8_i32_i4`, DPP row_bcast; no bf16_1k MFMA, `v_pk_fma_f32` or `v_dot2_f32_bf16`. | 1, 3, 5 |
| P4 | [vLLM ROCm paged attention](https://github.com/vllm-project/vllm/blob/main/csrc/rocm/attention.cu) | Split-KV (256-token partitions) plus reduce. `v_mfma_f32_4x4x4f16` kernel for gqa <= 4, 16x16x16 above. Multi-query rows for MTP. Runs on gfx908 with the gate macro added (btbtyler09 fork). | 4, 6 |
| P5 | llama.cpp [#14949](https://github.com/ggml-org/llama.cpp/pull/14949), #23227, #19806, #28576 | MFMA MMQ on gfx908 (1.08-3.39x at batch 32). Per-quant MMVQ->MMQ crossover (Q4_K/Q5_K to MMQ from batch 4, tuned on gfx90a only). | 2 |
| P6 | [LLVM GCNHazardRecognizer](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp), [amd_matrix_instruction_calculator](https://github.com/ROCm/amd_matrix_instruction_calculator) | gfx908 MFMA C/D live in AGPRs. AGPR read after MFMA write needs 4/10/18 wait states (4x4/16x16/32x32), so small tiles have the cheapest epilogue. | 2, 4 |
| P7 | btbtyler09 GDN Triton notes | Triton on gfx908: `tl.dot` with M or N < 16 miscompiles (pad to 16). `AMDGCN_USE_BUFFER_OPS=1` causes SGPR spills. `num_stages` costs VGPRs. | 3, 4 |
| P8 | [stew675/llama-cpp-rdna-boosts#57](https://github.com/stew675/llama-cpp-rdna-boosts/pull/57) | MMVQ with 1/2/4 rows per block per weight type for 2-8 columns, bit-exact. +22-30% for 27B with MTP (RDNA4). | 2 |

Not usable on gfx908: CK flash attention (MI200+), AITER CK ops, hipBLASLt (partial), upstream vLLM skinny GEMMs (gated to gfx90a+ in source, but work when the gate is added).

Power: decode barely improves above a 200 W cap on MI100 (btbtyler09). Raising the memory clock is untested on MI100.

KV memory for Qwen3.8-27B (16 attention layers x 4 KV heads x 256): 64 KiB per token at f16, so 262k context is ~16 GiB f16, ~8.5 GiB q8_0, ~4.5 GiB q4_0. Mixed K/V types (for example K q8_0, V q4_0) used to fall back to an f16 conversion on every decode call; commit 0e1f695d0 compiles all FA K-V pairs by default.

## Not gaps

- Native FP4: MI100 has no FP4 hardware. MXFP4 and NVFP4 already use the i8 MFMA path.
- Quantized KV: CUDA converts K/V to f16 for the tile and MMA kernels; MI100 now reads quantized K/V in the vector and MMA kernels (3a).
- Already work on HIP: conv2d/conv3d MFMA, rms_norm/rope/GLU/topk-moe fusions, HIP graphs, gated delta net, top-k.
- WMMA flash attention (`GGML_HIP_ROCWMMA_FATTN`): removed upstream. gfx908 has no WMMA.
