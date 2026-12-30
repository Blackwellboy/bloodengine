# Weight Formats & Model Architecture Matrix

## Tensor-Driven Format Detection (`pkg/formats`)

BloodEngine never trusts a single top-level `quantization_config` field to describe an entire model. Frontier checkpoints routinely mix quantization formats per projection (for example: `MXFP8` attention, `JANGT` gate/up experts, `JANGH 2-bit` down experts, `Affine 6-bit` LM head, and `BF16` norms).

Every projection is resolved independently from its tensor names, companion tensors, and dtypes:

| Format | Tensor Signature | Effective Bytes / Param | Target Kernels |
|---|---|---:|---|
| `BF16` / `F16` / `F32` | `.weight` only | `2.0` / `2.0` / `4.0` | Metal 3/4 NAX, CUDA HMMA, GB10 lossless `BF12` (`M <= 8`) |
| `Affine` (`2..8`-bit), `mlx-community` & `JANG` Mixed | `.weight` + `.scales` + `.biases` (`BF16`/`F16`/`F32`, 2D & 3D `switch_mlp`) | `bits/8 + 4/gs` | Branchless `2/3/4/5/6/8-bit` `qmv_fast` (Metal & CUDA!), fused `Gate+Up+Act`, GPU-resident 3D Sparse MoE |
| `JANGH` / `JANGH2` (Hadamard-32) | `.weight` + `.qbits`/`.qscales` or `.tq2_packed` + `.tq2_scale` | `bits/8 + 2/32` | Pre-transformed `FWHT-32` (`k_eng_fwht32_rows`) + 128B-coalesced `L1::no_allocate` GEMV & fused `Gate+Up+Act` |
| `JANGT` (Hadamard-128 Trellis) | `.trellis` + `.scales` | `bits/8 + 2/128` | Coalesced 128B sector decode, `H128`-aligned TP4/EP4 |
| `JANGHT` Hybrid | Mixed `JANGT` + `JANGH` + `MXFP8` | `~0.20–0.40` | Unified mixed-layer MoE + MXFP8 dense trunk |
| `JANGTQ` / `MXTQ` | Microblock turbo-quant tensors | `bits/8 + 2/32` | 2-stage SMEM FWHT + sorted MoE TC |
| `Bonsai` (`1.75b` / `2b`) | Hadamard-1024 affine / ternary | `~0.23–0.27` | Metal 4 `uint8 x uint2b` NAX, CUDA `BM=16` TC |
| `MXFP4` | `U8` weight + `U8` UE8M0 scales (g32) | `0.53125` | Blackwell `OMMA.SF` `m16n8k64`, Metal unpack-to-NAX |
| `MXFP8` | `F8_E4M3` weight + `U8` UE8M0 scales (g32) | `1.03125` | Blackwell `QMMA.SF` `m16n8k32` / cuBLASLt `128x4` swizzle |
| `NVFP4` | `U8` weight + `F8_E4M3` scale (g16) + `F32` `weight_scale_2` | `0.5625` | Blackwell `OMMA.SF` (`M >= 16`) / W4A16 (`M <= 8`), B300 `tcgen05` |
| `Block-[128,128]` & `Per-Channel FP8` | `F8_E4M3` weight + `weight_scale_inv` or `weight_scale` | `~1.0002` | Vectorized `L1::no_allocate` FP8 GEMV + fused `Gate+Up+Act` (CUDA & Metal) + `cuBLASLt` prefill |
| `GGUF` (11 native types) | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | `0.33–1.06` | Native Metal & CUDA GEMV + fused `Q4_K`/`Q6_K`/`IQ4_NL`/`Q4_0`/`Q8_0` `Gate+Up+Act` |
| `EXL3` (`MUL1` Trellis) | `.trellis` + `.suh` / `.svh` | `bits/8 + 1/128` | Zero-`I2F` `MUL1` `dp4a` decode + 3-term split-INT8 `igemm_had` |
| `GPTQ-Int4` / `AWQ-Int4` | `.qweight` + `.qzeros` + `.scales` | `bits/8 + 3/gs` | Load-time repack into row-major 128-bit coalesced `Affine 4-bit` (`dot_affine_4b_u4` + `qmv_fast_4r`) |
| `Compressed-Tensors W8A16` | `.weight_packed` (`I32`) + `.weight_scale` | `~1.001` | Zero-repack symmetric `INT8` load (`bias = -128 * scale`) into 128-bit `Affine 8-bit` |

## Zero-Copy Safetensors Alignment Audit

Mixed `BF16`/`U32` safetensors writers frequently place `U32` packed weight tensors at file offsets congruent to `2 (mod 4)`, forcing unified-memory Metal/CUDA runtimes to allocate duplicate resident copies in RAM. `pkg/formats/safetensors.blood` tracks `unaligned_u32_count` on every parsed header so bundles can be verified and re-aligned before serving.

## Supported Architecture Families (`pkg/core/config.blood`)

- **`DecoderGqa`:** Llama (`llama3` wavelength RoPE), Qwen2/2.5/3/3-MoE, Microsoft Phi-3 / Phi-4-mini (`phi3` fused `qkv_proj`/`gate_up_proj` + `75%` partial RoPE + `LongRoPE` `mscale`), IBM Granite 3.x (`granite` `embedding_multiplier`, `attention_multiplier`, `residual_multiplier`, `logits_scaling`), AllenAI OLMoE (`olmoe` full-row `qk_norm` + 64E top-8 Sparse MoE), Mistral, SmolLM2, MiniCPM, Nanbeige, Raptor (`spark2_5`), Muse-Glimmer.
- **`DeepSeekMla`:** DeepSeek-V2/V3/V4/V4.1, Ergo (MLA + DSA sparse attention + mHC + Engram + native Vision).
- **`HybridGdn`:** Qwen3.5 / Qwen3.5-MoE / Qwen3-Next / Qwen4 (Gated DeltaNet + gated/QSA sparse attention + mHC + PLE).
- **`HybridKda`:** Ling-3.2/3.3, Kimi-K3.1 (Kimi Delta Attention + CSA/MLA + 256E MoE + Vision).
- **`HybridMamba2`:** Nemotron-H, Jamba, GraniteHybrid (Mamba-2 SSM + attention + MoE).
- **`GemmaHybrid`:** Gemma-2/3/3n/4 (sliding-window + global + KV sharing + logit softcap + PLE).
- **`LoopSparse`:** GLM-5.4, Inkling-2 (looped layers + Dual-Bank SWA + DSA IndexShare).
- **`HybridLatentMoe`:** Hy4 / Hy4.1-Flash (Super-iHC + DSA + SWA-512 + 512E LatentMoE + Engram + 3D M-RoPE Vision).
- **`LfmHybrid`:** LiquidAI LFM2 / LFM2-MoE (`lfm2_moe` 24L ShortConv + GQA + `num_dense_layers` + 32E top-4 Sigmoid+Bias 3D `switch_mlp` Sparse MoE with mixed-bit quantized routers) / LFM3.
