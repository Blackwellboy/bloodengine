# Weight Formats & Model Architecture Matrix

## Tensor-Driven Format Detection (`pkg/formats`)

BloodEngine never trusts a single top-level `quantization_config` field to describe an entire model. Frontier checkpoints routinely mix quantization formats per projection (for example: `MXFP8` attention, `JANGT` gate/up experts, `JANGH 2-bit` down experts, `Affine 6-bit` LM head, and `BF16` norms).

Every projection is resolved independently from its tensor names, companion tensors, and dtypes:

| Format | Tensor Signature | Effective Bytes / Param | Target Kernels |
|---|---|---:|---|
| `BF16` / `F16` / `F32` | `.weight` only | `2.0` / `2.0` / `4.0` | Metal 3/4 NAX, CUDA HMMA, GB10 lossless `BF12` (`M <= 8`) |
| `Affine` (`2..8`-bit) & `JANG` Mixed | `.weight` + `.scales` + `.biases` | `bits/8 + 4/gs` | `qmv_fast`, lazy BF16 scale NAX, CUDA `IMMA`/`DP4A` |
| `JANGH` (Hadamard-32 Cubic) | `.weight` + `.qbits` + `.qscales` | `bits/8 + 2/32` | Fused H32 decode/verify, NAX & Blackwell `BM=16` TC |
| `JANGT` (Hadamard-128 Trellis) | `.trellis` + `.scales` | `bits/8 + 2/128` | Coalesced 128B sector decode, `H128`-aligned TP4/EP4 |
| `JANGHT` Hybrid | Mixed `JANGT` + `JANGH` + `MXFP8` | `~0.20–0.40` | Unified mixed-layer MoE + MXFP8 dense trunk |
| `JANGTQ` / `MXTQ` | Microblock turbo-quant tensors | `bits/8 + 2/32` | 2-stage SMEM FWHT + sorted MoE TC |
| `Bonsai` (`1.75b` / `2b`) | Hadamard-1024 affine / ternary | `~0.23–0.27` | Metal 4 `uint8 x uint2b` NAX, CUDA `BM=16` TC |
| `MXFP4` | `U8` weight + `U8` UE8M0 scales (g32) | `0.53125` | Blackwell `OMMA.SF` `m16n8k64`, Metal unpack-to-NAX |
| `MXFP8` | `F8_E4M3` weight + `U8` UE8M0 scales (g32) | `1.03125` | Blackwell `QMMA.SF` `m16n8k32` / cuBLASLt `128x4` swizzle |
| `NVFP4` | `U8` weight + `F8_E4M3` scale (g16) + `F32` `weight_scale_2` | `0.5625` | Blackwell `OMMA.SF` (`M >= 16`) / W4A16 (`M <= 8`), B300 `tcgen05` |
| `Block-[128,128] FP8` | `F8_E4M3` weight + `weight_scale_inv` | `~1.0002` | FP8 `m16n8k32` TC & Metal FP8 unpack |
| `GGUF` (`Q4_K`/`Q6_K`/`Q8_0`/`IQ4_*`) | GGUF v2/v3 binary container | `0.56–1.06` | Native Metal & CUDA `mmvq_tc16` / `mmq` |
| `EXL3` (`MUL1` Trellis) | `.trellis` + `.suh` / `.svh` | `bits/8 + 1/128` | Zero-`I2F` `MUL1` `dp4a` decode + 3-term split-INT8 `igemm_had` |
| `GPTQ` / `AWQ` / `BitNet` / `W8A8` | `.qweight` (+ `.qzeros`, `.scales`) | `bits/8 + 3/gs` | Packed 128-bit `uint4` loads |

## Zero-Copy Safetensors Alignment Audit

Mixed `BF16`/`U32` safetensors writers frequently place `U32` packed weight tensors at file offsets congruent to `2 (mod 4)`, forcing unified-memory Metal/CUDA runtimes to allocate duplicate resident copies in RAM. `pkg/formats/safetensors.blood` tracks `unaligned_u32_count` on every parsed header so bundles can be verified and re-aligned before serving.

## Supported Architecture Families (`pkg/core/config.blood`)

- **`DecoderGqa`:** Llama, Qwen2/3/3-MoE, Mistral, MiniCPM, Nanbeige, Raptor (`spark2_5`), Muse-Glimmer.
- **`DeepSeekMla`:** DeepSeek-V2/V3/V4/V4.1, Ergo (MLA + DSA sparse attention + mHC + Engram + native Vision).
- **`HybridGdn`:** Qwen3.5 / Qwen3.5-MoE / Qwen3-Next / Qwen4 (Gated DeltaNet + gated/QSA sparse attention + mHC + PLE).
- **`HybridKda`:** Ling-3.2/3.3, Kimi-K3.1 (Kimi Delta Attention + CSA/MLA + 256E MoE + Vision).
- **`HybridMamba2`:** Nemotron-H, Jamba, GraniteHybrid (Mamba-2 SSM + attention + MoE).
- **`GemmaHybrid`:** Gemma-2/3/3n/4 (sliding-window + global + KV sharing + logit softcap + PLE).
- **`LoopSparse`:** GLM-5.4, Inkling-2 (looped layers + Dual-Bank SWA + DSA IndexShare).
- **`HybridLatentMoe`:** Hy4 / Hy4.1-Flash (Super-iHC + DSA + SWA-512 + 512E LatentMoE + Engram + 3D M-RoPE Vision).
- **`LfmHybrid`:** LFM2 / LFM2-MoE / LFM3 (short causal conv + attention + MoE).
