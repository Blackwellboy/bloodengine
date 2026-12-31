# Weight Formats & Model Architecture Matrix

## Tensor-Driven Format Detection (`pkg/formats`)

BloodEngine never trusts a single top-level `quantization_config` field to describe an entire model. Frontier checkpoints routinely mix quantization formats per projection (for example: `MXFP8` attention, `JANGT` gate/up experts, `JANGH 2-bit` down experts, `Affine 6-bit` LM head, and `BF16` norms).

Every projection is resolved independently from its tensor names, companion tensors, and dtypes:

| Format | Tensor Signature | Effective Bytes / Param | Target Kernels |
|---|---|---:|---|
| `BF16` / `F16` / `F32` | `.weight` only | `2.0` / `2.0` / `4.0` | Metal 3/4 NAX, CUDA HMMA, GB10 lossless `BF12` (`M <= 8`) |
| `Affine` (`2..8`-bit), `mlx-community` & `JANG` Mixed | `.weight` + `.scales` + `.biases` (`BF16`/`F16`/`F32`, 2D & 3D `switch_mlp`) | `bits/8 + 4/gs` | Branchless `2/3/4/5/6/8-bit` `qmv_fast` (Metal & CUDA!), fused `Gate+Up+Act`, GPU-resident 3D Sparse MoE |
| `JANGH` / `JANGH2` (`OddCubicV2` H32) | `.weight` + `.qbits`/`.qscales` or `.tq2_packed` + `.tq2_scales` (`2/3/4/6/8`-bit, 2D & 3D MoE) | `bits/8 + 2/32` | Pre-transformed `FWHT-32` (`k_eng_fwht32_rows`) + 128B-coalesced `L1::no_allocate` GEMV & 3D MoE |
| `JANGT` v1 (Hadamard-128 Trellis + Outliers) | `.jt_packed` + `.jt_scale` + `.jt_su` + `.jt_ocol` + `.jt_wout` (+ `.jt_cs`, `1.0..3.0`-bit, 2D & 3D MoE) | `bits/8 + 2/128` | 12-bit state trellis + `FWHT-128` + original-basis `F16` outlier columns (`err < 2.5e-7` vs FP64) |
| `JANGHT` Hybrid (`1.4 / 2.3 / 2.4 / 3.0`) | Per-tensor mixed `JANGT` + `JANGH` + `MXFP8` + `Affine` + `Dense` | `~0.20–0.40` | Unified mixed-layer MoE + 4-stream `mHC` + dual-mode `PLE` (`Qwen4-35B-A3B-JANGHT2.3` `8.99 GB` resident **`45.0 tok/s`**) |
| `JANGTQ` / `MXTQ` | Microblock turbo-quant tensors | `bits/8 + 2/32` | 2-stage SMEM FWHT + sorted MoE TC |
| `Bonsai` / `Prism Hadamard` (`1.75b` / `2b`) | `.weight` (`U32`) + `.scales`/`.biases` + `.signs` + `hadamard.json` (`FWHT-512/1024`) | `~0.23–0.27` | `k_eng_prism_fwht_rows` / `be_m_prism_fwht_rows` (`FWHT-512` + `.signs`) + 2-bit `qmv_fast` (`109.8` CUDA / `111.9` Metal `tok/s`) |
| `MXFP4` (Compressed-Tensors & MLX) | `.weight_packed` (`U8`) + `.weight_scale` (`U8` UE8M0 g32) or MLX `.weight` (`U32`) + `.scales` (`U8` g32) | `0.53125` | `k_eng_qmv_fp4_micro_4r` / `be_m_qmv_fp4_micro_4r` + fused `Gate+Up+Act` & Blackwell `OMMA.SF` (`177.4` CUDA / `297.5` Metal `tok/s`) |
| `MXFP8` | `F8_E4M3` weight + `U8` UE8M0 scales (g32) | `1.03125` | Blackwell `QMMA.SF` `m16n8k32` / cuBLASLt `128x4` swizzle |
| `NVFP4` (Compressed-Tensors & MLX) | `.weight_packed` (`U8`) + `.weight_scale` (`F8_E4M3` g16) + `.weight_global_scale`/`.weight_scale_2` or MLX `.weight` (`U32`) + `.scales` (`F8_E4M3`/`U8` g16) | `0.5625` | `k_eng_qmv_fp4_micro_4r` / `be_m_qmv_fp4_micro_4r` + fused `Gate+Up+Act`, Blackwell `OMMA.SF`, B300 `tcgen05` (`172.1` CUDA / `267.8` Metal `tok/s`) |
| `bitsandbytes NF4 / FP4` | `.weight` (`U8` `[N*K/2, 1]`) + `.weight.absmax` + `.weight.quant_map` (+ optional `.nested_absmax`/`.nested_quant_map`) | `~0.516` | `k_eng_qmv_nf4_4r` / `be_m_qmv_nf4_4r` + fused `Gate+Up+Act` (`323.3` CUDA / `306.3` Metal `tok/s`) |
| `TorchAO _weight_qdata` (`INT8` / `FP8`) | `._weight_qdata` (`I8` or `F8_E4M3`) + `._weight_scale` (`BF16`/`F32`) | `~1.001` | Native `INT8`/`FP8` LLM & `FLUX.2`/`Wan 2.1` DiT execution (`50.06 dB` PSNR vs `MFLUX-Q8`) |
| `Block-[128,128]` & `Per-Channel FP8` | `F8_E4M3` weight + `weight_scale_inv` or `weight_scale` | `~1.0002` | Vectorized `L1::no_allocate` FP8 GEMV + fused `Gate+Up+Act` (CUDA & Metal) + `cuBLASLt` prefill |
| `GGUF` (all 31 native weight types + `UD-*` Dynamic 2.0) | `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K..Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0` | `0.14–2.00` | Native compressed-VRAM Metal & CUDA GEMV (33 KiB GPU-resident `BeIqGrids` — zero BF16 expansion!) |
| `EXL3` (`3INST` / `MCG` / `MUL1` `H128` Trellis, integer & half-integer `1.0..8.0 bpw`) | `.trellis` (`I16`) + `.suh`/`.su` + `.svh`/`.sv` + `.mcg`/`.mul1` (`2.75bpw_H5`, `3.5bpw`, `4.0bpw`, `4.5bpw` mixed) | `bits/8 + 1/128` | Multi-threaded 7-stage `FWHT-128` trellis decode into `BF16` or **`Lossless BF12`** (`225.0` CUDA / `278.3` Metal `tok/s`, bit-exact!) |
| `GPTQ-Int4` / `AWQ-Int4` | `.qweight` + `.qzeros` + `.scales` | `bits/8 + 3/gs` | Load-time repack into row-major 128-bit coalesced `Affine 4-bit` (`dot_affine_4b_u4` + `qmv_fast_4r`) |
| `Compressed-Tensors` Multi-Group (`W8A16` / `W8A8` / `FP8` / `NVFP4`) | `config_groups` + `ignore` lists (`.weight_packed` `I32` or `.weight` `I8`/`F8_E4M3` + `.weight_scale`) | `~1.001` | Per-tensor multi-group resolution + symmetric `INT8` load (`Llama-3.2-1B-w8a8` `137.4` CUDA / `251.4` Metal `tok/s`) |

## Zero-Copy Safetensors Alignment Audit

Mixed `BF16`/`U32` safetensors writers frequently place `U32` packed weight tensors at file offsets congruent to `2 (mod 4)`, forcing unified-memory Metal/CUDA runtimes to allocate duplicate resident copies in RAM. `pkg/formats/safetensors.blood` tracks `unaligned_u32_count` on every parsed header so bundles can be verified and re-aligned before serving.

## Supported Architecture Families (`pkg/core/config.blood`)

- **`DecoderGqa` (including `num_loops` Looped GQA):** Llama (`llama3` wavelength RoPE), Qwen2/2.5/3/3-MoE, Nanbeige (`Nanbeige4.2-3B` `num_loops=2` 44-pass looped GQA + `Nanbeige4.3-33B-JANG_4D` `41.4 tok/s` `1.82×` 0-ULP SpecDec), Microsoft Phi-3 / Phi-4-mini (`phi3` fused `qkv_proj`/`gate_up_proj` + `75%` partial RoPE + `LongRoPE` `mscale`), IBM Granite 3.x (`granite` 4-multiplier scaling), AllenAI OLMoE (`olmoe` full-row `qk_norm` + 64E top-8 Sparse MoE), Mistral, SmolLM2, MiniCPM, Raptor (`spark2_5`), Muse-Glimmer.
- **`DeepSeekMla`:** DeepSeek-V2/V3/V4/V4.1 (`kv_a_proj_with_mqa` + `kv_a_layernorm` + `kv_b_proj` + decoupled `qk_nope_head_dim=128` / `qk_rope_head_dim=64` `YaRN` `mscale_all_dim` RoPE + `64E top-6` routed MoE + `n_shared_experts` + `routed_scaling_factor`, live-verified on `DeepSeek-V2-Lite` at `112.1` CUDA / `139.7` Metal `tok/s`), Ergo.
- **`HybridGdn`:** Qwen3.5 / Qwen3.5-MoE / Qwen3-Next / Qwen4 (`qwen4_moe_text` 4-stream bottleneck `mHC` + Parallel Chunked `WY-32`/`WY-16` cold-prefill `GDN` with `SiLU` or `sigmoid` output gate + `QSA` sparse attention + 128-shard N-gram `PLE` `F_NOCACHE` SSD vs `--ple-vram` + `256E` 3D `JANGT`/`JANGH`/`Affine` MoE + `Prism Hadamard Bonsai 2-bit`).
- **`Omnimodal Diffusion, 3D Video DiT & FastConformer-TDT Speech ASR (`native/cuda/spark/` & `native/metal/`):**
  - **`FLUX.2-Klein-4B` (`txt2img` & `edit`):** 27L Qwen3 Text Encoder (`[9, 18, 27]` taps -> `[L_txt, 7680]`) + 5 Double / 20 Single Parallel MMDiT blocks (4D RoPE `axes=(32,32,32,32)`, `T=10` reference image conditioning) + `AutoencoderKLFlux2` 2D VAE Encoder & Decoder across `MFLUX-Q4`, `MFLUX-Q8`, `FP8 E4M3`, and `TorchAO INT8`.
  - **`Wan 2.1 T2V 1.3B` (`txt2vid`):** 24L `UMT5-XXL` `FP8` Text Encoder + 30-block `WanTransformer3DModel` (3D RoPE `axes=(44,42,42)`) + `WanVAE3D` 3D Causal Video VAE (`OITWH` causal 3D convs + frame-0-preserving `upsample3d`) across `Native BF16`, `Native FP8 E4M3`, `Symmetric INT8 W8A16`, and `MFLUX-Q4`.
  - **`Parakeet-TDT 0.6B v3` (`spark_audio.cu` & `metal_audio.mm`):** 16 kHz centered Hann STFT + 128-bin Slaney Mel filterbank + 8× depthwise-separable Conv2D subsampling + 24L `FastConformer` (`RelPosMHA` + 8-frame register-tiled `float4` linear + fused depthwise Conv1D/BatchNorm/SiLU) + 2L LSTM Token-and-Duration Transducer greedy decoder (`65.9×` RTFx Metal / `39.0×` RTFx CUDA, 40/40 bit-exact token parity).
- **`HybridKda`:** Ling-3.2/3.3, Kimi-K3.1 (Kimi Delta Attention + CSA/MLA + 256E MoE + Vision).
- **`HybridMamba2`:** Nemotron-H, Jamba, GraniteHybrid (Mamba-2 SSM + attention + MoE).
- **`GemmaHybrid`:** Gemma-2/3/3n/4 (sliding-window + global + KV sharing + logit softcap + PLE).
- **`LoopSparse`:** GLM-5.4, Inkling-2 (looped layers + Dual-Bank SWA + DSA IndexShare).
- **`HybridLatentMoe`:** Hy4 / Hy4.1-Flash (Super-iHC + DSA + SWA-512 + 512E LatentMoE + Engram + 3D M-RoPE Vision).
- **`LfmHybrid`:** LiquidAI LFM2 / LFM2-MoE (`lfm2_moe` 24L ShortConv + GQA + `num_dense_layers` + 32E top-4 Sigmoid+Bias 3D `switch_mlp` Sparse MoE with mixed-bit quantized routers) / LFM3.
