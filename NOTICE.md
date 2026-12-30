# Third-Party Notices & Upstream Attributions

BloodEngine is licensed under the MIT License (Copyright (c) 2026 Jinho Jang / jjang-ai).

## Upstream Interoperability & Format Compatibility

- **MLX C (`ml-explore/mlx-c`)** — MIT License, Copyright (c) 2023-2026 Apple Inc.
  Optional runtime `dlopen` interoperability bridge in `pkg/metal/native/mlxc_bridge.c`
  references the public C ABI symbol names from `ml-explore/mlx-c`. No MLX C binaries
  are bundled; `libmlxc` is loaded dynamically only if installed by the user.

- **JANGHT-CUDA (`jjang-ai/janght-cuda`)** — MIT License, Copyright (c) 2026 Eric / jjang-ai.
  Quantization format specifications (JANGT v1 12-bit trellis lattice constants, JANGH v2
  OddCubicV2 Hadamard-32 coefficients, H128-aligned `TP=4` sharding, and Blackwell C ABI
  patterns) share authorship with `jjang-ai/janght-cuda`.

- **Blood Language (`anomalyco/blood`)** — BloodEngine is built on the Blood compiler and
  standard library (`v0.0.28+`).
