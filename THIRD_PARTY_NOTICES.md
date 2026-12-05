# Third-Party Notices

This repository incorporates adapted CUDA sources from the following third-party project:

## Quartet II (`IST-DASLab/Quartet-II`)

- **Repository**: https://github.com/IST-DASLab/Quartet-II
- **Commit**: `5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d`
- **License**: Apache License 2.0 (see `morse_nvfp4/csrc/quartet2/LICENSE` and `morse_nvfp4/csrc/quartet2_backward/LICENSE`)
- **Affected directories**:
  - `morse_nvfp4/csrc/quartet2/` — adapted Quartet II forward Four Over Six and backward MS-EDEN CUDA kernels (`provenance.json` records upstream SHA-256 digests and modifications: explicit CUDA stream propagation, extracted scale-conversion launcher, pointer-only pybind11 binding, and BF16 conversion macro compatibility).
  - `morse_nvfp4/csrc/quartet2_backward/` — derived from `rht128_requant.cu` to implement the Mosaic gradient-only MS-EDEN / Four Over Six saved-operand requantization kernel (`provenance.json` documents the exact derivation).
