# texture matters: SOTA scan and repo proposal (Dec 2026)

## 1. Landscape: image → PBR

| Tier | Approach | Examples | Notes |
|---|---|---|---|
| Classic / procedural | Image filters (high-pass, Sobel, frequency split) | Materialize (GPL), GenPBR (browser), NormalMap-Online | Fast and runs anywhere. Height is "fake", no real albedo de-lighting |
| Depth-based | Monocular depth → height → normals | Depth Anything V2/V3, Distill-Any-Depth, FlashDepth (2K streaming) | Good height/normal. Runs in the browser (transformers.js + WebGPU) and in real time in TouchDesigner |
| Intrinsic decomposition | Diffusion prior → albedo / roughness / metallic | Marigold-IID-Appearance v1.1 (OpenRAIL++), Marigold-IID-Lighting, RGB↔X (Adobe) | Real de-lighting. Built on SD2, so GPU only |
| Dedicated material estimators | Diffusion model trained on SVBRDF data | **Ubisoft CHORD** (SIGGRAPH Asia 2025, ComfyUI nodes, research-only licence), MatE (CVPR 2026), PBRSense, ReMeDi | Current SOTA quality. Watch the licences |
| Text/image → tileable material | Generation with seamless constraints | CHORD stage 1, TileGen, DreamPBR, Comfy PatinaMaterialNode | |

### Seamless / tiling
- UNet models (SD1.5/SDXL): circular-padding Conv2d patch (spinagon/ComfyUI-seamless-tiling).
- DiT models (Flux, Qwen, Wan): latent rolling during sampling plus a circular VAE decode (ComfyUI-Universal-Seamless-Tiles). Padding tricks don't work on these.
- Research: Tiled Diffusion (arXiv 2412.15185) for cross-tile and rotated tiling.

### Realtime
- Browser: Depth Anything V2-small or Distill-Any-Depth ONNX on WebGPU at roughly interactive rates. Height→normal in a shader is trivial.
- TouchDesigner: Depth Anything TOP plugin (TensorRT), SSDR (Screen Space Depth Render), PBR MAT with an OpenGL (Y+) normal convention.
- Video: FlashDepth (2K at 24fps), DA3-Streaming.

## 2. Proposed repo structure: `texture-matters`

```
texture-matters/
├─ comfyui/        # cleaned VR-Terroir workflow (photo mix → seamless → PBR)
│   ├─ workflows/  #   mix_photos_to_seamless.json, seamless_to_pbr_chord.json, _marigold.json
│   └─ nodes/      #   optional small helper nodes (pack ORM, normal flip GL/DX, tile preview)
├─ web/            # zero-install browser app: drop image → seamless + depth → normal/AO/rough → three.js preview → zip export
├─ touchdesigner/  # .tox: webcam/TOP → depth → normal/rough → PBR MAT, live
├─ python/         # CLI: `tm pbr photo.jpg --backend chord|marigold|classic --tile`
├─ bench/          # small eval set + side-by-side renders across backends
└─ docs/           # map conventions (GL vs DX, ORM packing, sRGB vs linear), licence table
```

### Differentiators
1. **Multi-photo mixing → one seamless material** (the VR-Terroir pipeline). Most tools go from one image to one material.
2. **One pipeline, three runtimes:** offline quality (ComfyUI), zero-install (browser), live (TouchDesigner).
3. **Backend-agnostic** with a clear licence table. CHORD is research-only, Marigold is OpenRAIL, and the classic backend is MIT-clean.
4. **Export presets:** glTF / Unreal (ORM, DX normal) / Unity (mask map) / Blender / TD.

### MVP order
1. Port the LIN ComfyUI workflow into `comfyui/workflows` and strip local paths. Swap in CHORD and Marigold as alternative PBR stages.
2. Build `web/` with the classic + Depth Anything backends (good demo, runs on GitHub Pages).
3. Add the `touchdesigner/` .tox.
4. Add the bench and docs.

## 3. Addendum: 3D-as-code targets (Dec 2026)

[sand3d](https://github.com/Sandflow-ai/sand3d) (Sandflow, Apache-2.0) writes objects as short Python programs over `bpy`, with 100K-object and 10K organic datasets on Hugging Face and the open-weights Dust 9B model that writes them. Its materials are flat presets with no image textures, so texture-matters supplies the maps: `texture_matters.blender.apply_pbr` adds world-space box UVs and a tagged Principled BSDF that survives sand3d's export. See [docs/sand3d.md](docs/sand3d.md).

