# NeDO Blender Suite

**Experimental neural physics integration for Blender 5.3 · v0.6.0**

An independent, early-stage open-source project exploring how the Neural Deformable Optimizer (NeDO) can support interactive physics workflows inside Blender. Developed with AI-assisted coding and intended to grow into an accessible, unified simulation toolkit.

![Interactive CUDA cloth preview](docs/images/cuda-live.webp)

## Current prototype

- Live simulation controls, interactive grabbing and dragging, and cloth presets.
- Editable physics node graphs and coupled-world configuration.
- NumPy CPU and optional PyTorch CUDA backend implementations.
- Experimental rigid, deformable, fracture and MPM backend code.
- Simulation caching and baking workflows.

These are prototype capabilities, not guarantees of production readiness or numerical accuracy. The screenshots show development sessions on an RTX 3070 Ti; displayed frame rates are not controlled benchmarks.

![Physics node graph](docs/images/physics-nodes.webp)

![Live mesh manipulation](docs/images/drag-mesh.webp)

![CPU cloth preview](docs/images/live-drag.webp)

## Installation and development status

This source snapshot targets Blender 5.3 on Linux. The original development archive includes a converted neural checkpoint (`model.npz`), which is intentionally omitted from this public-source candidate until its redistribution rights are verified. Consequently, neural inference is not guaranteed to run from this snapshot alone. Developers who already have an authorized compatible checkpoint can place it in `nedo_suite/model.npz`. Do not substitute arbitrary checkpoints. CUDA execution additionally requires a compatible PyTorch/CUDA environment.

After obtaining the required dependencies and authorized weights, package the contents of `nedo_suite/` as a Blender extension ZIP and use Blender's Preferences > Get Extensions > Install from Disk. Installation and runtime behavior have not been independently validated for this repository snapshot.

## Roadmap

See [ROADMAP.md](ROADMAP.md). Contributions and reproducible bug reports are welcome.

## Attribution and licensing

This is an independent integration, not an official Blender or NeDO release. Original NeDO research: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen. See the [upstream project](https://github.com/zhojyu/nedo), [NOTICE](NOTICE.txt) and [upstream Apache 2.0 license](nedo_suite/NeDO-Apache-2.0.txt). The Blender extension manifest declares GPL-3.0-or-later for the integration; upstream components retain their applicable notices and terms. Verify all third-party redistribution rights before publishing.
