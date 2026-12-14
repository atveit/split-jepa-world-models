# split-jepa-world-models

**Split-JEPA World Models across Vision, Robotics, Neural Games, Text, and Code** — Exact SADL + Epps–Pulley SIGReg + Leak-Free 3-Mode INTACT Core + 250M 4-Step DiT Flow Shader + Pure-NumPy `picojepa.py` + Apple Silicon MLX Interactive Client.

<p align="center">
  <img src="artifacts/split_jepa_2tier_architecture.jpg" alt="Split-JEPA 2-Tier Architecture: Compact JEPA Core (~26M–52M) connected across a 30–60 KiB/s Latent State Pipe and γ=0.05 Damped Gradient Valve to Swappable Boundary Heads for Video, Robotics, Text & Code" width="900" />
</p>

---

## Attribution & Provenance

This repository is an **independent, open-source empirical exploration** sparked by the published work of:

- **Junhan Sun (`zju3dv`) & collaborators:** **INTACT** ([`arXiv:2607.26056`](https://arxiv.org/abs/2607.26056), [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA)) and **SADL** ([`arXiv:2611.21596`](https://arxiv.org/abs/2611.21596), [`zju3dv/SADL`](https://github.com/zju3dv/SADL)) — along with Junhan Sun's December 2026 teaser on split world-model architectures.
- **Randall Balestriero, Yann LeCun & collaborators:** **LeJEPA / Epps–Pulley SIGReg** ([`arXiv:2511.08544`](https://arxiv.org/abs/2511.08544)), **LeWM** ([`arXiv:2603.19312`](https://arxiv.org/abs/2603.19312)), and **Platonic JEPA** (*Proving and Improving the Platonic Representation Hypothesis with JEPAs*, [`arXiv:2610.39302`](https://arxiv.org/abs/2610.39302)).

To be completely clear: **we have no insider knowledge of what Junhan Sun, Randall Balestriero, Yann LeCun, or their collaborators will actually release or publish next.** Every architecture variant, leak-proof benchmark, GPU ablation, and negative result in this repo is our own independent implementation and falsification harness built from first principles to test what actually works (and what breaks) when splitting world models into a compact semantic JEPA core and a fast neural shader — and when pushing JEPA-style ideas into text and code.

## Methodology & Compute

- **Initial literature & X/Twitter discovery:** **Grok on `x.com`**
- **Engineering, ablations & experimentation:** **Gemini 4 Neon + Antigravity**
- **Editorial architecture figures:** **Gemini Nano Banana Pro 3**
- **Cloud GPU compute:** **`runpod.io`** (NVIDIA RTX 5090, H100 PCIe & H100 80GB HBM3, and 4× NVIDIA B300)
- **Local Apple Silicon inference:** **Apple M2 Max (MLX)** (`pip install mlx diffusers "huggingface-hub>=1.5.0,<2.0"`)

---

## Empirical Summary (Verified GPU & Local Results)

Every number below is backed by a saved JSON report and figure under [`artifacts/`](artifacts/). Both positive wins and honest negative results are reported as measured.

| Claim / Track | Benchmark & Hardware | Key Verified Result | Report |
|---|---|---|---|
| **Option A: 0-Leak Permanence** | Sealed 360° PyBullet Drawer-Orbit (`max_pixel_diff = 0`, 303.9M Split-JEPA, `γ = 0.05`, RTX 5090) | **100.0%** 60-step out-of-view 4-class identity (`R² = 0.9985`, `1.00 cm` RMSE); Reopen **43.05 dB** PSNR; **`z_t` ON 81.9% vs OFF 23.6%** (chance 25%); Counterfactual `z_t` swap **87.5%** target match (**94.4%** flip) | [`optionA_report.json`](artifacts/optionA/optionA_report.json) |
| **Collapse Audit** | 4-way regularizer audit (`Vanilla MSE`, `EMA-JEPA`, `SIGReg+BN`, `Exact SADL`, RTX 5090) | Vanilla MSE & EMA-JEPA: **100%** collapse (`eRank` 6.4 / 1.8); SIGReg+BN & Exact SADL: **0%** collapse; Exact SADL leads probe `R²` (**0.7677** vs `0.6598`) and 4-class (**80.8%**) | [`sprint30_report.json`](artifacts/sprint30/sprint30_report.json) |
| **Claim 1: Scaling & Queue-SADL** | Real Minecraft VPT (`18M → 315M` v1 + Queue-SADL Hybrid v2, NVIDIA B300) | v1 power-law error scaling (`slope = -0.0437`, `R² = 0.9487`, cos8 `0.798 → 0.880`); v2 Queue-SADL lifts 50M `eRank` **3.7×** (`12.85 → 47.86`, cos8 `0.882`); 168M reaches **0.998** cos8 and **0.468** mean spatial `R²` (`cum_fwd 0.985`, `cum_lat 0.811`) | [`claim1_report.json`](artifacts/claim1_scaling/claim1_report.json), [`claim1_v2_report.json`](artifacts/claim1_v2/claim1_v2_report.json) |
| **Claim 2: Multimodal Grounding** | Real CALVIN `ABC → D` (900 episodes, Masked InfoNCE v2, NVIDIA B300) | Joint vision+language lifts **vision-only** 34-class skill affordance **+19.2 pp** (`35.0% → 54.2%`, vs `40.0%` shuffled-text null) and hits **64.2%** cross-modal skill Recall@5 (`12.5%` null) | [`claim2_v2_report.json`](artifacts/claim2_v2/claim2_v2_report.json) |
| **Claim 4: Zero-Search Control** | Real CALVIN `ABC → D` (`1-Pass INTACT` vs `30×128 CEM`, NVIDIA B300) | **3,279 Hz** (`0.305 ms`) vs **59.0 Hz** (`16.96 ms`) — **55.6× faster** — with **165× lower** visual-goal action MSE (`0.0203` vs `3.3527`) and **167× lower** language-goal MSE (`0.0212` vs `3.5299`) | [`claim2_4_report.json`](artifacts/claim2_4_calvin/claim2_4_report.json) |
| **Claim 3A: Neural Minecraft** | 303.9M Split-JEPA (`52.4M` Core + `251.5M` 4-step DiT) on 38.4k real VPT frames (B300 + Apple Silicon MLX) | **231.7 fps** (`4.315 ms/frame`) B=1 CUDA-Graph Core+Shader (**2.24×** eager); `eRank = 150.7`; 60-frame rollout **`z_t` ON 14.95 dB vs OFF 13.36 dB (+1.59 dB)**; full native Apple Silicon MLX web client | [`minecraft_v2_report.json`](artifacts/minecraft_v2/minecraft_v2_report.json) |
| **Claim 3B: Text-JEPA Showdown** | 11 ~26M models on TinyStories + 4-step symbolic state tracking (NVIDIA H100 PCIe) | `v6_RecurrentDepth_16L_JEPA`: best prose (**0.740 bpb** vs AR `0.757`) & **79.3%** symbolic exact match (**2.78× AR** `28.5%`); `v9` / `v11` parallel-4 decoders hit **259k / 253k tok/s** (**2.73× / 2.68× AR**); pure block-diffusion variants lag on exact symbolic state (`0%–11%`) | [`claim3b_v101112_report.json`](artifacts/claim3b_v101112/claim3b_v101112_report.json) |
| **Claim 5A-1 (v1): SVG Visual-Diff** | 12k SVG code transitions, DC-AE latents (NVIDIA H100) | Forward latent renderer: **99.6%** state R@1, **89.8%** 1-attr hard-neg acc, **41.8× faster** than PIL (`0.0039 ms` vs `0.164 ms`); exposes 1-vector spatial pooling bottleneck on coordinate synthesis (AR `17.6%` exact / `23.62 dB` vs v1 JEPA `2.3%` / `18.39 dB`) | [`claim5a_svg_report.json`](artifacts/claim5a_svg/claim5a_svg_report.json) |
| **Claim 5A-1 (v2): SVG Spatial-64** | 64-token spatial grid fix (`scripts/claim5a_svg_v2_spatial64.py`, NVIDIA H100 HBM3) | 64-token spatial patch grid unlocks coordinate synthesis: Split-JEPA 1-shot **Exact `1.95% → 96.09%`** (**+94.14 pp** / **49.3×**), **PSNR `18.22 → 48.81 dB`** (**+30.59 dB**), **Mode 0 R@1 `99.22%`** (**35.4×** faster than PIL), alongside **AR v2 `98.05%` / `49.36 dB`** | [`claim5a_svg_v2_report.json`](artifacts/claim5a_svg_v2/claim5a_svg_v2_report.json) |
| **Claim 5A-2: Real WebSight** | `HuggingFaceM4/WebSight` real HTML+Tailwind screenshots (2k train / 400 unseen, H100) | Cross-modal grounding **31.5%** img→HTML R@5 (**25.2×** random) & **32.8%** HTML→img R@5; Split-JEPA Recurrent-Depth improves combined struct F1 **59.68% → 61.03% (+1.35 pts)**; batched Best-of-8 latent rerank in **0.43 ms/site** | [`claim5a_websight_report.json`](artifacts/claim5a_websight/claim5a_websight_report.json) |
| **Claim 5B: Executable Python** | 24k Python programs, sandboxed `exec()` `pass@1` bugfix + mental execution (H100) | `Adaptive_20L_to_8L_Par4_CodeJEPA`: **95.51%** sandboxed bugfix `pass@1` (**100%** syntax valid, edging AR `95.31%`) at **132.2k tok/s (3.38× AR)**; silent multi-step execution remains challenging at 26M (`6.6%–7.2%` vs AR `12.1%`) | [`claim5b_python_report.json`](artifacts/claim5b_python/claim5b_python_report.json) |

---

## Repository Layout

```text
split-jepa-world-models/
├── picojepa.py                 # ~100-LOC standalone pure-NumPy leak-free inference & .npz exporter
├── pyproject.toml              # Package metadata & dependencies
├── requirements.txt            # Pip requirements (with optional HF / Apple Silicon MLX notes)
├── src/split_jepa/
│   ├── sadl_sigreg.py          # Exact FP32 SADL (log-det CCA) + Epps-Pulley SIGReg + effective_rank
│   ├── encoders.py             # VisLatentEncoder, CompactTextEncoder, BatchNormProjector
│   ├── intact_core.py          # Leak-free 3-mode IsomorphicPredictor + 2-tier Persistent World RAM
│   ├── flow_shader.py          # 250M AdaLN-Zero DiT 4-step Rectified-Flow Neural Shader
│   └── envs/
│       ├── drawer_orbit.py     # PyBullet 360° Drawer-Orbit permanence environment (v1)
│       └── drawer_orbit_v2.py  # Ray-trace verified 0-bit pixel-leak sealed Drawer-Orbit (v2)
├── mlx_client/                 # Native Apple Silicon MLX 303.9M Neural Minecraft engine & web UI
│   ├── play_minecraft_mlx.py   # Zero-framework HTTP + HTML5 Canvas client (live z_t ON/OFF toggle)
│   ├── mlx_split_jepa.py       # Native MLX FP16 Core + 4-step DiT Flow Shader with mx.compile
│   ├── dcae_decoder.py         # DC-AE f32c32 MPS FP16 / CPU / mock RGB decoder
│   └── convert_pt_to_mlx.py    # PyTorch FP16 .pt -> MLX .safetensors converter
├── scripts/                    # Reproducible GPU experiment, benchmark, & CUPTI/CUDA profiling scripts
├── tests/                      # Unit, zero-leakage, pure-NumPy parity, & PyTorch-vs-MLX parity tests
└── artifacts/                  # Verified JSON benchmark reports & publication PNG figures
```

*(Large binary checkpoints `.pt`/`.safetensors`/`.npz` and raw `.mp4`/`.log` files are intentionally gitignored to keep the repository lightweight; all JSON metrics and PNG plots are checked in.)*

---

## Quickstart

### 1. Install & Verify All Local Tests (Including MLX Parity)

```bash
pip install -e .
# On Apple Silicon (optional, enables MLX parity tests & interactive client):
pip install mlx

python3 -m pytest -v
```

This runs 19 tests across:
- **Zero-leakage proofs** (`tests/test_no_leakage.py`): verifies Mode 0 forward dynamics has strictly zero gradient/information flow from future targets and learns genuine action dependence.
- **Exact SADL & Epps–Pulley SIGReg** (`tests/test_sadl_sigreg.py`): verifies FP32 numerical stability under BF16 autocast and collapse detection on BatchNorm nullspace perturbations.
- **Persistent RAM & Flow Shader** (`tests/test_persistent_ram.py`): end-to-end B=1 and batched forward pass verification.
- **Pure-NumPy `picojepa.py` parity** (`tests/test_picojepa_parity.py`): bit-accurate parity against PyTorch `IsomorphicPredictor`.
- **Apple Silicon MLX parity** (`tests/test_mlx_parity.py`): verifies every MLX module, Euler ODE sampler, weight converter, and `mx.compile` engine matches PyTorch.

### 2. Pure-NumPy Inference with `picojepa.py`

`picojepa.py` runs both **Mode 0 (forward dynamics)** and **Mode 1 (zero-search 1-pass intent-to-action control)** using only NumPy — zero PyTorch required at inference:

```python
import numpy as np
from split_jepa.intact_core import IsomorphicPredictor
from picojepa import export_predictor_npz, forward_dynamics_np, intent_to_action_np

pred = IsomorphicPredictor(d_model=512, action_dim=7, n_layer=6, n_head=8).eval()
params = export_predictor_npz(pred, "picojepa_core.npz")

s_t = np.random.randn(512).astype(np.float32)
a_t = np.random.randn(7).astype(np.float32)
s_next = forward_dynamics_np(s_t, a_t, params, n_layer=6, n_head=8)
a_opt  = intent_to_action_np(s_t, s_next - s_t, np.zeros(7, np.float32), params, n_layer=6, n_head=8)
```

### 3. Interactive Apple Silicon (MLX) Neural Minecraft Client

Launch immediately in zero-checkpoint `--demo` mode to try the exact 10-dim Minecraft VPT controls and live `z_t` Persistent Memory ON/OFF toggle in your browser (`http://127.0.0.1:8765`):

```bash
python3 mlx_client/play_minecraft_mlx.py --demo --open
```

To run the full **303.9M FP16 MLX Neural Minecraft** weights locally on Apple Silicon:
1. Train or regenerate the PyTorch FP16 checkpoints on GPU via `scripts/minecraft_speedrun_v2_b300.py` (writes `artifacts/minecraft_v2/minecraft_v2_50m_core_fp16.pt` and `minecraft_v2_250m_shader_fp16.pt`).
2. Convert to zero-copy MLX `.safetensors` (or let `play_minecraft_mlx.py` auto-convert on startup):
   ```bash
   python3 mlx_client/convert_pt_to_mlx.py \
     --core-ckpt artifacts/minecraft_v2/minecraft_v2_50m_core_fp16.pt \
     --shader-ckpt artifacts/minecraft_v2/minecraft_v2_250m_shader_fp16.pt \
     --out-dir artifacts/minecraft_v2/mlx
   python3 mlx_client/play_minecraft_mlx.py \
     --core-ckpt artifacts/minecraft_v2/minecraft_v2_50m_core_fp16.pt \
     --shader-ckpt artifacts/minecraft_v2/minecraft_v2_250m_shader_fp16.pt \
     --mlx-weights-dir artifacts/minecraft_v2/mlx \
     --open
   ```
See [`mlx_client/README.md`](mlx_client/README.md) for all flags, HUD telemetry, and keybindings.

---

## Companion 6-Post Series on `amund.blog`

This repository accompanies a 6-part deep-dive series on [amund.blog](https://amund.blog):

1. **Part 1 — Overview:** [Split-JEPA World Models Across Vision, Text, and Code](https://amund.blog/split-jepa-world-models-text-code/)
2. **Part 2 — Permanence & Scaling:** [Zero-Leak Object Permanence & Queue-SADL Scaling](https://amund.blog/split-jepa-object-permanence-queue-sadl-scaling/)
3. **Part 3 — Robotics & Control:** [Multimodal CALVIN Grounding & 3,279 Hz Zero-Search Control](https://amund.blog/split-jepa-calvin-multimodal-zero-search-control/)
4. **Part 4 — Neural Games:** [303.9M Neural Minecraft at 231.7 FPS on B300 & Apple Silicon MLX](https://amund.blog/split-jepa-neural-minecraft-b300-apple-mlx/)
5. **Part 5 — Text-JEPA:** [11-Model H100 Showdown: Recurrent Depth vs. Block Diffusion & Silent Reasoning](https://amund.blog/split-jepa-text-recurrent-depth-silent-reasoning/)
6. **Part 6 — Code-JEPA:** [Visual-Diff SVG, Real WebSight HTML/Tailwind, and Executable Python World Models](https://amund.blog/split-jepa-code-visual-diff-websight-python/)

---

## License

MIT License — see [`LICENSE`](LICENSE).
