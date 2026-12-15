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
- **Cloud GPU compute:** **`runpod.io`** (NVIDIA RTX 5090, H100 PCIe/HBM3, H200 SXM, and 4× NVIDIA B300)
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

### Compact JEPA Embeddings (4-Track Suite) & `modded-nanogpt-JEPA` FineWeb Showdown

Extending `Recurrent-Depth` + `Queue-SADL` + `SIGReg` + `Platonic JEPA` to compact **`≤35M` (`384`-d) retrieval encoders** (`src/split_jepa/jepa_embedder.py`, 4 parallel zero-leakage tracks on `NVIDIA B300`) and a **6-arm `Muon` FineWeb language-model showdown** (`4× NVIDIA H200`, `78.64M` tokens/arm):

| Track / Experiment | Benchmark & Hardware | Key Verified Result | Report |
|---|---|---|---|
| **Embed Track 1: Lean 4 Formal Math** | `zarc-lean` Exp 2 (`23.6k` axiom-clean / `38.3k` pool) + `LeanDojo` test, cryptographic 0-leakage (`1× B300`) | `JEPA-Embed-33M` (`+385` params, `16L`): cuts `zarc-lean` median exact rank **46.9×** (`#1,314.5 → #28.0`), `62.3%` macro `R@50` (vs `bge-small` `14.7%`, `10× bge-large` `29.6%`); `12L` inference hits `62.92%` macro `R@50`; pure scratch `31.4M` beats `10× bge-large` everywhere | [`track1_lean4_report.json`](artifacts/embed_track1_lean4/track1_lean4_report.json) |
| **Embed Track 2: MTEB Code (CoIR)** | `CoSQA` + AST docstring-stripped `CodeSearchNet` Python + `mteb/CSN`, 0-leakage SHA-1 audit (`1× B300`) | 3-View Platonic AST `JEPA-33M` tops `≤35M` across all 3 splits: CoSQA `0.2345`, CSN-Py `0.8105` (edging `10× bge-large` `0.8097`), `mteb/CSN` `0.8988`; collapses anisotropy `0.533 → 0.034` | [`track2_mteb_code_report.json`](artifacts/embed_track2_mteb_code/track2_mteb_code_report.json) |
| **Embed Track 3: BRIGHT Reasoning** | 4 official zero-shot `xlangai/BRIGHT` slices (`TheoremQA`, `StackOverflow`, `AoPS`, `LeetCode`, `1× B300`) | Honest mixed/negative result: `Arm 3` edges iso-data `Arm 1` (`9.60%` vs `9.49%` macro `nDCG@10`) and lifts `TheoremQA` (`8.06%` vs `bge-small` `6.81%`), but zero-shot `bge-small` (`11.26%`) and `bge-large` (`12.63%`) stay ahead on `StackOverflow` & `AoPS` | [`track3_bright_report.json`](artifacts/embed_track3_bright/track3_bright_report.json) |
| **Embed Track 4: SciFact, NFCorpus & Zarc** | Zero-shot `mteb/scifact` + `mteb/nfcorpus` + IEEE-754 `float64` Zarc Certified Exclusion (`100.0%` exact `R@10`, `1× B300`) | `Arm 3` leads `≤35M` macro `nDCG@10` (`0.5297`, NFCorpus `0.3506` vs `bge-small` `0.3432`), cuts SciFact anisotropy `0.628 → 0.299`, and lifts exact Zarc `Orth-128` pruning from `62.6%` (`2.67×`) to **`83.2%` (`5.94×`)** (`96.4%` / `28.0×` at `Orth-192`) | [`track4_mteb_scifact_report.json`](artifacts/embed_track4_mteb_scifact/track4_mteb_scifact_report.json) |
| **`modded-nanogpt-JEPA` FineWeb** | 6 `Muon` arms (`124M`, `51.5M 20L`, `32.5M 18L`) on real `kjj0/fineweb10B-gpt2` (`78.64M` tok/arm, `4× H200`) | `Arm B` (`JEPA + Queue-SADL`) edges strict `124M` `Arm A` (`4.0862` vs `4.0879` val loss, `0` extra inf params); **`Arm D` (`JEPA + Par4 Spec`)** ties `#1` (`4.0862`) with **`295.4 tok/s`** lossless decoding (**`1.63×`** vs `Arm A`, **`2.08×`** vs own AR, `100%` bit-exact); `32.5M Arm F` trains `5.3%` faster (`207.2 s`) with `2×` better isotropy (`0.321` vs `0.606`), while trailing on raw FineWeb CE (`4.2555`) | [`modded_nanogpt_jepa_report.json`](artifacts/modded_nanogpt_jepa/modded_nanogpt_jepa_report.json) |

### Code-JEPA Generalization, JEV-JEPA Routing, ARC-AGI-3 & Apple Silicon MLX

Scaling Code-JEPA to strict OOD generalization (`NVIDIA H200`), real agent tool-routing (`nvidia/When2Call` + AA-Symmetry), black-box zero-LLM ARC-AGI-3 world modeling (`25` games, `183` levels), and native Apple Silicon FP16 MLX inference (`mlx_client/code_jepa_mlx.py`):

| Track / Experiment | Script & Hardware | Key Verified Result | Report |
|---|---|---|---|
| **Code Track 1: SVG Visual-Diff OOD** | [`code_track1_svg_generalization.py`](scripts/code_track1_svg_generalization.py) (`1× H200`, `16k` train, 5 splits) | Split-JEPA v2 hits **98.83%** ID exact (**49.64 dB**), **84.77%** OOD count (5–7 shapes, `k=8`), **91.41%** compound 2-edit, and **99.61% / 98.83% / 99.61%** 3-step Mode 0 rollout R@1 (**30.7×** faster than PIL); honest OOD-composition gap (**79.69%** vs AR **95.31%** on 4 held-out `(shape, color)` pairs) | [`code_track1_svg_generalization.json`](artifacts/code_track1_svg_generalization.json) |
| **Code Track 2: Real WebSight (12k)** | [`code_track2_websight_generalization.py`](scripts/code_track2_websight_generalization.py), [`render_websight_gallery.py`](scripts/render_websight_gallery.py) (`1× H200`) | 6× scaled `WebSight v0.2` (`12k` train / `500` ID / `300` dark-theme OOD, SHA-256 0-leak): **43.6%** img→HTML & **60.6%** HTML→img R@5 (**88.0%** Tailwind color hard-neg acc); zero-browser Best-of-8 rerank lifts struct F1 on both ID (**63.98%** vs AR **62.91%**, `+1.07 pts`) & dark-theme OOD (**40.55%** vs **39.49%**, `+1.06 pts`) at **1.33 ms/site** | [`code_track2_websight_generalization.json`](artifacts/code_track2_websight_generalization.json), [`code_track2_websight_render_audit.json`](artifacts/code_track2_websight_render_audit.json) |
| **Code Track 3: Python, MBPP & Lossless SpecVerify** | [`code_track3_python_generalization.py`](scripts/code_track3_python_generalization.py) (`1× H200`) | `Adaptive_20L_to_8L_Par4_SpecVerify` matches **93.75%** ID `pass@1` & lifts real `MBPP` (`304` tasks) `pass@1` (**6.25%** vs AR **4.61%**, **57.89%** line loc) at **1,320.6 tok/s** (**2.34× AR**, **2.29×** own 1-tok KV, `mean ᾱ = 3.67`, **100%** lossless); honest negative: 26M scratch arms score **0%** on LOFO/length-OOD bugfix & **0.8%–1.8%** on length-OOD silent execution | [`code_track3_python_generalization.json`](artifacts/code_track3_python_generalization.json) |
| **JEV-JEPA Agent Routing (`When2Call`)** | [`jev_jepa_agent_benchmark.py`](scripts/jev_jepa_agent_benchmark.py) (`1× H200`, `3,652` BFCL v2 Live MCQ) | `SplitJEPA-Decision-33M` lifts Decision Score **+7.89 pts** over `Flat-33M` (**26.54** vs **18.65**), symmetry **88.14%** vs **70.59%**, and worst-view DS **+25.84** vs **-12.62** at **7.93 ms** B=1 (`4,440 dec/s`); honest gap remains vs zero-shot `GLiDE-0.4B` (**59.09**) & `GLiDE-2B` (**65.64**) | [`jev_jepa_agent_report.json`](artifacts/jev_jepa_agent_report.json) |
| **ARC-AGI-3 (25 Games, 4 Arms, Zero-LLM)** | [`arc3_split_jepa_agent.py`](scripts/arc3_split_jepa_agent.py) (`2× H200`, `15.7M` Split-JEPA, 100% black-box) | `split_jepa_online` reaches **0.33% RHAE** (**5/183** levels: `LP85`, `CD82`, `R11L`, `VC33`, `M0R0`) — **6.65× Random** (`0.05%`, `1/183`) & **5.31× Tabular-BFS** (`0.06%`, `2/183`), including a **superhuman 13-action `LP85` clear** (`115.0%` vs `17` human baseline) and `3.70 ms` batch-32 frontier scoring (`1.12 GB` VRAM); honest boundary: synthetic prior cold-start over-predicted effects (`0.12%`, `2/183`) and `0/25` full games won | [`arc3_split_jepa_report.json`](artifacts/arc3_split_jepa_report.json), [`profile_arc3.json`](artifacts/arc3_split_jepa/profile_arc3.json) |
| **Local Apple Silicon MLX (Code Tracks 1–3)** | [`mlx_client/code_jepa_mlx.py`](mlx_client/code_jepa_mlx.py) (`Apple M2 Max` FP16) | Direct `.pt` → native MLX with exact PyTorch MPS parity: SVG 16L KV **324.1 tok/s** (**3.72×** MPS) & **0.606 ms** Mode 0; WebSight 16L **584.9 tok/s** (**4.42×** MPS); Python lossless `Par4_SpecVerify` **1,018.5 tok/s** (**2.11×** MPS) & raw Par4 **1,662.9 tok/s** | [`local_apple_silicon_inference.json`](artifacts/local_apple_silicon_inference.json) |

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
│   ├── jepa_embedder.py        # 33M Recurrent-Depth JEPA embedder, Queue-SADL, Platonic predictor & eval
│   └── envs/
│       ├── drawer_orbit.py     # PyBullet 360° Drawer-Orbit permanence environment (v1)
│       └── drawer_orbit_v2.py  # Ray-trace verified 0-bit pixel-leak sealed Drawer-Orbit (v2)
├── mlx_client/                 # Native Apple Silicon MLX clients (Neural Minecraft & Code-JEPA Tracks 1–3)
│   ├── play_minecraft_mlx.py   # Zero-framework HTTP + HTML5 Canvas client (live z_t ON/OFF toggle)
│   ├── mlx_split_jepa.py       # Native MLX FP16 Core + 4-step DiT Flow Shader with mx.compile
│   ├── code_jepa_mlx.py        # Direct .pt -> native MLX CLI for Code-JEPA Tracks 1–3 (SVG, WebSight, Python)
│   ├── dcae_decoder.py         # DC-AE f32c32 MPS FP16 / CPU / mock RGB decoder
│   └── convert_pt_to_mlx.py    # PyTorch FP16 .pt -> MLX .safetensors converter
├── scripts/                    # GPU benchmarks: Split-JEPA, 4-track embedders, FineWeb Muon, Code Tracks 1–3, JEV-JEPA & ARC-AGI-3
├── tests/                      # Unit, zero-leakage, embedder/Queue-SADL, NumPy & MLX parity tests (35)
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

This runs 35 tests across:
- **Code-JEPA MLX parity** (`tests/test_code_jepa_mlx_parity.py`): 5 tests verifying exact FP32 mathematical parity, lossless `Par4_SpecVerify` KV-rollback equivalence, and direct PyTorch `.pt` loading across Tracks 1–3 (`SVG`, `WebSight`, `Python`).
- **JEPA Embedder & Queue-SADL** (`tests/test_jepa_embedder.py`): 11 tests covering 33M scratch/warm-start recurrent-depth parity, zero-init identity, FIFO Queue-SADL rank stability, lazy scheduling without `.item()` syncs, and exact retrieval/isotropy metrics.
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

### 4. Local Apple Silicon (MLX) Code-JEPA Tracks 1–3 CLI

Run native Apple Silicon MLX inference directly from the FP16 PyTorch checkpoints (or benchmark MLX vs PyTorch MPS) across SVG visual-diff (`--task svg`), WebSight HTML/Tailwind zero-browser reranking (`--task websight`), and lossless Python `Par4_SpecVerify` (`--task python`):

```bash
python3 mlx_client/code_jepa_mlx.py --task all --benchmark-mps
```

---

## Companion Series on `amund.blog`

This repository accompanies the 6-part Split-JEPA series plus 5 follow-up posts on [amund.blog](https://amund.blog):

**Split-JEPA World Models (Parts 1–6):**
1. **Overview:** [Split-JEPA World Models Across Vision, Text, and Code](https://amund.blog/split-jepa-world-models-text-code/)
2. **Part 1 — Permanence & Scaling:** [Zero-Leak Object Permanence & Queue-SADL Scaling](https://amund.blog/split-jepa-object-permanence-queue-sadl-scaling/)
3. **Part 2 — Robotics & Control:** [Multimodal CALVIN Grounding & 3,279 Hz Zero-Search Control](https://amund.blog/split-jepa-calvin-multimodal-zero-search-control/)
4. **Part 3 — Neural Games:** [303.9M Neural Minecraft at 231.7 FPS on B300 & Apple Silicon MLX](https://amund.blog/split-jepa-neural-minecraft-b300-apple-mlx/)
5. **Part 4 — Text-JEPA:** [11-Model H100 Showdown: Recurrent Depth vs. Block Diffusion & Silent Reasoning](https://amund.blog/split-jepa-text-recurrent-depth-silent-reasoning/)
6. **Part 5 — Code-JEPA:** [Visual-Diff SVG, Real WebSight HTML/Tailwind, and Executable Python World Models](https://amund.blog/split-jepa-code-visual-diff-websight-python/)

**Compact JEPA Embeddings (4 Tracks) & `modded-nanogpt-JEPA` Follow-Ups:**
7. **Embed Track 1 — Lean 4:** [47× Lower Lean 4 Premise Rank with a 33M Core — Weight-Class SOTA?](https://amund.blog/jepa-embeddings-lean4-formal-math/)
8. **Embed Track 2 — MTEB Code (CoIR):** [Platonic 3-View Python AST Embeddings on MTEB Code (CoIR)](https://amund.blog/jepa-embeddings-mteb-code-coir/)
9. **Embed Track 3 — BRIGHT:** [Multi-Hop Reasoning Retrieval on BRIGHT with a 33M Recurrent-Depth Core](https://amund.blog/jepa-embeddings-bright-reasoning-retrieval/)
10. **Embed Track 4 — SciFact & Zarc Geometry:** [SciFact, NFCorpus, and How Isotropic Geometry Tightens Zarc Exact Pruning](https://amund.blog/jepa-embeddings-scifact-zarc-isotropic-geometry/)
11. **Bonus — FineWeb Speedrun:** [Modded-NanoGPT + Split-JEPA on FineWeb: 124M vs. 51M vs. 32M and Lossless Par4 Speculation](https://amund.blog/modded-nanogpt-split-jepa-fineweb/)

---

## License

MIT License — see [`LICENSE`](LICENSE).
