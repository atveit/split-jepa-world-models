# Split-JEPA Neural Minecraft — Interactive Apple Silicon (MLX) Web Client

Play our **303.9M Split-JEPA Neural Minecraft** world model (**52.4M Persistent-RAM Exact-SADL Core + 251.5M 4-Step AdaLN-Zero DiT Flow Shader**) locally on Apple Silicon (M2 Max) right in your browser — with **zero Flask/FastAPI dependencies**.

---

## 1-Command Launch

Install the MLX + real `AutoencoderDC` decoder dependencies once (pinning `huggingface-hub<2.0` so `diffusers` / `transformers` cleanly load `mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers` on Apple Silicon `mps` instead of falling back to `MOCK-FALLBACK`):

```bash
pip install mlx diffusers "huggingface-hub>=1.5.0,<2.0"
```

From the `split-jepa-world-models/` repository root:

```bash
python3 mlx_client/play_minecraft_mlx.py --open
```

Then open **http://127.0.0.1:8765** (auto-opened with `--open`). First run downloads MIT's `AutoencoderDC` (`~1.25 GB`) into your local Hugging Face cache; once loaded, the HUD badge switches to `DECODER: MPS`.

### How Startup Auto-Detection Works
1. **Live 303.9M MLX Mode (Automatic):** When `artifacts/minecraft/minecraft_50m_core_fp16.pt` and `artifacts/minecraft/minecraft_250m_shader_fp16.pt` exist, the server automatically converts them on first launch into zero-copy MLX `.safetensors` under `artifacts/minecraft/mlx/` (via `mlx_client/convert_pt_to_mlx.py`), boots `MLXSplitMinecraftEngine` in FP16 with `mx.compile`, and decodes `[1, 32, 8, 8]` DC-AE latents on Apple Silicon `mps` (FP16) with automatic CPU fallback.
2. **Instant Interactive Demo Mode:** If checkpoints have not finished downloading yet (or if you pass `--demo`), the server cleanly starts an interactive procedural voxel demo engine modeling the exact 10-dim action space and live **`z_t` Persistent Memory ON vs. OFF** amnesia behavior so you can test the UI immediately:
   ```bash
   python3 mlx_client/play_minecraft_mlx.py --demo --open
   ```

### Optional Flags
| Flag | Default | Description |
|---|---|---|
| `--port` | `8765` | Local HTTP server port (`http://127.0.0.1:<port>`) |
| `--demo` | off | Force instant zero-checkpoint interactive demo engine |
| `--mock-decoder` | off | Use instant procedural checkerboard/voxel latent decoder instead of `diffusers.AutoencoderDC` |
| `--decoder-device` | `auto` | DC-AE decode device: `auto` (`mps` FP16 on Apple Silicon -> `cpu` fallback), `mps`, `cuda`, `cpu` |
| `--core-ckpt` | `artifacts/minecraft/minecraft_50m_core_fp16.pt` | Path to 52.4M Core PyTorch FP16 checkpoint |
| `--shader-ckpt` | `artifacts/minecraft/minecraft_250m_shader_fp16.pt` | Path to 251.5M DiT Shader PyTorch FP16 checkpoint |
| `--mlx-weights-dir` | `artifacts/minecraft/mlx` | Directory for auto-converted MLX `.safetensors` weights |
| `--seeds-path` | auto-detect | Optional `.npz` / `.npy` / `.pt` file of real `[K, 32, 8, 8]` Minecraft seed latents |
| `--open` | off | Automatically open `http://127.0.0.1:8765` in your browser |

---

## Controls Table

Matches the exact **10-dim Minecraft VPT action space** used during training (`[W, S, A, D, JUMP, SPRINT, SNEAK, ATTACK_OR_USE, MOUSE_DX_NORM, MOUSE_DY_NORM]`):

| Input | Action Index / Function | Description |
|---|---|---|
| **`W` / `S` / `A` / `D`** | `0..3` | Move Forward / Back / Strafe Left / Strafe Right |
| **`Space`** | `4` (`JUMP`) | Jump |
| **`Ctrl`** | `5` (`SPRINT`) | Sprint |
| **`Shift`** | `6` (`SNEAK`) | Sneak / Crouch |
| **`F`** | `7` (`ATTACK_OR_USE`) | Attack / Use / Interact |
| **Canvas Drag** / **`← → ↑ ↓`** / **`J L I K`** | `8..9` (`MOUSE_DX`, `MOUSE_DY`) | Look Left / Right / Up / Down (clipped to `[-2.5, 2.5]`) |
| **`Z`** (or Toggle Button) | Live `z_t` Memory ON/OFF | Toggle 52.4M Persistent JEPA Core ON vs. Memoryless Shader (`null_z`) live to witness Oasis-style amnesia in real time |
| **`R`** (or Reset Button) | `/api/reset` | Reset world state `(s_curr, mem_list, x_curr, x_anchor)` to the selected biome seed |
| **`P`** (or Pause Button) | Pause / Resume | Freeze or resume the real-time rollout loop |
| **`.`** (or Step +1 Button) | Single Step | Advance exactly 1 world-model frame while paused |
| **Save PNG Button** | Screenshot | Download current crisp `512×512` canvas frame as PNG |

---

## Architecture & Files

- **`mlx_client/play_minecraft_mlx.py`** — Stdlib `ThreadingHTTPServer` serving the self-contained dark-mode HTML5 Canvas client (`/`), `/api/status`, `/api/step`, and `/api/reset`. Includes live HUD telemetry (`FPS`, `Core ms`, `Shader ms`, `Decode ms`, `State Pipe: 30 KiB/s`, `Frame #`, stacked latency bar, active key + look-vector visualizer, ODE Steps `2/4/8`, CFG `1.0–2.5`, Biome Seed selector).
- **`mlx_client/dcae_decoder.py`** — Fast `[1, 32, 8, 8]` FP16 latent -> `256×256×3` uint8 RGB / JPEG decoder using `diffusers.AutoencoderDC` (`mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers`) on Apple Silicon `mps` (FP16) with CPU fallback and `--mock` procedural preview mode.
- **`mlx_client/mlx_split_jepa.py`** — Native Apple Silicon MLX implementation of `MLXSplitMinecraftEngine` (52.4M Core + 251.5M 4-Step DiT Flow Shader).
- **`mlx_client/convert_pt_to_mlx.py`** — One-shot PyTorch FP16 `.pt` -> MLX `.safetensors` converter.

### Requirements
- Core web client & MLX inference: `python3`, `numpy`, `pillow`, `mlx` (no Flask/FastAPI required)
- Real DC-AE neural RGB decoding: `torch`, `diffusers`, `accelerate`, `transformers` (automatically falls back to `--mock` procedural decoder if `diffusers` is not installed)
