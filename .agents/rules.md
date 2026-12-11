# Workspace Agent Rules

## Ownership Boundaries
1. **Codex (`core/` only)**
   - Owns all simulation, physics, game rules, and AI core code under `core/`.
   - Must not edit files in `view/`, `assets/`, or `tools/`.
2. **Antigravity (`view/`, `assets/`, `tools/` only)**
   - Owns 3D humanoid models, animations, cameras, HUD in `view/`.
   - Owns asset management in `assets/` (never commit `assets/mixamo/`).
   - Owns headless evaluation runners and automation scripts in `tools/`.
   - Must not edit files in `core/`.

## Technical Constraints
- Target Engine: Godot `4.7.2-stable`
- Physics Tick Rate: `120 Hz` (`max_physics_steps_per_frame=8`)
- AI Decision Rate: `30 Hz` (1 decision every 4 physics ticks)
- RL Environment: WSL2 Ubuntu 24.04 with Python 3.11 (`~/rl`), `godot-rl==0.8.2`, `stable-baselines3`, `tensorboard`.
