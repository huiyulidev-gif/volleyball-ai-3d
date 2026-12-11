# AGENTS.md - Multi-Agent Ownership & Collaboration Rules

This repository separates simulation logic from visual presentation so multiple agents can work safely without merge conflicts.

## Folder Ownership Rules
- **Codex**:
  - **Allowed to modify**: `core/` ONLY (simulation, physics, volleyball rules, AI core).
  - **Restricted**: Do NOT modify `view/`, `assets/`, or `tools/`.
- **Antigravity**:
  - **Allowed to modify**: `view/`, `assets/`, and `tools/` ONLY (3D human models, animations, cameras, HUD, asset placement, headless evaluation runners, automation scripts).
  - **Restricted**: Do NOT modify `core/`.
- **Shared / Coordination**:
  - `rl/` (RL drill scenes and training scripts) and root documentation (`GAME_DESIGN.md`, `AGENTS.md`, `.agents/rules.md`) should only be modified when explicitly requested or coordinated.
  - `assets/mixamo/` is excluded from version control via `.gitignore`.
  - Simulation timing contract: Physics 120 Hz / AI decision-making 30 Hz (once every 4 ticks).
