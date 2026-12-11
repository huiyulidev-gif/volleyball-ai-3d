# Volleyball AI 3D - Game Design Document

## Overview
A 3D volleyball simulation and reinforcement learning (RL) environment built with Godot 4.7.2-stable and `godot-rl` / `stable-baselines3`.

## Architecture & Directory Structure
- `core/`: Simulation, physics, volleyball rules, state machine, and AI core logic.
- `view/`: 3D humanoid models, animations, cameras, lighting, court visuals, and HUD.
- `assets/`: Art and animation assets (`assets/quaternius/` for CC0 assets, `assets/mixamo/` ignored by Git).
- `rl/`: Reinforcement learning drill scenes, reward shaping, and training scripts.
- `tools/`: Headless evaluation runners and automation scripts.

## Core Simulation Specs
- Physics tick rate: 120 Hz (`physics/common/physics_ticks_per_second=120`, `max_physics_steps_per_frame=8`)
- AI decision rate: 30 Hz (1 decision every 4 physics ticks)
- Deterministic / headless-capable simulation in `core/` decoupled from `view/` rendering.
