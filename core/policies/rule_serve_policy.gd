extends "res://core/skill_policy.gd"

const Config = preload("res://core/sim_config.gd")
const Encoder = preload("res://rl/obs_encoder.gd")

func decide(context: Dictionary) -> Dictionary:
	return Config.PlayerInput.make(Vector2.ZERO, false, context.phase_ticks >= 30, Encoder.base_aim(context))
