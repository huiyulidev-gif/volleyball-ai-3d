extends "res://core/skill_policy.gd"

const Config = preload("res://core/sim_config.gd")
const Encoder = preload("res://rl/obs_encoder.gd")


func decide(context: Dictionary) -> Dictionary:
	var input := contact_input(context, false)
	# Wait to read the direction of a fast attack near the net.
	if absf(context.ball_vel.x) > 11.0 and context.ball_pos.x * Config.side(context.team) < 3.2:
		input.move_dir = Vector2.ZERO
	return input


static func contact_input(context: Dictionary, spike: bool) -> Dictionary:
	var pos: Vector3 = context.positions[context.slot]
	var ball: Vector3 = context.ball_pos
	var intercept: Vector3 = context.intercept
	var offset := Config.horizontal(intercept - pos)
	var jump: bool = spike and context.intercept_time >= 0.0 and context.intercept_time <= 0.37 \
		and intercept.y > 2.7 and offset.length_squared() < 1.44
	var action: bool = context.ball_vel.y < 0.0 and ball.x * Config.side(context.team) > 0.05 \
		and Config.horizontal(ball - pos).length_squared() <= 0.64 \
		and ball.y - pos.y >= 0.58 and ball.y - pos.y <= 2.18 \
		and (not spike or ball.y > 2.72 or ball.y < 1.6)
	var move := (offset * 8.0).limit_length() if offset.length_squared() > 0.0009 else Vector2.ZERO
	return Config.PlayerInput.make(move, jump, action, Encoder.base_aim(context))
