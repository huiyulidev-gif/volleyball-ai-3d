class_name DummyRulePolicy
extends "res://core/skill_policy.gd"

const Config = preload("res://core/sim_config.gd")
const Phase = Config.MatchPhase


func decide(obs_context: Dictionary) -> Dictionary:
	var slot: int = obs_context.slot
	var team := Config.team_of(slot)
	var side := Config.side(team)
	var positions: PackedVector3Array = obs_context.positions
	var pos := Config.horizontal(positions[slot])
	var home := Config.horizontal(Config.FORMATION[slot])
	var ball: Vector3 = obs_context.ball_pos
	var ball_xz := Config.horizontal(ball)
	var destination := home

	if obs_context.phase == Phase.SERVE_PREP and slot == obs_context.server_slot:
		var aim := Vector2(-side * Config.SERVE_TARGET_DEPTH, obs_context.shot_lane * 3.9) - ball_xz
		return Config.PlayerInput.make(Vector2.ZERO, false, obs_context.phase_ticks >= 30, aim.normalized())

	var landing: Vector3 = obs_context.landing_hint
	var flight_out: bool = (
		obs_context.landing_time > 0.0
		and (absf(landing.z) > Config.COURT_HALF_WIDTH or absf(landing.x) > Config.COURT_HALF_LENGTH)
	)
	if slot != obs_context.chaser or flight_out:
		var chaser: int = obs_context.chaser
		if chaser >= 0 and Config.team_of(chaser) == team:
			var offset := pos - Config.horizontal(positions[chaser])
			if offset.length_squared() < 0.9 * 0.9:
				destination = pos + offset.normalized() * 0.8
		return Config.PlayerInput.make(_move_toward(pos, destination))

	var touches: int = obs_context.team_touches
	var intercept: Vector3 = obs_context.intercept
	var jump: bool = (
		touches == 2 and obs_context.intercept_time <= 0.37
		and obs_context.intercept_time >= 0.0 and intercept.y > 2.7
		and pos.distance_squared_to(Config.horizontal(intercept)) < 1.2 * 1.2
	)
	var action: bool = (
		ball.x * side > Config.NET_THICKNESS * 0.5 and obs_context.ball_vel.y < 0.0
		and pos.distance_squared_to(ball_xz) <= 0.80 * 0.80
		and ball.y >= 0.58 + positions[slot].y and ball.y <= 2.18 + positions[slot].y
		and (touches < 2 or ball.y > 2.72 or ball.y < 1.6)
	)
	var aim: Vector2
	if touches < 2:
		var best_distance := INF
		for ally in range(6 * team, 6 * team + 3):
			if ally != slot:
				var target := Config.horizontal(Config.FORMATION[ally])
				var distance := ball_xz.distance_squared_to(target)
				if distance < best_distance:
					best_distance = distance
					aim = target - ball_xz
	else:
		aim = Vector2(-side * Config.ATTACK_TARGET_DEPTH, obs_context.shot_lane * 7.35) - ball_xz
	return Config.PlayerInput.make(
		_move_toward(pos, Config.horizontal(intercept)), jump, action, aim.normalized()
	)


func _move_toward(pos: Vector2, target: Vector2) -> Vector2:
	var delta := target - pos
	return (delta * 8.0).limit_length() if delta.length_squared() > 0.03 * 0.03 else Vector2.ZERO
