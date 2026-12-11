class_name VolleyballObsEncoder
extends RefCounted

const Config = preload("res://core/sim_config.gd")
const SIZE := 21
const ACTION_SIZE := 5
const AIM_RADIANS := 0.42


static func base_aim(context: Dictionary) -> Vector2:
	return Config.horizontal(target(context) - context.ball_pos).normalized()


static func target(context: Dictionary) -> Vector3:
	var side := Config.side(context.team)
	match context.skill:
		"serve":
			return Vector3(-side * Config.SERVE_TARGET_DEPTH, Config.BALL_RADIUS, context.shot_lane * 3.9)
		"spike":
			return Vector3(-side * Config.ATTACK_TARGET_DEPTH, Config.BALL_RADIUS, context.shot_lane * 7.35)
	var first: int = 6 * context.team
	if context.skill == "receive" and context.slot != first + 1:
		return Config.FORMATION[first + 1]
	var ball: Vector3 = context.ball_pos
	var best := INF
	var destination := Vector3.ZERO
	for slot in range(first, first + 3):
		if slot == context.slot:
			continue
		var home: Vector3 = Config.FORMATION[slot]
		if context.skill == "toss":
			home.x = side * 0.60
		var distance := Config.horizontal(home - ball).length_squared()
		if distance < best:
			best = distance
			destination = home
	return destination


## Mirror X so the opponent always lies in the positive X direction.
static func encode(context: Dictionary) -> PackedFloat32Array:
	var forward := -Config.side(context.team)
	var player: Vector3 = context.positions[context.slot]
	var delta: Vector3 = context.ball_pos - player
	var vel: Vector3 = context.ball_vel
	var intercept: Vector3 = context.intercept - player
	var landing: Vector3 = context.landing_hint - player
	var aim := base_aim(context)
	return PackedFloat32Array([
		player.x * forward / 10.0, player.y / 1.5, player.z / 4.7,
		delta.x * forward / 12.0, delta.y / 5.0, delta.z / 9.0,
		vel.x * forward / 18.0, vel.y / 10.0, vel.z / 12.0,
		intercept.x * forward / 12.0, intercept.y / 5.0, intercept.z / 9.0,
		landing.x * forward / 16.0, landing.z / 10.0,
		clampf(context.intercept_time, 0.0, 3.0) / 3.0,
		clampf(context.landing_time, 0.0, 3.0) / 3.0,
		aim.x * forward, aim.y, context.shot_lane,
		clampf(context.phase_ticks / 120.0, 0.0, 2.0) / 2.0,
		1.0 if context.phase == Config.MatchPhase.SERVE_PREP else 0.0,
	])


static func decode(action: PackedFloat32Array, context: Dictionary) -> Dictionary:
	var forward := -Config.side(context.team)
	var base := base_aim(context)
	var canonical_aim := Vector2(base.x * forward, base.y)
	var aimed := canonical_aim.rotated(AIM_RADIANS * clampf(action[4], -1.0, 1.0))
	var movement := Vector2(clampf(action[0], -1.0, 1.0) * forward, clampf(action[1], -1.0, 1.0))
	return Config.PlayerInput.make(movement, action[2] > 0.0, action[3] > 0.0, Vector2(aimed.x * forward, aimed.y))
