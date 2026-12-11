extends "res://core/match_simulation.gd"
## A single controlled slot uses the match's actual movement, strike window and ball solver.

const Encoder = preload("res://rl/obs_encoder.gd")
const DRILL_TICKS := 330

var skill := "receive"
var _slot := 0
var _drill_seed := RandomNumberGenerator.new()
var _input := {}
var _target := Vector3.ZERO
var _defenders: Array[Vector3] = []
var _contact := false
var _shaping_distance := 0.0


func configure(skill_name: String, seed_value: int) -> void:
	skill = skill_name
	_drill_seed.seed = seed_value


func reset_episode(seed_value: Variant = null) -> PackedFloat32Array:
	if seed_value != null:
		_drill_seed.seed = int(seed_value)
	reset_match(_drill_seed.randi())
	_rules.serving_team = 0
	_prepare_serve()
	_contact = false
	_defenders.clear()
	if skill == "serve":
		_rules.serve_order[0] = _drill_seed.randi_range(0, 5)
		_prepare_serve()
		_slot = _rules.server_slot()
		for index in range(6, 12):
			var home: Vector3 = Config.FORMATION[index]
			_defenders.append(home + Vector3(_drill_seed.randf_range(-1.0, 1.0), 0.0, _drill_seed.randf_range(-0.9, 0.9)))
	else:
		_spawn_feed()
	_input = Config.PlayerInput.make()
	var context := _context()
	_shaping_distance = _distance(context)
	return Encoder.encode(context)


func _spawn_feed() -> void:
	_players[_rules.server_slot()].pos = Config.FORMATION[_rules.server_slot()]
	_rules.phase = Phase.RALLY
	var land := Vector3(-6.4, Config.BALL_RADIUS, _drill_seed.randf_range(-4.15, 4.15))
	var duration := _drill_seed.randf_range(0.6, 1.40)
	var hitter := 6
	var touches := 1
	match skill:
		"receive":
			_ball_pos = Vector3(_drill_seed.randf_range(0.30, 2.0), _drill_seed.randf_range(2.85, 3.6), _drill_seed.randf_range(-3.1, 3.1))
			_slot = _nearest(land, 3, 6)
			_target = Vector3(-2.0, 3.0, 0.0)
		"toss":
			hitter = 4
			_slot = 1
			_ball_pos = Vector3(-5.7, _drill_seed.randf_range(1.25, 2.15), _drill_seed.randf_range(-3.4, 3.4))
			land.x = _drill_seed.randf_range(-3.5, -1.2)
			land.z = _drill_seed.randf_range(-2.65, 2.65)
			duration = _drill_seed.randf_range(1.28, 1.53)
			_target = Vector3(-0.8, 3.2, 0.0)
		"spike":
			hitter = 1
			touches = 2
			_ball_pos = Vector3(-3.2, _drill_seed.randf_range(1.85, 2.36), _drill_seed.randf_range(-2.9, 2.9))
			land.x = _drill_seed.randf_range(-2.5, -1.3)
			_slot = _nearest(land, 0, 3, hitter)
			duration = _drill_seed.randf_range(1.69, 1.85)
			for index in range(6, 12):
				var home: Vector3 = Config.FORMATION[index]
				_defenders.append(home + Vector3(_drill_seed.randf_range(-1.0, 1.0), 0.0, _drill_seed.randf_range(-0.75, 0.75)))
	_rules.last_touch = hitter
	_rules.team_touches = touches
	_ball_vel = _velocity_to(land, duration)


func _nearest(pos: Vector3, first: int, end: int, excluded: int = -1) -> int:
	var best := INF
	var nearest := first
	for slot in range(first, end):
		if slot == excluded:
			continue
		var distance := Config.horizontal(_players[slot].pos - pos).length_squared()
		if distance < best:
			best = distance
			nearest = slot
	return nearest


func _context() -> Dictionary:
	var positions := PackedVector3Array()
	for player in _players:
		positions.append(player.pos)
	var context := _observation(positions)
	context.slot = _slot
	context.team = 0
	context.skill = skill
	context.team_touches = _rules.touches_for(0)
	return context


func _update_inputs() -> void:
	_apply_player_input(_players[_slot], _input)


func advance(action: PackedFloat32Array) -> Dictionary:
	var context := _context()
	_input = Encoder.decode(action, context)
	var touches_before := _rules.total_touches
	var reward := -0.006
	var finished := false
	var success := false
	for tick in range(Config.AI_DECISION_INTERVAL):
		step_sim()
		if _rules.total_touches > touches_before:
			_contact = true
			var result := _grade_shot()
			reward += result.reward
			success = result.success
			finished = true
			break
		if _rules.phase == Phase.POINT_SCORED:
			var miss := -1.5 if _rules.last_fault == Rules.Fault.OUT else -2.0
			reward += -2.5 if skill == "serve" else miss
			finished = true
			break
	var next := _context()
	if skill != "serve":
		var distance := _distance(next)
		reward += 0.14 * clampf(_shaping_distance - distance, -0.30, 0.30)
		_shaping_distance = distance
	var timeout := _tick >= DRILL_TICKS and not finished
	return {
		"observation": Array(Encoder.encode(next)), "reward": reward,
		"terminated": finished, "truncated": timeout,
		"info": {"success": success, "contact": _contact},
	}


func _distance(context: Dictionary) -> float:
	var player: Vector3 = context.positions[_slot]
	return Config.horizontal(context.intercept - player).length()


func _grade_shot() -> Dictionary:
	var strike_height := _ball_pos.y
	var launch_speed := _ball_vel.length()
	var crossing_time := Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, _target.y)
	var at_target := Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, maxf(crossing_time, 0.0))
	# Use the same floor, wall and net sweep as the match, without a second player.
	var crossed_net := false
	var touched_net := false
	for tick in range(420):
		var x_speed := _ball_vel.x
		_advance_ball()
		crossed_net = crossed_net or _ball_pos.x > NET_BALL_EDGE
		touched_net = touched_net or _rules.last_fault == Rules.Fault.NET or x_speed * _ball_vel.x < 0.0
		if _rules.phase == Phase.POINT_SCORED:
			break
	var in_court := _rules.last_fault == Rules.Fault.NONE and _ball_pos.x > 0.0 and not touched_net
	match skill:
		"receive":
			if _rules.last_fault == Rules.Fault.OUT:
				return {"reward": -0.5, "success": false}
			var landed_near := Config.horizontal(_ball_pos - _target).length() <= 1.0
			var over_zone := crossing_time >= 0.0 and Config.horizontal(at_target - _target).length() <= 1.75
			return {"reward": 1.0 + (3.0 if landed_near and over_zone else 0.0), "success": landed_near and over_zone}
		"toss":
			if crossed_net or touched_net or _rules.last_fault == Rules.Fault.OUT:
				return {"reward": -1.0, "success": false}
			var lateral_error := minf(absf(at_target.z), minf(absf(at_target.z - 2.8), absf(at_target.z + 2.8)))
			var close := crossing_time >= 0.0 and Vector2(at_target.x - _target.x, lateral_error).length() <= 0.85
			return {"reward": 1.0 + (3.5 if close else 0.0), "success": close}
		"serve":
			if not in_court:
				return {"reward": -2.5, "success": false}
			var gap := _defender_gap()
			return {"reward": 1.0 + minf(launch_speed / 35.0, 0.6) + (2.5 if gap >= 2.0 else 0.0), "success": true}
		_:
			var high := strike_height >= 2.95
			var reward := 1.5 if high else 0.0
			if not in_court:
				return {"reward": reward - 2.5, "success": false}
			return {"reward": reward + (3.0 if high else 0.25) + (2.0 if _defender_gap() >= 2.0 else 0.0), "success": high}


func _defender_gap() -> float:
	var gap := INF
	for defender in _defenders:
		gap = minf(gap, Config.horizontal(defender - _ball_pos).length())
	return gap
