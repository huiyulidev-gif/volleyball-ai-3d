extends "res://core/match_simulation.gd"
## A single controlled slot uses the match's actual movement, strike window and ball solver.

const Encoder = preload("res://rl/obs_encoder.gd")
const Coordinator = preload("res://core/team_coordinator.gd")
const DRILL_TICKS := 330

var skill := "receive"
var _slot := 0
var _drill_seed := RandomNumberGenerator.new()
var _input := {}
var _target := Vector3.ZERO
var _defenders: Array[Vector3] = []
var _contact := false
var _shaping_distance := 0.0
var _difficulty := 1.0
var _alignment := 0.0
var _recorded_feeds: Dictionary = {}


func load_spike_feeds(path: String, holdout: bool) -> bool:
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	if not data is Array or data.is_empty():
		return false
	for index in range(data.size()):
		if (index % 8 == 0) != holdout:
			continue
		var row: Dictionary = data[index]
		if not _recorded_feeds.has(row.variant):
			_recorded_feeds[row.variant] = []
		_recorded_feeds[row.variant].append(row)
	return _recorded_feeds.size() == 3


func set_curriculum(fraction: float) -> void:
	_difficulty = clampf(fraction, 0.0, 1.0)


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
	_alignment = 0.0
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
	if skill == "spike" and not _recorded_feeds.is_empty() and _drill_seed.randf() < 0.85:
		_spawn_recorded_spike()
		return
	_players[_rules.server_slot()].pos = Config.FORMATION[_rules.server_slot()]
	_rules.phase = Phase.RALLY
	var land := Vector3(-6.4, Config.BALL_RADIUS, _drill_seed.randf_range(-4.15, 4.15))
	var duration := _drill_seed.randf_range(0.6, 1.40)
	var hitter := 6
	var touches := 1
	match skill:
		"receive":
			var lane := _drill_seed.randf_range(-1.0, 1.0)
			land.z = lane * lerpf(1.45, 4.35, _difficulty)
			var fast := _drill_seed.randf() < 0.57 * _difficulty
			if fast:
				land.x = _drill_seed.randf_range(-7.4, -3.0)
				duration = _drill_seed.randf_range(0.44, 0.74)
				_ball_pos = Vector3(0.45, _drill_seed.randf_range(3.05, 3.65), _drill_seed.randf_range(-3.0, 3.0))
				_slot = _nearest(land, 0, 6)
			else:
				land.x = _drill_seed.randf_range(-6.3 - _difficulty, -5.8 + _difficulty)
				duration = _drill_seed.randf_range(1.19, 1.45)
				_ball_pos = Vector3(lerpf(0.6, 3.5, _difficulty), _drill_seed.randf_range(3.05, 3.65), lane * 1.1)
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
			land.x = _drill_seed.randf_range(-1.35, -0.58)
			_slot = _nearest(land, 0, 3, hitter)
			duration = _drill_seed.randf_range(1.69, 1.85)
			for index in range(6, 12):
				var home: Vector3 = Config.FORMATION[index]
				_defenders.append(home + Vector3(_drill_seed.randf_range(-1.0, 1.0), 0.0, _drill_seed.randf_range(-0.75, 0.75)))
	_rules.last_touch = hitter
	_rules.team_touches = touches
	_ball_vel = _velocity_to(land, duration)


func _spawn_recorded_spike() -> void:
	var variant: String = ["rule", "toss", "receive_toss"][_drill_seed.randi_range(0, 2)]
	var group: Array = _recorded_feeds[variant]
	var row: Dictionary = group[_drill_seed.randi_range(0, group.size() - 1)]
	for index in range(12):
		_players[index].pos = _read_vector(row.players[index])
	_rules.phase = Phase.RALLY
	_rules.last_touch = int(row.last)
	_rules.team_touches = 2
	_rules._next_touch_tick = Config.ACTION_TICKS
	_phase_ticks = int(row.phase_ticks)
	_ball_pos = _read_vector(row.pos)
	_ball_vel = _read_vector(row.vel)
	_shot_lane = row.lane
	var context := _context()
	var assignment := Coordinator.assignment(context)
	if assignment.slot >= 0:
		_slot = assignment.slot
	else:
		_slot = _nearest(context.landing_hint, 0, 3, _rules.last_touch)
	for index in range(6, 12):
		_defenders.append(_players[index].pos)


static func _read_vector(values: Array) -> Vector3:
	return Vector3(values[0], values[1], values[2])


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
	if skill == "receive":
		var destination := Encoder.target(context)
		_target = Vector3(destination.x, 3.0, destination.z)
		var player: Vector3 = context.positions[_slot]
		var alignment_dist := Config.horizontal(context.intercept - player).length()
		if context.intercept_time >= 0.08 and context.intercept_time <= 0.28:
			_alignment = maxf(_alignment, maxf(0.0, 1.0 - alignment_dist / 1.15))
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
		var scale := 0.05 if skill == "receive" else 0.14
		if skill == "receive":
			# Use incoming landing distance only. A successful shot changes the trajectory.
			if not finished:
				reward += scale * (_shaping_distance - distance)
		else:
			reward += scale * clampf(_shaping_distance - distance, -0.30, 0.30)
		_shaping_distance = distance
	var timeout := _tick >= DRILL_TICKS and not finished
	return {
		"observation": Array(Encoder.encode(next)), "reward": reward,
		"terminated": finished, "truncated": timeout,
		"info": {"success": success, "contact": _contact},
	}


func _distance(context: Dictionary) -> float:
	var player: Vector3 = context.positions[_slot]
	var target: Vector3 = context.landing_hint if skill == "receive" else context.intercept
	return Config.horizontal(target - player).length()


func _grade_shot() -> Dictionary:
	var strike_height := _ball_pos.y
	var launch_speed := _ball_vel.length()
	var downward_speed := -_ball_vel.y
	var landing_time := Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, Config.BALL_RADIUS)
	var defensive_time := Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, 1.15)
	var defensive_point := Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, maxf(0.0, defensive_time))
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
			var placement := Config.horizontal(at_target - _target).length()
			return {"reward": 1.0 + 0.8 * _alignment + maxf(0.0, 1.0 - placement / 3.0)
				+ (5.0 if landed_near and over_zone else 0.0), "success": landed_near and over_zone}
		"toss":
			if crossed_net or touched_net or _rules.last_fault == Rules.Fault.OUT:
				return {"reward": -1.0, "success": false}
			var lateral_error := minf(absf(at_target.z), minf(absf(at_target.z - 2.8), absf(at_target.z + 2.8)))
			var close := crossing_time >= 0.0 and Vector2(at_target.x - _target.x, lateral_error).length() <= 0.85
			return {"reward": 1.0 + (3.5 if close else 0.0), "success": close}
		"serve":
			if not in_court:
				return {"reward": -2.5, "success": false}
			var gap := _defender_gap(_ball_pos)
			var reach := 0.65 + 3.4 * maxf(0.0, defensive_time - 0.82)
			var ace := defensive_time >= 0.0 and _defender_gap(defensive_point) > reach
			var speed_reward := clampf((launch_speed - 10.0) * 0.80, -1.25, 4.0)
			return {"reward": 0.3 + speed_reward + minf(gap, 3.0) * 0.8 + (4.0 if ace else 0.0),
				"success": true}
		_:
			if not in_court:
				return {"reward": -3.5, "success": false}
			var hard := strike_height >= 2.95 and downward_speed >= 2.5 and landing_time <= 0.67
			if not hard:
				return {"reward": -1.8, "success": false}
			var pace := minf(downward_speed, 6.0) * 0.65
			return {"reward": 3.3 + pace + minf(_defender_gap(_ball_pos), 2.5) * 0.65,
				"success": true}


func _defender_gap(point: Vector3) -> float:
	var gap := INF
	for defender in _defenders:
		gap = minf(gap, Config.horizontal(defender - point).length())
	return gap
