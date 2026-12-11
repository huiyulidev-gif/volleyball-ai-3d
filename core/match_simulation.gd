class_name MatchSimulation
extends Node3D

const Config = preload("res://core/sim_config.gd")
const Predictor = preload("res://core/ball_predictor.gd")
const Policy = preload("res://core/skill_policy.gd")
const DefaultPolicy = preload("res://core/dummy_rule_policy.gd")
const Rules = preload("res://core/match_rules.gd")
const Phase = Config.MatchPhase
const Anim = Config.AnimState

const RUN_SPEED := 5.2
const JUMP_SPEED := 5.9
const PLAYER_GRAVITY := 13.0
const SERVE_PREP_LIMIT := 5 * Config.PHYSICS_HZ
const POINT_PAUSE_TICKS := 42
const NET_BALL_EDGE := Config.NET_THICKNESS * 0.5 + Config.BALL_RADIUS

var _policies: Array[Policy] = [DefaultPolicy.new(), DefaultPolicy.new()]
var _rules: Rules
var _rng := RandomNumberGenerator.new()
var _tick := 0
var _phase_ticks := 0
var _accumulated_dt := 0.0
var _manual_clock := false
var _ball_pos := Vector3.ZERO
var _ball_vel := Vector3.ZERO
var _shot_lane := 0.0
var _errors := 0
var _skill_counts: Dictionary
var _last_spike_team := -1
var _spike_kills_by_team: Array[int] = [0, 0]
var _serve_aces_by_team: Array[int] = [0, 0]
var _players: Array[Player] = []


class Player:
	var slot: int
	var pos: Vector3
	var yaw: float
	var vertical_speed := 0.0
	var input := Config.PlayerInput.make()
	var action_until := 0
	var anim: int = Anim.IDLE
	var anim_tick := 0

	func _init(index: int) -> void:
		slot = index
		pos = Config.FORMATION[slot]
		yaw = -Config.side(Config.team_of(slot)) * PI / 2.0

	func animate(state: int, tick: int) -> void:
		if anim != state:
			anim = state
			anim_tick = tick


func _init() -> void:
	reset_match()


func _ready() -> void:
	set_physics_process(not _manual_clock)


func reset_match(seed_val: int = -1) -> void:
	if seed_val == -1:
		_rng.randomize()
	else:
		_rng.seed = seed_val
	_rules = Rules.new()
	_rules.serving_team = _rng.randi_range(0, 1)
	_tick = 0
	_accumulated_dt = 0.0
	_errors = 0
	_spike_kills_by_team = [0, 0]
	_serve_aces_by_team = [0, 0]
	_skill_counts = {"receive_count": 0, "toss_count": 0, "spike_count": 0, "three_hit_attacks": 0, "spike_kills": 0}
	_prepare_serve()


func set_team_policy(team: int, policy: Policy) -> void:
	assert(team >= 0 and team < _policies.size())
	assert(policy != null)
	_policies[team] = policy


func is_set_over() -> bool:
	return _rules != null and _rules.phase == Phase.SET_OVER


func _physics_process(_dt: float) -> void:
	if not is_set_over():
		_step_tick()


## Explicit stepping takes ownership of the clock when called on a live scene.
## Custom dt is accumulated into whole 120 Hz ticks.
func step_sim(dt: float = Config.FIXED_DT) -> void:
	if not is_finite(dt) or dt <= 0.0 or is_set_over():
		return
	if not _manual_clock:
		_manual_clock = true
		set_physics_process(false)
	_accumulated_dt += dt
	while _accumulated_dt + 1e-10 >= Config.FIXED_DT and not is_set_over():
		_accumulated_dt = maxf(0.0, _accumulated_dt - Config.FIXED_DT)
		_step_tick()


func _prepare_serve() -> void:
	_rules.prepare_serve()
	_last_spike_team = -1
	_phase_ticks = 0
	_players.clear()
	for slot in range(12):
		_players.append(Player.new(slot))
	var server := _players[_rules.server_slot()]
	var side := Config.side(_rules.serving_team)
	server.pos.x = side * 9.4
	_ball_pos = server.pos + Vector3(-side * 0.28, 2.35, 0)
	_ball_vel = Vector3.ZERO
	_shot_lane = _rng.randf_range(-1.0, 1.0)


func _step_tick() -> void:
	var phase_before := _rules.phase
	if phase_before == Phase.POINT_SCORED:
		_tick += 1
		_phase_ticks += 1
		if _phase_ticks >= POINT_PAUSE_TICKS:
			_prepare_serve()
		return

	if _tick % Config.AI_DECISION_INTERVAL == 0:
		_update_inputs()
	_move_players()
	if phase_before == Phase.SERVE_PREP:
		var server := _players[_rules.server_slot()]
		var side := Config.side(_rules.serving_team)
		_ball_pos = Vector3(server.pos.x - side * 0.28, 2.35, server.pos.z)
		if server.action_until > _tick:
			_rules.start_serve(_tick)
			_animate_hit(server, Anim.SERVE)
			if server.input.get("jump", false):
				_ball_pos.y = 3.55
				_ball_vel = _aim_across_net(server, Config.SERVE_TARGET_DEPTH, 1.15)
			else:
				_ball_vel = _aim_across_net(server, Config.SERVE_TARGET_DEPTH, 1.68)
			_shot_lane = _rng.randf_range(-1.0, 1.0)
		elif _phase_ticks >= SERVE_PREP_LIMIT:
			_rules.award_point(1 - _rules.serving_team, Rules.Fault.SERVE_TIMEOUT)
	else:
		_advance_ball()
		if _rules.can_touch(_tick):
			_check_contacts()
		if _rules.phase == Phase.RALLY or _rules.phase == Phase.SERVE_IN_FLIGHT:
			_rules.update_watchdogs(_ball_vel.length())

	if _rules.phase == Phase.POINT_SCORED or _rules.phase == Phase.SET_OVER:
		_ball_vel = Vector3.ZERO
	_tick += 1
	_phase_ticks = _phase_ticks + 1 if phase_before == _rules.phase else 0


func _update_inputs() -> void:
	var positions := PackedVector3Array()
	for player in _players:
		positions.append(player.pos)
	var context := _observation(positions)
	for player in _players:
		var team := Config.team_of(player.slot)
		context.slot = player.slot
		context.team = team
		context.team_touches = _rules.touches_for(team)
		var input := _policies[team].decide(context.duplicate())
		var move: Variant = input.get("move_dir", Vector2.ZERO)
		var aim: Variant = input.get("aim_dir", Vector2.ZERO)
		if (
			not (move is Vector2) or not move.is_finite() or not (aim is Vector2)
			or not aim.is_finite() or not (input.get("jump", false) is bool)
			or not (input.get("action", false) is bool)
		):
			_errors += 1
			input = Config.PlayerInput.make()
		_apply_player_input(player, input)


func _apply_player_input(player: Player, input: Dictionary) -> void:
	if input.get("action", false) and player.action_until <= _tick:
		player.action_until = _tick + Config.ACTION_TICKS
	player.input = input


func _observation(positions: PackedVector3Array) -> Dictionary:
	var context := {
		"tick": _tick, "phase": _rules.phase, "phase_ticks": _phase_ticks,
		"score": _rules.score.duplicate(), "server_slot": _rules.server_slot(),
		"serving_team": _rules.serving_team, "ball_pos": _ball_pos, "ball_vel": _ball_vel,
		"positions": positions, "shot_lane": _shot_lane, "last_touch": _rules.last_touch,
		"intercept": _ball_pos, "intercept_time": -1.0, "chaser": -1,
		"landing_hint": _ball_pos, "landing_time": -1.0,
	}
	if _rules.phase == Phase.SERVE_PREP:
		return context

	var landing_time := Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, Config.BALL_RADIUS)
	var landing := Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, maxf(landing_time, 0.0))
	context.landing_hint = landing
	context.landing_time = landing_time
	var team := 0 if landing.x < 0.0 else 1
	if _rules.phase == Phase.SERVE_IN_FLIGHT and team == _rules.serving_team:
		return context
	var height := 1.25
	if _rules.touches_for(team) == 2:
		height = 3.32
	var time := Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, height)
	if time < 0.0:
		time = Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, 1.25)
	var intercept := Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, maxf(time, 0.0))
	context.intercept = intercept
	context.intercept_time = time
	var closest := INF
	for slot in range(6 * team, 6 * team + 6):
		if slot == _rules.last_touch:
			continue
		var distance := Config.horizontal(positions[slot]).distance_squared_to(Config.horizontal(landing))
		if distance < closest:
			closest = distance
			context.chaser = slot
	return context


func _move_players() -> void:
	for player in _players:
		var move: Vector2 = player.input.get("move_dir", Vector2.ZERO)
		move = move.limit_length()
		var team := Config.team_of(player.slot)
		var side := Config.side(team)
		var serving := _rules.phase == Phase.SERVE_PREP and player.slot == _rules.server_slot()
		var x_min := 9.25 if serving else 0.45
		var x_max := 10.3 if serving else 9.35
		var pos := player.pos
		pos.x = side * clampf(side * (pos.x + move.x * RUN_SPEED * Config.FIXED_DT), x_min, x_max)
		pos.z = clampf(pos.z + move.y * RUN_SPEED * Config.FIXED_DT, -4.7, 4.7)
		if player.input.get("jump", false) and pos.y == 0.0 and not serving:
			player.vertical_speed = JUMP_SPEED
		if pos.y > 0.0 or player.vertical_speed > 0.0:
			pos.y = maxf(0.0, pos.y + player.vertical_speed * Config.FIXED_DT)
			player.vertical_speed -= PLAYER_GRAVITY * Config.FIXED_DT
			if pos.y == 0.0:
				player.vertical_speed = 0.0
		player.pos = pos

		var state := Anim.IDLE
		if pos.y > 0.0:
			state = Anim.JUMP
		elif move.length_squared() > 0.01:
			state = Anim.RUN
		if move.length_squared() > 0.01:
			player.yaw = atan2(move.x, move.y)
		if player.anim < Anim.RECEIVE or _tick - player.anim_tick >= Config.ACTION_TICKS:
			player.animate(state, _tick)


## Advance a ballistic segment, resolving the earliest floor, net or wall contact.
func _advance_ball() -> void:
	var dt := Config.FIXED_DT
	var next := Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, dt)
	var floor_time := INF
	if next.y <= Config.BALL_RADIUS:
		var crossing := Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, Config.BALL_RADIUS)
		floor_time = clampf(crossing, 0.0, dt)

	var net_time := _net_contact_time(dt)
	var wall_time := INF
	var x_edge := Config.WORLD_HALF_LENGTH - Config.BALL_RADIUS
	var z_edge := Config.WORLD_HALF_WIDTH - Config.BALL_RADIUS
	if absf(next.x) >= x_edge:
		wall_time = (signf(next.x) * x_edge - _ball_pos.x) / _ball_vel.x
	if absf(next.z) >= z_edge:
		wall_time = minf(wall_time, (signf(next.z) * z_edge - _ball_pos.z) / _ball_vel.z)
	var travel_time := minf(dt, minf(floor_time, minf(net_time, wall_time)))
	var end := Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, travel_time)
	if _rules.phase == Phase.SERVE_IN_FLIGHT:
		var side := Config.side(_rules.serving_team)
		if end.x * side <= -NET_BALL_EDGE and _ball_pos.x * side > -NET_BALL_EDGE:
			_rules.mark_net_crossing()
	_ball_pos = end
	_ball_vel.y -= Config.GRAVITY * travel_time
	if net_time <= travel_time:
		if _rules.phase == Phase.SERVE_IN_FLIGHT:
			_rules.out_contact(Rules.Fault.NET)
		else:
			var top := Config.NET_HEIGHT + Config.BALL_RADIUS
			if absf(_ball_pos.x) < NET_BALL_EDGE - 0.0001 and _ball_vel.y < 0.0:
				_ball_pos.y = top + 0.0001
				_ball_vel.y *= -0.3
				_ball_vel.x *= 0.65
			else:
				_ball_pos.x = signf(-_ball_vel.x) * (NET_BALL_EDGE + 0.0001)
				_ball_vel.x *= -0.22
				_ball_vel.y *= 0.45
	elif wall_time <= travel_time:
		_rules.out_contact(Rules.Fault.OUT)
	elif floor_time <= travel_time:
		_ball_pos.y = Config.BALL_RADIUS
		var rallies_before := _rules.total_rallies
		var attack_team := _last_spike_team
		var was_serve := _rules.phase == Phase.SERVE_IN_FLIGHT
		var serves_before := _rules.serve_successes
		_rules.floor_contact(_ball_pos)
		if was_serve and _rules.serve_successes > serves_before:
			_serve_aces_by_team[_rules.serving_team] += 1
		if attack_team >= 0 and _rules.total_rallies > rallies_before \
			and _rules.last_fault == Rules.Fault.NONE and _rules.serving_team == attack_team:
			_skill_counts.spike_kills += 1
			_spike_kills_by_team[attack_team] += 1


func _net_contact_time(dt: float) -> float:
	# Sweep through the net slab, including a descent onto the top inside the slab.
	if is_zero_approx(_ball_vel.x):
		return INF if absf(_ball_pos.x) > NET_BALL_EDGE else _net_vertical_contact(0.0, dt)
	var first := (-NET_BALL_EDGE - _ball_pos.x) / _ball_vel.x
	var second := (NET_BALL_EDGE - _ball_pos.x) / _ball_vel.x
	var entry := maxf(0.0, minf(first, second))
	var exit_time := minf(dt, maxf(first, second))
	return _net_vertical_contact(entry, exit_time) if entry <= exit_time else INF


func _net_vertical_contact(entry: float, exit_time: float) -> float:
	var top := Config.NET_HEIGHT + Config.BALL_RADIUS
	var contact := Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, entry)
	if contact.y > top:
		entry = Predictor.time_to_height(_ball_pos, _ball_vel, Config.GRAVITY, top)
		if entry < 0.0 or entry > exit_time:
			return INF
		contact = Predictor.position_at(_ball_pos, _ball_vel, Config.GRAVITY, entry)
	return entry if absf(contact.z) <= Config.COURT_HALF_WIDTH + Config.BALL_RADIUS else INF


func _check_contacts() -> void:
	var candidates := {}
	for player in _players:
		if player.action_until <= _tick:
			continue
		var hand_height := clampf(_ball_pos.y - player.pos.y, 0.95, 1.89)
		var center := player.pos + Vector3.UP * hand_height
		var distance := center.distance_squared_to(_ball_pos)
		if distance <= 0.88 * 0.88:
			candidates[player.slot] = distance
	var slot := Rules.closest_contact(candidates)
	if slot < 0:
		return
	for candidate: int in candidates:
		_players[candidate].action_until = 0
	if _rules.try_touch(slot, _tick):
		_hit_ball(_players[slot])


func _hit_ball(player: Player) -> void:
	_last_spike_team = -1
	match _rules.team_touches:
		1:
			_skill_counts.receive_count += 1
			_animate_hit(player, Anim.RECEIVE)
			var apex := maxf(_ball_pos.y + 0.25, 3.55)
			var launch_t := sqrt(2.0 * (apex - _ball_pos.y) / Config.GRAVITY)
			var fall_t := sqrt(2.0 * (apex - Config.BALL_RADIUS) / Config.GRAVITY)
			_ball_vel = _aim_at_teammate(player, launch_t + fall_t)
		2:
			_skill_counts.toss_count += 1
			_animate_hit(player, Anim.TOSS)
			_ball_vel = _aim_at_teammate(player, 1.92, true)
		3:
			_skill_counts.three_hit_attacks += 1
			if _ball_pos.y >= 2.95:
				_skill_counts.spike_count += 1
				_last_spike_team = Config.team_of(player.slot)
				_animate_hit(player, Anim.SPIKE)
				_ball_vel = _drive_spike(player)
			else:
				_animate_hit(player, Anim.TOSS)
				_ball_vel = _aim_across_net(player, Config.ATTACK_TARGET_DEPTH, 1.4)
	_shot_lane = _rng.randf_range(-1.0, 1.0)


func _animate_hit(player: Player, state: int) -> void:
	player.action_until = 0
	player.anim = state
	player.anim_tick = _tick


func _aim_at_teammate(player: Player, duration: float, attack_set: bool = false) -> Vector3:
	var team := Config.team_of(player.slot)
	var aim := _aim_direction(player)
	var best := -INF
	var target := Vector3.ZERO
	for slot in range(6 * team, 6 * team + 6):
		if slot == player.slot:
			continue
		if attack_set and slot % 6 >= 3:
			continue
		var home: Vector3 = Config.FORMATION[slot]
		if attack_set:
			home.x = Config.side(team) * 0.60
		var offset := Config.horizontal(home - _ball_pos)
		var preference := aim.dot(offset.normalized()) - offset.length() * 0.025
		if preference > best:
			best = preference
			target = home
	return _velocity_to(target + Vector3.UP * Config.BALL_RADIUS, duration)


## Use the shortest flight that clears both net faces when physically possible.
## A contact too low or too far back can still hit the tape.
func _drive_spike(player: Player) -> Vector3:
	var depth: float = Config.ATTACK_TARGET_DEPTH
	var span := absf(_ball_pos.x) + depth
	var duration := 0.49
	for face in [-NET_BALL_EDGE, NET_BALL_EDGE]:
		var portion := (absf(_ball_pos.x) + float(face)) / span
		if portion > 0.02 and portion < 0.98:
			var straight_height := lerpf(_ball_pos.y, Config.BALL_RADIUS, portion)
			var rise := Config.NET_HEIGHT + Config.BALL_RADIUS + 0.065 - straight_height
			if rise > 0.0:
				var needed := sqrt(2.0 * rise / (Config.GRAVITY * portion * (1.0 - portion)))
				duration = maxf(duration, needed)
	return _aim_across_net(player, depth, minf(duration, 0.67))


func _aim_across_net(player: Player, depth: float, duration: float) -> Vector3:
	var side := Config.side(Config.team_of(player.slot))
	var aim := _aim_direction(player)
	var target_x := -side * depth
	if aim.x * side >= -0.05:
		# A sideways or backward input keeps its direction and can fault.
		var target := Config.horizontal(_ball_pos) + aim * (depth + absf(_ball_pos.x))
		return _velocity_to(Vector3(target.x, Config.BALL_RADIUS, target.y), duration)
	var target_z := _ball_pos.z + aim.y * (target_x - _ball_pos.x) / aim.x
	return _velocity_to(Vector3(target_x, Config.BALL_RADIUS, target_z), duration)


func _aim_direction(player: Player) -> Vector2:
	var aim: Vector2 = player.input.get("aim_dir", Vector2.ZERO)
	if aim.is_zero_approx():
		return Vector2(-Config.side(Config.team_of(player.slot)), 0.0)
	return aim.normalized()


func _velocity_to(target: Vector3, duration: float) -> Vector3:
	return (target - _ball_pos) / duration + Vector3.UP * (0.5 * Config.GRAVITY * duration)


func get_snapshot() -> Dictionary:
	var players := []
	for player in _players:
		var age := float(_tick - player.anim_tick)
		var animation_phase := fmod(age, 120.0) / 120.0
		if player.anim >= Anim.RECEIVE:
			animation_phase = clampf(age / Config.ACTION_TICKS, 0.0, 1.0)
		players.append({
			"slot": player.slot, "team": Config.team_of(player.slot), "pos": player.pos,
			"yaw": player.yaw, "anim_state": player.anim, "anim_phase": animation_phase,
		})
	var landing_time := 0.0
	var landing := _ball_pos
	if _rules.phase == Phase.SERVE_IN_FLIGHT or _rules.phase == Phase.RALLY:
		var hint := Predictor.predict(_ball_pos, _ball_vel, Config.GRAVITY)
		landing = Vector3(hint.lx, Config.BALL_RADIUS, hint.lz)
		landing_time = maxf(0.0, hint.t)
	return {
		"tick": _tick, "phase": Phase.keys()[_rules.phase], "phase_id": _rules.phase,
		"score": _rules.score.duplicate(), "set_over": is_set_over(),
		"serving_team": _rules.serving_team, "server_slot": _rules.server_slot(),
		"ball_pos": _ball_pos, "ball_vel": _ball_vel, "landing_hint": landing,
		"landing_time": landing_time, "players": players,
	}


func get_match_stats() -> Dictionary:
	return {
		"winner": _rules.winner, "score": _rules.score.duplicate(),
		"total_rallies": _rules.total_rallies, "total_touches": _rules.total_touches,
		"serve_attempts": _rules.serve_attempts, "serve_successes": _rules.serve_successes,
		"deadball_resets": _rules.deadball_resets, "errors": _errors,
		"receive_count": _skill_counts.receive_count, "toss_count": _skill_counts.toss_count,
		"spike_count": _skill_counts.spike_count, "three_hit_attacks": _skill_counts.three_hit_attacks,
		"spike_kills": _skill_counts.spike_kills,
		"spike_kills_by_team": _spike_kills_by_team.duplicate(),
		"serve_aces_by_team": _serve_aces_by_team.duplicate(),
	}
