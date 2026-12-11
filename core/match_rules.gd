class_name MatchRules
extends RefCounted

const Config = preload("res://core/sim_config.gd")
const Phase = Config.MatchPhase

enum Fault { NONE, DOUBLE_TOUCH, FOUR_TOUCHES, OUT, NET, SERVE_WRONG_COURT, DEADBALL, SERVE_TIMEOUT }

var phase: int = Phase.SERVE_PREP
var score: Array[int] = [0, 0]
var serving_team: int = 0
var serve_order: Array[int] = [0, 0]
var winner: int = -1
var last_touch: int = -1
var team_touches: int = 0
var total_rallies: int = 0
var total_touches: int = 0
var serve_attempts: int = 0
var serve_successes: int = 0
var deadball_resets: int = 0
var last_fault: int = Fault.NONE
var _next_touch_tick: int = 0
var _flight_ticks: int = 0
var _stall_ticks: int = 0
var _serve_crossed: bool = false


func server_slot() -> int:
	return 6 * serving_team + serve_order[serving_team]


func prepare_serve() -> void:
	phase = Phase.SERVE_PREP
	last_touch = -1
	team_touches = 0
	_next_touch_tick = 0
	_flight_ticks = 0
	_stall_ticks = 0
	_serve_crossed = false


func start_serve(tick: int) -> void:
	assert(phase == Phase.SERVE_PREP)
	phase = Phase.SERVE_IN_FLIGHT
	serve_attempts += 1
	_record_touch(server_slot(), tick)


func can_touch(tick: int) -> bool:
	return tick >= _next_touch_tick and (phase == Phase.RALLY or phase == Phase.SERVE_IN_FLIGHT)


## The caller supplies only eligible players whose active strike volume overlaps the ball.
static func closest_contact(candidates: Dictionary) -> int:
	var closest := -1
	var distance := INF
	for slot: int in candidates:
		var candidate_distance: float = candidates[slot]
		if candidate_distance < distance or (candidate_distance == distance and slot < closest):
			distance = candidate_distance
			closest = slot
	return closest


func try_touch(slot: int, tick: int) -> bool:
	if not can_touch(tick):
		return false
	var team := Config.team_of(slot)
	if phase == Phase.SERVE_IN_FLIGHT:
		if team == serving_team or not _serve_crossed:
			award_point(1 - serving_team, Fault.SERVE_WRONG_COURT)
			return false
		serve_successes += 1
		phase = Phase.RALLY
	if last_touch == slot:
		award_point(1 - team, Fault.DOUBLE_TOUCH)
		return false
	if touches_for(team) >= 3:
		award_point(1 - team, Fault.FOUR_TOUCHES)
		return false
	_record_touch(slot, tick)
	return true


func touches_for(team: int) -> int:
	return team_touches if last_touch >= 0 and Config.team_of(last_touch) == team else 0


func _record_touch(slot: int, tick: int) -> void:
	team_touches = touches_for(Config.team_of(slot)) + 1
	last_touch = slot
	total_touches += 1
	_next_touch_tick = tick + Config.ACTION_TICKS


func mark_net_crossing() -> void:
	_serve_crossed = true


func floor_contact(pos: Vector3) -> void:
	# The ground contact point is in bounds on the lines.
	if absf(pos.x) > Config.COURT_HALF_LENGTH or absf(pos.z) > Config.COURT_HALF_WIDTH:
		out_contact(Fault.OUT)
		return
	var ground_team := 0 if pos.x < 0.0 else 1
	if phase == Phase.SERVE_IN_FLIGHT:
		if not _serve_crossed or ground_team == serving_team:
			award_point(1 - serving_team, Fault.SERVE_WRONG_COURT)
			return
		serve_successes += 1
	award_point(1 - ground_team)


func out_contact(fault: int) -> void:
	var fault_team := serving_team if last_touch < 0 else Config.team_of(last_touch)
	award_point(1 - fault_team, fault)


func update_watchdogs(speed: float) -> void:
	_flight_ticks += 1
	_stall_ticks = _stall_ticks + 1 if speed < Config.STALL_SPEED else 0
	if _flight_ticks > Config.RALLY_TIMEOUT_TICKS or _stall_ticks >= Config.STALL_TICKS:
		deadball_resets += 1
		out_contact(Fault.DEADBALL)


func award_point(team: int, fault: int = Fault.NONE) -> void:
	score[team] += 1
	total_rallies += 1
	last_fault = fault
	# Each team's first serve uses local slot zero. Rotate after that team serves.
	if phase != Phase.SERVE_PREP or fault == Fault.SERVE_TIMEOUT:
		serve_order[serving_team] = (serve_order[serving_team] + 1) % 6
	serving_team = team
	if score[team] >= 15 or (score[team] >= 11 and score[team] - score[1 - team] >= 2):
		winner = team
		phase = Phase.SET_OVER
	else:
		phase = Phase.POINT_SCORED
