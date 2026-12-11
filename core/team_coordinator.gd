class_name TeamCoordinator
extends RefCounted

const Config = preload("res://core/sim_config.gd")
const Phase = Config.MatchPhase

static func assignment(context: Dictionary) -> Dictionary:
	var team: int = context.team
	var first := team * 6
	var touches: int = context.team_touches
	if context.phase == Phase.SERVE_PREP:
		var server: int = context.server_slot
		return {"slot": server if Config.team_of(server) == team else -1, "skill": "serve"}
	var landing: Vector3 = context.landing_hint
	var side := Config.side(team)
	if landing.x * side <= 0.0 or absf(landing.x) > Config.COURT_HALF_LENGTH or absf(landing.z) > Config.COURT_HALF_WIDTH:
		return {"slot": -1, "skill": ""}
	if context.phase == Phase.SERVE_IN_FLIGHT and context.serving_team == team:
		return {"slot": -1, "skill": ""}
	var last: int = context.last_touch
	var positions: PackedVector3Array = context.positions
	if touches == 1 and last != first + 1:
		return {"slot": first + 1, "skill": "toss"}
	var nearest := -1
	var best := INF
	var end := first + (3 if touches == 2 else 6)
	for slot in range(first, end):
		if slot == last:
			continue
		var distance := Config.horizontal(positions[slot] - landing).length_squared()
		if distance < best:
			best = distance
			nearest = slot
	return {"slot": nearest, "skill": ["receive", "toss", "spike"][mini(touches, 2)]}
