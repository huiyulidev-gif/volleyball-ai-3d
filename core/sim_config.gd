class_name SimConfig
extends RefCounted

const COURT_HALF_LENGTH := 9.0
const COURT_HALF_WIDTH := 4.5
const NET_HEIGHT := 2.43
const NET_THICKNESS := 0.1
const WORLD_HALF_LENGTH := 13.0
const WORLD_HALF_WIDTH := 8.0

const PHYSICS_HZ := 120
const FIXED_DT := 1.0 / 120.0
const AI_DECISION_INTERVAL := 4
const GRAVITY := 7.35
const BALL_RADIUS := 0.18
const LINEAR_DAMP := 0.0
const ACTION_TICKS := 18
const RALLY_TIMEOUT_TICKS := 60 * PHYSICS_HZ
const STALL_TICKS := 2 * PHYSICS_HZ
const STALL_SPEED := 0.05
const SERVE_TARGET_DEPTH := 6.8
const ATTACK_TARGET_DEPTH := 4.35

const FORMATION := [
	Vector3(-2.0, 0, -2.8), Vector3(-2.0, 0, 0), Vector3(-2.0, 0, 2.8),
	Vector3(-6.2, 0, -2.8), Vector3(-6.2, 0, 0), Vector3(-6.2, 0, 2.8),
	Vector3(2.0, 0, -2.8), Vector3(2.0, 0, 0), Vector3(2.0, 0, 2.8),
	Vector3(6.2, 0, -2.8), Vector3(6.2, 0, 0), Vector3(6.2, 0, 2.8),
]

enum AnimState { IDLE, RUN, JUMP, RECEIVE, TOSS, SPIKE, SERVE, DIVE }
enum MatchPhase { SERVE_PREP, SERVE_IN_FLIGHT, RALLY, POINT_SCORED, SET_OVER }

class PlayerInput:
	static func make(
		move_dir: Vector2 = Vector2.ZERO, jump: bool = false,
		action: bool = false, aim_dir: Vector2 = Vector2.ZERO
	) -> Dictionary:
		return {"move_dir": move_dir, "jump": jump, "action": action, "aim_dir": aim_dir}


static func team_of(slot: int) -> int:
	return 0 if slot < 6 else 1


static func side(team: int) -> float:
	return -1.0 if team == 0 else 1.0


static func horizontal(pos: Vector3) -> Vector2:
	return Vector2(pos.x, pos.z)
