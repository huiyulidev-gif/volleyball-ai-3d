class_name BallPredictor
extends RefCounted

const Config = preload("res://core/sim_config.gd")


## Time to the descending crossing of target_y. A time of -1 means no crossing.
static func time_to_height(pos: Vector3, vel: Vector3, gravity: float, target_y: float) -> float:
	if gravity <= 0.0:
		if vel.y < 0.0 and pos.y >= target_y:
			return (target_y - pos.y) / vel.y
		return 0.0 if is_equal_approx(pos.y, target_y) and is_zero_approx(vel.y) else -1.0
	var discriminant := vel.y * vel.y + 2.0 * gravity * (pos.y - target_y)
	if discriminant < 0.0:
		return -1.0
	var root := sqrt(discriminant)
	if vel.y < 0.0:
		# The equivalent quotient avoids cancellation near a descending crossing.
		return 2.0 * (pos.y - target_y) / (root - vel.y)
	return (vel.y + root) / gravity


static func predict(
	pos: Vector3, vel: Vector3, gravity: float, target_y: float = Config.BALL_RADIUS
) -> Dictionary:
	var time := time_to_height(pos, vel, gravity, target_y)
	var end := pos + vel * maxf(time, 0.0)
	return {"lx": end.x, "lz": end.z, "t": time}


static func position_at(pos: Vector3, vel: Vector3, gravity: float, time: float) -> Vector3:
	return pos + vel * time - Vector3.UP * (0.5 * gravity * time * time)
