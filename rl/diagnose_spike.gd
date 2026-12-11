extends SceneTree

const Baseline = preload("res://core/baseline_team_policy.gd")
const Actor = preload("res://core/policies/rl_skill_policy.gd")

class Instrumented extends "res://core/match_simulation.gd":
	var watched_team := 0
	var strikes := 0
	var downward := 0
	var speed_sum := 0.0
	var angle_sum := 0.0
	var pre_resolution_velocity := Vector3.ZERO

	func _advance_ball() -> void:
		super._advance_ball()
		pre_resolution_velocity = _ball_vel

	func _hit_ball(player: Player) -> void:
		super._hit_ball(player)
		pre_resolution_velocity = _ball_vel
		if Config.team_of(player.slot) != watched_team or _rules.team_touches != 3:
			return
		strikes += 1
		speed_sum += _ball_vel.length()
		angle_sum += rad_to_deg(atan2(-_ball_vel.y, Config.horizontal(_ball_vel).length()))
		if _ball_vel.y < 0.0:
			downward += 1


func _initialize() -> void:
	var actor := Actor.new()
	var args := OS.get_cmdline_user_args()
	var path := args[0] if not args.is_empty() else "res://rl/models/spike.json"
	if actor.load_model(path) != OK:
		quit(1)
		return
	var learned := Baseline.new()
	learned.set_skill_policy("spike", actor)
	var baseline := Baseline.new()
	var sim := Instrumented.new()
	var kills := 0
	var points := 0
	var touches := 0
	var deadballs := 0
	for game in range(100):
		@warning_ignore("integer_division")
		var seed_value := 4031 + 7919 * (game / 2)
		sim.watched_team = game % 2
		sim.set_team_policy(sim.watched_team, learned)
		sim.set_team_policy(1 - sim.watched_team, baseline)
		sim.reset_match(seed_value)
		for tick in range(120000):
			var side := sim._rules.serving_team
			var phase := sim._rules.phase
			var flight_ticks := sim._rules._flight_ticks
			sim.step_sim()
			if sim._rules.deadball_resets > deadballs:
				deadballs = sim._rules.deadball_resets
				print(JSON.stringify({
					"set": game + 1, "seed": seed_value, "tick": sim._tick, "phase_before": phase,
					"position": Array([sim._ball_pos.x, sim._ball_pos.y, sim._ball_pos.z]),
					"velocity": Array([sim.pre_resolution_velocity.x, sim.pre_resolution_velocity.y, sim.pre_resolution_velocity.z]),
					"flight_ticks": flight_ticks + 1, "stall_ticks": sim._rules._stall_ticks,
					"serving_team_before": side, "last_touch": sim._rules.last_touch,
					"team_touches": sim._rules.team_touches, "score_after": sim._rules.score,
				}))
			if sim.is_set_over():
				break
		if not sim.is_set_over():
			sim.free()
			quit(1)
			return
		var stats := sim.get_match_stats()
		kills += stats.spike_kills
		points += stats.total_rallies
		touches += stats.total_touches
		deadballs = 0
	print(JSON.stringify({"attacks": sim.strikes, "mean_speed": sim.speed_sum / maxi(1, sim.strikes),
		"downward_fraction": float(sim.downward) / maxi(1, sim.strikes),
		"mean_down_angle_deg": sim.angle_sum / maxi(1, sim.strikes), "spike_kills": kills,
		"touches_per_point": float(touches) / maxi(1, points)}))
	sim.free()
	quit()
