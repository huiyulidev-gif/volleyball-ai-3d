extends SceneTree

const Policy = preload("res://core/baseline_team_policy.gd")
const Actor = preload("res://core/policies/rl_skill_policy.gd")

class Recorder extends "res://core/match_simulation.gd":
	var feeds: Array[Dictionary] = []
	var variant := ""

	func _hit_ball(player: Player) -> void:
		super._hit_ball(player)
		if _rules.team_touches != 2 or Config.team_of(player.slot) != 0:
			return
		var positions := []
		for teammate in _players:
			positions.append(_vector(teammate.pos))
		var feed := {
			"variant": variant, "pos": _vector(_ball_pos), "vel": _vector(_ball_vel),
			"players": positions, "last": _rules.last_touch, "lane": _shot_lane,
			"phase_ticks": _phase_ticks,
		}
		feeds.append(feed)

	func _vector(value: Vector3) -> Array[float]:
		return [value.x, value.y, value.z]


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 1:
		quit(2)
		return
	var sim := Recorder.new()
	sim.set_team_policy(1, Policy.new())
	for variant in ["rule", "toss", "receive_toss"]:
		var team := Policy.new()
		for skill in ["receive", "toss"]:
			if not variant.contains(skill):
				continue
			var model := Actor.new()
			if model.load_model("res://rl/models/" + skill + ".json") != OK:
				sim.free()
				quit(1)
				return
			team.set_skill_policy(skill, model)
		sim.variant = variant
		sim.set_team_policy(0, team)
		for index in range(24):
			sim.reset_match(10387 + 5837 * index)
			for tick in range(50000):
				sim.step_sim()
				if sim.is_set_over():
					break
	var file := FileAccess.open(args[0], FileAccess.WRITE)
	if file == null:
		sim.free()
		quit(1)
		return
	file.store_string(JSON.stringify(sim.feeds))
	file.close()
	print("Recorded %d actual toss trajectories" % sim.feeds.size())
	sim.free()
	quit()
