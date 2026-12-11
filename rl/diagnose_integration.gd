extends SceneTree

const Baseline = preload("res://core/baseline_team_policy.gd")
const Actor = preload("res://core/policies/rl_skill_policy.gd")
const Sim = preload("res://core/match_simulation.gd")


func _initialize() -> void:
	var variants := [
		["receive"], ["toss"], ["receive", "toss"], ["receive", "spike"],
		["receive", "serve", "spike"], ["serve", "toss", "spike"],
		["receive", "serve", "toss", "spike"],
	]
	for which: Array in variants:
		var team := Baseline.new()
		for skill: String in which:
			var actor := Actor.new()
			if actor.load_model("res://rl/models/" + skill + ".json") != OK:
				quit(1)
				return
			team.set_skill_policy(skill, actor)
		var sim := Sim.new()
		sim.set_team_policy(0, team)
		sim.set_team_policy(1, Baseline.new())
		var counts := {}
		var losses := 0
		for index in range(8):
			sim.reset_match(4031 + 7919 * index)
			var rally := 0
			for tick in range(90000):
				sim.step_sim()
				if sim._rules.total_rallies > rally:
					rally = sim._rules.total_rallies
					var rules := sim._rules
					var tag := "%s: fault=%s, last=%s, touches=%s" % [
						"won" if rules.serving_team == 0 else "lost",
						rules.last_fault, rules.last_touch, rules.team_touches,
					]
					counts[tag] = counts.get(tag, 0) + 1
				if sim.is_set_over():
					losses += 1 if sim._rules.winner == 1 else 0
					break
		print(JSON.stringify({"skills": which, "losses": losses, "points": counts}))
		sim.free()
	quit()
