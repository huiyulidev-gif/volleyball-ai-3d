extends SceneTree
## Headless 100-set RL vs RL mirror evaluation runner.
## Both Team 0 and Team 1 load all promoted skills from rl/models/promoted_manifest.json.

const MATCH_SIM_PATH := "res://core/MatchSimulation.tscn"
const MANIFEST_PATH := "res://rl/models/promoted_manifest.json"
const BASELINE_POLICY_PATH := "res://core/baseline_team_policy.gd"
const RL_POLICY_PATH := "res://core/policies/rl_skill_policy.gd"
const REPORT_PATH := "res://tools/rl_mirror_eval_report.json"

const FIXED_DT := 1.0 / 120.0
const MAX_TICKS_PER_SET := 120_000

var _eval_games: int = 100


func _initialize() -> void:
	_eval_games = _parse_eval_games()

	if not FileAccess.file_exists(MANIFEST_PATH):
		printerr("[MirrorEval] Missing manifest: %s" % MANIFEST_PATH)
		quit(1)
		return

	var manifest_var: Variant = JSON.parse_string(FileAccess.get_file_as_string(MANIFEST_PATH))
	if not (manifest_var is Dictionary):
		printerr("[MirrorEval] Invalid manifest JSON.")
		quit(1)
		return
	var manifest: Dictionary = manifest_var

	var baseline_script := load(BASELINE_POLICY_PATH) as GDScript
	var rl_script := load(RL_POLICY_PATH) as GDScript
	var sim_scene := load(MATCH_SIM_PATH) as PackedScene
	if baseline_script == null or rl_script == null or sim_scene == null:
		printerr("[MirrorEval] Failed to load required core scripts/scene.")
		quit(1)
		return

	var team_a: Variant = _build_rl_team(baseline_script, rl_script, manifest)
	var team_b: Variant = _build_rl_team(baseline_script, rl_script, manifest)
	if team_a == null or team_b == null:
		quit(1)
		return

	var sim := sim_scene.instantiate()
	root.add_child(sim)
	sim.call("set_team_policy", 0, team_a)
	sim.call("set_team_policy", 1, team_b)

	var sets_completed := 0
	var errors := 0
	var deadball_resets := 0
	var team_a_wins := 0
	var team_b_wins := 0
	var total_points := 0
	var total_touches := 0
	var total_rallies := 0
	var three_hit_attacks := 0
	var spike_kills := 0
	var serve_attempts := 0
	var serve_successes := 0
	var total_compute_sec := 0.0

	for idx in range(_eval_games):
		var start_usec := Time.get_ticks_usec()
		sim.call("reset_match", 1009 + 7919 * idx)

		var ticks := 0
		while not bool(sim.call("is_set_over")) and ticks < MAX_TICKS_PER_SET:
			sim.call("step_sim", FIXED_DT)
			ticks += 1

		total_compute_sec += float(Time.get_ticks_usec() - start_usec) / 1_000_000.0
		sets_completed += 1

		if ticks >= MAX_TICKS_PER_SET:
			errors += 1

		var stats: Dictionary = sim.call("get_match_stats")
		var winner := int(stats.get("winner", -1))
		if winner == 0:
			team_a_wins += 1
		elif winner == 1:
			team_b_wins += 1

		errors += int(stats.get("errors", 0))
		deadball_resets += int(stats.get("deadball_resets", 0))
		total_touches += int(stats.get("total_touches", 0))
		total_rallies += int(stats.get("total_rallies", 0))
		three_hit_attacks += int(stats.get("three_hit_attacks", 0))
		spike_kills += int(stats.get("spike_kills", 0))
		serve_attempts += int(stats.get("serve_attempts", 0))
		serve_successes += int(stats.get("serve_successes", 0))

		var sc: Array = stats.get("score", [0, 0])
		if sc.size() >= 2:
			total_points += int(sc[0]) + int(sc[1])

	var total_f := maxf(float(sets_completed), 1.0)
	var pts_f := maxf(float(total_points), 1.0)
	var report := {
		"mode": "RL vs RL",
		"promoted_skills": manifest.get("promoted_skills", []),
		"total_sets": sets_completed,
		"errors": errors,
		"deadball_resets": deadball_resets,
		"team_a_wins": team_a_wins,
		"team_b_wins": team_b_wins,
		"team_a_win_rate": float(team_a_wins) / total_f,
		"team_b_win_rate": float(team_b_wins) / total_f,
		"total_points": total_points,
		"total_touches": total_touches,
		"total_rallies": total_rallies,
		"avg_touches_per_point": float(total_touches) / pts_f,
		"three_hit_attacks": three_hit_attacks,
		"spike_kills": spike_kills,
		"spike_kills_per_100_points": float(spike_kills) / pts_f * 100.0,
		"serve_attempts": serve_attempts,
		"serve_successes": serve_successes,
		"serve_success_rate": float(serve_successes) / maxf(float(serve_attempts), 1.0),
		"avg_compute_sec_per_set": total_compute_sec / total_f,
		"total_compute_sec": total_compute_sec,
	}

	var f := FileAccess.open(REPORT_PATH, FileAccess.WRITE)
	if f != null:
		f.store_string(JSON.stringify(report, "\t"))
		f.close()

	print("=== RL vs RL Mirror Evaluation Summary ===")
	print("Promoted skills: %s" % JSON.stringify(report["promoted_skills"]))
	print("Total sets: %d" % sets_completed)
	print("Errors / timeouts: %d" % errors)
	print("Deadball forced resets: %d" % deadball_resets)
	print("Team A win rate: %.2f%% (%d/%d)" % [report["team_a_win_rate"] * 100.0, team_a_wins, sets_completed])
	print("Team B win rate: %.2f%% (%d/%d)" % [report["team_b_win_rate"] * 100.0, team_b_wins, sets_completed])
	print("Avg touches per point: %.2f" % report["avg_touches_per_point"])
	print("Three-hit attacks: %d" % three_hit_attacks)
	print("Spike kills: %d (%.2f per 100 points)" % [spike_kills, report["spike_kills_per_100_points"]])
	print("Serve success rate: %.2f%% (%d/%d)" % [report["serve_success_rate"] * 100.0, serve_successes, serve_attempts])
	print("Avg compute sec per set: %.4f s" % report["avg_compute_sec_per_set"])
	print("Report saved to: %s" % REPORT_PATH)
	quit(0 if errors == 0 else 1)


func _build_rl_team(baseline_script: GDScript, rl_script: GDScript, manifest: Dictionary) -> Variant:
	var team: Variant = baseline_script.new()
	var models: Dictionary = manifest.get("models", {})
	for skill_var in manifest.get("promoted_skills", []):
		var skill := str(skill_var)
		if not models.has(skill):
			printerr("[MirrorEval] Missing model entry for skill: %s" % skill)
			return null
		var path := "res://" + str(models[skill].get("path", ""))
		var actor: Variant = rl_script.new()
		if actor.call("load_model", path) != OK:
			printerr("[MirrorEval] Failed to load model: %s" % path)
			return null
		team.call("set_skill_policy", skill, actor)
	return team


func _parse_eval_games() -> int:
	var all_args: Array[String] = []
	all_args.append_array(OS.get_cmdline_user_args())
	all_args.append_array(OS.get_cmdline_args())
	for arg in all_args:
		if arg.begins_with("--eval-games="):
			var val := arg.substr("--eval-games=".length()).to_int()
			if val > 0:
				return val
	return 100
