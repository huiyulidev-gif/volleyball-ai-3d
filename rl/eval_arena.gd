extends SceneTree

const Simulation = preload("res://core/MatchSimulation.tscn")
const Baseline = preload("res://core/baseline_team_policy.gd")
const RLPolicy = preload("res://core/policies/rl_skill_policy.gd")
const SKILLS := ["receive", "serve", "toss", "spike"]
const SETS := 100
const MAX_TICKS := 120_000
const PROMOTION_RATE := 0.55
const STRONG_DRILL_RATE := 0.85
const DIRECTORY := "res://rl/models/"
var _results_path := DIRECTORY + "arena_results.json"
var _phase_d := false
var _drill_success := {}
var _baseline: Dictionary = {}


func _initialize() -> void:
	var training_success := {}
	var resume := false
	var probe := ""
	for argument in OS.get_cmdline_user_args():
		if argument == "--resume":
			resume = true
		elif argument.begins_with("--probe="):
			probe = argument.trim_prefix("--probe=")
		elif argument == "--phase-d":
			_phase_d = true
			_results_path = DIRECTORY + "arena_results_v2.json"
		elif argument.begins_with("--training-success="):
			var supplied: Variant = JSON.parse_string(argument.trim_prefix("--training-success="))
			if supplied is Dictionary:
				training_success = supplied
	_drill_success = training_success
	if not probe.is_empty():
		if probe not in SKILLS:
			quit(2)
			return
		var skill_to_probe: Array[String] = [probe]
		var measured := _evaluate(skill_to_probe)
		print(JSON.stringify(measured))
		quit(0 if not measured.is_empty() else 1)
		return
	var hashes := {}
	for skill: String in SKILLS:
		hashes[skill] = FileAccess.get_sha256(DIRECTORY + skill + ".json")
		if hashes[skill].is_empty():
			printerr("Missing trained actor: ", skill)
			quit(1)
			return
	var results := {"model_sha256": hashes, "training_success": training_success, "matchups": {}}
	if resume and FileAccess.file_exists(_results_path):
		var saved: Variant = JSON.parse_string(FileAccess.get_file_as_string(_results_path))
		if saved is Dictionary and saved.get("model_sha256") == hashes and saved.get("training_success") == training_success:
			results = saved
		elif _phase_d and saved is Dictionary and saved.get("matchups") is Dictionary:
			var previous_hashes: Dictionary = saved.get("model_sha256", {})
			for name: String in saved.matchups:
				var prior: Dictionary = saved.matchups[name]
				var same_models := true
				for skill: String in prior.skills:
					same_models = same_models and previous_hashes.get(skill) == hashes[skill]
				if same_models:
					results.matchups[name] = prior

	if _phase_d:
		var no_models: Array[String] = []
		if not _ensure_matchup(results, "baseline", no_models):
			quit(1)
			return
		_baseline = results.matchups.baseline

	var individual: Array[String] = []
	var candidates: Array[String] = []
	for skill: String in SKILLS:
		var isolated: Array[String] = [skill]
		if not _ensure_matchup(results, skill, isolated):
			quit(1)
			return
		var record: Dictionary = results.matchups[skill]
		if record.passed:
			individual.append(skill)
		if record.passed or training_success.get(skill, 0.0) >= STRONG_DRILL_RATE:
			candidates.append(skill)

	if _phase_d:
		candidates.assign(SKILLS)
	if not _ensure_matchup(results, "integrated", candidates):
		quit(1)
		return
	var integrated: Dictionary = results.matchups.integrated
	var combined_pass: bool = integrated.passed and not candidates.is_empty()
	var all_stable := true
	for record: Dictionary in results.matchups.values():
		all_stable = all_stable and record.completed == SETS and record.errors == 0 and record.deadball_resets == 0
	var complete: bool = combined_pass and (not _phase_d or (all_stable and "receive" in individual and "spike" in individual))
	var promoted := individual.duplicate()
	if complete:
		for skill in candidates:
			if skill not in promoted:
				promoted.append(skill)
	var model_files := {}
	for skill in promoted:
		model_files[skill] = {"path": "rl/models/" + skill + ".json", "sha256": hashes[skill]}
	var manifest := {
		"sets_per_matchup": SETS, "win_rate_threshold": PROMOTION_RATE,
		"drill_candidate_threshold": STRONG_DRILL_RATE,
		"individual_passes": individual, "integrated_candidates": candidates,
		"integrated_passed": combined_pass,
		"promoted_skills": promoted, "models": model_files,
	}
	if _phase_d:
		manifest["phase"] = "D"
		manifest["integrated_win_rate_threshold"] = 0.70
		manifest["receive_drill_success_threshold"] = 0.80
		manifest["all_matchups_stable"] = all_stable
		manifest["four_skill_promotion_passed"] = complete
	if not _save_json(DIRECTORY + "promoted_manifest.json", manifest):
		quit(1)
		return
	print("Promotion manifest: ", JSON.stringify(manifest))
	quit(0)


func _ensure_matchup(results: Dictionary, name: String, skills: Array[String]) -> bool:
	if results.matchups.has(name) and results.matchups[name].skills == skills:
		var restored: Dictionary = results.matchups[name]
		restored.passed = _passes(name, restored)
		print("Restored ", name, ": ", JSON.stringify(restored))
		return _save_json(_results_path, results)
	var record := _evaluate(skills)
	if record.is_empty():
		return false
	record.passed = _passes(name, record)
	results.matchups[name] = record
	print(name, ": ", JSON.stringify(record))
	return _save_json(_results_path, results)


func _evaluate(skills: Array[String]) -> Dictionary:
	var learned := Baseline.new()
	var rules := Baseline.new()
	for skill in skills:
		var actor := RLPolicy.new()
		var status := actor.load_model(DIRECTORY + skill + ".json")
		if status != OK:
			printerr("Failed to load ", skill, ": ", error_string(status))
			return {}
		learned.set_skill_policy(skill, actor)

	var simulation := Simulation.instantiate()
	var record := {"skills": skills, "completed": 0, "rl_wins": 0, "rule_wins": 0,
		"errors": 0, "deadball_resets": 0, "total_touches": 0, "points": 0,
		"three_hit_attacks": 0, "spike_kills": 0,
		"rl_spike_kills": 0, "rule_spike_kills": 0, "rl_aces": 0, "rule_aces": 0}
	var started := Time.get_ticks_usec()
	for index in range(SETS):
		var rl_team := index % 2
		@warning_ignore("integer_division")
		var seed_value := 4031 + 7919 * (index / 2)
		simulation.set_team_policy(rl_team, learned)
		simulation.set_team_policy(1 - rl_team, rules)
		simulation.reset_match(seed_value)
		for tick in range(MAX_TICKS):
			simulation.step_sim()
			if simulation.is_set_over():
				break
		var stats: Dictionary = simulation.get_match_stats()
		if simulation.is_set_over():
			record.completed += 1
			if stats.winner == rl_team:
				record.rl_wins += 1
			else:
				record.rule_wins += 1
		else:
			record.errors += 1
		for field in ["errors", "deadball_resets", "total_touches", "three_hit_attacks", "spike_kills"]:
			record[field] += stats[field]
		record.points += stats.total_rallies
		record.rl_spike_kills += stats.spike_kills_by_team[rl_team]
		record.rule_spike_kills += stats.spike_kills_by_team[1 - rl_team]
		record.rl_aces += stats.serve_aces_by_team[rl_team]
		record.rule_aces += stats.serve_aces_by_team[1 - rl_team]
	simulation.free()
	record.seconds = (Time.get_ticks_usec() - started) / 1_000_000.0
	record.win_rate = float(record.rl_wins) / SETS
	record.mean_touches = float(record.total_touches) / maxi(1, record.points)
	return record


func _passes(name: String, record: Dictionary) -> bool:
	var healthy: bool = record.completed == SETS and record.errors == 0
	if not _phase_d:
		return healthy and record.win_rate >= PROMOTION_RATE
	if not healthy or record.deadball_resets != 0:
		return false
	match name:
		"baseline":
			return true
		"integrated":
			return record.win_rate >= 0.70
		"receive":
			return record.win_rate >= PROMOTION_RATE and _drill_success.get("receive", 0.0) >= 0.80
		"spike":
			var rate := float(record.rl_spike_kills) / maxi(1, record.points)
			var baseline_rate := float(_baseline.rl_spike_kills) / maxi(1, _baseline.points)
			return record.win_rate >= PROMOTION_RATE and rate > baseline_rate \
				and rate >= baseline_rate * 1.20 and record.mean_touches <= _baseline.mean_touches * 1.10
		_:
			return record.win_rate >= PROMOTION_RATE


func _save_json(path: String, contents: Dictionary) -> bool:
	var temp := path + ".tmp"
	var file := FileAccess.open(temp, FileAccess.WRITE)
	if file == null:
		printerr("Unable to write ", temp)
		return false
	file.store_string(JSON.stringify(contents, "\t") + "\n")
	file.close()
	var status := DirAccess.rename_absolute(ProjectSettings.globalize_path(temp), ProjectSettings.globalize_path(path))
	if status != OK:
		printerr("Unable to publish ", path, ": ", error_string(status))
	return status == OK
