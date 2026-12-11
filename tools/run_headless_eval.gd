extends SceneTree
## Headless evaluation CLI runner for res://core/MatchSimulation.tscn.
## Usage:
##   godot --headless --path . --script tools/run_headless_eval.gd -- --eval-games=100

const MATCH_SIM_PATH := "res://core/MatchSimulation.tscn"
const REPORT_PATH := "res://tools/eval_report.json"
const FIXED_DT := 1.0 / 120.0
const MAX_TICKS_PER_SET := 72000 # 10 minutes of simulated 120Hz time

var _eval_games: int = 100
var _sim: Node = null

var _sets_completed: int = 0
var _errors: int = 0
var _deadball_resets: int = 0
var _team_a_wins: int = 0
var _team_b_wins: int = 0
var _serve_attempts: int = 0
var _serve_successes: int = 0
var _total_touches: int = 0
var _total_points: int = 0
var _total_rallies: int = 0
var _total_compute_sec: float = 0.0


func _initialize() -> void:
	_eval_games = _parse_eval_games()

	if not ResourceLoader.exists(MATCH_SIM_PATH):
		printerr("[EvalRunner] ERROR: %s does not exist." % MATCH_SIM_PATH)
		_errors += 1
		_write_report()
		quit(1)
		return

	var sim_scene := load(MATCH_SIM_PATH) as PackedScene
	if sim_scene == null:
		printerr("[EvalRunner] ERROR: Failed to load %s." % MATCH_SIM_PATH)
		_errors += 1
		_write_report()
		quit(1)
		return

	_sim = sim_scene.instantiate()
	if _sim == null:
		printerr("[EvalRunner] ERROR: Failed to instantiate MatchSimulation.")
		_errors += 1
		_write_report()
		quit(1)
		return

	root.add_child(_sim)

	for method_name in ["reset_match", "step_sim", "is_set_over", "get_match_stats"]:
		if not _sim.has_method(method_name):
			printerr("[EvalRunner] ERROR: MatchSimulation missing required method: %s" % method_name)
			_errors += 1
			_write_report()
			quit(1)
			return

	_run_eval()


func _run_eval() -> void:
	for set_idx in range(_eval_games):
		var start_usec := Time.get_ticks_usec()
		_sim.call("reset_match")

		var ticks := 0
		while not bool(_sim.call("is_set_over")) and ticks < MAX_TICKS_PER_SET:
			_sim.call("step_sim", FIXED_DT)
			ticks += 1

		var elapsed_sec := float(Time.get_ticks_usec() - start_usec) / 1_000_000.0
		_total_compute_sec += elapsed_sec
		_sets_completed += 1

		if ticks >= MAX_TICKS_PER_SET:
			_errors += 1
			printerr("[EvalRunner] Set %d timed out after %d ticks." % [set_idx + 1, ticks])

		var stats_var: Variant = _sim.call("get_match_stats")
		if stats_var is Dictionary:
			var stats: Dictionary = stats_var
			var winner := int(stats.get("winner", -1))
			if winner == 0:
				_team_a_wins += 1
			elif winner == 1:
				_team_b_wins += 1

			_errors += int(stats.get("errors", 0))
			_deadball_resets += int(stats.get("deadball_resets", 0))
			_serve_attempts += int(stats.get("serve_attempts", 0))
			_serve_successes += int(stats.get("serve_successes", 0))
			_total_touches += int(stats.get("total_touches", 0))
			_total_rallies += int(stats.get("total_rallies", 0))

			var sc: Array = stats.get("score", [0, 0])
			if sc.size() >= 2:
				_total_points += int(sc[0]) + int(sc[1])
		else:
			_errors += 1

	_finish_eval()


func _finish_eval() -> void:
	var report := _write_report()
	print("=== Headless Evaluation Summary ===")
	print("Total sets: %d" % report["total_sets"])
	print("Errors / timeouts: %d" % report["errors"])
	print("Deadball forced resets: %d" % report["deadball_resets"])
	print("Team A win rate: %.2f%% (%d/%d)" % [report["team_a_win_rate"] * 100.0, _team_a_wins, _sets_completed])
	print("Team B win rate: %.2f%% (%d/%d)" % [report["team_b_win_rate"] * 100.0, _team_b_wins, _sets_completed])
	print("Serve success rate: %.2f%% (%d/%d)" % [report["serve_success_rate"] * 100.0, _serve_successes, _serve_attempts])
	print("Avg touches per point: %.2f" % report["avg_touches_per_point"])
	print("Avg compute sec per set: %.4f s" % report["avg_compute_sec_per_set"])
	print("Total compute sec: %.4f s" % report["total_compute_sec"])
	print("Report saved to: %s" % REPORT_PATH)
	quit(0 if _errors == 0 else 1)


func _write_report() -> Dictionary:
	var total_f := maxf(float(_sets_completed), 1.0)
	var serve_rate := float(_serve_successes) / float(_serve_attempts) if _serve_attempts > 0 else 0.0
	var avg_touches := float(_total_touches) / float(_total_points) if _total_points > 0 else 0.0

	var report := {
		"total_sets": _sets_completed,
		"errors": _errors,
		"deadball_resets": _deadball_resets,
		"team_a_wins": _team_a_wins,
		"team_b_wins": _team_b_wins,
		"team_a_win_rate": float(_team_a_wins) / total_f,
		"team_b_win_rate": float(_team_b_wins) / total_f,
		"serve_attempts": _serve_attempts,
		"serve_successes": _serve_successes,
		"serve_success_rate": serve_rate,
		"total_points": _total_points,
		"total_touches": _total_touches,
		"total_rallies": _total_rallies,
		"avg_touches_per_point": avg_touches,
		"avg_compute_sec_per_set": _total_compute_sec / total_f,
		"total_compute_sec": _total_compute_sec,
	}

	var file := FileAccess.open(REPORT_PATH, FileAccess.WRITE)
	if file != null:
		file.store_string(JSON.stringify(report, "\t"))
		file.close()
	else:
		printerr("[EvalRunner] ERROR: Could not write %s" % REPORT_PATH)
	return report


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
