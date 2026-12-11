extends SceneTree

const Config = preload("res://core/sim_config.gd")
const Rules = preload("res://core/match_rules.gd")
const Predictor = preload("res://core/ball_predictor.gd")
const Simulation = preload("res://core/MatchSimulation.tscn")
const Phase = Config.MatchPhase
const Baseline = preload("res://core/baseline_team_policy.gd")
const SETS := 100
const MAX_SET_TICKS := 120_000

var _passed := 0
var _failed := 0


class TimingPolicy extends "res://core/skill_policy.gd":
	var decisions: Array[int] = []

	func decide(context: Dictionary) -> Dictionary:
		if context.slot == 0:
			decisions.append(context.tick)
		return Config.PlayerInput.make(Vector2(0.0, 1.0))


func _initialize() -> void:
	_test_rules()
	_test_timing()
	print("Unit checks: %d/%d passed" % [_passed, _passed + _failed])
	if _failed > 0:
		quit(1)
		return
	_run_sets()


func _check(condition: bool, description: String) -> void:
	if condition:
		_passed += 1
		print("PASS: ", description)
	else:
		_failed += 1
		printerr("FAIL: ", description)


func _rally() -> Rules:
	var rules := Rules.new()
	rules.start_serve(0)
	rules.mark_net_crossing()
	rules.try_touch(6, 18)
	return rules


func _test_rules() -> void:
	var rules := _rally()
	var second := rules.try_touch(7, 36)
	var third := rules.try_touch(8, 54)
	var fourth := rules.try_touch(9, 72)
	_check(second and third and not fourth and rules.last_fault == Rules.Fault.FOUR_TOUCHES
		and rules.score == [1, 0] and rules.total_touches == 4, "Three touches are legal; fourth loses the point")
	rules = _rally()
	_check(not rules.try_touch(6, 35) and rules.phase == Phase.RALLY, "17th tick is still on cooldown")
	_check(not rules.try_touch(6, 36) and rules.last_fault == Rules.Fault.DOUBLE_TOUCH
		and rules.score == [1, 0], "Same player touching again after cooldown loses the point")
	_check(Rules.closest_contact({8: 0.49, 3: 0.25, 7: 0.25}) == 3
		and Rules.closest_contact({}) == -1, "Closest contact wins with deterministic slot tie-break")

	rules = _rally()
	rules.floor_contact(Vector3(-9.01, Config.BALL_RADIUS, 0))
	_check(rules.score == [1, 0] and rules.last_fault == Rules.Fault.OUT, "Beyond end line is out")
	rules = _rally()
	rules.floor_contact(Vector3(-9.0, Config.BALL_RADIUS, 4.5))
	_check(rules.score == [0, 1] and rules.last_fault == Rules.Fault.NONE, "Court corner is in")
	rules = Rules.new()
	rules.start_serve(0)
	rules.mark_net_crossing()
	rules.floor_contact(Vector3(8.0, Config.BALL_RADIUS, 4.51))
	_check(rules.score == [0, 1] and rules.serve_successes == 0, "Serve past sideline is a fault")
	rules = Rules.new()
	rules.start_serve(0)
	rules.out_contact(Rules.Fault.NET)
	_check(rules.score == [0, 1] and rules.serve_successes == 0
		and rules.last_fault == Rules.Fault.NET, "Serve into net is a fault")
	rules = Rules.new()
	rules.start_serve(0)
	rules.mark_net_crossing()
	rules.floor_contact(Vector3(9.0, Config.BALL_RADIUS, 4.5))
	_check(rules.score == [1, 0] and rules.serve_successes == 1, "Legal untouched serve counts as success")

	rules = Rules.new()
	var order: Array[int] = []
	for index in range(7):
		order.append(rules.server_slot())
		rules.start_serve(0)
		rules.award_point(0)
		rules.prepare_serve()
	_check(order == [0, 1, 2, 3, 4, 5, 0], "Server order wraps across all six slots")
	rules.start_serve(0)
	rules.award_point(1)
	rules.prepare_serve()
	_check(rules.serving_team == 1 and rules.server_slot() == 6, "Point winner serves with its own rotation")
	rules.start_serve(0)
	rules.award_point(0)
	rules.prepare_serve()
	_check(rules.server_slot() == 2, "Rotation resumes when team regains serve")

	rules = Rules.new()
	rules.score.assign([10, 9])
	rules.award_point(0)
	_check(rules.winner == 0 and rules.phase == Phase.SET_OVER, "11–9 ends the set")
	rules = Rules.new()
	rules.score.assign([10, 10])
	rules.award_point(0)
	_check(rules.winner == -1 and rules.phase == Phase.POINT_SCORED, "11–10 continues")
	rules.award_point(0)
	_check(rules.winner == 0 and rules.score == [12, 10], "12–10 wins in deuce")
	rules = Rules.new()
	rules.score.assign([14, 14])
	rules.award_point(1)
	_check(rules.winner == 1 and rules.score == [14, 15], "15-point cap ends a one-point lead")

	rules = _rally()
	for tick in range(Config.STALL_TICKS - 1):
		rules.update_watchdogs(0.049)
	_check(rules.deadball_resets == 0, "Stall below two seconds does not end rally")
	rules.update_watchdogs(0.049)
	_check(rules.deadball_resets == 1 and rules.last_fault == Rules.Fault.DEADBALL,
		"Two-second stall increments deadball counter")
	rules = _rally()
	for tick in range(Config.RALLY_TIMEOUT_TICKS):
		rules.update_watchdogs(1.0)
	_check(rules.deadball_resets == 0, "Exactly 60 seconds does not end rally")
	rules.update_watchdogs(1.0)
	_check(rules.deadball_resets == 1 and rules.last_fault == Rules.Fault.DEADBALL,
		"Rally beyond 60 seconds increments deadball counter")


func _test_timing() -> void:
	var landing := Predictor.predict(Vector3(1.0, 3.855, 2.0), Vector3(4.0, 0.0, -1.0), Config.GRAVITY)
	_check(is_equal_approx(landing.t, 1.0) and is_equal_approx(landing.lx, 5.0)
		and is_equal_approx(landing.lz, 1.0), "Analytic landing gives known position and time")
	var simulation := Simulation.instantiate()
	simulation.reset_match(1234)
	simulation.step_sim(Config.FIXED_DT / 2.0)
	_check(simulation.get_snapshot().tick == 0, "Fractional step does not advance physics yet")
	simulation.step_sim(Config.FIXED_DT * 11.5)
	var snapshot: Dictionary = simulation.get_snapshot()
	_check(snapshot.tick == 12 and snapshot.players.size() == 12, "Accumulated step uses 120 Hz and exposes 12 slots")
	simulation.reset_match(1234)
	for tick in range(12):
		simulation.step_sim()
	_check(simulation.get_snapshot() == snapshot, "Same seed and ticks yield the same snapshot")
	var policy := TimingPolicy.new()
	simulation.set_team_policy(0, policy)
	simulation.reset_match(1234)
	var start: Vector3 = simulation.get_snapshot().players[0].pos
	for tick in range(9):
		simulation.step_sim()
	var finish: Vector3 = simulation.get_snapshot().players[0].pos
	_check(policy.decisions == [0, 4, 8] and is_equal_approx(finish.z - start.z, 5.2 * 9.0 / 120.0),
		"Policy decisions run at 30 Hz and movement input persists between decisions")
	simulation.free()


func _run_sets() -> void:
	var simulation := Simulation.instantiate()
	simulation.set_team_policy(0, Baseline.new())
	simulation.set_team_policy(1, Baseline.new())
	var skill_counts := {"receive_count": 0, "toss_count": 0, "spike_count": 0, "three_hit_attacks": 0, "spike_kills": 0}
	var wins := [0, 0]
	var completed := 0
	var errors := 0
	var deadballs := 0
	var serves := 0
	var successes := 0
	var touches := 0
	var points := 0
	var elapsed_usec := 0
	for game in range(SETS):
		var started := Time.get_ticks_usec()
		simulation.reset_match(1031 + 7919 * game)
		for tick in range(MAX_SET_TICKS):
			simulation.step_sim()
			if simulation.is_set_over():
				break
		elapsed_usec += Time.get_ticks_usec() - started
		var stats: Dictionary = simulation.get_match_stats()
		if not simulation.is_set_over():
			errors += 1
			printerr("Set %d exceeded %d ticks" % [game + 1, MAX_SET_TICKS])
		else:
			completed += 1
			wins[stats.winner] += 1
		errors += stats.errors
		deadballs += stats.deadball_resets
		serves += stats.serve_attempts
		successes += stats.serve_successes
		touches += stats.total_touches
		points += stats.total_rallies
		for key: String in skill_counts:
			skill_counts[key] += stats[key]
	simulation.free()
	var seconds := float(elapsed_usec) / 1_000_000.0
	var mean_sec := seconds / SETS
	var serve_rate := float(successes) / maxi(1, serves)
	var mean_touches := float(touches) / maxi(1, points)
	print("=== Fixed-step 120 Hz / AI 30 Hz: 100-set evaluation ===")
	print("Sets completed: %d/%d | Errors/timeouts: %d | Deadball resets: %d" % [
		completed, SETS, errors, deadballs,
	])
	print("Team A/B: %d/%d wins (%.2f%% / %.2f%%)" % [
		wins[0], wins[1], 100.0 * wins[0] / SETS, 100.0 * wins[1] / SETS,
	])
	print("Serve success: %d/%d (%.2f%%)" % [successes, serves, 100.0 * serve_rate])
	print("Touches per point: %d/%d (%.4f)" % [touches, points, mean_touches])
	print("Compute time: %.4f s/set (%.4f s total)" % [mean_sec, seconds])
	var meets_targets: bool = (
		completed == SETS and errors == 0 and deadballs == 0 and mean_sec <= 4.0
		and wins[0] >= 45 and wins[0] <= 55 and serve_rate >= 0.85 and mean_touches >= 2.5
	)
	print("Skill counts: ", JSON.stringify(skill_counts))
	meets_targets = meets_targets and skill_counts.three_hit_attacks > 0 and skill_counts.spike_kills > 0
	print("Acceptance targets: ", "PASS" if meets_targets else "FAIL")
	quit(0 if meets_targets else 1)
