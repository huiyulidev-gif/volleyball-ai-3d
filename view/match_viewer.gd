extends Node3D
class_name MatchViewer
## Mirrors simulation snapshots from res://core/MatchSimulation.tscn into 3D visuals and HUD.
## Loads promoted RL policies from rl/models/promoted_manifest.json for Team 0 vs Rule Team 1.

const MATCH_SIM_PATH := "res://core/MatchSimulation.tscn"
const HUMANOID_SCENE := preload("res://view/humanoid_prototype.tscn")
const MANIFEST_PATH := "res://rl/models/promoted_manifest.json"
const BASELINE_POLICY_PATH := "res://core/baseline_team_policy.gd"
const RL_POLICY_PATH := "res://core/policies/rl_skill_policy.gd"

enum AnimState {
	IDLE = 0,
	RUN = 1,
	JUMP = 2,
	RECEIVE = 3,
	TOSS = 4,
	SPIKE = 5,
	SERVE = 6,
	DIVE = 7,
}

const SKILL_LABELS := {
	AnimState.RECEIVE: "RECEIVE",
	AnimState.TOSS: "TOSS",
	AnimState.SPIKE: "SPIKE",
	AnimState.SERVE: "SERVE",
}

@export var use_promoted_rl: bool = true

@onready var _players_root: Node3D = $Players
@onready var _ball_mesh: MeshInstance3D = $Ball
@onready var _landing_marker: MeshInstance3D = $LandingMarker
@onready var _score_label: Label = $HUD/TopBar/Panel/Margin/VBox/ScoreLabel
@onready var _status_label: Label = $HUD/TopBar/Panel/Margin/VBox/StatusLabel

var _sim: Node = null
var _player_nodes: Dictionary = {} # key: "team_slot" -> CharacterBody3D
var _team_materials: Array[StandardMaterial3D] = []
var _team_a_policy_name: String = "Rule"
var _team_b_policy_name: String = "Rule"
var _promoted_skills: Array[String] = []
var _rally_base_touches: int = 0
var _last_phase: String = ""


func _ready() -> void:
	_init_materials()
	_init_sim()


func _init_materials() -> void:
	var mat_blue := StandardMaterial3D.new()
	mat_blue.albedo_color = Color(0.18, 0.48, 0.95)
	mat_blue.roughness = 0.6

	var mat_red := StandardMaterial3D.new()
	mat_red.albedo_color = Color(0.92, 0.24, 0.22)
	mat_red.roughness = 0.6

	_team_materials = [mat_blue, mat_red]


func _init_sim() -> void:
	if not ResourceLoader.exists(MATCH_SIM_PATH):
		_status_label.text = "Waiting for res://core/MatchSimulation.tscn"
		return

	var packed := load(MATCH_SIM_PATH) as PackedScene
	if packed == null:
		_status_label.text = "Failed to load MatchSimulation.tscn"
		return

	_sim = packed.instantiate()
	add_child(_sim)
	_configure_policies()
	_status_label.text = "Simulation connected (%s vs %s)" % [_team_a_policy_name, _team_b_policy_name]


func _configure_policies() -> void:
	if _sim == null or not _sim.has_method("set_team_policy"):
		return

	if not use_promoted_rl or not FileAccess.file_exists(MANIFEST_PATH):
		return
	if not ResourceLoader.exists(BASELINE_POLICY_PATH) or not ResourceLoader.exists(RL_POLICY_PATH):
		return

	var manifest_text := FileAccess.get_file_as_string(MANIFEST_PATH)
	var parsed: Variant = JSON.parse_string(manifest_text)
	if not (parsed is Dictionary):
		return
	var manifest: Dictionary = parsed

	var baseline_script := load(BASELINE_POLICY_PATH) as GDScript
	var rl_script := load(RL_POLICY_PATH) as GDScript
	if baseline_script == null or rl_script == null:
		return

	var rl_team: Variant = baseline_script.new()
	var rule_team: Variant = baseline_script.new()
	var models: Dictionary = manifest.get("models", {})
	_promoted_skills.clear()

	for skill_var in manifest.get("promoted_skills", []):
		var skill := str(skill_var)
		if not models.has(skill):
			continue
		var entry: Dictionary = models[skill]
		var model_path := "res://" + str(entry.get("path", ""))
		if not FileAccess.file_exists(model_path):
			continue
		var actor: Variant = rl_script.new()
		if actor.call("load_model", model_path) == OK:
			rl_team.call("set_skill_policy", skill, actor)
			_promoted_skills.append(skill)

	if not _promoted_skills.is_empty():
		_team_a_policy_name = "RL"
		_team_b_policy_name = "Rule"
		_sim.call("set_team_policy", 0, rl_team)
		_sim.call("set_team_policy", 1, rule_team)
		if _sim.has_method("reset_match"):
			_sim.call("reset_match")


func _process(_delta: float) -> void:
	if _sim == null or not _sim.has_method("get_snapshot"):
		return

	var snap_var: Variant = _sim.call("get_snapshot")
	if not (snap_var is Dictionary):
		return
	var snap: Dictionary = snap_var

	_update_ball(snap)
	_update_landing_marker(snap)
	_update_hud(snap)
	_update_players(snap)


func _update_ball(snap: Dictionary) -> void:
	var ball_pos: Variant = snap.get("ball_pos", Vector3.ZERO)
	if ball_pos is Vector3:
		_ball_mesh.global_position = ball_pos


func _update_landing_marker(snap: Dictionary) -> void:
	var landing_time := float(snap.get("landing_time", 0.0))
	var hint_var: Variant = snap.get("landing_hint", Vector3.ZERO)
	if landing_time > 0.0 and hint_var is Vector3:
		var hint: Vector3 = hint_var
		_landing_marker.visible = true
		_landing_marker.global_position = Vector3(hint.x, 0.02, hint.z)
		var pulse := 1.0 + 0.12 * sin(float(snap.get("tick", 0)) * 0.25)
		_landing_marker.scale = Vector3(pulse, 1.0, pulse)
	else:
		_landing_marker.visible = false


func _update_hud(snap: Dictionary) -> void:
	var score_arr: Array = snap.get("score", [0, 0])
	var score_a := int(score_arr[0]) if score_arr.size() > 0 else 0
	var score_b := int(score_arr[1]) if score_arr.size() > 1 else 0
	_score_label.text = "TEAM A [%s] (BLUE)  %d  :  %d  TEAM B [%s] (RED)" % [
		_team_a_policy_name, score_a, score_b, _team_b_policy_name
	]

	var tick := int(snap.get("tick", 0))
	var phase := str(snap.get("phase", "-"))
	var serving_team := int(snap.get("serving_team", 0))
	var server_slot := int(snap.get("server_slot", 0))
	var team_name := "A" if serving_team == 0 else "B"

	var total_touches := 0
	if _sim.has_method("get_match_stats"):
		var stats_var: Variant = _sim.call("get_match_stats")
		if stats_var is Dictionary:
			total_touches = int((stats_var as Dictionary).get("total_touches", 0))

	if phase == "SERVE_PREP" or phase == "POINT_SCORED" or (phase != _last_phase and phase == "SERVE_IN_FLIGHT"):
		if phase == "SERVE_PREP" or phase == "POINT_SCORED":
			_rally_base_touches = total_touches
	_last_phase = phase

	var rally_touches := 0
	if phase == "SERVE_IN_FLIGHT" or phase == "RALLY":
		rally_touches = maxi(0, total_touches - _rally_base_touches)

	var skills_str := ",".join(_promoted_skills) if not _promoted_skills.is_empty() else "none"
	_status_label.text = "Phase: %s  |  Rally Touches: %d  |  Serve: Team %s #%d  |  RL[%s]  |  Tick: %d" % [
		phase, rally_touches, team_name, server_slot, skills_str, tick
	]


func _update_players(snap: Dictionary) -> void:
	var players: Array = snap.get("players", [])
	var seen_keys: Dictionary = {}

	for p_var in players:
		if not (p_var is Dictionary):
			continue
		var p: Dictionary = p_var
		var team := clampi(int(p.get("team", 0)), 0, 1)
		var slot := int(p.get("slot", 0))
		var key := "%d_%d" % [team, slot]
		seen_keys[key] = true

		var node := _get_or_create_player(key, team)
		node.visible = true

		var pos_var: Variant = p.get("pos", Vector3.ZERO)
		if pos_var is Vector3:
			node.global_position = pos_var
		node.rotation = Vector3(0.0, float(p.get("yaw", 0.0)), 0.0)

		var anim_state := int(p.get("anim_state", AnimState.IDLE))
		var anim_phase := float(p.get("anim_phase", 0.0))
		_apply_procedural_pose(node, anim_state, anim_phase)
		_update_player_skill_label(node, anim_state)

	for key in _player_nodes.keys():
		if not seen_keys.has(key):
			(_player_nodes[key] as Node3D).visible = false


func _get_or_create_player(key: String, team: int) -> CharacterBody3D:
	if _player_nodes.has(key):
		return _player_nodes[key] as CharacterBody3D

	var instance := HUMANOID_SCENE.instantiate() as CharacterBody3D
	instance.name = "Player_%s" % key
	_players_root.add_child(instance)
	_apply_team_material(instance, _team_materials[team])

	var skill_label := Label3D.new()
	skill_label.name = "SkillLabel"
	skill_label.position = Vector3(0.0, 2.4, 0.0)
	skill_label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	skill_label.font_size = 96
	skill_label.outline_size = 18
	skill_label.modulate = Color(1.0, 0.96, 0.45) if team == 0 else Color(1.0, 0.85, 0.85)
	skill_label.visible = false
	instance.add_child(skill_label)

	_player_nodes[key] = instance
	return instance


func _update_player_skill_label(player_node: Node, anim_state: int) -> void:
	var label := player_node.get_node_or_null("SkillLabel") as Label3D
	if label == null:
		return
	if SKILL_LABELS.has(anim_state):
		label.text = SKILL_LABELS[anim_state]
		label.visible = true
	else:
		label.visible = false


func _apply_team_material(player_node: Node, mat: StandardMaterial3D) -> void:
	var visual_root := player_node.get_node_or_null("VisualRoot")
	if visual_root == null:
		return
	for child in visual_root.get_children():
		if child is MeshInstance3D:
			(child as MeshInstance3D).material_override = mat


func _apply_procedural_pose(player_node: Node, anim_state: int, anim_phase: float) -> void:
	var visual_root := player_node.get_node_or_null("VisualRoot") as Node3D
	if visual_root == null:
		return

	var torso := visual_root.get_node_or_null("Torso") as Node3D
	var head := visual_root.get_node_or_null("Head") as Node3D
	var left_arm := visual_root.get_node_or_null("LeftArm") as Node3D
	var right_arm := visual_root.get_node_or_null("RightArm") as Node3D
	if torso == null or head == null or left_arm == null or right_arm == null:
		return

	# Reset to neutral baseline before applying state-specific pose
	visual_root.position = Vector3.ZERO
	visual_root.rotation = Vector3.ZERO
	torso.position = Vector3(0.0, 0.85, 0.0)
	torso.rotation = Vector3.ZERO
	head.position = Vector3(0.0, 1.6, 0.0)
	left_arm.position = Vector3(-0.32, 1.05, 0.0)
	left_arm.rotation = Vector3(0.0, 0.0, 0.26)
	right_arm.position = Vector3(0.32, 1.05, 0.0)
	right_arm.rotation = Vector3(0.0, 0.0, -0.26)

	var p := clampf(anim_phase, 0.0, 1.0)

	match anim_state:
		AnimState.IDLE:
			var breathe := sin(p * TAU) * 0.025
			visual_root.position.y = breathe
		AnimState.RUN:
			var swing := sin(p * TAU)
			visual_root.position.y = absf(swing) * 0.08
			torso.rotation.x = 0.14
			left_arm.rotation = Vector3(swing * 0.85, 0.0, 0.22)
			right_arm.rotation = Vector3(-swing * 0.85, 0.0, -0.22)
		AnimState.JUMP:
			visual_root.position.y = 0.12
			left_arm.position = Vector3(-0.28, 1.48, -0.08)
			left_arm.rotation = Vector3(-2.6, 0.0, 0.15)
			right_arm.position = Vector3(0.28, 1.48, -0.08)
			right_arm.rotation = Vector3(-2.6, 0.0, -0.15)
		AnimState.RECEIVE:
			visual_root.position.y = -0.22
			torso.rotation.x = 0.35
			head.position = Vector3(0.0, 1.52, -0.18)
			left_arm.position = Vector3(-0.14, 0.92, -0.34)
			left_arm.rotation = Vector3(-1.15, -0.25, 0.32)
			right_arm.position = Vector3(0.14, 0.92, -0.34)
			right_arm.rotation = Vector3(-1.15, 0.25, -0.32)
		AnimState.TOSS:
			var push := sin(p * PI) * 0.1
			visual_root.position.y = -0.08 + push
			left_arm.position = Vector3(-0.18, 1.58 + push, -0.18)
			left_arm.rotation = Vector3(-2.3, -0.2, 0.1)
			right_arm.position = Vector3(0.18, 1.58 + push, -0.18)
			right_arm.rotation = Vector3(-2.3, 0.2, -0.1)
		AnimState.SPIKE:
			var strike := lerpf(-2.9, -0.6, p)
			torso.rotation.x = lerpf(-0.22, 0.3, p)
			left_arm.position = Vector3(-0.26, 1.2, -0.18)
			left_arm.rotation = Vector3(-1.2, 0.0, 0.3)
			right_arm.position = Vector3(0.3, 1.42, -0.12)
			right_arm.rotation = Vector3(strike, 0.0, -0.2)
		AnimState.SERVE:
			var serve_swing := lerpf(-2.6, -0.7, p)
			torso.rotation.x = lerpf(-0.15, 0.22, p)
			left_arm.position = Vector3(-0.24, 1.35, -0.25)
			left_arm.rotation = Vector3(-1.8, 0.0, 0.15)
			right_arm.position = Vector3(0.32, 1.32, -0.1)
			right_arm.rotation = Vector3(serve_swing, 0.0, -0.25)
		AnimState.DIVE:
			visual_root.position = Vector3(0.0, 0.28, -0.2)
			visual_root.rotation.x = 1.25
			left_arm.position = Vector3(-0.2, 1.45, -0.25)
			left_arm.rotation = Vector3(-2.6, 0.0, 0.1)
			right_arm.position = Vector3(0.2, 1.45, -0.25)
			right_arm.rotation = Vector3(-2.6, 0.0, -0.1)
