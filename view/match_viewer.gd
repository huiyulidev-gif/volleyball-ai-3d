extends Node3D
class_name MatchViewer
## Mirrors simulation snapshots from res://core/MatchSimulation.tscn into 3D visuals and HUD.
## Supports RL vs Rule and RL vs RL modes (toggle with M) and 3 broadcast cameras (keys 1/2/3).

const MATCH_SIM_PATH := "res://core/MatchSimulation.tscn"
const ROBOT_PLAYER_SCENE := preload("res://view/RobotPlayer.tscn")
const MANIFEST_PATH := "res://rl/models/promoted_manifest.json"
const BASELINE_POLICY_PATH := "res://core/baseline_team_policy.gd"
const RL_POLICY_PATH := "res://core/policies/rl_skill_policy.gd"

enum MatchMode {
	RL_VS_RULE = 0,
	RL_VS_RL = 1,
}

enum CameraMode {
	SIDELINE = 0,
	ENDLINE = 1,
	TOP_VIEW = 2,
}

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

const CAMERA_NAMES := {
	CameraMode.SIDELINE: "Sideline",
	CameraMode.ENDLINE: "Endline",
	CameraMode.TOP_VIEW: "TopView",
}

@export var match_mode: MatchMode = MatchMode.RL_VS_RL

@onready var _camera: Camera3D = $Camera3D
@onready var _players_root: Node3D = $Players
@onready var _ball_mesh: MeshInstance3D = $Ball
@onready var _ball_shadow: MeshInstance3D = $BallShadow
@onready var _landing_marker: MeshInstance3D = $LandingMarker
@onready var _net_mesh: MeshInstance3D = $NetGroup/NetMesh
@onready var _score_label: Label = $HUD/TopBar/Panel/Margin/VBox/ScoreLabel
@onready var _status_label: Label = $HUD/TopBar/Panel/Margin/VBox/StatusLabel

var _sim: Node = null
var _player_nodes: Dictionary = {} # key: "team_slot" -> RobotPlayer
var _team_a_policy_name: String = "Rule"
var _team_b_policy_name: String = "Rule"
var _promoted_skills: Array[String] = []
var _rally_base_touches: int = 0
var _camera_mode: CameraMode = CameraMode.SIDELINE
var _cam_focus: Vector3 = Vector3.ZERO


func _ready() -> void:
	_init_net_material()
	_init_sim()


func _init_net_material() -> void:
	if _net_mesh == null:
		return
	var tex_size := 32
	var img := Image.create(tex_size, tex_size, false, Image.FORMAT_RGBA8)
	img.fill(Color(0.0, 0.0, 0.0, 0.08))
	for i in range(tex_size):
		img.set_pixel(i, 0, Color(0.92, 0.94, 0.96, 0.72))
		img.set_pixel(i, 1, Color(0.92, 0.94, 0.96, 0.45))
		img.set_pixel(0, i, Color(0.92, 0.94, 0.96, 0.72))
		img.set_pixel(1, i, Color(0.92, 0.94, 0.96, 0.45))
	var tex := ImageTexture.create_from_image(img)

	var net_mat := StandardMaterial3D.new()
	net_mat.albedo_texture = tex
	net_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	net_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	net_mat.uv1_scale = Vector3(1.0, 12.0, 92.0)
	net_mat.uv1_triplanar = true
	net_mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
	_net_mesh.material_override = net_mat


func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey):
		return
	var key_event := event as InputEventKey
	if not key_event.pressed or key_event.echo:
		return

	match key_event.keycode:
		KEY_1:
			_camera_mode = CameraMode.SIDELINE
		KEY_2:
			_camera_mode = CameraMode.ENDLINE
		KEY_3:
			_camera_mode = CameraMode.TOP_VIEW
		KEY_M:
			var next_mode := MatchMode.RL_VS_RULE if match_mode == MatchMode.RL_VS_RL else MatchMode.RL_VS_RL
			set_match_mode(next_mode)


func set_match_mode(mode: int) -> void:
	match_mode = clampi(mode, MatchMode.RL_VS_RULE, MatchMode.RL_VS_RL) as MatchMode
	_rally_base_touches = 0
	_configure_policies()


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

	if not FileAccess.file_exists(MANIFEST_PATH):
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

	var team_a: Variant = _build_rl_team(baseline_script, rl_script, manifest)
	var team_b: Variant = _build_rl_team(baseline_script, rl_script, manifest) if match_mode == MatchMode.RL_VS_RL else baseline_script.new()

	if not _promoted_skills.is_empty():
		_team_a_policy_name = "RL"
		_team_b_policy_name = "RL" if match_mode == MatchMode.RL_VS_RL else "Rule"
		_sim.call("set_team_policy", 0, team_a)
		_sim.call("set_team_policy", 1, team_b)
		if _sim.has_method("reset_match"):
			_sim.call("reset_match")


func _build_rl_team(baseline_script: GDScript, rl_script: GDScript, manifest: Dictionary) -> Variant:
	var team: Variant = baseline_script.new()
	var models: Dictionary = manifest.get("models", {})
	var loaded_skills: Array[String] = []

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
			team.call("set_skill_policy", skill, actor)
			loaded_skills.append(skill)

	if _promoted_skills.is_empty():
		_promoted_skills = loaded_skills
	return team


func _process(delta: float) -> void:
	if _sim == null or not _sim.has_method("get_snapshot"):
		return

	var snap_var: Variant = _sim.call("get_snapshot")
	if not (snap_var is Dictionary):
		return
	var snap: Dictionary = snap_var

	_update_ball(snap)
	_update_landing_marker(snap)
	_update_camera(snap, delta)
	_update_hud(snap)
	_update_players(snap)


func _update_ball(snap: Dictionary) -> void:
	var ball_pos: Variant = snap.get("ball_pos", Vector3.ZERO)
	if ball_pos is Vector3:
		var bp: Vector3 = ball_pos
		_ball_mesh.global_position = bp
		if _ball_shadow != null:
			_ball_shadow.global_position = Vector3(bp.x, 0.008, bp.z)
			var s := clampf(1.15 - bp.y * 0.1, 0.45, 1.15)
			_ball_shadow.scale = Vector3(s, 1.0, s)


func _update_landing_marker(snap: Dictionary) -> void:
	var landing_time := float(snap.get("landing_time", 0.0))
	var hint_var: Variant = snap.get("landing_hint", Vector3.ZERO)
	if landing_time > 0.0 and hint_var is Vector3:
		var hint: Vector3 = hint_var
		_landing_marker.visible = true
		_landing_marker.global_position = Vector3(hint.x, 0.015, hint.z)
		var pulse := 1.0 + 0.12 * sin(float(snap.get("tick", 0)) * 0.25)
		_landing_marker.scale = Vector3(pulse, 1.0, pulse)
	else:
		_landing_marker.visible = false


func _update_camera(snap: Dictionary, delta: float) -> void:
	if _camera == null:
		return

	var ball_pos: Vector3 = snap.get("ball_pos", Vector3.ZERO)
	var smooth := clampf(delta * 5.0, 0.0, 1.0)
	_cam_focus = _cam_focus.lerp(ball_pos, smooth)

	var target_pos := Vector3.ZERO
	var look_target := Vector3.ZERO
	var up_vec := Vector3.UP

	match _camera_mode:
		CameraMode.SIDELINE:
			# ~28% closer & slightly lower angle so articulated robot limbs are clearly visible
			var zoom_offset := clampf(_cam_focus.y * 0.28, 0.0, 1.3)
			target_pos = Vector3(_cam_focus.x * 0.48, 5.4 + zoom_offset, 9.6 - zoom_offset * 0.65)
			look_target = Vector3(_cam_focus.x * 0.72, clampf(_cam_focus.y * 0.42, 0.9, 2.3), _cam_focus.z * 0.28)
		CameraMode.ENDLINE:
			target_pos = Vector3(-13.5, 5.5 + clampf(_cam_focus.y * 0.25, 0.0, 1.3), _cam_focus.z * 0.35)
			look_target = Vector3(1.5, 1.3 + clampf(_cam_focus.y * 0.25, 0.0, 1.3), _cam_focus.z * 0.45)
		CameraMode.TOP_VIEW:
			target_pos = Vector3(0.0, 18.5, 0.0)
			look_target = Vector3(0.0, 0.0, 0.0)
			up_vec = Vector3(0.0, 0.0, -1.0)

	_camera.global_position = _camera.global_position.lerp(target_pos, clampf(delta * 6.0, 0.0, 1.0))
	_camera.look_at(look_target, up_vec)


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

	if phase == "SERVE_PREP" or phase == "POINT_SCORED":
		_rally_base_touches = total_touches

	var rally_touches := 0
	if phase == "SERVE_IN_FLIGHT" or phase == "RALLY":
		rally_touches = maxi(0, total_touches - _rally_base_touches)

	var cam_name: String = CAMERA_NAMES.get(_camera_mode, "Sideline")
	var mode_name := "%s vs %s" % [_team_a_policy_name, _team_b_policy_name]
	_status_label.text = "Phase: %s  |  Rally Touches: %d  |  Serve: Team %s #%d  |  Cam[1/2/3]: %s  |  Mode[M]: %s  |  Tick: %d" % [
		phase, rally_touches, team_name, server_slot, cam_name, mode_name, tick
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
		node.call("update_pose", anim_state, anim_phase)
		if SKILL_LABELS.has(anim_state):
			node.call("set_skill_text", SKILL_LABELS[anim_state], true)
		else:
			node.call("set_skill_text", "", false)

	for key in _player_nodes.keys():
		if not seen_keys.has(key):
			(_player_nodes[key] as Node3D).visible = false


func _get_or_create_player(key: String, team: int) -> Node3D:
	if _player_nodes.has(key):
		return _player_nodes[key] as Node3D

	var instance := ROBOT_PLAYER_SCENE.instantiate() as Node3D
	instance.name = "Player_%s" % key
	instance.call("set_team", team)
	_players_root.add_child(instance)
	_player_nodes[key] = instance
	return instance
