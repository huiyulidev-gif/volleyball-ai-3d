extends Node3D
class_name MjxViewer
## Real-time MuJoCo MJX UDP skeleton receiver (port 4242).
## Converts MuJoCo Z-up coordinates to Godot Y-up: Godot(x, y, z) = MuJoCo(x, z, -y).

const ROBOT_PLAYER_SCENE := preload("res://view/RobotPlayer.tscn")
const UDP_PORT := 4242
const UDP_HOST := "127.0.0.1"

enum CameraMode {
	SIDELINE = 0,
	ENDLINE = 1,
	TOP_VIEW = 2,
}

const CAMERA_NAMES := {
	CameraMode.SIDELINE: "Sideline",
	CameraMode.ENDLINE: "Endline",
	CameraMode.TOP_VIEW: "TopView",
}

const SKELETON_EDGES := [
	["pelvis", "torso"],
	["torso", "head"],
	["torso", "l_shoulder"],
	["l_shoulder", "l_elbow"],
	["l_elbow", "l_hand"],
	["torso", "r_shoulder"],
	["r_shoulder", "r_elbow"],
	["r_elbow", "r_hand"],
	["pelvis", "l_hip"],
	["l_hip", "l_knee"],
	["l_knee", "l_foot"],
	["pelvis", "r_hip"],
	["r_hip", "r_knee"],
	["r_knee", "r_foot"],
]

@export var show_debug_skeleton: bool = true

@onready var _camera: Camera3D = $Camera3D
@onready var _players_root: Node3D = $Players
@onready var _ball_mesh: MeshInstance3D = $Ball
@onready var _ball_shadow: MeshInstance3D = $BallShadow
@onready var _target_marker: MeshInstance3D = $TargetMarker
@onready var _net_mesh: MeshInstance3D = $NetGroup/NetMesh
@onready var _debug_lines_mesh: MeshInstance3D = $DebugSkeletonLines
@onready var _debug_joints_root: Node3D = $DebugJoints
@onready var _status_label: Label = $HUD/TopLeft/Panel/Margin/StatusLabel

var _udp := PacketPeerUDP.new()
var _player_nodes: Dictionary = {} # id -> RobotPlayer
var _joint_pool: Array[MeshInstance3D] = []
var _imm_mesh := ImmediateMesh.new()
var _debug_line_mat := StandardMaterial3D.new()
var _joint_sphere_mesh := SphereMesh.new()

var _camera_mode: CameraMode = CameraMode.SIDELINE
var _cam_focus: Vector3 = Vector3.ZERO
var _last_packet: Dictionary = {}
var _rx_count_window: int = 0
var _rx_fps: float = 0.0
var _rx_timer: float = 0.0
var _last_step: int = -1
var _last_mode: String = "waiting"


func _ready() -> void:
	_init_net_material()
	_init_debug_draw()
	_init_udp()


func _exit_tree() -> void:
	_udp.close()


func _init_udp() -> void:
	var err := _udp.bind(UDP_PORT, UDP_HOST)
	if err != OK:
		printerr("[MjxViewer] UDP bind failed on %s:%d (%s)" % [UDP_HOST, UDP_PORT, error_string(err)])
	else:
		print("[MjxViewer] Listening UDP on %s:%d" % [UDP_HOST, UDP_PORT])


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


func _init_debug_draw() -> void:
	_debug_line_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_debug_line_mat.albedo_color = Color(0.15, 1.0, 0.75)
	_debug_line_mat.no_depth_test = true
	_debug_lines_mesh.mesh = _imm_mesh

	var jmat := StandardMaterial3D.new()
	jmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	jmat.albedo_color = Color(1.0, 0.9, 0.2)
	jmat.no_depth_test = true
	_joint_sphere_mesh.radius = 0.042
	_joint_sphere_mesh.height = 0.084
	_joint_sphere_mesh.material = jmat


func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey):
		return
	var ke := event as InputEventKey
	if not ke.pressed or ke.echo:
		return

	match ke.keycode:
		KEY_1:
			_camera_mode = CameraMode.SIDELINE
		KEY_2:
			_camera_mode = CameraMode.ENDLINE
		KEY_3:
			_camera_mode = CameraMode.TOP_VIEW
		KEY_D:
			show_debug_skeleton = not show_debug_skeleton
			_debug_lines_mesh.visible = show_debug_skeleton
			_debug_joints_root.visible = show_debug_skeleton


func _process(delta: float) -> void:
	_rx_timer += delta
	var newest_packet: Dictionary = {}
	while _udp.get_available_packet_count() > 0:
		var raw := _udp.get_packet().get_string_from_utf8()
		var parsed: Variant = JSON.parse_string(raw)
		if parsed is Dictionary:
			newest_packet = parsed as Dictionary
			_rx_count_window += 1

	if _rx_timer >= 0.5:
		_rx_fps = float(_rx_count_window) / _rx_timer
		_rx_count_window = 0
		_rx_timer = 0.0

	if not newest_packet.is_empty():
		_last_packet = newest_packet
		_apply_packet(_last_packet)

	_update_camera(delta)
	_update_hud()


func _mj_pos_to_godot(arr: Array) -> Vector3:
	if arr.size() < 3:
		return Vector3.ZERO
	return Vector3(float(arr[0]), float(arr[2]), -float(arr[1]))


func _mj_quat_to_godot(arr: Array) -> Quaternion:
	if arr.size() < 4:
		return Quaternion.IDENTITY
	# MuJoCo [w, x, y, z] -> Godot(x, z, -y, w)
	return Quaternion(float(arr[1]), float(arr[3]), -float(arr[2]), float(arr[0])).normalized()


func _apply_packet(pkt: Dictionary) -> void:
	_last_step = int(pkt.get("step", 0))
	_last_mode = str(pkt.get("mode", "unknown"))

	if pkt.has("ball_pos") and pkt["ball_pos"] is Array:
		var bp := _mj_pos_to_godot(pkt["ball_pos"])
		_ball_mesh.visible = true
		_ball_mesh.global_position = bp
		_ball_shadow.visible = true
		_ball_shadow.global_position = Vector3(bp.x, 0.008, bp.z)
		var s := clampf(1.15 - bp.y * 0.1, 0.45, 1.15)
		_ball_shadow.scale = Vector3(s, 1.0, s)
	else:
		_ball_mesh.visible = false
		_ball_shadow.visible = false

	if pkt.has("target_pos") and pkt["target_pos"] is Array:
		var tp := _mj_pos_to_godot(pkt["target_pos"])
		_target_marker.visible = true
		_target_marker.global_position = Vector3(tp.x, 0.018, tp.z)
	else:
		_target_marker.visible = false

	var players: Array = pkt.get("players", [])
	var seen_ids: Dictionary = {}
	var focus_sum := Vector3.ZERO
	var focus_count := 0

	_imm_mesh.clear_surfaces()
	if show_debug_skeleton and not players.is_empty():
		_imm_mesh.surface_begin(Mesh.PRIMITIVE_LINES, _debug_line_mat)

	var joint_idx := 0
	for p_var in players:
		if not (p_var is Dictionary):
			continue
		var p: Dictionary = p_var
		var pid := int(p.get("id", 0))
		var team := clampi(int(p.get("team", 0)), 0, 1)
		seen_ids[pid] = true

		var node := _get_or_create_player(pid, team)
		node.visible = true

		var root_pos := _mj_pos_to_godot(p.get("root_pos", [0.0, 0.0, 0.98]))
		var root_quat := _mj_quat_to_godot(p.get("root_quat", [1.0, 0.0, 0.0, 0.0]))
		var kp_raw: Dictionary = p.get("key_points", {})
		var kp_godot: Dictionary = {}
		for k in kp_raw.keys():
			if kp_raw[k] is Array:
				kp_godot[k] = _mj_pos_to_godot(kp_raw[k])

		node.call("apply_mjx_pose", root_pos, root_quat, kp_godot)
		focus_sum += Vector3(root_pos.x, 1.0, root_pos.z)
		focus_count += 1

		if show_debug_skeleton:
			for edge in SKELETON_EDGES:
				if kp_godot.has(edge[0]) and kp_godot.has(edge[1]):
					_imm_mesh.surface_add_vertex(kp_godot[edge[0]])
					_imm_mesh.surface_add_vertex(kp_godot[edge[1]])
			for k in kp_godot.keys():
				var jm := _get_joint_sphere(joint_idx)
				jm.visible = true
				jm.global_position = kp_godot[k]
				joint_idx += 1

	if show_debug_skeleton and not players.is_empty():
		_imm_mesh.surface_end()

	for i in range(joint_idx, _joint_pool.size()):
		_joint_pool[i].visible = false

	for pid in _player_nodes.keys():
		if not seen_ids.has(pid):
			(_player_nodes[pid] as Node3D).visible = false

	if focus_count > 0:
		_cam_focus = _cam_focus.lerp(focus_sum / float(focus_count), 0.25)


func _get_or_create_player(pid: int, team: int) -> Node3D:
	if _player_nodes.has(pid):
		return _player_nodes[pid] as Node3D
	var instance := ROBOT_PLAYER_SCENE.instantiate() as Node3D
	instance.name = "MjxPlayer_%d" % pid
	instance.call("set_team", team)
	_players_root.add_child(instance)
	_player_nodes[pid] = instance
	return instance


func _get_joint_sphere(idx: int) -> MeshInstance3D:
	while _joint_pool.size() <= idx:
		var mi := MeshInstance3D.new()
		mi.mesh = _joint_sphere_mesh
		_debug_joints_root.add_child(mi)
		_joint_pool.append(mi)
	return _joint_pool[idx]


func _update_camera(delta: float) -> void:
	if _camera == null:
		return
	var target_pos := Vector3.ZERO
	var look_target := _cam_focus
	var up_vec := Vector3.UP

	match _camera_mode:
		CameraMode.SIDELINE:
			target_pos = Vector3(_cam_focus.x * 0.6, 3.2, 5.2 + _cam_focus.z * 0.4)
			look_target = Vector3(_cam_focus.x, 1.0, _cam_focus.z)
		CameraMode.ENDLINE:
			target_pos = Vector3(-11.0, 4.5, _cam_focus.z * 0.4)
			look_target = Vector3(0.0, 1.1, _cam_focus.z * 0.5)
		CameraMode.TOP_VIEW:
			target_pos = Vector3(_cam_focus.x, 14.0, _cam_focus.z)
			look_target = Vector3(_cam_focus.x, 0.0, _cam_focus.z)
			up_vec = Vector3(0.0, 0.0, -1.0)

	_camera.global_position = _camera.global_position.lerp(target_pos, clampf(delta * 6.0, 0.0, 1.0))
	_camera.look_at(look_target, up_vec)


func _update_hud() -> void:
	var n_players := (_last_packet.get("players", []) as Array).size() if not _last_packet.is_empty() else 0
	var cam_name: String = CAMERA_NAMES.get(_camera_mode, "Sideline")
	var dbg := "ON" if show_debug_skeleton else "OFF"
	_status_label.text = (
		"MJX UDP :%d  |  Rx FPS: %.1f\n" +
		"Mode: %s  |  Step: %d  |  Players: %d\n" +
		"Debug[D]: %s  |  Cam[1/2/3]: %s"
	) % [UDP_PORT, _rx_fps, _last_mode, _last_step, n_players, dbg, cam_name]
