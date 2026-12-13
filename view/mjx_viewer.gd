extends Node3D
class_name MjxViewer
## Real-time MuJoCo MJX UDP skeleton receiver (port 4242).
## Converts MuJoCo Z-up coordinates to Godot Y-up: Godot(x, y, z) = MuJoCo(x, z, -y).

const ROBOT_PLAYER_SCENE := preload("res://view/RobotPlayer.tscn")
const UDP_PORT := 4242
const UDP_HOST := "*"

enum CameraMode {
	SIDELINE = 0,
	ENDLINE = 1,
	TOP_VIEW = 2,
	FOLLOW = 3,
}

enum RefViewMode {
	ROBOT_ONLY = 0,
	SIDE_BY_SIDE = 1,
	OVERLAID = 2,
}

const REF_VIEW_NAMES := {
	RefViewMode.ROBOT_ONLY: "RobotOnly",
	RefViewMode.SIDE_BY_SIDE: "SideBySide",
	RefViewMode.OVERLAID: "Overlaid",
}

const SIDE_BY_SIDE_OFFSET := Vector3(1.15, 0.0, 0.0)

const CAMERA_NAMES := {
	CameraMode.SIDELINE: "Sideline",
	CameraMode.ENDLINE: "Endline",
	CameraMode.TOP_VIEW: "TopView",
	CameraMode.FOLLOW: "Follow",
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
var _ref_node: Node3D = null
var _ref_view_mode: RefViewMode = RefViewMode.SIDE_BY_SIDE
var _has_ref_packet: bool = false
var _last_metrics: Dictionary = {}
var _joint_pool: Array[MeshInstance3D] = []
var _imm_mesh := ImmediateMesh.new()
var _debug_line_mat := StandardMaterial3D.new()
var _joint_sphere_mesh := SphereMesh.new()

var _camera_mode: CameraMode = CameraMode.SIDELINE
var _focus_target := Vector3.ZERO
var _single := false
var _manual := false
var _snap := true
var _yaw := 0.0
var _pitch := 0.21
var _distance := 4.0
var _silence := 0.0
var _warned := false
var _received := false
var _next_focus_log := 0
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
	_camera.make_current()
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


func _input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_RIGHT:
		_camera_mode = CameraMode.FOLLOW
		_manual = true
		_yaw -= event.relative.x * 0.006
		_pitch = clampf(_pitch + event.relative.y * 0.006, -0.12, 1.35)
		return
	if event is InputEventMouseButton and event.pressed:
		if event.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
			_camera_mode = CameraMode.FOLLOW
			_manual = true
			_distance = clampf(_distance * (0.88 if event.button_index == MOUSE_BUTTON_WHEEL_UP else 1.0 / 0.88), 1.6, 26.0)
		return
	if not (event is InputEventKey):
		return
	var ke := event as InputEventKey
	if not ke.pressed or ke.echo:
		return

	if ke.keycode in [KEY_1, KEY_2, KEY_3]:
		_manual = true
	match ke.keycode:
		KEY_F:
			_manual = false
			_camera_mode = CameraMode.FOLLOW if _single else CameraMode.SIDELINE
			_yaw = 0.0
			_pitch = 0.21
			_distance = 4.0
			_snap = true
			_update_camera(0.0)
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
		KEY_R:
			_ref_view_mode = ((int(_ref_view_mode) + 1) % 3) as RefViewMode
			if not _last_packet.is_empty():
				_apply_packet(_last_packet)


func _process(delta: float) -> void:
	_rx_timer += delta
	var newest_packet: Dictionary = {}
	while _udp.get_available_packet_count() > 0:
		var raw := _udp.get_packet().get_string_from_utf8()
		var parsed: Variant = JSON.parse_string(raw)
		if parsed is Dictionary and parsed.get("players") is Array:
			newest_packet = parsed as Dictionary
			_rx_count_window += 1

	if _rx_timer >= 0.5:
		_rx_fps = float(_rx_count_window) / _rx_timer
		_rx_count_window = 0
		_rx_timer = 0.0

	if not newest_packet.is_empty():
		_last_packet = newest_packet
		_apply_packet(_last_packet)

	_silence += delta
	if _silence > (5.0 if _received else 20.0) and not _warned:
		_warned = true
		printerr("[MjxViewer] No player packets on UDP 4242 for %.1f seconds" % _silence)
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
	var drawing := false

	var joint_idx := 0
	for p_var in players:
		if not (p_var is Dictionary):
			continue
		var p: Dictionary = p_var
		if not (p.get("root_pos") is Array) or p["root_pos"].size() < 3:
			continue
		if not (p.get("root_quat", []) is Array) or not (p.get("key_points", {}) is Dictionary):
			continue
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

		_align_player(node, root_pos, root_quat, kp_godot, p.get("feet", {}))
		focus_sum += root_pos
		focus_count += 1

		if show_debug_skeleton:
			for edge in SKELETON_EDGES:
				if kp_godot.has(edge[0]) and kp_godot.has(edge[1]):
					if not drawing:
						_imm_mesh.surface_begin(Mesh.PRIMITIVE_LINES, _debug_line_mat)
						drawing = true
					_imm_mesh.surface_add_vertex(kp_godot[edge[0]])
					_imm_mesh.surface_add_vertex(kp_godot[edge[1]])
			for k in kp_godot.keys():
				var jm := _get_joint_sphere(joint_idx)
				jm.visible = true
				jm.global_position = kp_godot[k]
				joint_idx += 1

	if drawing:
		_imm_mesh.surface_end()

	for i in range(joint_idx, _joint_pool.size()):
		_joint_pool[i].visible = false

	for pid in _player_nodes.keys():
		if not seen_ids.has(pid):
			(_player_nodes[pid] as Node3D).visible = false

	_apply_ref_player(pkt.get("ref_player", null))
	_last_metrics = pkt.get("metrics", {}) if pkt.get("metrics") is Dictionary else {}

	if focus_count > 0:
		if not _received or _warned or _last_step == 0 or _silence > 0.5:
			print("[MjxViewer] Received UDP step=%d players=%d" % [_last_step, focus_count])
		_silence = 0.0
		_warned = false
		var next_focus := focus_sum / float(focus_count)
		if _single != (focus_count == 1) or not _received or next_focus.distance_to(_focus_target) > 3.0:
			_snap = true
		_single = focus_count == 1
		if not _manual:
			_camera_mode = CameraMode.FOLLOW if _single else CameraMode.SIDELINE
		_focus_target = next_focus
		_received = true


# Xbot is authored in centimetres. Measure its actual skinned rest mesh once.
var _body_scale := 1.0
var _sole_clouds: Dictionary = {}

func _measure_xbot(rig: Skeleton3D) -> void:
	var hips := rig.to_global(rig.get_bone_global_rest(rig.find_bone("mixamorig_Hips")).origin)
	var bottom := INF
	var samples := {"l": PackedVector3Array(), "r": PackedVector3Array()}
	for child in rig.get_children():
		if not child is MeshInstance3D:
			continue
		var model := child as MeshInstance3D
		for surface in model.mesh.get_surface_count():
			var arrays := model.mesh.surface_get_arrays(surface)
			var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
			var bones: PackedInt32Array = arrays[Mesh.ARRAY_BONES]
			var weights: PackedFloat32Array = arrays[Mesh.ARRAY_WEIGHTS]
			var count := int(bones.size() / vertices.size())
			var binds: Array[Transform3D] = []
			for b in model.skin.get_bind_count():
				var idx := model.skin.get_bind_bone(b)
				if idx < 0:
					idx = rig.find_bone(model.skin.get_bind_name(b))
				binds.append(rig.global_transform * rig.get_bone_global_rest(idx) * model.skin.get_bind_pose(b))
			for i in vertices.size():
				var v := vertices[i]
				if model.to_global(v).y > hips.y - 0.80:
					continue
				var world := Vector3.ZERO
				for j in count:
					var ix := i * count + j
					world += (binds[bones[ix]] * v) * weights[ix]
				bottom = minf(bottom, world.y)
				if world.y < hips.y - 0.86:
					var side := "l" if world.x > hips.x else "r"
					samples[side].append(world)
	_body_scale = 0.98 / (hips.y - bottom)
	for side in samples:
		var prefix := "mixamorig_Left" if side == "l" else "mixamorig_Right"
		var ankle := rig.to_global(rig.get_bone_global_rest(rig.find_bone(prefix + "Foot")).origin)
		var cloud := PackedVector3Array()
		for pt in samples[side]:
			cloud.append((pt - ankle) * _body_scale)
		_sole_clouds[side] = cloud
	print("[MjxViewer] Xbot hips to sole %.5f m, scale %.5f" % [hips.y-bottom, _body_scale])


func _align_player(node: Node3D, root_pos: Vector3, quat: Quaternion, kp: Dictionary, feet: Dictionary) -> void:
	var rig := node.get_node("Xbot/Armature/Skeleton3D") as Skeleton3D
	if _sole_clouds.is_empty():
		_measure_xbot(rig)
	var model := node.get_node("Xbot") as Node3D
	model.scale = Vector3.ONE * _body_scale
	var targets := kp.duplicate()
	for side in ["l", "r"]:
		if feet.has(side):
			targets[side+"_foot"] = _mj_pos_to_godot(feet[side]["ankle"])
	node.call("apply_mjx_pose", root_pos, quat, targets)
	if not kp.has("pelvis"):
		return
	var hip_id := rig.find_bone("mixamorig_Hips")
	node.global_position += kp["pelvis"] - rig.to_global(rig.get_bone_global_pose(hip_id).origin)
	var inv := rig.global_transform.affine_inverse()
	for side in ["l", "r"]:
		var key: String = side + "_foot"
		if not kp.has(key) or not kp.has(side+"_hip") or not kp.has(side+"_knee"):
			continue
		var prefix := "mixamorig_Left" if side == "l" else "mixamorig_Right"
		var foot_id := rig.find_bone(prefix + "Foot")
		var foot := rig.get_bone_global_pose(foot_id)
		var orient := node.global_basis.orthonormalized()
		var base: Vector3 = kp[key]
		var height := maxf(base.y - 0.05, 0.)
		var ankle: Vector3 = base + Vector3.UP * .04 - orient.z * .025
		if feet.has(side):
			var packet: Dictionary = feet[side]
			var forward := _mj_pos_to_godot(packet["forward"]).normalized()
			var up := _mj_pos_to_godot(packet["up"]).normalized()
			orient = Basis(up.cross(forward), up, forward).orthonormalized()
			ankle = targets[key]
			height = maxf(0., float(packet["bottom"]))
		# Use the support point for the current pitch and roll, not a fixed ankle offset.
		var support := INF
		var vertical := orient.transposed() * Vector3.UP
		var cloud: PackedVector3Array = _sole_clouds[side]
		for pt in cloud:
			support = minf(support, vertical.dot(pt))
		ankle.y = height - support + 0.0001
		base.y = height
		kp[key] = base
		# Retain the measured hip and knee centers, aiming each segment at its
		# child. Foot orientation is independent of the calf during toe-off.
		var endpoints := [kp[side+"_hip"], kp[side+"_knee"], ankle]
		var ids := [rig.find_bone(prefix+"UpLeg"), rig.find_bone(prefix+"Leg"), foot_id]
		for i in 2:
			var bone := rig.get_bone_global_pose(ids[i])
			var axis := (bone.basis * rig.get_bone_rest(ids[i+1]).origin).normalized()
			var goal: Vector3 = (inv * endpoints[i+1] - inv * endpoints[i]).normalized()
			if not goal.is_zero_approx():
				bone.basis = Basis(Quaternion(axis, goal)) * bone.basis
			bone.origin = inv * endpoints[i]
			rig.set_bone_global_pose(ids[i], bone)
		foot.basis = inv.basis.orthonormalized() * orient * rig.get_bone_global_rest(foot_id).basis
		foot.origin = inv * ankle
		rig.set_bone_global_pose(foot_id, foot)


func _get_or_create_ref_player() -> Node3D:
	if _ref_node != null:
		return _ref_node
	var instance := ROBOT_PLAYER_SCENE.instantiate() as Node3D
	instance.name = "RefPlayer"
	_players_root.add_child(instance)
	var surf := instance.get_node_or_null("Xbot/Armature/Skeleton3D/Beta_Surface") as MeshInstance3D
	var jnts := instance.get_node_or_null("Xbot/Armature/Skeleton3D/Beta_Joints") as MeshInstance3D
	var ref_surf_mat := StandardMaterial3D.new()
	ref_surf_mat.albedo_color = Color(0.58, 0.78, 0.94, 0.42)
	ref_surf_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	ref_surf_mat.roughness = 0.35
	ref_surf_mat.depth_draw_mode = BaseMaterial3D.DEPTH_DRAW_DISABLED
	var ref_jnt_mat := StandardMaterial3D.new()
	ref_jnt_mat.albedo_color = Color(0.45, 0.55, 0.65, 0.42)
	ref_jnt_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	ref_jnt_mat.roughness = 0.45
	ref_jnt_mat.depth_draw_mode = BaseMaterial3D.DEPTH_DRAW_DISABLED
	if surf != null:
		surf.material_override = ref_surf_mat
	if jnts != null:
		jnts.material_override = ref_jnt_mat
	_ref_node = instance
	return _ref_node


func _apply_ref_player(ref_var: Variant) -> void:
	if not (ref_var is Dictionary):
		_has_ref_packet = false
		if _ref_node != null:
			_ref_node.visible = false
		return
	var ref: Dictionary = ref_var
	if not (ref.get("root_pos") is Array) or ref["root_pos"].size() < 3:
		_has_ref_packet = false
		if _ref_node != null:
			_ref_node.visible = false
		return
	_has_ref_packet = true
	var ref_node := _get_or_create_ref_player()
	if _ref_view_mode == RefViewMode.ROBOT_ONLY:
		ref_node.visible = false
		return
	ref_node.visible = true
	var offset := SIDE_BY_SIDE_OFFSET if _ref_view_mode == RefViewMode.SIDE_BY_SIDE else Vector3.ZERO
	var root_pos := _mj_pos_to_godot(ref.get("root_pos", [0.0, 0.0, 0.98])) + offset
	var root_quat := _mj_quat_to_godot(ref.get("root_quat", [1.0, 0.0, 0.0, 0.0]))
	var kp_raw: Dictionary = ref.get("key_points", {})
	var kp_godot: Dictionary = {}
	for k in kp_raw.keys():
		if kp_raw[k] is Array:
			kp_godot[k] = _mj_pos_to_godot(kp_raw[k]) + offset
	var feet_raw: Dictionary = ref.get("feet", {})
	var feet_shifted := {}
	for side in feet_raw.keys():
		if feet_raw[side] is Dictionary:
			var f: Dictionary = (feet_raw[side] as Dictionary).duplicate()
			if f.has("ankle") and f["ankle"] is Array:
				var a := f["ankle"] as Array
				# Convert offset back to MuJoCo X (+x_godot) for _mj_pos_to_godot compatibility
				f["ankle"] = [float(a[0]) + offset.x, float(a[1]) - offset.z, float(a[2]) + offset.y]
			feet_shifted[side] = f
	_align_player(ref_node, root_pos, root_quat, kp_godot, feet_shifted)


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
	var snap := _snap
	_snap = false
	_cam_focus = _focus_target if snap else _cam_focus.lerp(_focus_target, 1.0 - exp(-14.0 * delta))
	if _camera_mode == CameraMode.FOLLOW:
		var offset := Vector3(sin(_yaw) * cos(_pitch), sin(_pitch), cos(_yaw) * cos(_pitch))
		_camera.global_position = _cam_focus + offset * _distance
		_camera.look_at(_focus_target, Vector3.UP)
		if snap or _last_step >= _next_focus_log:
			_next_focus_log = _last_step + 120
			var screen := _camera.unproject_position(_focus_target)
			var center := get_viewport().get_visible_rect().get_center()
			print("[MjxViewer] Focus step=%d root=%s center_error=%.2fpx visible=%s" % [
				_last_step, _focus_target, screen.distance_to(center), _camera.is_position_in_frustum(_focus_target)])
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

	_camera.global_position = _camera.global_position.lerp(target_pos, 1.0 if snap else clampf(delta * 6.0, 0.0, 1.0))
	_camera.look_at(look_target, up_vec)


func _update_hud() -> void:
	var n_players := (_last_packet.get("players", []) as Array).size() if not _last_packet.is_empty() else 0
	var cam_name: String = CAMERA_NAMES.get(_camera_mode, "Sideline")
	var dbg := "ON" if show_debug_skeleton else "OFF"
	var ref_name: String = REF_VIEW_NAMES.get(_ref_view_mode, "SideBySide")
	var metrics_line := ""
	if not _last_metrics.is_empty():
		var jump_cm := float(_last_metrics.get("jump_cm", 0.0))
		var slip_mm := float(_last_metrics.get("foot_slip_mm", 0.0))
		var err_m := float(_last_metrics.get("ball_target_err_m", 0.0))
		metrics_line = "\nQA Metrics  |  Jump: %.1f cm  |  FootSlip: %.2f mm  |  BallErr: %.2f m" % [jump_cm, slip_mm, err_m]
	_status_label.text = (
		"MJX UDP :%d  |  Rx FPS: %.1f\n" +
		"Mode: %s  |  Step: %d  |  Players: %d  |  Ref[R]: %s\n" +
		"Debug[D]: %s  |  Cam[1/2/3]: %s  |  F: Focus  RMB: Orbit  Wheel: Zoom%s"
	) % [UDP_PORT, _rx_fps, _last_mode, _last_step, n_players, ref_name, dbg, cam_name, metrics_line]
