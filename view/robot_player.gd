extends Node3D
class_name RobotPlayer
## Rigged humanoid robot controller for Xbot.glb with team materials,
## AnimationPlayer locomotion, and procedural Skeleton3D volleyball poses.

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

@onready var _xbot: Node3D = $Xbot
@onready var _anim_player: AnimationPlayer = $Xbot/AnimationPlayer
@onready var _skeleton: Skeleton3D = $Xbot/Armature/Skeleton3D
@onready var _surface_mesh: MeshInstance3D = $Xbot/Armature/Skeleton3D/Beta_Surface
@onready var _joints_mesh: MeshInstance3D = $Xbot/Armature/Skeleton3D/Beta_Joints
@onready var _skill_label: Label3D = $SkillLabel

var _bones: Dictionary = {}
var _current_anim: String = ""
var _team: int = 0


func _ready() -> void:
	_cache_bones()
	_ensure_looping_anims()
	apply_team_colors(_team)


func _cache_bones() -> void:
	if _skeleton == null:
		return
	var names := [
		"mixamorig_Hips",
		"mixamorig_Spine",
		"mixamorig_Spine1",
		"mixamorig_Spine2",
		"mixamorig_Neck",
		"mixamorig_LeftShoulder",
		"mixamorig_LeftArm",
		"mixamorig_LeftForeArm",
		"mixamorig_RightShoulder",
		"mixamorig_RightArm",
		"mixamorig_RightForeArm",
		"mixamorig_LeftUpLeg",
		"mixamorig_LeftLeg",
		"mixamorig_RightUpLeg",
		"mixamorig_RightLeg",
	]
	for bname in names:
		var idx := _skeleton.find_bone(bname)
		if idx >= 0:
			_bones[bname] = idx


func _ensure_looping_anims() -> void:
	if _anim_player == null:
		return
	for anim_name in ["idle", "run", "walk"]:
		if _anim_player.has_animation(anim_name):
			var anim := _anim_player.get_animation(anim_name)
			if anim != null:
				anim.loop_mode = Animation.LOOP_LINEAR


func set_team(team: int) -> void:
	_team = clampi(team, 0, 1)
	if is_inside_tree():
		apply_team_colors(_team)


func apply_team_colors(team: int) -> void:
	var outer_mat := StandardMaterial3D.new()
	outer_mat.albedo_color = Color(0.14, 0.46, 0.96) if team == 0 else Color(0.92, 0.22, 0.20)
	outer_mat.metallic = 0.45
	outer_mat.roughness = 0.28

	var joint_mat := StandardMaterial3D.new()
	joint_mat.albedo_color = Color(0.16, 0.18, 0.22)
	joint_mat.metallic = 0.65
	joint_mat.roughness = 0.35

	if _surface_mesh != null:
		_surface_mesh.material_override = outer_mat
	if _joints_mesh != null:
		_joints_mesh.material_override = joint_mat
	if _skill_label != null:
		_skill_label.modulate = Color(0.65, 0.88, 1.0) if team == 0 else Color(1.0, 0.72, 0.72)


func set_skill_text(text: String, show: bool) -> void:
	if _skill_label == null:
		return
	_skill_label.text = text
	_skill_label.visible = show


func update_pose(anim_state: int, anim_phase: float) -> void:
	if _skeleton == null or _anim_player == null:
		return

	var p := clampf(anim_phase, 0.0, 1.0)

	if anim_state == AnimState.IDLE:
		_xbot.position = Vector3(0.0, 0.0032, 0.0)
		_xbot.rotation = Vector3.ZERO
		_play_clip("idle", 1.0)
		return
	elif anim_state == AnimState.RUN:
		_xbot.position = Vector3(0.0, 0.0032, 0.0)
		_xbot.rotation = Vector3.ZERO
		_play_clip("run", 1.25)
		return

	# For action / jump states, stop clip and apply crisp procedural skeleton poses
	if _anim_player.is_playing():
		_anim_player.stop()
	_current_anim = ""
	_skeleton.reset_bone_poses()
	_xbot.position = Vector3(0.0, 0.0032, 0.0)
	_xbot.rotation = Vector3.ZERO

	match anim_state:
		AnimState.JUMP:
			_apply_jump_pose()
		AnimState.RECEIVE:
			_apply_receive_pose(p)
		AnimState.TOSS:
			_apply_toss_pose(p)
		AnimState.SPIKE:
			_apply_spike_pose(p)
		AnimState.SERVE:
			_apply_serve_pose(p)
		AnimState.DIVE:
			_apply_dive_pose()


func _play_clip(clip_name: String, speed: float) -> void:
	if _current_anim == clip_name and _anim_player.is_playing():
		return
	if _anim_player.has_animation(clip_name):
		_current_anim = clip_name
		_anim_player.play(clip_name, 0.12, speed)


func _rot_bone(bone_name: String, euler_deg: Vector3) -> void:
	if not _bones.has(bone_name):
		return
	var idx: int = _bones[bone_name]
	var rest := _skeleton.get_bone_rest(idx)
	var delta_q := Quaternion.from_euler(Vector3(
		deg_to_rad(euler_deg.x),
		deg_to_rad(euler_deg.y),
		deg_to_rad(euler_deg.z)
	))
	_skeleton.set_bone_pose_rotation(idx, rest.basis.get_rotation_quaternion() * delta_q)


func _apply_jump_pose() -> void:
	_rot_bone("mixamorig_Spine", Vector3(-6.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftArm", Vector3(-115.0, 0.0, -25.0))
	_rot_bone("mixamorig_LeftForeArm", Vector3(-15.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightArm", Vector3(-115.0, 0.0, 25.0))
	_rot_bone("mixamorig_RightForeArm", Vector3(-15.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftUpLeg", Vector3(-28.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftLeg", Vector3(45.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightUpLeg", Vector3(-28.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightLeg", Vector3(45.0, 0.0, 0.0))


func _apply_receive_pose(p: float) -> void:
	# Low athletic crouch + arms joined forward for underhand forearm pass
	var dip := -0.18 - 0.05 * sin(p * PI)
	_xbot.position.y = 0.0032 + dip
	_rot_bone("mixamorig_Spine", Vector3(26.0, 0.0, 0.0))
	_rot_bone("mixamorig_Spine1", Vector3(14.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftArm", Vector3(-48.0, -28.0, -45.0))
	_rot_bone("mixamorig_LeftForeArm", Vector3(-12.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightArm", Vector3(-48.0, 28.0, 45.0))
	_rot_bone("mixamorig_RightForeArm", Vector3(-12.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftUpLeg", Vector3(-42.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftLeg", Vector3(72.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightUpLeg", Vector3(-42.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightLeg", Vector3(72.0, 0.0, 0.0))


func _apply_toss_pose(p: float) -> void:
	# Overhead set: knees slightly bent, both hands raised above forehead
	var push := sin(p * PI)
	_xbot.position.y = 0.0032 - 0.08 * (1.0 - push)
	_rot_bone("mixamorig_Spine", Vector3(-8.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftArm", Vector3(-105.0 - 15.0 * push, -22.0, -35.0))
	_rot_bone("mixamorig_LeftForeArm", Vector3(-55.0 + 25.0 * push, 0.0, 0.0))
	_rot_bone("mixamorig_RightArm", Vector3(-105.0 - 15.0 * push, 22.0, 35.0))
	_rot_bone("mixamorig_RightForeArm", Vector3(-55.0 + 25.0 * push, 0.0, 0.0))
	_rot_bone("mixamorig_LeftUpLeg", Vector3(-20.0 * (1.0 - push), 0.0, 0.0))
	_rot_bone("mixamorig_LeftLeg", Vector3(36.0 * (1.0 - push), 0.0, 0.0))
	_rot_bone("mixamorig_RightUpLeg", Vector3(-20.0 * (1.0 - push), 0.0, 0.0))
	_rot_bone("mixamorig_RightLeg", Vector3(36.0 * (1.0 - push), 0.0, 0.0))


func _apply_spike_pose(p: float) -> void:
	# Jump spike: torso arches back then snaps forward, right arm swings overhead
	var swing := lerpf(-145.0, -35.0, p)
	_rot_bone("mixamorig_Spine", Vector3(lerpf(-18.0, 22.0, p), -15.0, 0.0))
	_rot_bone("mixamorig_LeftArm", Vector3(-65.0, 0.0, -35.0))
	_rot_bone("mixamorig_LeftForeArm", Vector3(-40.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightArm", Vector3(swing, 0.0, 20.0))
	_rot_bone("mixamorig_RightForeArm", Vector3(lerpf(-55.0, -10.0, p), 0.0, 0.0))
	_rot_bone("mixamorig_LeftUpLeg", Vector3(-22.0, 0.0, 0.0))
	_rot_bone("mixamorig_LeftLeg", Vector3(48.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightUpLeg", Vector3(-22.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightLeg", Vector3(48.0, 0.0, 0.0))


func _apply_serve_pose(p: float) -> void:
	# Overhead serve: left arm tosses up, right arm strikes forward
	var strike := lerpf(-140.0, -45.0, p)
	_rot_bone("mixamorig_Spine", Vector3(lerpf(-10.0, 16.0, p), 0.0, 0.0))
	_rot_bone("mixamorig_LeftArm", Vector3(-95.0, 0.0, -25.0))
	_rot_bone("mixamorig_LeftForeArm", Vector3(-15.0, 0.0, 0.0))
	_rot_bone("mixamorig_RightArm", Vector3(strike, 0.0, 22.0))
	_rot_bone("mixamorig_RightForeArm", Vector3(lerpf(-45.0, -12.0, p), 0.0, 0.0))


func _apply_dive_pose() -> void:
	_xbot.position = Vector3(0.0, 0.35, 0.0)
	_xbot.rotation = Vector3(deg_to_rad(72.0), 0.0, 0.0)
	_rot_bone("mixamorig_LeftArm", Vector3(-140.0, 0.0, -15.0))
	_rot_bone("mixamorig_RightArm", Vector3(-140.0, 0.0, 15.0))


func apply_mjx_pose(root_pos: Vector3, root_quat: Quaternion, kp: Dictionary) -> void:
	if _skeleton == null or _anim_player == null:
		return

	if _anim_player.is_playing():
		_anim_player.stop()
	_current_anim = ""
	_skeleton.reset_bone_poses()

	# Orient player root using shoulders/spine if available, else root_quat
	var has_shoulders := kp.has("l_shoulder") and kp.has("r_shoulder")
	var has_spine := kp.has("pelvis") and kp.has("torso")
	if has_shoulders and has_spine:
		var ls: Vector3 = kp["l_shoulder"]
		var rs: Vector3 = kp["r_shoulder"]
		var pelvis: Vector3 = kp["pelvis"]
		var torso: Vector3 = kp["torso"]
		var up_v := (torso - pelvis).normalized()
		var left_v := (ls - rs).normalized()
		if up_v.length_squared() > 0.01 and left_v.length_squared() > 0.01:
			var fwd_v := left_v.cross(up_v).normalized()
			if fwd_v.length_squared() > 0.01:
				var yaw := atan2(fwd_v.x, fwd_v.z)
				global_rotation = Vector3(0.0, yaw, 0.0)
	else:
		global_transform.basis = Basis(root_quat)

	# Position root so mixamorig_Hips aligns with MuJoCo pelvis
	if kp.has("pelvis"):
		var pelvis: Vector3 = kp["pelvis"]
		var hips_offset_y := 0.96
		if _bones.has("mixamorig_Hips"):
			var hips_world := _skeleton.to_global(_skeleton.get_bone_global_rest(_bones["mixamorig_Hips"]).origin)
			hips_offset_y = hips_world.y - global_position.y
		global_position = Vector3(pelvis.x, pelvis.y - hips_offset_y, pelvis.z)
	else:
		global_position = Vector3(root_pos.x, maxf(0.0, root_pos.y - 0.96), root_pos.z)

	_xbot.position = Vector3(0.0, 0.0032, 0.0)
	_xbot.rotation = Vector3.ZERO

	# Align spine and limbs to MuJoCo key_points in world space
	if kp.has("pelvis") and kp.has("torso"):
		_aim_bone_world("mixamorig_Spine", "mixamorig_Spine1", kp["pelvis"], kp["torso"])
	if kp.has("torso") and kp.has("head"):
		_aim_bone_world("mixamorig_Neck", "mixamorig_Head", kp["torso"], kp["head"])
	if kp.has("l_shoulder") and kp.has("l_elbow"):
		_aim_bone_world("mixamorig_LeftArm", "mixamorig_LeftForeArm", kp["l_shoulder"], kp["l_elbow"])
	if kp.has("l_elbow") and kp.has("l_hand"):
		_aim_bone_world("mixamorig_LeftForeArm", "mixamorig_LeftHand", kp["l_elbow"], kp["l_hand"])
	if kp.has("r_shoulder") and kp.has("r_elbow"):
		_aim_bone_world("mixamorig_RightArm", "mixamorig_RightForeArm", kp["r_shoulder"], kp["r_elbow"])
	if kp.has("r_elbow") and kp.has("r_hand"):
		_aim_bone_world("mixamorig_RightForeArm", "mixamorig_RightHand", kp["r_elbow"], kp["r_hand"])
	if kp.has("l_hip") and kp.has("l_knee"):
		_aim_bone_world("mixamorig_LeftUpLeg", "mixamorig_LeftLeg", kp["l_hip"], kp["l_knee"])
	if kp.has("l_knee") and kp.has("l_foot"):
		_aim_bone_world("mixamorig_LeftLeg", "mixamorig_LeftFoot", kp["l_knee"], kp["l_foot"])
	if kp.has("r_hip") and kp.has("r_knee"):
		_aim_bone_world("mixamorig_RightUpLeg", "mixamorig_RightLeg", kp["r_hip"], kp["r_knee"])
	if kp.has("r_knee") and kp.has("r_foot"):
		_aim_bone_world("mixamorig_RightLeg", "mixamorig_RightFoot", kp["r_knee"], kp["r_foot"])


func _aim_bone_world(bone_name: String, child_name: String, p_from: Vector3, p_to: Vector3) -> void:
	var dir_world := p_to - p_from
	if dir_world.length_squared() < 1e-6:
		return
	dir_world = dir_world.normalized()

	var idx := _skeleton.find_bone(bone_name)
	var child_idx := _skeleton.find_bone(child_name)
	if idx < 0 or child_idx < 0:
		return

	var dir_skel := (_skeleton.global_transform.basis.inverse() * dir_world).normalized()
	var parent_idx := _skeleton.get_bone_parent(idx)
	var parent_global := _skeleton.get_bone_global_pose(parent_idx) if parent_idx >= 0 else Transform3D.IDENTITY
	var rest_local := _skeleton.get_bone_rest(idx)
	var curr_global_basis := parent_global.basis * rest_local.basis

	var local_axis := _skeleton.get_bone_rest(child_idx).origin
	if local_axis.length_squared() < 1e-6:
		return
	local_axis = local_axis.normalized()

	var curr_dir_skel := (curr_global_basis * local_axis).normalized()
	var dot := curr_dir_skel.dot(dir_skel)
	var delta_q := Quaternion.IDENTITY
	if dot < -0.999:
		var ortho := curr_dir_skel.cross(Vector3.UP)
		if ortho.length_squared() < 1e-4:
			ortho = curr_dir_skel.cross(Vector3.RIGHT)
		delta_q = Quaternion(ortho.normalized(), PI)
	elif dot < 0.9999:
		delta_q = Quaternion(curr_dir_skel, dir_skel)
	var new_global_basis := Basis(delta_q) * curr_global_basis
	var new_local_basis := parent_global.basis.inverse() * new_global_basis
	_skeleton.set_bone_pose_rotation(idx, new_local_basis.get_rotation_quaternion())

