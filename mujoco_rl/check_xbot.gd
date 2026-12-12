extends SceneTree
## Verify actual skinned vertices, independent from the viewer's support calculation.

func _initialize() -> void:
	call_deferred("inspect")

func inspect() -> void:
	var viewer := (load("res://view/MjxViewer.tscn") as PackedScene).instantiate()
	root.add_child(viewer)
	var frames: Array = JSON.parse_string(FileAccess.get_file_as_string("res://mujoco_rl/runs/physics_fix/poses.json"))
	var min_y := INF
	var worst := 0.0
	var knee_error := 0.0
	var data := []
	for idx in frames.size():
		var frame: Dictionary = frames[idx]
		frame.step = idx
		viewer.call("_apply_packet", frame)
		var rig: Skeleton3D = viewer.get_node("Players/MjxPlayer_0/Xbot/Armature/Skeleton3D")
		if data.is_empty():
			for model in rig.get_children():
				if not model is MeshInstance3D:
					continue
				var skin: Skin = model.skin
				var array: Array = model.mesh.surface_get_arrays(0)
				var pts: PackedVector3Array = array[Mesh.ARRAY_VERTEX]
				var bones: PackedInt32Array = array[Mesh.ARRAY_BONES]
				var weights: PackedFloat32Array = array[Mesh.ARRAY_WEIGHTS]
				var count := int(bones.size() / pts.size())
				var ids := []
				for i in skin.get_bind_count():
					var id := skin.get_bind_bone(i)
					if id < 0:
						id = rig.find_bone(skin.get_bind_name(i))
					assert(id >= 0)
					ids.append(id)
				var rows := []
				for i in pts.size():
					if pts[i].y < 19.:
						rows.append(i)
				data.append([skin, ids, rows, pts, bones, weights, count])
		var feet := [INF,INF]
		for arr in data:
			var mats := []
			for b in arr[1].size():
				mats.append(rig.global_transform * rig.get_bone_global_pose(arr[1][b]) * arr[0].get_bind_pose(b))
			for i in arr[2]:
				var v: Vector3 = arr[3][i]
				var y := 0.
				for k in arr[6]:
					var offset: int = i * arr[6] + k
					if arr[5][offset] > 0.0:
						y += (mats[arr[4][offset]] * v).y * arr[5][offset]
				var side := 0 if v.x > 0 else 1
				feet[side] = minf(y,feet[side])
		for i in 2:
			var side := "l" if i == 0 else "r"
			var packet: Dictionary = frame.players[0]
			var target := maxf(0.,packet.feet[side].bottom)
			min_y = minf(min_y,feet[i])
			worst = maxf(worst, absf(feet[i] - target))
			var bone := rig.find_bone("mixamorig_LeftLeg" if i == 0 else "mixamorig_RightLeg")
			var knee := rig.to_global(rig.get_bone_global_pose(bone).origin)
			knee_error = maxf(knee_error, knee.distance_to(viewer.call("_mj_pos_to_godot",packet.key_points[side+"_knee"])))
	print("frames=",frames.size()," min_y=",min_y," worst_sole_error=",worst," knee_error=",knee_error)
	quit(0 if min_y >= -.001 and worst < .005 and knee_error < .001 else 1)
