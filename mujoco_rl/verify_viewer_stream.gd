extends SceneTree
## Run with WSL Godot alongside eval_locomotion.py --stream-udp.

var viewer: Node
var started: int
var last_seen := -1


func _initialize() -> void:
	var packed := load("res://view/MjxViewer.tscn") as PackedScene
	if packed == null:
		quit(1)
		return
	viewer = packed.instantiate()
	root.call_deferred("add_child", viewer)
	started = Time.get_ticks_msec()


func _process(_dt: float) -> bool:
	if viewer != null:
		var step: int = viewer.get("_last_step")
		var players: Dictionary = viewer.get("_player_nodes")
		if players.size() == 1 and viewer.get("_last_mode") == "stage1_locomotion":
			if last_seen < 0:
				last_seen = step
			if step >= last_seen + 30:
				print("MjxViewer has one humanoid and decoded stream steps ", last_seen, " to ", step)
				quit(0)
				return true
	if Time.get_ticks_msec() - started > 45000:
		printerr("MjxViewer did not receive a continuous pose stream")
		quit(1)
		return true
	return false
