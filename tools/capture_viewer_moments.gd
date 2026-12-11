extends SceneTree
## Runs view/MatchViewer.tscn with Windows Godot and captures 3 gameplay screenshots:
## 1) Serve moment (01_serve.png)
## 2) Receive moment (02_receive.png)
## 3) Mid-rally moment (03_rally.png)

const VIEWER_PATH := "res://view/MatchViewer.tscn"
const CAPTURE_DIR := "res://tools/captures"
const MAX_FRAMES := 3600

var _viewer: Node = null
var _sim: Node = null
var _frame_count: int = 0

var _captured_serve: bool = false
var _captured_receive: bool = false
var _captured_rally: bool = false
var _receive_tick: int = -1


func _initialize() -> void:
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(CAPTURE_DIR))

	var packed := load(VIEWER_PATH) as PackedScene
	if packed == null:
		printerr("[Capture] ERROR: Failed to load %s" % VIEWER_PATH)
		quit(1)
		return

	_viewer = packed.instantiate()
	root.add_child(_viewer)


func _process(_delta: float) -> bool:
	_frame_count += 1
	if _sim == null and _viewer != null:
		_sim = _viewer.get("_sim")
	if _sim == null or not _sim.has_method("get_snapshot"):
		if _frame_count > 60:
			printerr("[Capture] ERROR: MatchViewer did not instantiate MatchSimulation.")
			quit(1)
			return true
		return false

	# Wait a few frames so the viewport renders the initial scene cleanly
	if _frame_count < 5:
		return false

	var snap_var: Variant = _sim.call("get_snapshot")
	if not (snap_var is Dictionary):
		return false
	var snap: Dictionary = snap_var
	var phase := str(snap.get("phase", ""))
	var tick := int(snap.get("tick", 0))
	var players: Array = snap.get("players", [])

	if not _captured_serve:
		if phase == "SERVE_IN_FLIGHT" or _has_anim_state(players, 6):
			_save_screenshot("01_serve.png")
			_captured_serve = true
			return false

	if _captured_serve and not _captured_receive:
		if _has_anim_state(players, 3) or (phase == "RALLY" and tick > 150):
			_save_screenshot("02_receive.png")
			_captured_receive = true
			_receive_tick = tick
			return false

	if _captured_receive and not _captured_rally:
		if phase == "RALLY" and tick >= _receive_tick + 90:
			_save_screenshot("03_rally.png")
			_captured_rally = true
			print("[Capture] All 3 screenshots saved to %s" % CAPTURE_DIR)
			quit(0)
			return true

	if _frame_count >= MAX_FRAMES:
		printerr("[Capture] Timed out before capturing all 3 moments.")
		quit(1)
		return true

	return false


func _has_anim_state(players: Array, target_state: int) -> bool:
	for p_var in players:
		if p_var is Dictionary and int((p_var as Dictionary).get("anim_state", -1)) == target_state:
			return true
	return false


func _save_screenshot(filename: String) -> void:
	var img := root.get_texture().get_image()
	if img == null:
		printerr("[Capture] Failed to get viewport image for %s" % filename)
		return
	var out_path := "%s/%s" % [CAPTURE_DIR, filename]
	var err := img.save_png(out_path)
	if err == OK:
		print("[Capture] Saved %s" % out_path)
	else:
		printerr("[Capture] Error saving %s: %d" % [out_path, err])
