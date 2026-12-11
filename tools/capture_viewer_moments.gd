extends SceneTree
## Runs view/MatchViewer.tscn with Windows Godot and captures 4 skill moments:
## 1) SERVE   (01_serve.png)
## 2) RECEIVE (02_receive.png)
## 3) TOSS    (03_toss.png)
## 4) SPIKE   (04_spike.png)

const VIEWER_PATH := "res://view/MatchViewer.tscn"
const CAPTURE_DIR := "res://tools/captures"
const MAX_FRAMES := 4800

var _viewer: Node = null
var _sim: Node = null
var _frame_count: int = 0

var _captured := {
	"serve": false,
	"receive": false,
	"toss": false,
	"spike": false,
}
var _pending_key: String = ""
var _pending_file: String = ""


func _initialize() -> void:
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(CAPTURE_DIR))
	Engine.time_scale = 2.0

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

	if _frame_count < 5:
		return false

	if not _pending_key.is_empty():
		_save_screenshot(_pending_file)
		_captured[_pending_key] = true
		_pending_key = ""
		_pending_file = ""
		if _captured["serve"] and _captured["receive"] and _captured["toss"] and _captured["spike"]:
			print("[Capture] All 4 skill screenshots saved to %s" % CAPTURE_DIR)
			quit(0)
			return true
		return false

	var snap_var: Variant = _sim.call("get_snapshot")
	if not (snap_var is Dictionary):
		return false
	var snap: Dictionary = snap_var
	var players: Array = snap.get("players", [])

	if not _captured["serve"] and _has_anim_state(players, 6):
		_pending_key = "serve"
		_pending_file = "01_serve.png"
	elif not _captured["receive"] and _has_anim_state(players, 3):
		_pending_key = "receive"
		_pending_file = "02_receive.png"
	elif not _captured["toss"] and _has_anim_state(players, 4):
		_pending_key = "toss"
		_pending_file = "03_toss.png"
	elif not _captured["spike"] and _has_anim_state(players, 5):
		_pending_key = "spike"
		_pending_file = "04_spike.png"

	if _frame_count >= MAX_FRAMES:
		printerr("[Capture] Timed out. Captured: %s" % JSON.stringify(_captured))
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
