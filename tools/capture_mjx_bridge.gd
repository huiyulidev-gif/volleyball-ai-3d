extends SceneTree
## Runs view/MjxViewer.tscn, waits for UDP packets + rendering, and captures mjx_bridge_test.png.

const VIEWER_PATH := "res://view/MjxViewer.tscn"
const OUT_PATH := "res://tools/captures/mjx_bridge_test.png"

var _viewer: Node = null
var _frames: int = 0
var _rx_frames: int = 0


func _initialize() -> void:
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path("res://tools/captures"))
	var packed := load(VIEWER_PATH) as PackedScene
	if packed == null:
		printerr("[MjxCapture] Failed to load %s" % VIEWER_PATH)
		quit(1)
		return
	_viewer = packed.instantiate()
	root.add_child(_viewer)


func _process(_delta: float) -> bool:
	_frames += 1
	if _viewer == null:
		return false

	var last_step := int(_viewer.get("_last_step"))
	if last_step >= 0:
		_rx_frames += 1

	if _rx_frames >= 35:
		var img := root.get_texture().get_image()
		if img != null and img.save_png(OUT_PATH) == OK:
			print("[MjxCapture] Saved %s (last_step=%d)" % [OUT_PATH, last_step])
			quit(0)
			return true
		printerr("[MjxCapture] Failed to save screenshot.")
		quit(1)
		return true

	if _frames > 600:
		printerr("[MjxCapture] Timed out waiting for UDP packets on port 4242.")
		quit(1)
		return true

	return false
