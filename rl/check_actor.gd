extends SceneTree

const Actor = preload("res://core/mlp_inference.gd")


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 2:
		quit(2)
		return
	var actor := Actor.new()
	var status := actor.load_model(args[0])
	var cases: Variant = JSON.parse_string(FileAccess.get_file_as_string(args[1]))
	if status != OK or not cases is Array or cases.is_empty():
		printerr("Invalid actor or parity fixtures")
		quit(2)
		return
	var max_error := 0.0
	for entry: Dictionary in cases:
		var actual := actor.infer(PackedFloat32Array(entry.obs))
		if actual.size() != entry.expected.size():
			quit(2)
			return
		for index in range(actual.size()):
			max_error = maxf(max_error, absf(actual[index] - entry.expected[index]))
	var obs := PackedFloat32Array(cases[0].obs)
	var timings: Array[float] = []
	for batch in range(5):
		var start := Time.get_ticks_usec()
		for run in range(400):
			actor.infer(obs)
		timings.append((Time.get_ticks_usec() - start) / 400000.0)
	timings.sort()
	print(JSON.stringify({"max_abs_error": max_error, "ms_per_inference": timings[2]}))
	quit(0 if max_error < 1e-4 else 1)
