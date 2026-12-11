extends SceneTree

const Drill = preload("res://rl/drill_environment.gd")
const Encoder = preload("res://rl/obs_encoder.gd")
const MAX_LINE := 16384

var _drill: Drill
var _active := true
var _pending := PackedByteArray()


func _initialize() -> void:
	var options := {"skill": "receive", "port": "0", "seed": "0", "feeds": "", "holdout": "false"}
	for argument in OS.get_cmdline_user_args():
		var pair := argument.trim_prefix("--").split("=", true, 1)
		if pair.size() == 2 and options.has(pair[0]):
			options[pair[0]] = pair[1]
	var port := int(options.port)
	if port < 1 or port > 65535 or options.skill not in ["receive", "serve", "toss", "spike"]:
		printerr("Expected -- --skill=<receive|serve|toss|spike> --port=<int> --seed=<int>")
		quit(2)
		return
	var listener := TCPServer.new()
	var status := listener.listen(port, "127.0.0.1")
	if status != OK:
		printerr("Unable to bind localhost port ", port, ": ", error_string(status))
		quit(2)
		return
	_drill = Drill.new()
	_drill.configure(options.skill, int(options.seed))
	if not options.feeds.is_empty() and not _drill.load_spike_feeds(options.feeds, options.holdout == "true"):
		printerr("Unable to load all recorded toss variants")
		_drill.free()
		quit(2)
		return
	while not listener.is_connection_available():
		OS.delay_usec(500)
	var peer := listener.take_connection()
	peer.set_no_delay(true)
	while _active and peer.poll() == OK and peer.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		var available := peer.get_available_bytes()
		if available == 0:
			OS.delay_usec(100)
			continue
		var read := peer.get_data(mini(available, MAX_LINE))
		if read[0] != OK:
			break
		_pending.append_array(read[1])
		while _active:
			var split := _pending.find(10)
			if split < 0:
				if _pending.size() > MAX_LINE:
					_active = false
				break
			var request: Variant = JSON.parse_string(_pending.slice(0, split).get_string_from_utf8())
			_pending = _pending.slice(split + 1)
			var response := _dispatch(request)
			if peer.put_data((JSON.stringify(response) + "\n").to_utf8_buffer()) != OK:
				_active = false
	peer.disconnect_from_host()
	listener.stop()
	_drill.free()
	quit()


func _dispatch(request: Variant) -> Dictionary:
	if not request is Dictionary:
		return {"error": "Expected a JSON object"}
	match request.get("op"):
		"curriculum":
			var fraction: Variant = request.get("fraction")
			if not (fraction is int or fraction is float) or not is_finite(fraction):
				return {"error": "Curriculum requires a finite difficulty"}
			_drill.set_curriculum(fraction)
			return {"ok": true}
		"reset":
			return {"observation": Array(_drill.reset_episode(request.get("seed")))}
		"step":
			var values: Variant = request.get("action")
			if not values is Array or values.size() != Encoder.ACTION_SIZE:
				return {"error": "Expected five bounded action values"}
			for value: Variant in values:
				if not (value is float or value is int) or not is_finite(value) or absf(value) > 1.00001:
					return {"error": "Action value outside [-1, 1]"}
			return _drill.advance(PackedFloat32Array(values))
		"close":
			_active = false
			return {"closed": true}
	return {"error": "Unknown operation"}
