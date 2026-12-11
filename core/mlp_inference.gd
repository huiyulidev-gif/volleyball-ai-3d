class_name MLPInference
extends RefCounted

## Four input and output lanes per block use Godot's native value-type math.
## GDScript owns normalization, dense layer traversal and activations.
class Layer:
	var inputs: int
	var blocks: Array[Projection] = []
	var bias: Array[Vector4] = []
	var output: Array[Vector4] = []

var input_size := 0
var output_size := 0
var _mean: PackedFloat32Array
var _inverse_std: PackedFloat32Array
var _normalized: Array[Vector4] = []
var _layers: Array[Layer] = []


func load_model(path: String) -> Error:
	if not FileAccess.file_exists(path):
		return ERR_FILE_NOT_FOUND
	var document: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	if not document is Dictionary or document.get("activation") != "tanh":
		return ERR_FILE_CORRUPT
	var mean := _numeric_array(document.get("obs_mean"))
	var std := _numeric_array(document.get("obs_std"))
	if mean.is_empty() or mean.size() != std.size() or not document.get("layers") is Array:
		return ERR_FILE_CORRUPT
	var inverse := PackedFloat32Array()
	for deviation in std:
		if deviation <= 0.0:
			return ERR_FILE_CORRUPT
		inverse.append(1.0 / deviation)
	var layers: Array[Layer] = []
	var width := mean.size()
	for raw: Variant in document.layers:
		if not raw is Dictionary or not raw.get("weights") is Array:
			return ERR_FILE_CORRUPT
		var bias := _numeric_array(raw.get("bias"))
		if bias.is_empty() or bias.size() != raw.weights.size():
			return ERR_FILE_CORRUPT
		var rows: Array[PackedFloat32Array] = []
		for row: Variant in raw.weights:
			var converted := _numeric_array(row)
			if converted.size() != width:
				return ERR_FILE_CORRUPT
			rows.append(converted)
		layers.append(_pack_layer(rows, bias, width))
		width = bias.size()
	if layers.is_empty():
		return ERR_FILE_CORRUPT
	input_size = mean.size()
	output_size = width
	_mean = mean
	_inverse_std = inverse
	_layers = layers
	_normalized.resize(ceili(input_size / 4.0))
	return OK


static func _pack_layer(rows: Array[PackedFloat32Array], bias: PackedFloat32Array, width: int) -> Layer:
	var layer := Layer.new()
	layer.inputs = ceili(width / 4.0)
	for row in range(0, rows.size(), 4):
		var offset := Vector4.ZERO
		for lane in range(mini(4, rows.size() - row)):
			offset[lane] = bias[row + lane]
		layer.bias.append(offset)
		for column in range(0, width, 4):
			var matrix := Projection.ZERO
			for input_lane in range(mini(4, width - column)):
				var values := Vector4.ZERO
				for output_lane in range(mini(4, rows.size() - row)):
					values[output_lane] = rows[row + output_lane][column + input_lane]
				matrix[input_lane] = values
			layer.blocks.append(matrix)
	layer.output.resize(layer.bias.size())
	return layer


func infer(observation: PackedFloat32Array) -> PackedFloat32Array:
	if observation.size() != input_size or _layers.is_empty():
		return PackedFloat32Array()
	for index in range(_normalized.size()):
		var values := Vector4.ZERO
		var start := index * 4
		for lane in range(mini(4, input_size - start)):
			var source_index := start + lane
			values[lane] = (observation[source_index] - _mean[source_index]) * _inverse_std[source_index]
		_normalized[index] = values
	var source := _normalized
	for index in range(_layers.size()):
		var layer := _layers[index]
		var cursor := 0
		var hidden := index < _layers.size() - 1
		for row in range(layer.output.size()):
			var sum := layer.bias[row]
			for column in range(layer.inputs):
				sum += layer.blocks[cursor] * source[column]
				cursor += 1
			layer.output[row] = Vector4(tanh(sum.x), tanh(sum.y), tanh(sum.z), tanh(sum.w)) if hidden else sum
		source = layer.output
	var result := PackedFloat32Array()
	result.resize(output_size)
	for index in range(output_size):
		result[index] = source[index >> 2][index & 3]
	return result


static func _numeric_array(raw: Variant) -> PackedFloat32Array:
	var result := PackedFloat32Array()
	if not raw is Array:
		return result
	for value: Variant in raw:
		if not (value is float or value is int) or not is_finite(value):
			return PackedFloat32Array()
		result.append(value)
	return result
