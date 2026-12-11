class_name RLSkillPolicy
extends "res://core/skill_policy.gd"

const MLP = preload("res://core/mlp_inference.gd")
const Encoder = preload("res://rl/obs_encoder.gd")
const Config = preload("res://core/sim_config.gd")

var _actor := MLP.new()


func load_model(path: String) -> Error:
	var status := _actor.load_model(path)
	if status != OK:
		return status
	if _actor.input_size != Encoder.SIZE or _actor.output_size != Encoder.ACTION_SIZE:
		return ERR_INVALID_DATA
	return OK


func decide(context: Dictionary) -> Dictionary:
	var action := _actor.infer(Encoder.encode(context))
	if action.size() != Encoder.ACTION_SIZE:
		return Config.PlayerInput.make()
	return Encoder.decode(action, context)
