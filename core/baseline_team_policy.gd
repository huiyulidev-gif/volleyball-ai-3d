class_name BaselineTeamPolicy
extends "res://core/skill_policy.gd"

const Coordinator = preload("res://core/team_coordinator.gd")
const Dummy = preload("res://core/dummy_rule_policy.gd")
const Policy = preload("res://core/skill_policy.gd")

var _skills := {
	"serve": preload("res://core/policies/rule_serve_policy.gd").new(),
	"receive": preload("res://core/policies/rule_receive_policy.gd").new(),
	"toss": preload("res://core/policies/rule_toss_policy.gd").new(),
	"spike": preload("res://core/policies/rule_spike_policy.gd").new(),
}
var _formation := Dummy.new()
var _assignment: Dictionary
var _tick := -1
var _team := -1


func set_skill_policy(skill_name: String, policy: Policy) -> void:
	assert(_skills.has(skill_name) and policy != null)
	_skills[skill_name] = policy


func decide(obs_context: Dictionary) -> Dictionary:
	# The first slot also invalidates the cache after resetting a set at tick zero.
	if _tick != obs_context.tick or _team != obs_context.team or obs_context.slot % 6 == 0:
		_assignment = Coordinator.assignment(obs_context)
		_tick = obs_context.tick
		_team = obs_context.team
	obs_context.chaser = _assignment.slot
	if obs_context.slot == _assignment.slot:
		obs_context.skill = _assignment.skill
		return _skills[_assignment.skill].decide(obs_context)
	return _formation.decide(obs_context)
