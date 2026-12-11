extends "res://core/skill_policy.gd"

const Receive = preload("res://core/policies/rule_receive_policy.gd")

func decide(context: Dictionary) -> Dictionary:
	return Receive.contact_input(context, false)
