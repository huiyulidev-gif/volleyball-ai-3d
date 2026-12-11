@abstract
class_name SkillPolicy
extends RefCounted


## Called once per player every four physics ticks. Return a PlayerInput dictionary.
## Observation dictionaries are read-only. Vector2 control axes are world X and Z.
@abstract func decide(obs_context: Dictionary) -> Dictionary
