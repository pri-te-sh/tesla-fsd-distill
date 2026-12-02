extends Node3D

## Root orchestrator for the Tesla Model Y Juniper 9-Camera NYC Manhattan Simulator.

const WorldBuilderScript = preload("res://scripts/world_builder.gd")
const TeslaModelYScript = preload("res://scripts/tesla_model_y.gd")
const TeslaHUDScript = preload("res://scripts/tesla_hud.gd")


func _ready() -> void:
	var world: WorldBuilder = WorldBuilderScript.new()
	world.name = "World"
	add_child(world)

	var tesla: TeslaModelY = TeslaModelYScript.new()
	tesla.name = "TeslaModelY"
	tesla.world_ref = world
	# Spawn cleanly in the right-hand lane of 5th Avenue heading North (+Z) past Central Park South & Midtown!
	tesla.position = Vector3(-2.2, 0.45, -46.0)
	add_child(tesla)
	world.player_car = tesla

	var hud: TeslaHUD = TeslaHUDScript.new()
	hud.name = "TeslaHUD"
	add_child(hud)
	hud.setup(tesla, world)
