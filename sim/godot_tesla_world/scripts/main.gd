extends Node3D

## Root orchestrator for the Real Midtown Manhattan GIS Tesla Model Y Juniper 9-Camera Simulator.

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
	# Spawn cleanly on a legal Midtown Manhattan street near Rockefeller Center (5th Ave & 50th St)
	if world.graph != null and world.graph.loaded:
		var sp: Dictionary = world.graph.get_spawn_transform_near_poi("rockefeller")
		var xf: Transform3D = sp.get("transform", Transform3D.IDENTITY)
		tesla.transform = xf
	else:
		tesla.position = Vector3(-2.05, 0.45, -46.0)
	add_child(tesla)
	world.player_car = tesla

	var hud: TeslaHUD = TeslaHUDScript.new()
	hud.name = "TeslaHUD"
	add_child(hud)
	hud.setup(tesla, world)
