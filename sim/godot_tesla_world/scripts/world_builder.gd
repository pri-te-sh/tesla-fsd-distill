extends Node3D
class_name WorldBuilder

## Seamless Infinite New York City Streaming Engine (O(1) RAM & VRAM):
##  - Streams deterministic 100m x 100m Manhattan chunks within a 5x5 active window (radius=2 = 25 chunks)
##  - Automatically frees chunks behind the player (`queue_free`) and builds up to 2 chunks/frame ahead
##  - Shares all PBR materials & primitive meshes across chunks (zero duplicate VRAM!)
##  - Active Entity Bubble Pool: 24 smart mixed NYC vehicles, 32 animated pedestrians, 12 animals
##    recycle seamlessly ahead of the Tesla as you drive endlessly — dense streets, constant memory!
##  - Live local Ollama d1-omni:600m (System 1) + gemma4:e2b (System 2) NYC AI NPC Director!

const TrafficCarScript = preload("res://scripts/traffic_car.gd")
const NPCWalkerScript = preload("res://scripts/npc_walker.gd")

const BLOCK_SPAN: float = 100.0
const ROAD_W: float = 16.0
const SEG_LEN: float = BLOCK_SPAN - ROAD_W # 84 m
const CHUNK_RADIUS: int = 2                # 5x5 = 25 active chunks (~500m x 500m loaded window)
const MAX_CHUNKS_PER_FRAME: int = 1        # Zero-hitch progressive streaming!

const SIGNAL_CYCLE: float = 28.0
var signal_timer: float = 0.0

# Streaming & Pool Telemetry (read by TeslaHUD)
var current_chunk := Vector2i(0, 0)
var loaded_chunk_count: int = 0
var active_vehicle_count: int = 0
var active_ped_count: int = 0
var active_animal_count: int = 0

# Local Ollama d1-omni:600m + gemma4:e2b AI Director parameters
var ai_speed_mult: float = 1.0
var ai_aggression_boost: float = 0.12
var ai_jaywalk_prob: float = 0.18
var ai_ped_speed_mult: float = 1.05
var ai_double_park_rate: float = 0.22
var ai_bus_stop_rate: float = 0.28
var ai_d1_summary: String = "d1-omni:600m warming up..."
var ai_gemma_summary: String = "gemma4:e2b: Midtown Manhattan Flow"
var director_url: String = "http://127.0.0.1:8785/npc_director"
var _dir_http: HTTPRequest = null
var _dir_timer: float = 2.5
var _dir_busy: bool = false
var player_car: Node3D = null

# Active chunks & streaming queues (with 2-tier LOD: inner 3x3 full detail, outer ring skyline-only!)
var _chunks: Dictionary = {}      # Vector2i -> Node3D
var _chunk_lods: Dictionary = {}  # Vector2i -> bool (true = full detail, false = skyline LOD)
var _chunk_build_queue: Array[Vector2i] = []
var _stream_timer: float = 0.0
var _pool_timer: float = 0.0
var _ground_anchor: Node3D = null

# Pooled NPC entities (fixed O(1) memory, recycled smoothly ahead of player!)
var _traffic_cars: Array[TrafficCar] = []
var _pedestrians: Array[NPCWalker] = []
var _animals: Array[NPCWalker] = []
var _pool_rng := RandomNumberGenerator.new()

# Shared GPU resources (allocated ONCE, reused by every streamed chunk!)
var _ns_red_mat: StandardMaterial3D
var _ns_yellow_mat: StandardMaterial3D
var _ns_green_mat: StandardMaterial3D
var _ew_red_mat: StandardMaterial3D
var _ew_yellow_mat: StandardMaterial3D
var _ew_green_mat: StandardMaterial3D
var _streetlamp_bulb_mat: StandardMaterial3D

var _road_mat: StandardMaterial3D
var _inter_mat: StandardMaterial3D
var _sidewalk_mat: StandardMaterial3D
var _glass_mat: StandardMaterial3D
var _limestone_mat: StandardMaterial3D
var _brick_mat: StandardMaterial3D
var _roof_mat: StandardMaterial3D
var _grass_mat: StandardMaterial3D
var _pond_mat: StandardMaterial3D
var _pole_mat: StandardMaterial3D
var _nyc_yellow_head_mat: StandardMaterial3D
var _trunk_mat: StandardMaterial3D
var _leaf_mat: StandardMaterial3D
var _hydrant_mat: StandardMaterial3D
var _cone_orange_mat: StandardMaterial3D
var _cone_band_mat: StandardMaterial3D
var _awning_mats: Array[StandardMaterial3D] = []
var _billboard_mats: Array[StandardMaterial3D] = []

var _unit_box_mesh: BoxMesh
var _unit_box_shape: BoxShape3D
var _road_plane_mesh: PlaneMesh
var _inter_plane_mesh: PlaneMesh
var _sidewalk_box_mesh: BoxMesh
var _sidewalk_box_shape: BoxShape3D
var _signal_pole_mesh: CylinderMesh
var _signal_arm_mesh: CylinderMesh
var _signal_head_mesh: BoxMesh
var _signal_bulb_mesh: SphereMesh
var _trunk_mesh: CylinderMesh
var _leaf_mesh: SphereMesh
var _lamp_pole_mesh: CylinderMesh
var _lamp_bulb_mesh: BoxMesh
var _hydrant_mesh: CylinderMesh
var _cone_mesh: CylinderMesh
var _cone_band_mesh: CylinderMesh
var _cone_shape: CylinderShape3D

var _world_env: WorldEnvironment = null
var _sun_light: DirectionalLight3D = null
var _sky_mat: ProceduralSkyMaterial = null
var lighting_preset_index: int = 0
const LIGHTING_NAMES: Array[String] = ["NYC Golden Hour", "Midtown Noon", "Manhattan Night"]


func _ready() -> void:
	_pool_rng.seed = 212026
	_setup_environment()
	_init_shared_assets()
	_build_moving_ground_anchor()
	# Pre-populate initial 5x5 chunk window synchronously around spawn chunk (0, 0)
	_sync_chunks_immediate(Vector2i(0, 0))
	_init_entity_pools()
	_setup_ai_director()
	apply_lighting_preset(0)


func _process(delta: float) -> void:
	signal_timer = fmod(signal_timer + delta, SIGNAL_CYCLE)
	_update_traffic_signals()

	# 1. Progressive chunk streaming (max 2 chunks built per frame -> zero hitch!)
	_stream_timer += delta
	if _stream_timer >= 0.25:
		_stream_timer = 0.0
		_refresh_chunk_window()
	_process_chunk_queue()

	# 2. Recycle far NPC vehicles, pedestrians & animals back ahead of the Tesla (O(1) memory!)
	_pool_timer += delta
	if _pool_timer >= 0.45:
		_pool_timer = 0.0
		_recycle_entity_pools()

	# 3. Poll local Ollama d1-omni:600m + gemma4:e2b AI NPC Director asynchronously
	if not _dir_busy and player_car != null:
		_dir_timer += delta
		if _dir_timer >= 4.5:
			_dir_timer = 0.0
			_poll_ai_director()


# ============================================================================
# CHUNK STREAMING ENGINE (Infinite Manhattan, 25 Active Chunks in Memory!)
# ============================================================================

func _world_to_chunk(pos: Vector3) -> Vector2i:
	return Vector2i(int(floor((pos.x + BLOCK_SPAN * 0.5) / BLOCK_SPAN)), int(floor((pos.z + BLOCK_SPAN * 0.5) / BLOCK_SPAN)))


func _sync_chunks_immediate(center: Vector2i) -> void:
	current_chunk = center
	for dx in range(-CHUNK_RADIUS, CHUNK_RADIUS + 1):
		for dz in range(-CHUNK_RADIUS, CHUNK_RADIUS + 1):
			var c := Vector2i(center.x + dx, center.y + dz)
			if not _chunks.has(c):
				_chunks[c] = _build_chunk(c, true)
				_chunk_lods[c] = true
	loaded_chunk_count = _chunks.size()


func _refresh_chunk_window() -> void:
	if player_car == null or not is_instance_valid(player_car):
		return
	var new_center: Vector2i = _world_to_chunk(player_car.global_position)
	if new_center == current_chunk and _chunk_build_queue.is_empty():
		return
	current_chunk = new_center

	if _ground_anchor != null:
		_ground_anchor.global_position = Vector3(float(current_chunk.x) * BLOCK_SPAN, 0.0, float(current_chunk.y) * BLOCK_SPAN)

	# Unload ONLY chunks outside CHUNK_RADIUS (zero LOD-flip rebuild thrashing when crossing blocks!)
	var to_unload: Array[Vector2i] = []
	for key in _chunks.keys():
		var c: Vector2i = key
		if abs(c.x - current_chunk.x) > CHUNK_RADIUS or abs(c.y - current_chunk.y) > CHUNK_RADIUS:
			to_unload.append(c)
	for c in to_unload:
		var node: Node3D = _chunks[c]
		_chunks.erase(c)
		_chunk_lods.erase(c)
		if is_instance_valid(node):
			node.queue_free()

	_chunk_build_queue.clear()
	var needed: Array[Vector2i] = []
	for dx in range(-CHUNK_RADIUS, CHUNK_RADIUS + 1):
		for dz in range(-CHUNK_RADIUS, CHUNK_RADIUS + 1):
			var c := Vector2i(current_chunk.x + dx, current_chunk.y + dz)
			if not _chunks.has(c):
				needed.append(c)
	needed.sort_custom(func(a: Vector2i, b: Vector2i) -> bool:
		return a.distance_squared_to(current_chunk) < b.distance_squared_to(current_chunk)
	)
	_chunk_build_queue = needed
	loaded_chunk_count = _chunks.size()


func _process_chunk_queue() -> void:
	var built := 0
	while built < MAX_CHUNKS_PER_FRAME and not _chunk_build_queue.is_empty():
		var c: Vector2i = _chunk_build_queue.pop_front()
		if not _chunks.has(c) and abs(c.x - current_chunk.x) <= CHUNK_RADIUS and abs(c.y - current_chunk.y) <= CHUNK_RADIUS:
			_chunks[c] = _build_chunk(c, true)
			_chunk_lods[c] = true
			built += 1
	loaded_chunk_count = _chunks.size()


func _chunk_seed(c: Vector2i) -> int:
	return abs((c.x * 73856093) ^ (c.y * 19349663) ^ 212917)


func _build_chunk(c: Vector2i, high_lod: bool = true) -> Node3D:
	## 2-Tier LOD Chunk Builder:
	##  - high_lod (inner 3x3 = 9 chunks): full road, crosswalks, 2 diagonal NYC signals, buildings, trees, lamps, cones
	##  - skyline LOD (outer 16 chunks): ONLY road ribbons + simple skyscraper silhouettes (~6 draw calls total, zero colliders!)
	var root := Node3D.new()
	root.name = "Chunk_%d_%d" % [c.x, c.y]
	root.position = Vector3(float(c.x) * BLOCK_SPAN, 0.0, float(c.y) * BLOCK_SPAN)
	add_child(root)

	var rng := RandomNumberGenerator.new()
	rng.seed = _chunk_seed(c)

	# 1. Intersection tile + seamless North/East roads
	var inter := MeshInstance3D.new()
	inter.mesh = _inter_plane_mesh
	inter.material_override = _inter_mat
	inter.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	inter.position = Vector3(0.0, 0.008, 0.0)
	root.add_child(inter)

	var road_n := MeshInstance3D.new()
	road_n.mesh = _road_plane_mesh
	road_n.material_override = _road_mat
	road_n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	road_n.position = Vector3(0.0, 0.005, 50.0)
	root.add_child(road_n)

	var road_e := MeshInstance3D.new()
	road_e.mesh = _road_plane_mesh
	road_e.material_override = _road_mat
	road_e.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	road_e.position = Vector3(50.0, 0.005, 0.0)
	road_e.rotation_degrees.y = 90.0
	root.add_child(road_e)

	# 2. Only inner 3x3 chunks get traffic signals (2 diagonal gantries = half draw calls, covers N/S & E/W!)
	if high_lod:
		_add_signal_gantry(root, Vector3(9.2, 0.0, 9.2), 0.0, true)
		_add_signal_gantry(root, Vector3(-9.2, 0.0, 9.2), 90.0, false)

	var is_park: bool = (c.x == 0 and (c.y == -1 or c.y == -2)) or ((posmod(c.x + 3, 6) == 0) and (posmod(c.y + 2, 6) == 0))
	var is_midtown: bool = (abs(c.x) <= 1 and abs(c.y) <= 2) or (posmod(c.x, 4) == 0)

	# Outer skyline ring: ultra-fast silhouette-only buildings (zero colliders, zero props, zero shadows!)
	if not high_lod:
		if not is_park:
			for lo in [Vector2(31.5, 31.5), Vector2(68.5, 31.5), Vector2(31.5, 68.5), Vector2(68.5, 68.5)]:
				var w := rng.randf_range(26.0, 33.0)
				var d := rng.randf_range(26.0, 33.0)
				var h: float = rng.randf_range(54.0, 132.0) if is_midtown else rng.randf_range(20.0, 68.0)
				var mat_pick: int = rng.randi() % 3
				var fmat: Material = _glass_mat if mat_pick == 0 else (_limestone_mat if mat_pick == 1 else _brick_mat)
				var b := MeshInstance3D.new()
				var bm := BoxMesh.new()
				bm.size = Vector3(w, h, d)
				b.mesh = bm
				b.material_override = fmat
				b.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				b.position = Vector3(lo.x, h * 0.5, lo.y)
				root.add_child(b)
		return root

	# 3. Inner 3x3 Full-Detail Manhattan Block
	var sw := StaticBody3D.new()
	sw.position = Vector3(50.0, 0.04, 50.0)
	sw.collision_layer = 1
	var sw_col := CollisionShape3D.new()
	sw_col.shape = _sidewalk_box_shape
	sw.add_child(sw_col)
	var sw_mesh := MeshInstance3D.new()
	sw_mesh.mesh = _sidewalk_box_mesh
	sw_mesh.material_override = _sidewalk_mat
	sw_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	sw.add_child(sw_mesh)
	root.add_child(sw)

	var trees: Array[Transform3D] = []
	var lamps: Array[Transform3D] = [
		Transform3D(Basis.IDENTITY, Vector3(24.0, 0.08, 10.2)),
		Transform3D(Basis.IDENTITY, Vector3(76.0, 0.08, 10.2)),
		Transform3D(Basis(Vector3.UP, PI), Vector3(24.0, 0.08, 89.8)),
		Transform3D(Basis(Vector3.UP, PI), Vector3(76.0, 0.08, 89.8)),
	]
	var hydrants: Array[Transform3D] = [
		Transform3D(Basis.IDENTITY, Vector3(11.5, 0.08, 11.5)),
		Transform3D(Basis.IDENTITY, Vector3(88.5, 0.08, 88.5)),
	]

	if is_park:
		var lawn := MeshInstance3D.new()
		var lm := BoxMesh.new()
		lm.size = Vector3(72.0, 0.04, 72.0)
		lawn.mesh = lm
		lawn.material_override = _grass_mat
		lawn.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		lawn.position = Vector3(50.0, 0.09, 50.0)
		root.add_child(lawn)

		if posmod(c.y, 2) != 0:
			var pond := MeshInstance3D.new()
			var pm := CylinderMesh.new()
			pm.top_radius = 15.0
			pm.bottom_radius = 15.0
			pm.height = 0.05
			pm.radial_segments = 14
			pond.mesh = pm
			pond.material_override = _pond_mat
			pond.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			pond.position = Vector3(54.0, 0.10, 46.0)
			root.add_child(pond)

		for _t in range(12):
			var tx := 50.0 + rng.randf_range(-32.0, 32.0)
			var tz := 50.0 + rng.randf_range(-32.0, 32.0)
			if posmod(c.y, 2) != 0 and Vector2(tx - 54.0, tz - 46.0).length() < 17.0:
				continue
			trees.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * rng.randf_range(0.95, 1.4)), Vector3(tx, 0.10, tz)))
	else:
		var lots: Array[Vector2] = [
			Vector2(31.5, 31.5),
			Vector2(68.5, 31.5),
			Vector2(31.5, 68.5),
			Vector2(68.5, 68.5),
		]
		for li in range(lots.size()):
			var lo: Vector2 = lots[li]
			var w := rng.randf_range(26.0, 33.0)
			var d := rng.randf_range(26.0, 33.0)
			var h: float = rng.randf_range(54.0, 132.0) if is_midtown else rng.randf_range(20.0, 68.0)
			var mat_pick: int = rng.randi() % 3
			var fmat: Material = _glass_mat if (mat_pick == 0 or (is_midtown and li < 2)) else (_limestone_mat if mat_pick == 1 else _brick_mat)
			var bpos := Vector3(lo.x, 0.08, lo.y)
			_add_nyc_building(root, bpos, Vector3(w, h, d), fmat, _awning_mats[rng.randi() % _awning_mats.size()], h > 72.0)

			if is_midtown and li == 0 and rng.randf() < 0.72:
				_add_billboard(
					root,
					Vector3(bpos.x, 15.0, bpos.z - d * 0.5 - 0.35),
					0.0,
					Vector2(w * 0.72, 9.2),
					_billboard_mats[posmod(c.x + c.y, _billboard_mats.size())],
				)

		for off in [24.0, 50.0, 76.0]:
			trees.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.78), Vector3(off, 0.08, 11.5)))
			trees.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.78), Vector3(off, 0.08, 88.5)))

	if rng.randf() < 0.16 and not (c.x == 0 and c.y == -1):
		for ci in range(4):
			_add_cone(root, Vector3(-5.8, 0.0, 26.0 + ci * 5.0))

	_add_chunk_multimeshes(root, trees, lamps, hydrants)
	return root


func _add_chunk_multimeshes(
	root: Node3D,
	trees: Array[Transform3D],
	lamps: Array[Transform3D],
	hydrants: Array[Transform3D],
) -> void:
	if not trees.is_empty():
		var nt := trees.size()
		var mm_t := MultiMesh.new()
		mm_t.transform_format = MultiMesh.TRANSFORM_3D
		mm_t.mesh = _trunk_mesh
		mm_t.instance_count = nt
		var mm_l := MultiMesh.new()
		mm_l.transform_format = MultiMesh.TRANSFORM_3D
		mm_l.mesh = _leaf_mesh
		var offs: Array[Vector3] = [Vector3(0.0, 4.1, 0.0), Vector3(0.95, 3.6, 0.55), Vector3(-0.9, 3.7, -0.5)]
		mm_l.instance_count = nt * offs.size()
		var idx := 0
		for i in range(nt):
			mm_t.set_instance_transform(i, trees[i].translated_local(Vector3(0.0, 1.6, 0.0)))
			for o in offs:
				mm_l.set_instance_transform(idx, trees[i].translated_local(o))
				idx += 1
		var mmi_t := MultiMeshInstance3D.new()
		mmi_t.multimesh = mm_t
		mmi_t.material_override = _trunk_mat
		root.add_child(mmi_t)
		var mmi_l := MultiMeshInstance3D.new()
		mmi_l.multimesh = mm_l
		mmi_l.material_override = _leaf_mat
		root.add_child(mmi_l)

	if not lamps.is_empty():
		var nl := lamps.size()
		var mm_p := MultiMesh.new()
		mm_p.transform_format = MultiMesh.TRANSFORM_3D
		mm_p.mesh = _lamp_pole_mesh
		mm_p.instance_count = nl
		var mm_b := MultiMesh.new()
		mm_b.transform_format = MultiMesh.TRANSFORM_3D
		mm_b.mesh = _lamp_bulb_mesh
		mm_b.instance_count = nl
		for i in range(nl):
			mm_p.set_instance_transform(i, lamps[i].translated_local(Vector3(0.0, 3.7, 0.0)))
			mm_b.set_instance_transform(i, lamps[i].translated_local(Vector3(0.0, 7.35, -0.55)))
		var mmi_p := MultiMeshInstance3D.new()
		mmi_p.multimesh = mm_p
		mmi_p.material_override = _pole_mat
		mmi_p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		root.add_child(mmi_p)
		var mmi_b := MultiMeshInstance3D.new()
		mmi_b.multimesh = mm_b
		mmi_b.material_override = _streetlamp_bulb_mat
		mmi_b.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		root.add_child(mmi_b)

	if not hydrants.is_empty():
		var nh := hydrants.size()
		var mm_h := MultiMesh.new()
		mm_h.transform_format = MultiMesh.TRANSFORM_3D
		mm_h.mesh = _hydrant_mesh
		mm_h.instance_count = nh
		for i in range(nh):
			mm_h.set_instance_transform(i, hydrants[i].translated_local(Vector3(0.0, 0.39, 0.0)))
		var mmi_h := MultiMeshInstance3D.new()
		mmi_h.multimesh = mm_h
		mmi_h.material_override = _hydrant_mat
		mmi_h.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		root.add_child(mmi_h)


func _add_signal_gantry(parent: Node3D, pos: Vector3, yaw_deg: float, is_ns: bool) -> void:
	var root := Node3D.new()
	root.position = pos
	root.rotation_degrees.y = yaw_deg
	parent.add_child(root)

	var pole := MeshInstance3D.new()
	pole.mesh = _signal_pole_mesh
	pole.material_override = _pole_mat
	pole.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	pole.position = Vector3(0.0, 3.15, 0.0)
	root.add_child(pole)

	var arm := MeshInstance3D.new()
	arm.mesh = _signal_arm_mesh
	arm.material_override = _pole_mat
	arm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	arm.rotation_degrees.z = 90.0
	arm.position = Vector3(-3.0, 6.0, 0.0)
	root.add_child(arm)

	var head := MeshInstance3D.new()
	head.mesh = _signal_head_mesh
	head.material_override = _nyc_yellow_head_mat
	head.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	head.position = Vector3(-4.6, 5.75, 0.0)
	root.add_child(head)

	var mats: Array[StandardMaterial3D] = []
	if is_ns:
		mats = [_ns_red_mat, _ns_yellow_mat, _ns_green_mat]
	else:
		mats = [_ew_red_mat, _ew_yellow_mat, _ew_green_mat]

	for idx in range(3):
		var y_off: float = 0.34 - idx * 0.34
		for z_face in [-0.16, 0.16]:
			var bulb := MeshInstance3D.new()
			bulb.mesh = _signal_bulb_mesh
			bulb.material_override = mats[idx]
			bulb.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			bulb.position = Vector3(-4.6, 5.75 + y_off, z_face)
			root.add_child(bulb)


func _add_nyc_building(
	parent: Node3D,
	base_pos: Vector3,
	size: Vector3,
	facade_mat: Material,
	awning_mat: Material,
	add_spire: bool,
) -> void:
	# Reuses shared unit BoxMesh & BoxShape3D -> zero mesh allocation stall during streaming!
	var sb := StaticBody3D.new()
	sb.position = base_pos + Vector3(0.0, size.y * 0.5, 0.0)
	sb.collision_layer = 1
	var col := CollisionShape3D.new()
	col.shape = _unit_box_shape
	col.scale = size
	sb.add_child(col)

	var body := MeshInstance3D.new()
	body.mesh = _unit_box_mesh
	body.scale = size
	body.material_override = facade_mat
	sb.add_child(body)

	var awning := MeshInstance3D.new()
	awning.mesh = _unit_box_mesh
	awning.scale = Vector3(size.x + 1.2, 0.65, size.z + 1.2)
	awning.material_override = awning_mat
	awning.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	awning.position = Vector3(0.0, -size.y * 0.5 + 4.0, 0.0)
	sb.add_child(awning)

	if add_spire:
		var crown := MeshInstance3D.new()
		crown.mesh = _unit_box_mesh
		crown.scale = Vector3(size.x * 0.60, 8.0, size.z * 0.60)
		crown.material_override = facade_mat
		crown.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		crown.position = Vector3(0.0, size.y * 0.5 + 4.0, 0.0)
		sb.add_child(crown)

	parent.add_child(sb)


func _add_billboard(parent: Node3D, pos: Vector3, yaw_deg: float, sz: Vector2, mat: Material) -> void:
	var m := MeshInstance3D.new()
	var pm := BoxMesh.new()
	pm.size = Vector3(sz.x, sz.y, 0.4)
	m.mesh = pm
	m.material_override = mat
	m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	m.position = pos
	m.rotation_degrees.y = yaw_deg
	parent.add_child(m)


func _add_cone(parent: Node3D, pos: Vector3) -> void:
	var cone_body := StaticBody3D.new()
	cone_body.position = pos
	cone_body.collision_layer = 2
	var col := CollisionShape3D.new()
	col.shape = _cone_shape
	col.position = Vector3(0.0, 0.39, 0.0)
	cone_body.add_child(col)

	var cone := MeshInstance3D.new()
	cone.mesh = _cone_mesh
	cone.material_override = _cone_orange_mat
	cone.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	cone.position = Vector3(0.0, 0.38, 0.0)
	cone_body.add_child(cone)

	var stripe := MeshInstance3D.new()
	stripe.mesh = _cone_band_mesh
	stripe.material_override = _cone_band_mat
	stripe.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	stripe.position = Vector3(0.0, 0.52, 0.0)
	cone_body.add_child(stripe)
	parent.add_child(cone_body)


# ============================================================================
# ACTIVE ENTITY BUBBLE POOL (Constant Memory, Always Bustling Around Player!)
# ============================================================================

func _init_entity_pools() -> void:
	# 1. Pool of 24 Mixed NYC Traffic Vehicles (recycled dynamically within 180m bubble!)
	var fleet: Array[Dictionary] = [
		{"path": "res://assets/models/vehicles/car2.gltf",      "w": 2.2, "h": 1.7, "l": 5.4, "spd": 13.0, "aggr": 0.80, "bus": false, "taxi": true,  "police": false, "deliv": false},
		{"path": "res://assets/models/vehicles/car-taxi.glb",   "w": 2.1, "h": 1.65,"l": 4.75,"spd": 12.6, "aggr": 0.78, "bus": false, "taxi": true,  "police": false, "deliv": false},
		{"path": "res://assets/models/vehicles/car6.gltf",      "w": 2.0, "h": 1.5, "l": 5.0, "spd": 12.0, "aggr": 0.52, "bus": false, "taxi": false, "police": false, "deliv": false},
		{"path": "res://assets/models/vehicles/car5.gltf",      "w": 2.2, "h": 1.9, "l": 4.5, "spd": 11.4, "aggr": 0.48, "bus": false, "taxi": false, "police": false, "deliv": false},
		{"path": "res://assets/models/vehicles/car-police.glb", "w": 2.1, "h": 1.6, "l": 4.75,"spd": 12.8, "aggr": 0.68, "bus": false, "taxi": false, "police": true,  "deliv": false},
		{"path": "res://assets/models/vehicles/bus-city.glb",   "w": 2.9, "h": 3.4, "l": 12.8,"spd": 8.6,  "aggr": 0.15, "bus": true,  "taxi": false, "police": false, "deliv": false},
		{"path": "res://assets/models/vehicles/car-pickup.glb", "w": 2.25,"h": 1.9, "l": 5.6, "spd": 10.6, "aggr": 0.42, "bus": false, "taxi": false, "police": false, "deliv": true},
		{"path": "res://assets/models/vehicles/car-suv.glb",    "w": 2.2, "h": 1.75,"l": 4.8, "spd": 11.6, "aggr": 0.58, "bus": false, "taxi": false, "police": false, "deliv": false},
		{"path": "res://assets/models/vehicles/SM_Tesla.glb",   "w": 2.1, "h": 1.45,"l": 4.95,"spd": 12.5, "aggr": 0.62, "bus": false, "taxi": false, "police": false, "deliv": false},
		{"path": "res://assets/models/vehicles/car1.gltf",      "w": 3.0, "h": 3.8, "l": 12.0,"spd": 8.4,  "aggr": 0.15, "bus": true,  "taxi": false, "police": false, "deliv": false},
	]

	for i in range(16):
		var spec: Dictionary = fleet[i % fleet.size()]
		var car: TrafficCar = TrafficCarScript.new()
		car.name = "NYCPoolCar_%d" % i
		car.model_path = spec["path"]
		car.vehicle_width = spec["w"]
		car.vehicle_height = spec["h"]
		car.vehicle_length = spec["l"]
		car.base_cruise_speed = spec["spd"]
		car.aggression = spec["aggr"]
		car.is_bus = spec["bus"]
		car.is_taxi = spec["taxi"]
		car.is_police = spec["police"]
		car.is_delivery = spec["deliv"]
		car.world_ref = self

		var gx: int = (i % 3) - 1
		var gz: int = ((i / 3) % 3) - 1
		var d_idx: int = i % 4
		var step: Vector2i = TrafficCarScript.DIR_GRID_STEP[d_idx]
		var d_vec: Vector3 = TrafficCarScript.DIRS[d_idx]
		var r_vec := Vector3(-d_vec.z, 0.0, d_vec.x)
		var lane: int = i % 2
		var pos: Vector3 = Vector3(float(gx) * BLOCK_SPAN, 0.0, float(gz) * BLOCK_SPAN) + d_vec * _pool_rng.randf_range(22.0, 68.0) + r_vec * TrafficCarScript.LANE_OFFSETS[lane]
		if pos.distance_to(Vector3(-2.2, 0.0, -46.0)) < 20.0:
			pos += d_vec * 32.0
		car.position = pos
		car.grid_idx = Vector2i(gx, gz) + step
		car.dir_idx = d_idx
		car.lane_idx = lane
		add_child(car)
		_traffic_cars.append(car)

	# 2. Pool of 18 Fast Animated NYC Pedestrians (4.7K-poly CesiumMan + light Soldier walkers; NO 28K-poly Michelle!)
	var ped_models: Array[Dictionary] = [
		{"path": "res://assets/models/pedestrians/CesiumMan.glb", "scale": 1.05, "yaw": 0.0,   "anim": "Anim_0", "spd": 1.48},
		{"path": "res://assets/models/pedestrians/CesiumMan.glb", "scale": 1.02, "yaw": 0.0,   "anim": "Anim_0", "spd": 1.62},
		{"path": "res://assets/models/pedestrians/CesiumMan.glb", "scale": 1.08, "yaw": 0.0,   "anim": "Anim_0", "spd": 1.38},
		{"path": "res://assets/models/pedestrians/Soldier.glb",   "scale": 1.00, "yaw": 180.0, "anim": "Walk",   "spd": 1.58},
		{"path": "res://assets/models/pedestrians/Soldier.glb",   "scale": 1.00, "yaw": 180.0, "anim": "Run",    "spd": 3.10},
	]
	for i in range(18):
		var spec: Dictionary = ped_models[i % ped_models.size()]
		var p: NPCWalker = NPCWalkerScript.new()
		p.name = "NYCPoolPed_%d" % i
		p.model_path = spec["path"]
		p.model_scale = spec["scale"]
		p.model_yaw_offset_deg = spec["yaw"]
		p.preferred_anim = spec["anim"]
		p.walk_speed = spec["spd"] * _pool_rng.randf_range(0.88, 1.16)
		p.city_roamer = true
		p.is_animal = false
		p.corner_grid = Vector2i((i % 3) - 1, ((i / 3) % 3) - 1)
		p.corner_sign = Vector2i(1 if _pool_rng.randf() < 0.5 else -1, 1 if _pool_rng.randf() < 0.5 else -1)
		p.world_ref = self
		add_child(p)
		_pedestrians.append(p)

	# 3. Pool of 8 Animated Animals (4 roaming dogs/foxes, 2 Central Park horses, 2 soaring birds!)
	var animal_specs: Array[Dictionary] = [
		{"model": "res://assets/models/animals/Fox.glb",   "scale": 0.011,  "anim": "Walk",        "spd": 2.4, "fly": false, "roam": true,  "rad": 0.3,  "h": 0.7},
		{"model": "res://assets/models/animals/Fox.glb",   "scale": 0.011,  "anim": "Run",         "spd": 3.5, "fly": false, "roam": true,  "rad": 0.3,  "h": 0.7},
		{"model": "res://assets/models/animals/Fox.glb",   "scale": 0.010,  "anim": "Walk",        "spd": 2.2, "fly": false, "roam": true,  "rad": 0.3,  "h": 0.7},
		{"model": "res://assets/models/animals/Fox.glb",   "scale": 0.011,  "anim": "Run",         "spd": 3.3, "fly": false, "roam": true,  "rad": 0.3,  "h": 0.7},
		{"model": "res://assets/models/animals/Horse.glb", "scale": 0.0085, "anim": "horse_A_",    "spd": 3.4, "fly": false, "roam": false, "rad": 0.65, "h": 1.6},
		{"model": "res://assets/models/animals/Horse.glb", "scale": 0.0082, "anim": "horse_A_",    "spd": 3.1, "fly": false, "roam": false, "rad": 0.65, "h": 1.6},
		{"model": "res://assets/models/animals/Stork.glb", "scale": 0.015,  "anim": "storkFly_B_", "spd": 9.5, "fly": true,  "roam": false, "rad": 0.3,  "h": 0.5},
		{"model": "res://assets/models/animals/Stork.glb", "scale": 0.014,  "anim": "storkFly_B_", "spd": 8.6, "fly": true,  "roam": false, "rad": 0.3,  "h": 0.5},
	]
	for i in range(animal_specs.size()):
		var a: Dictionary = animal_specs[i]
		var w: NPCWalker = NPCWalkerScript.new()
		w.name = "NYCPoolAnimal_%d" % i
		w.model_path = a["model"]
		w.model_scale = a["scale"]
		w.preferred_anim = a["anim"]
		w.walk_speed = a["spd"]
		w.is_flying = a["fly"]
		w.is_animal = true
		w.city_roamer = a["roam"]
		w.collider_radius = a["rad"]
		w.collider_height = a["h"]
		w.world_ref = self
		if a["roam"]:
			w.corner_grid = Vector2i((i % 2), -1 + (i % 2))
			w.corner_sign = Vector2i(1 if i % 2 == 0 else -1, 1)
		elif a["fly"]:
			var alt: float = 19.0 + float(i % 4) * 3.5
			w.waypoints = [
				Vector3(50.0, alt, -60.0),
				Vector3(-60.0, alt + 2.0, -40.0),
				Vector3(-50.0, alt, 60.0),
				Vector3(60.0, alt + 3.0, 50.0),
			]
		else:
			var z_off: float = -50.0 if i % 2 == 0 else -150.0
			w.waypoints = [
				Vector3(28.0, 0.12, z_off + 20.0),
				Vector3(74.0, 0.12, z_off + 20.0),
				Vector3(74.0, 0.12, z_off - 24.0),
				Vector3(28.0, 0.12, z_off - 24.0),
			]
		add_child(w)
		_animals.append(w)

	active_vehicle_count = _traffic_cars.size()
	active_ped_count = _pedestrians.size()
	active_animal_count = _animals.size()


func _recycle_entity_pools() -> void:
	if player_car == null or not is_instance_valid(player_car):
		return
	var ppos: Vector3 = player_car.global_position
	var pfwd: Vector3 = player_car.global_transform.basis.z
	pfwd.y = 0.0
	pfwd = pfwd.normalized() if pfwd.length() > 0.1 else Vector3(0.0, 0.0, 1.0)
	# Bias recycled entities slightly ahead of the Tesla's travel vector!
	var lead_chunk: Vector2i = _world_to_chunk(ppos + pfwd * 95.0)

	# 1. Recycle Traffic Cars farther than 145m so 16 pooled cars stay densely packed around you!
	for car in _traffic_cars:
		if not is_instance_valid(car):
			continue
		if car.global_position.distance_to(ppos) > 145.0:
			var dx: int = _pool_rng.randi_range(-1, 1)
			var dz: int = _pool_rng.randi_range(-1, 1)
			var spawn_g := Vector2i(lead_chunk.x + dx, lead_chunk.y + dz)
			var d_idx: int = _pool_rng.randi() % 4
			var step: Vector2i = TrafficCarScript.DIR_GRID_STEP[d_idx]
			var d_vec: Vector3 = TrafficCarScript.DIRS[d_idx]
			var r_vec := Vector3(-d_vec.z, 0.0, d_vec.x)
			var lane: int = _pool_rng.randi() % 2
			var spawn_pos: Vector3 = Vector3(float(spawn_g.x) * BLOCK_SPAN, 0.0, float(spawn_g.y) * BLOCK_SPAN) + d_vec * _pool_rng.randf_range(20.0, 62.0) + r_vec * TrafficCarScript.LANE_OFFSETS[lane]
			# Never pop-in directly next to the player
			if spawn_pos.distance_to(ppos) > 75.0:
				car.recycle_to(spawn_pos, spawn_g + step, d_idx, lane)

	# 2. Recycle Pedestrians farther than 105m so 18 pooled peds stay packed along nearby crosswalks!
	for p in _pedestrians:
		if not is_instance_valid(p):
			continue
		if p.global_position.distance_to(ppos) > 105.0:
			var g := Vector2i(lead_chunk.x + _pool_rng.randi_range(-1, 1), lead_chunk.y + _pool_rng.randi_range(-1, 1))
			var s := Vector2i(1 if _pool_rng.randf() < 0.5 else -1, 1 if _pool_rng.randf() < 0.5 else -1)
			var candidate := Vector3(float(g.x) * BLOCK_SPAN + float(s.x) * 9.4, 0.08, float(g.y) * BLOCK_SPAN + float(s.y) * 9.4)
			if candidate.distance_to(ppos) > 65.0:
				p.recycle_to_corner(g, s)

	# 3. Recycle Roaming Animals & Flying Birds farther than 170m
	for a in _animals:
		if not is_instance_valid(a):
			continue
		if a.global_position.distance_to(ppos) > 170.0:
			if a.city_roamer:
				var g := Vector2i(lead_chunk.x + _pool_rng.randi_range(-1, 1), lead_chunk.y + _pool_rng.randi_range(-1, 1))
				var s := Vector2i(1 if _pool_rng.randf() < 0.5 else -1, 1 if _pool_rng.randf() < 0.5 else -1)
				a.recycle_to_corner(g, s)
			elif a.is_flying:
				var alt: float = _pool_rng.randf_range(19.0, 31.0)
				var cx: float = float(lead_chunk.x) * BLOCK_SPAN
				var cz: float = float(lead_chunk.y) * BLOCK_SPAN
				a.recycle_to_loop([
					Vector3(cx + 60.0, alt, cz - 60.0),
					Vector3(cx - 60.0, alt + 2.0, cz - 50.0),
					Vector3(cx - 55.0, alt, cz + 60.0),
					Vector3(cx + 65.0, alt + 3.0, cz + 50.0),
				])


# ============================================================================
# SHARED RESOURCES, TRAFFIC SIGNALS, LIGHTING & AI DIRECTOR
# ============================================================================

func _build_moving_ground_anchor() -> void:
	_ground_anchor = Node3D.new()
	_ground_anchor.name = "MovingGroundAnchor"
	add_child(_ground_anchor)

	var ground_body := StaticBody3D.new()
	ground_body.collision_layer = 1
	ground_body.collision_mask = 1
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(800.0, 2.0, 800.0)
	col.shape = box
	col.position = Vector3(0.0, -1.0, 0.0)
	ground_body.add_child(col)
	_ground_anchor.add_child(ground_body)

	var base_mat := StandardMaterial3D.new()
	base_mat.albedo_texture = _load_tex("res://assets/textures/sidewalk_albedo.png")
	base_mat.roughness = 0.88
	base_mat.uv1_scale = Vector3(85.0, 85.0, 1.0)
	var apron := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(900.0, 900.0)
	apron.mesh = pm
	apron.material_override = base_mat
	apron.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	apron.position = Vector3(0.0, -0.04, 0.0)
	_ground_anchor.add_child(apron)


func _init_shared_assets() -> void:
	_ns_red_mat = _make_emissive_mat(Color(0.2, 0.02, 0.02), Color(1.0, 0.08, 0.05), 0.0)
	_ns_yellow_mat = _make_emissive_mat(Color(0.2, 0.16, 0.02), Color(1.0, 0.78, 0.05), 0.0)
	_ns_green_mat = _make_emissive_mat(Color(0.02, 0.2, 0.06), Color(0.08, 1.0, 0.32), 6.0)
	_ew_red_mat = _make_emissive_mat(Color(0.2, 0.02, 0.02), Color(1.0, 0.08, 0.05), 6.0)
	_ew_yellow_mat = _make_emissive_mat(Color(0.2, 0.16, 0.02), Color(1.0, 0.78, 0.05), 0.0)
	_ew_green_mat = _make_emissive_mat(Color(0.02, 0.2, 0.06), Color(0.08, 1.0, 0.32), 0.0)
	_streetlamp_bulb_mat = _make_emissive_mat(Color(1.0, 0.94, 0.80), Color(1.0, 0.86, 0.62), 1.0)

	_road_mat = StandardMaterial3D.new()
	_road_mat.albedo_texture = _load_tex("res://assets/textures/road_4lane_albedo.png")
	_road_mat.roughness_texture = _load_tex("res://assets/textures/road_4lane_roughness.png")
	_road_mat.normal_enabled = true
	_road_mat.normal_texture = _load_tex("res://assets/textures/road_4lane_normal.png")
	_road_mat.normal_scale = 0.72
	_road_mat.uv1_scale = Vector3(1.0, SEG_LEN / 18.0, 1.0)

	_inter_mat = StandardMaterial3D.new()
	_inter_mat.albedo_texture = _load_tex("res://assets/textures/road_intersection_albedo.png")
	_inter_mat.normal_enabled = true
	_inter_mat.normal_texture = _load_tex("res://assets/textures/road_4lane_normal.png")
	_inter_mat.roughness = 0.78

	_sidewalk_mat = StandardMaterial3D.new()
	_sidewalk_mat.albedo_texture = _load_tex("res://assets/textures/sidewalk_albedo.png")
	_sidewalk_mat.normal_enabled = true
	_sidewalk_mat.normal_texture = _load_tex("res://assets/textures/sidewalk_normal.png")
	_sidewalk_mat.roughness = 0.85
	_sidewalk_mat.uv1_scale = Vector3(14.0, 14.0, 1.0)

	_glass_mat = StandardMaterial3D.new()
	_glass_mat.albedo_texture = _load_tex("res://assets/textures/building_glass_albedo.png")
	_glass_mat.roughness_texture = _load_tex("res://assets/textures/building_glass_roughness.png")
	_glass_mat.metallic = 0.40
	_glass_mat.uv1_triplanar = true
	_glass_mat.uv1_scale = Vector3(0.042, 0.042, 0.042)

	_limestone_mat = StandardMaterial3D.new()
	_limestone_mat.albedo_texture = _load_tex("res://assets/textures/building_concrete_albedo.png")
	_limestone_mat.roughness_texture = _load_tex("res://assets/textures/building_concrete_roughness.png")
	_limestone_mat.metallic = 0.08
	_limestone_mat.uv1_triplanar = true
	_limestone_mat.uv1_scale = Vector3(0.052, 0.052, 0.052)

	_brick_mat = StandardMaterial3D.new()
	_brick_mat.albedo_texture = _load_tex("res://assets/textures/nyc_brick_albedo.png")
	_brick_mat.roughness_texture = _load_tex("res://assets/textures/nyc_brick_roughness.png")
	_brick_mat.metallic = 0.05
	_brick_mat.uv1_triplanar = true
	_brick_mat.uv1_scale = Vector3(0.055, 0.055, 0.055)

	_roof_mat = StandardMaterial3D.new()
	_roof_mat.albedo_color = Color(0.22, 0.24, 0.27)
	_roof_mat.roughness = 0.88

	_grass_mat = StandardMaterial3D.new()
	_grass_mat.albedo_texture = _load_tex("res://assets/textures/grass_albedo.png")
	_grass_mat.uv1_scale = Vector3(11.0, 11.0, 1.0)
	_grass_mat.roughness = 0.90

	_pond_mat = StandardMaterial3D.new()
	_pond_mat.albedo_color = Color(0.08, 0.24, 0.32)
	_pond_mat.metallic = 0.35
	_pond_mat.roughness = 0.12

	_pole_mat = StandardMaterial3D.new()
	_pole_mat.albedo_color = Color(0.15, 0.17, 0.20)
	_pole_mat.metallic = 0.72
	_pole_mat.roughness = 0.35

	_nyc_yellow_head_mat = StandardMaterial3D.new()
	_nyc_yellow_head_mat.albedo_color = Color(0.88, 0.66, 0.06)
	_nyc_yellow_head_mat.roughness = 0.42

	_trunk_mat = StandardMaterial3D.new()
	_trunk_mat.albedo_color = Color(0.28, 0.20, 0.13)
	_trunk_mat.roughness = 0.92

	_leaf_mat = StandardMaterial3D.new()
	_leaf_mat.albedo_color = Color(0.18, 0.36, 0.15)
	_leaf_mat.roughness = 0.84

	_hydrant_mat = StandardMaterial3D.new()
	_hydrant_mat.albedo_color = Color(0.76, 0.10, 0.08)
	_hydrant_mat.metallic = 0.35
	_hydrant_mat.roughness = 0.38

	_cone_orange_mat = StandardMaterial3D.new()
	_cone_orange_mat.albedo_color = Color(0.98, 0.36, 0.04)
	_cone_orange_mat.roughness = 0.42

	_cone_band_mat = _make_emissive_mat(Color(0.95, 0.96, 0.98), Color(0.9, 0.92, 0.96), 0.5)

	for ac in [Color(0.68, 0.12, 0.12), Color(0.10, 0.36, 0.20), Color(0.12, 0.22, 0.48), Color(0.75, 0.52, 0.10)]:
		var am := StandardMaterial3D.new()
		am.albedo_color = ac
		am.roughness = 0.65
		_awning_mats.append(am)

	for bi in range(1, 4):
		var bm := StandardMaterial3D.new()
		var btex := _load_tex("res://assets/textures/nyc_billboard_%d.png" % bi)
		bm.albedo_texture = btex
		bm.emission_enabled = true
		bm.emission_texture = btex
		bm.emission_energy_multiplier = 2.0
		bm.roughness = 0.2
		_billboard_mats.append(bm)

	# Shared primitive meshes & shapes (reused across all streamed chunks -> zero GPU upload hitch!)
	_unit_box_mesh = BoxMesh.new()
	_unit_box_mesh.size = Vector3.ONE
	_unit_box_shape = BoxShape3D.new()
	_unit_box_shape.size = Vector3.ONE
	_road_plane_mesh = PlaneMesh.new()
	_road_plane_mesh.size = Vector2(ROAD_W, SEG_LEN)
	_inter_plane_mesh = PlaneMesh.new()
	_inter_plane_mesh.size = Vector2(ROAD_W, ROAD_W)
	_sidewalk_box_mesh = BoxMesh.new()
	_sidewalk_box_mesh.size = Vector3(82.0, 0.08, 82.0)
	_sidewalk_box_shape = BoxShape3D.new()
	_sidewalk_box_shape.size = Vector3(82.0, 0.08, 82.0)

	_signal_pole_mesh = CylinderMesh.new()
	_signal_pole_mesh.top_radius = 0.12; _signal_pole_mesh.bottom_radius = 0.16; _signal_pole_mesh.height = 6.3; _signal_pole_mesh.radial_segments = 7
	_signal_arm_mesh = CylinderMesh.new()
	_signal_arm_mesh.top_radius = 0.08; _signal_arm_mesh.bottom_radius = 0.10; _signal_arm_mesh.height = 6.0; _signal_arm_mesh.radial_segments = 7
	_signal_head_mesh = BoxMesh.new()
	_signal_head_mesh.size = Vector3(0.42, 1.18, 0.34)
	_signal_bulb_mesh = SphereMesh.new()
	_signal_bulb_mesh.radius = 0.13; _signal_bulb_mesh.height = 0.26; _signal_bulb_mesh.radial_segments = 8; _signal_bulb_mesh.rings = 4

	_trunk_mesh = CylinderMesh.new()
	_trunk_mesh.top_radius = 0.16; _trunk_mesh.bottom_radius = 0.25; _trunk_mesh.height = 3.2; _trunk_mesh.radial_segments = 7
	_leaf_mesh = SphereMesh.new()
	_leaf_mesh.radius = 1.85; _leaf_mesh.height = 2.8; _leaf_mesh.radial_segments = 9; _leaf_mesh.rings = 5
	_lamp_pole_mesh = CylinderMesh.new()
	_lamp_pole_mesh.top_radius = 0.07; _lamp_pole_mesh.bottom_radius = 0.11; _lamp_pole_mesh.height = 7.4; _lamp_pole_mesh.radial_segments = 6
	_lamp_bulb_mesh = BoxMesh.new()
	_lamp_bulb_mesh.size = Vector3(0.45, 0.12, 0.95)
	_hydrant_mesh = CylinderMesh.new()
	_hydrant_mesh.top_radius = 0.14; _hydrant_mesh.bottom_radius = 0.17; _hydrant_mesh.height = 0.78; _hydrant_mesh.radial_segments = 8
	_cone_mesh = CylinderMesh.new()
	_cone_mesh.top_radius = 0.06; _cone_mesh.bottom_radius = 0.24; _cone_mesh.height = 0.76; _cone_mesh.radial_segments = 8
	_cone_band_mesh = CylinderMesh.new()
	_cone_band_mesh.top_radius = 0.115; _cone_band_mesh.bottom_radius = 0.145; _cone_band_mesh.height = 0.14; _cone_band_mesh.radial_segments = 8
	_cone_shape = CylinderShape3D.new()
	_cone_shape.radius = 0.25; _cone_shape.height = 0.78


func _setup_ai_director() -> void:
	_dir_http = HTTPRequest.new()
	_dir_http.name = "AIDirectorHTTP"
	_dir_http.timeout = 12.0
	add_child(_dir_http)
	_dir_http.request_completed.connect(_on_director_response)


func _poll_ai_director() -> void:
	var ppos: Vector3 = player_car.global_position
	var imu: Dictionary = player_car.call("get_imu_dict") if player_car.has_method("get_imu_dict") else {}
	var zone: String = "Central Park" if (current_chunk.x == 0 and (current_chunk.y == -1 or current_chunk.y == -2)) else ("Midtown Manhattan" if abs(current_chunk.x) <= 1 else "Manhattan Avenues")
	var payload := {
		"zone": zone,
		"speed_kmh": float(imu.get("speed_kmh", 0.0)),
		"g_lat": float(imu.get("g_lat", 0.0)),
		"jerk": float(imu.get("jerk_total_mps3", 0.0)),
		"nearby_vehicles": get_nearby_vehicle_count(ppos, 65.0),
		"nearby_pedestrians": get_nearby_pedestrian_count(ppos, 55.0),
		"lighting": get_lighting_name(),
	}
	var headers := PackedStringArray(["Content-Type: application/json"])
	if _dir_http.request(director_url, headers, HTTPClient.METHOD_POST, JSON.stringify(payload)) == OK:
		_dir_busy = true


func _on_director_response(result: int, code: int, _headers: PackedStringArray, body: PackedByteArray) -> void:
	_dir_busy = false
	if result != HTTPRequest.RESULT_SUCCESS or code != 200:
		return
	var parsed: Variant = JSON.parse_string(body.get_string_from_utf8())
	if typeof(parsed) != TYPE_DICTIONARY:
		return
	ai_speed_mult = clampf(float(parsed.get("speed_mult", 1.0)), 0.65, 1.35)
	ai_aggression_boost = clampf(float(parsed.get("aggression_boost", 0.1)), -0.2, 0.50)
	ai_jaywalk_prob = clampf(float(parsed.get("jaywalk_prob", 0.18)), 0.05, 0.58)
	ai_ped_speed_mult = clampf(float(parsed.get("ped_speed_mult", 1.05)), 0.8, 1.5)
	ai_double_park_rate = clampf(float(parsed.get("double_park_rate", 0.22)), 0.05, 0.55)
	ai_bus_stop_rate = clampf(float(parsed.get("bus_stop_rate", 0.28)), 0.10, 0.55)

	var d1_m: String = str(parsed.get("d1_model", "d1-omni"))
	var d1_ms: float = float(parsed.get("d1_latency_ms", 0.0))
	var cab_mode: String = str(parsed.get("cab_mode", "normal"))
	var ped_mode: String = str(parsed.get("ped_mode", "crosswalk"))
	var haz_pct: int = int(round(float(parsed.get("sudden_hazard_prob", 0.0)) * 100.0))
	ai_d1_summary = "%s (%.0fms): cabs=%s • peds=%s • haz=%d%%" % [d1_m, d1_ms, cab_mode, ped_mode, haz_pct]

	var g_m: String = str(parsed.get("gemma_model", "gemma4"))
	var title_s: String = str(parsed.get("scenario_title", "Midtown"))
	var dir_s: String = str(parsed.get("npc_directive", ""))
	ai_gemma_summary = "%s: %s — %s" % [g_m, title_s, dir_s]


func get_nearby_vehicle_count(pos: Vector3, radius: float = 50.0) -> int:
	var count := 0
	for car in _traffic_cars:
		if is_instance_valid(car) and car.global_position.distance_to(pos) <= radius:
			count += 1
	return count


func get_nearby_pedestrian_count(pos: Vector3, radius: float = 55.0) -> int:
	var count := 0
	for p in _pedestrians:
		if is_instance_valid(p) and p.global_position.distance_to(pos) <= radius:
			count += 1
	return count


func should_stop_for_light(pos: Vector3, dir: Vector3) -> bool:
	var ns_moving: bool = absf(dir.z) > absf(dir.x)
	var light_is_green: bool = (signal_timer < 11.0) if ns_moving else (signal_timer >= 14.0 and signal_timer < 25.0)
	if light_is_green:
		return false

	# O(1) math check against the single nearest 100m Manhattan intersection (works infinitely!)
	var near_gx: float = round(pos.x / BLOCK_SPAN) * BLOCK_SPAN
	var near_gz: float = round(pos.z / BLOCK_SPAN) * BLOCK_SPAN
	var inter := Vector3(near_gx, 0.0, near_gz)
	var to_inter := inter - pos
	to_inter.y = 0.0
	var forward_dist: float = to_inter.dot(dir)
	var lateral_dist: float = absf(to_inter.cross(dir).y)
	return forward_dist > 10.5 and forward_dist < 18.0 and lateral_dist < 7.5


func cycle_lighting_preset() -> String:
	lighting_preset_index = (lighting_preset_index + 1) % LIGHTING_NAMES.size()
	apply_lighting_preset(lighting_preset_index)
	return LIGHTING_NAMES[lighting_preset_index]


func get_lighting_name() -> String:
	return LIGHTING_NAMES[lighting_preset_index]


func apply_lighting_preset(idx: int) -> void:
	lighting_preset_index = idx
	if _world_env == null or _sun_light == null or _sky_mat == null:
		return
	var env: Environment = _world_env.environment
	var night_mode := false

	if idx == 0:
		_sun_light.rotation_degrees = Vector3(-24.0, 36.0, 0.0)
		_sun_light.light_color = Color(1.0, 0.86, 0.68)
		_sun_light.light_energy = 1.65
		_sky_mat.sky_top_color = Color(0.16, 0.34, 0.66)
		_sky_mat.sky_horizon_color = Color(0.92, 0.68, 0.48)
		_sky_mat.ground_bottom_color = Color(0.14, 0.16, 0.19)
		_sky_mat.ground_horizon_color = Color(0.65, 0.55, 0.46)
		env.ambient_light_energy = 0.62
		env.fog_enabled = true
		env.fog_light_color = Color(0.84, 0.72, 0.60)
		env.fog_density = 0.0024 # Smoothly blends chunk streaming edge at 250m into horizon!
		env.glow_intensity = 0.42
	elif idx == 1:
		_sun_light.rotation_degrees = Vector3(-58.0, 26.0, 0.0)
		_sun_light.light_color = Color(1.0, 0.97, 0.92)
		_sun_light.light_energy = 1.85
		_sky_mat.sky_top_color = Color(0.15, 0.44, 0.84)
		_sky_mat.sky_horizon_color = Color(0.70, 0.84, 0.96)
		_sky_mat.ground_bottom_color = Color(0.18, 0.20, 0.22)
		_sky_mat.ground_horizon_color = Color(0.58, 0.66, 0.74)
		env.ambient_light_energy = 0.72
		env.fog_enabled = true
		env.fog_light_color = Color(0.76, 0.86, 0.95)
		env.fog_density = 0.0020
		env.glow_intensity = 0.28
	else:
		night_mode = true
		_sun_light.rotation_degrees = Vector3(-18.0, -35.0, 0.0)
		_sun_light.light_color = Color(0.42, 0.54, 0.88)
		_sun_light.light_energy = 0.36
		_sky_mat.sky_top_color = Color(0.02, 0.035, 0.10)
		_sky_mat.sky_horizon_color = Color(0.12, 0.14, 0.26)
		_sky_mat.ground_bottom_color = Color(0.02, 0.025, 0.04)
		_sky_mat.ground_horizon_color = Color(0.09, 0.11, 0.18)
		env.ambient_light_energy = 0.32
		env.fog_enabled = true
		env.fog_light_color = Color(0.10, 0.12, 0.22)
		env.fog_density = 0.0032
		env.glow_intensity = 0.78

	if _streetlamp_bulb_mat != null:
		_streetlamp_bulb_mat.emission_energy_multiplier = 8.0 if night_mode else 1.0


func _setup_environment() -> void:
	_sky_mat = ProceduralSkyMaterial.new()
	_sky_mat.sky_curve = 0.14
	_sky_mat.ground_curve = 0.08
	var sky := Sky.new()
	sky.sky_material = _sky_mat

	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 1.05
	env.ssao_enabled = false
	env.ssr_enabled = false
	env.glow_enabled = false

	_world_env = WorldEnvironment.new()
	_world_env.name = "WorldEnvironment"
	_world_env.environment = env
	add_child(_world_env)

	_sun_light = DirectionalLight3D.new()
	_sun_light.name = "SunLight"
	_sun_light.shadow_enabled = true
	_sun_light.shadow_bias = 0.10
	_sun_light.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	_sun_light.directional_shadow_max_distance = 75.0
	add_child(_sun_light)


func _update_traffic_signals() -> void:
	var ns_state: int = 2
	var ew_state: int = 0
	if signal_timer < 11.0:
		ns_state = 2; ew_state = 0
	elif signal_timer < 14.0:
		ns_state = 1; ew_state = 0
	elif signal_timer < 25.0:
		ns_state = 0; ew_state = 2
	else:
		ns_state = 0; ew_state = 1

	_ns_red_mat.emission_energy_multiplier = 7.5 if ns_state == 0 else 0.05
	_ns_yellow_mat.emission_energy_multiplier = 7.5 if ns_state == 1 else 0.05
	_ns_green_mat.emission_energy_multiplier = 7.5 if ns_state == 2 else 0.05
	_ew_red_mat.emission_energy_multiplier = 7.5 if ew_state == 0 else 0.05
	_ew_yellow_mat.emission_energy_multiplier = 7.5 if ew_state == 1 else 0.05
	_ew_green_mat.emission_energy_multiplier = 7.5 if ew_state == 2 else 0.05


func _make_emissive_mat(base: Color, glow: Color, energy: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = base
	m.roughness = 0.2
	m.emission_enabled = true
	m.emission = glow
	m.emission_energy_multiplier = energy
	return m


func _load_tex(path: String) -> Texture2D:
	var res := load(path)
	if res is Texture2D:
		return res
	return null
