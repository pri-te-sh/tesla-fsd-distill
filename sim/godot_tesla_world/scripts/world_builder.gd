extends Node3D
class_name WorldBuilder

## True Midtown Manhattan 3D GIS Driving World (NYC Open Data):
##  - 2,832 real DoITT building footprints extruded to exact roof heights (33rd St -> 59th St, 8th Ave -> 3rd Ave)
##  - Iconic spires on Empire State Building, Chrysler Building, One Vanderbilt, Bank of America Tower
##  - 530 real CSCL Manhattan streets & avenues (two-way & one-way lane markings, zebra crosswalks, stop bars)
##  - 12 real NYC parks (Bryant Park, Central Park South, Herald Square, Father Duffy Square) with batched trees
##  - Batched GPU meshes (~10 draw calls total!) for locked 60 FPS on Apple Silicon
##  - Graph-routed NYC traffic cars & signal-obeying crosswalk pedestrians!

const ManhattanGraphScript = preload("res://scripts/manhattan_graph.gd")
const TrafficCarScript = preload("res://scripts/traffic_car.gd")
const NPCWalkerScript = preload("res://scripts/npc_walker.gd")

const SIGNAL_CYCLE: float = 28.0
var signal_timer: float = 0.0

var graph: ManhattanGraph = null

# Telemetry read by TeslaHUD
var current_chunk := Vector2i(0, 0)
var loaded_chunk_count: int = 0
var active_vehicle_count: int = 0
var active_ped_count: int = 0
var active_animal_count: int = 0
var current_street_name: String = "5 AVE"
var current_neighborhood: String = "Midtown Manhattan"

# Local Ollama d1-omni:600m + gemma4:e2b AI Director parameters
var ai_speed_mult: float = 1.0
var ai_aggression_boost: float = 0.12
var ai_jaywalk_prob: float = 0.14
var ai_ped_speed_mult: float = 1.05
var ai_double_park_rate: float = 0.18
var ai_bus_stop_rate: float = 0.25
var ai_d1_summary: String = "Midtown GIS Active (2,832 buildings • 530 streets)"
var ai_gemma_summary: String = "Click Map [M] to route anywhere in Midtown!"
var director_url: String = "http://127.0.0.1:8785/npc_director"
var _dir_http: HTTPRequest = null
var _dir_timer: float = 3.0
var _dir_busy: bool = false
var player_car: Node3D = null

# Pooled NPC entities (fixed O(1) memory, recycled along real Manhattan streets ahead of player!)
var _traffic_cars: Array[TrafficCar] = []
var _pedestrians: Array[NPCWalker] = []
var _signal_heads: Array[Dictionary] = []
var _animals: Array[NPCWalker] = []
var _pool_rng := RandomNumberGenerator.new()
var _pool_timer: float = 0.0

# Shared GPU materials
var _ave_red_mat: StandardMaterial3D
var _ave_yellow_mat: StandardMaterial3D
var _ave_green_mat: StandardMaterial3D
var _st_red_mat: StandardMaterial3D
var _st_yellow_mat: StandardMaterial3D
var _st_green_mat: StandardMaterial3D
var _ped_ave_walk_mat: StandardMaterial3D
var _ped_ave_dont_mat: StandardMaterial3D
var _ped_st_walk_mat: StandardMaterial3D
var _ped_st_dont_mat: StandardMaterial3D
var _streetlamp_bulb_mat: StandardMaterial3D

var _road_tw_mat: StandardMaterial3D
var _road_ow_mat: StandardMaterial3D
var _asphalt_mat: StandardMaterial3D
var _paint_white_mat: StandardMaterial3D
var _sidewalk_mat: StandardMaterial3D
var _glass_mat: StandardMaterial3D
var _limestone_mat: StandardMaterial3D
var _brick_mat: StandardMaterial3D
var _roof_mat: StandardMaterial3D
var _spire_mat: StandardMaterial3D
var _grass_mat: StandardMaterial3D
var _pole_mat: StandardMaterial3D
var _nyc_yellow_head_mat: StandardMaterial3D
var _trunk_mat: StandardMaterial3D
var _leaf_mat: StandardMaterial3D
var _sign_pole_mat: StandardMaterial3D
var _sign_back_mat: StandardMaterial3D
var _sign_speed_mat: StandardMaterial3D
var _sign_ow_right_mat: StandardMaterial3D
var _sign_ow_left_mat: StandardMaterial3D
var _sign_stop_mat: StandardMaterial3D
var _sign_dne_mat: StandardMaterial3D
var _sign_ped_mat: StandardMaterial3D

var _unit_box_mesh: BoxMesh
var _signal_pole_mesh: CylinderMesh
var _signal_arm_mesh: CylinderMesh
var _signal_head_mesh: BoxMesh
var _signal_bulb_mesh: QuadMesh
var _sign_post_mesh: CylinderMesh
var _trunk_mesh: CylinderMesh
var _leaf_mesh: SphereMesh

var _world_env: WorldEnvironment = null
var _sun_light: DirectionalLight3D = null
var _sky_mat: ProceduralSkyMaterial = null
var lighting_preset_index: int = 0
const LIGHTING_NAMES: Array[String] = ["NYC Golden Hour", "Midtown Noon", "Manhattan Night"]

# Manhattan avenue unit axis (~29° rotated from geographic North in our (-X=East, +Z=North) frame)
const AVE_AXIS := Vector2(-0.483, 0.876)


func _ready() -> void:
	_pool_rng.seed = 212026
	graph = ManhattanGraphScript.new()
	graph.load_gis()

	_setup_environment()
	_init_shared_assets()
	_build_ground_base()
	_build_gis_roads_and_intersections()
	_build_gis_buildings_batched()
	_build_gis_parks()
	_build_signal_gantries()
	_build_gis_road_signs()
	_build_grab3d_nyc_streetscape()
	_spawn_npc_pools()
	_setup_ai_director()
	apply_lighting_preset(0)
	loaded_chunk_count = graph.buildings.size()


func _process(delta: float) -> void:
	signal_timer = fmod(signal_timer + delta, SIGNAL_CYCLE)
	_update_traffic_signals()

	_pool_timer += delta
	if _pool_timer >= 0.55:
		_pool_timer = 0.0
		_recycle_entity_pools()
		_update_player_location_label()

	_dir_timer += delta
	if _dir_timer >= 9.0 and not _dir_busy and player_car != null and is_instance_valid(player_car):
		_dir_timer = 0.0
		_poll_ai_director()


# ============================================================================
# REAL MIDTOWN MANHATTAN GIS MESH GENERATORS (BATCHED -> LOCKED 60 FPS!)
# ============================================================================

func _build_ground_base() -> void:
	var ground_body := StaticBody3D.new()
	ground_body.name = "ManhattanGround"
	ground_body.collision_layer = 1
	ground_body.collision_mask = 1
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(5000.0, 2.0, 5000.0)
	col.shape = box
	col.position = Vector3(250.0, -1.0, 100.0)
	ground_body.add_child(col)
	add_child(ground_body)

	var apron := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(5200.0, 5200.0)
	apron.mesh = pm
	apron.material_override = _sidewalk_mat
	apron.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	apron.position = Vector3(250.0, 0.0, 100.0)
	add_child(apron)


func _add_quad(st: SurfaceTool, v0: Vector3, v1: Vector3, v2: Vector3, v3: Vector3, uv0: Vector2, uv1: Vector2, uv2: Vector2, uv3: Vector2, n: Vector3) -> void:
	st.set_normal(n)
	st.set_uv(uv0); st.add_vertex(v0)
	st.set_uv(uv1); st.add_vertex(v1)
	st.set_uv(uv2); st.add_vertex(v2)
	st.set_normal(n)
	st.set_uv(uv0); st.add_vertex(v0)
	st.set_uv(uv2); st.add_vertex(v2)
	st.set_uv(uv3); st.add_vertex(v3)


func _build_gis_roads_and_intersections() -> void:
	if graph == null or not graph.loaded:
		return

	var st_tw := SurfaceTool.new()
	st_tw.begin(Mesh.PRIMITIVE_TRIANGLES)
	var st_ow := SurfaceTool.new()
	st_ow.begin(Mesh.PRIMITIVE_TRIANGLES)
	var st_pad := SurfaceTool.new()
	st_pad.begin(Mesh.PRIMITIVE_TRIANGLES)
	var st_paint := SurfaceTool.new()
	st_paint.begin(Mesh.PRIMITIVE_TRIANGLES)

	var up := Vector3.UP

	# 1. Track max road width at each intersection node for clean asphalt pads
	var node_radius: Array[float] = []
	node_radius.resize(graph.nodes.size())
	for i in range(node_radius.size()):
		node_radius[i] = 6.5

	for ed in graph.edges:
		var hw: float = float(ed["width_m"]) * 0.5
		var u: int = int(ed["u"])
		var v: int = int(ed["v"])
		node_radius[u] = maxf(node_radius[u], hw + 1.4)
		node_radius[v] = maxf(node_radius[v], hw + 1.4)

		var pts: Array[Vector3] = ed["pts"]
		var st_road: SurfaceTool = st_tw if int(ed["oneway"]) == 0 else st_ow
		var v_acc: float = 0.0
		for i in range(pts.size() - 1):
			var a: Vector3 = pts[i]
			var b: Vector3 = pts[i + 1]
			var d: Vector3 = b - a
			d.y = 0.0
			var seg_l: float = d.length()
			if seg_l < 0.2:
				continue
			d = d / seg_l
			var r := Vector3(-d.z, 0.0, d.x)
			# Extend slightly into intersection pads so zero cracks appear
			var a_ext: Vector3 = a - d * 1.2
			var b_ext: Vector3 = b + d * 1.2
			var y_r: float = 0.015
			var v0 := Vector3(a_ext.x - r.x * hw, y_r, a_ext.z - r.z * hw)
			var v1 := Vector3(a_ext.x + r.x * hw, y_r, a_ext.z + r.z * hw)
			var v2 := Vector3(b_ext.x + r.x * hw, y_r, b_ext.z + r.z * hw)
			var v3 := Vector3(b_ext.x - r.x * hw, y_r, b_ext.z - r.z * hw)
			var v_next: float = v_acc + (seg_l + 2.4) / 18.0
			_add_quad(st_road, v0, v1, v2, v3, Vector2(0.0, v_acc), Vector2(1.0, v_acc), Vector2(1.0, v_next), Vector2(0.0, v_next), up)
			v_acc = v_next

	# 2. Clean dark asphalt intersection octagons at every node (deg >= 2)
	for n in graph.nodes:
		var nid: int = int(n["id"])
		var center: Vector3 = n["pos"]
		center.y = 0.019
		var rad: float = node_radius[nid]
		var segs: int = 10
		for k in range(segs):
			var a0: float = TAU * float(k) / float(segs)
			var a1: float = TAU * float(k + 1) / float(segs)
			var p0 := Vector3(center.x + cos(a0) * rad, 0.019, center.z + sin(a0) * rad)
			var p1 := Vector3(center.x + cos(a1) * rad, 0.019, center.z + sin(a1) * rad)
			st_pad.set_normal(up)
			st_pad.set_uv(Vector2(0.5, 0.5)); st_pad.add_vertex(center)
			st_pad.set_uv(Vector2(0.5 + cos(a1) * 0.5, 0.5 + sin(a1) * 0.5)); st_pad.add_vertex(p1)
			st_pad.set_uv(Vector2(0.5 + cos(a0) * 0.5, 0.5 + sin(a0) * 0.5)); st_pad.add_vertex(p0)

	# 3. Crisp NYC Zebra Crosswalks & Right-Hand Stop Bars at every signalized intersection arm!
	for ed in graph.edges:
		var u: int = int(ed["u"])
		var v: int = int(ed["v"])
		var hw: float = float(ed["width_m"]) * 0.5
		var oneway: int = int(ed["oneway"])
		var len_m: float = float(ed["length_m"])
		if len_m < 24.0:
			continue

		for end_idx in range(2):
			var nid: int = u if end_idx == 0 else v
			if not bool(graph.nodes[nid]["signal"]):
				continue
			var npos: Vector3 = graph.nodes[nid]["pos"]
			var other_pos: Vector3 = graph.nodes[v if end_idx == 0 else u]["pos"]
			var out_d: Vector3 = other_pos - npos
			out_d.y = 0.0
			if out_d.length() < 1.0:
				continue
			out_d = out_d.normalized()
			var r_vec := Vector3(-out_d.z, 0.0, out_d.x)

			# Zebra crosswalk centered at pad_radius + 1.5m (2.6m deep)
			var cw_c: float = node_radius[nid] + 1.5
			var cw_half_d: float = 1.3
			var usable_hw: float = hw - 0.65
			var n_bars: int = maxi(4, int(floor((usable_hw * 2.0) / 1.25)))
			for bi in range(n_bars):
				var frac: float = -usable_hw + (float(bi) + 0.5) * ((usable_hw * 2.0) / float(n_bars))
				var bar_hw: float = 0.30
				var c_pt: Vector3 = npos + out_d * cw_c + r_vec * frac
				var y_p: float = 0.024
				var q0: Vector3 = c_pt - out_d * cw_half_d - r_vec * bar_hw; q0.y = y_p
				var q1: Vector3 = c_pt - out_d * cw_half_d + r_vec * bar_hw; q1.y = y_p
				var q2: Vector3 = c_pt + out_d * cw_half_d + r_vec * bar_hw; q2.y = y_p
				var q3: Vector3 = c_pt + out_d * cw_half_d - r_vec * bar_hw; q3.y = y_p
				_add_quad(st_paint, q0, q1, q2, q3, Vector2.ZERO, Vector2.RIGHT, Vector2.ONE, Vector2.DOWN, up)

			# White Stop Bar 1.5m behind crosswalk for approaches entering `nid`!
			# Direction entering `nid` is `-out_d`, whose RIGHT-hand side is `-r_vec`!
			var approaching_legal: bool = (oneway == 0) or (end_idx == 0 and oneway == -1) or (end_idx == 1 and oneway == 1)
			if approaching_legal:
				var sb_c: float = cw_c + 2.45
				var sb_a: float = -usable_hw if oneway != 0 else -usable_hw
				var sb_b: float = usable_hw if oneway != 0 else -0.30
				var y_s: float = 0.024
				var s0: Vector3 = npos + out_d * (sb_c - 0.30) + r_vec * sb_a; s0.y = y_s
				var s1: Vector3 = npos + out_d * (sb_c - 0.30) + r_vec * sb_b; s1.y = y_s
				var s2: Vector3 = npos + out_d * (sb_c + 0.30) + r_vec * sb_b; s2.y = y_s
				var s3: Vector3 = npos + out_d * (sb_c + 0.30) + r_vec * sb_a; s3.y = y_s
				_add_quad(st_paint, s0, s1, s2, s3, Vector2.ZERO, Vector2.RIGHT, Vector2.ONE, Vector2.DOWN, up)

	_commit_mesh("ManhattanTwoWayRoads", st_tw, _road_tw_mat, false)
	_commit_mesh("ManhattanOneWayRoads", st_ow, _road_ow_mat, false)
	_commit_mesh("ManhattanIntersectionPads", st_pad, _asphalt_mat, false)
	_commit_mesh("ManhattanCrosswalksAndBars", st_paint, _paint_white_mat, false)


func _build_gis_buildings_batched() -> void:
	if graph == null or not graph.loaded:
		return

	var st_glass := SurfaceTool.new(); st_glass.begin(Mesh.PRIMITIVE_TRIANGLES)
	var st_lime := SurfaceTool.new(); st_lime.begin(Mesh.PRIMITIVE_TRIANGLES)
	var st_brick := SurfaceTool.new(); st_brick.begin(Mesh.PRIMITIVE_TRIANGLES)
	var st_roof := SurfaceTool.new(); st_roof.begin(Mesh.PRIMITIVE_TRIANGLES)
	var st_spire := SurfaceTool.new(); st_spire.begin(Mesh.PRIMITIVE_TRIANGLES)

	var col_body := StaticBody3D.new()
	col_body.name = "ManhattanBuildingColliders"
	col_body.collision_layer = 1
	col_body.collision_mask = 1
	add_child(col_body)

	var up := Vector3.UP

	for b in graph.buildings:
		var ring: Array = b["p"]
		var n_pts: int = ring.size()
		if n_pts < 3:
			continue
		var h: float = float(b["h"])
		var style: String = str(b.get("s", "limestone"))
		var st_wall: SurfaceTool = st_glass if style == "glass" else (st_brick if style == "brick" else st_lime)

		var poly2 := PackedVector2Array()
		var min_x: float = 1e9; var max_x: float = -1e9
		var min_z: float = 1e9; var max_z: float = -1e9

		for i in range(n_pts):
			var p0: Array = ring[i]
			var p1: Array = ring[(i + 1) % n_pts]
			var x0: float = float(p0[0]); var z0: float = float(p0[1])
			var x1: float = float(p1[0]); var z1: float = float(p1[1])
			poly2.append(Vector2(x0, z0))
			min_x = minf(min_x, x0); max_x = maxf(max_x, x0)
			min_z = minf(min_z, z0); max_z = maxf(max_z, z0)

			var dx: float = x1 - x0
			var dz: float = z1 - z0
			var edge_len: float = sqrt(dx * dx + dz * dz)
			if edge_len < 0.15:
				continue
			var norm := Vector3(dz / edge_len, 0.0, -dx / edge_len)
			var a := Vector3(x0, 0.0, z0)
			var b_pt := Vector3(x1, 0.0, z1)
			var c := Vector3(x1, h, z1)
			var d := Vector3(x0, h, z0)
			var u1: float = edge_len * 0.055
			var v1: float = h * 0.055
			_add_quad(st_wall, a, b_pt, c, d, Vector2(0.0, 0.0), Vector2(u1, 0.0), Vector2(u1, v1), Vector2(0.0, v1), norm)

		# Triangulated flat rooftop (Geometry2D.triangulate_polygon handles arbitrary NYC footprints!)
		var tris: PackedInt32Array = Geometry2D.triangulate_polygon(poly2)
		if tris.size() >= 3:
			for t in range(0, tris.size(), 3):
				var pa: Vector2 = poly2[tris[t]]
				var pb: Vector2 = poly2[tris[t + 1]]
				var pc: Vector2 = poly2[tris[t + 2]]
				st_roof.set_normal(up)
				st_roof.set_uv(Vector2(pa.x * 0.05, pa.y * 0.05)); st_roof.add_vertex(Vector3(pa.x, h, pa.y))
				st_roof.set_uv(Vector2(pc.x * 0.05, pc.y * 0.05)); st_roof.add_vertex(Vector3(pc.x, h, pc.y))
				st_roof.set_uv(Vector2(pb.x * 0.05, pb.y * 0.05)); st_roof.add_vertex(Vector3(pb.x, h, pb.y))

		# Iconic Manhattan Skyscraper Spires (Empire State, Chrysler, One Vanderbilt, BoA Tower!)
		var spire_h: float = float(b.get("spire", 0.0))
		if spire_h > 1.0:
			var c_arr: Array = b["c"]
			var sx: float = float(c_arr[0])
			var sz: float = float(c_arr[1])
			var base_r: float = minf(6.5, maxf(2.5, (max_x - min_x) * 0.14))
			# Tapered Art Deco crown + needle spire
			var tip := Vector3(sx, h + spire_h, sz)
			var crown_pts: Array[Vector3] = [
				Vector3(sx - base_r, h, sz - base_r),
				Vector3(sx + base_r, h, sz - base_r),
				Vector3(sx + base_r, h, sz + base_r),
				Vector3(sx - base_r, h, sz + base_r),
			]
			for si in range(4):
				var q0: Vector3 = crown_pts[si]
				var q1: Vector3 = crown_pts[(si + 1) % 4]
				var fn: Vector3 = (tip - q0).cross(q1 - q0).normalized()
				st_spire.set_normal(fn)
				st_spire.set_uv(Vector2(0.0, 0.0)); st_spire.add_vertex(q0)
				st_spire.set_uv(Vector2(1.0, 0.0)); st_spire.add_vertex(q1)
				st_spire.set_uv(Vector2(0.5, 1.0)); st_spire.add_vertex(tip)

		# Exact Manhattan-grid-aligned OBB building collider (rotated -28.9° to match Manhattan avenues so it NEVER juts into streets!)
		var ave2 := AVE_AXIS.normalized()
		var st2 := Vector2(-ave2.y, ave2.x)
		var min_a: float = 1e9; var max_a: float = -1e9
		var min_s: float = 1e9; var max_s: float = -1e9
		for v2 in poly2:
			var pa_proj: float = v2.dot(ave2)
			var ps_proj: float = v2.dot(st2)
			min_a = minf(min_a, pa_proj); max_a = maxf(max_a, pa_proj)
			min_s = minf(min_s, ps_proj); max_s = maxf(max_s, ps_proj)
		var obb_len_a: float = max_a - min_a - 1.8
		var obb_len_s: float = max_s - min_s - 1.8
		if obb_len_a > 3.0 and obb_len_s > 3.0:
			var ca: float = (min_a + max_a) * 0.5
			var cs_p: float = (min_s + max_s) * 0.5
			var center2: Vector2 = ave2 * ca + st2 * cs_p
			if not graph.is_point_on_roadway(Vector3(center2.x, 0.0, center2.y), 2.0):
				var cs := CollisionShape3D.new()
				var bx := BoxShape3D.new()
				bx.size = Vector3(obb_len_s, minf(h, 18.0), obb_len_a)
				cs.shape = bx
				var obb_yaw: float = atan2(ave2.x, ave2.y)
				cs.transform = Transform3D(Basis(Vector3.UP, obb_yaw), Vector3(center2.x, minf(h, 18.0) * 0.5, center2.y))
				col_body.add_child(cs)

	_commit_mesh("ManhattanGlassTowers", st_glass, _glass_mat, false)
	_commit_mesh("ManhattanLimestoneTowers", st_lime, _limestone_mat, false)
	_commit_mesh("ManhattanPreWarBrick", st_brick, _brick_mat, false)
	_commit_mesh("ManhattanRooftops", st_roof, _roof_mat, false)
	_commit_mesh("ManhattanIconicSpires", st_spire, _spire_mat, false)


func _build_gis_parks() -> void:
	if graph == null or not graph.loaded:
		return
	var st_park := SurfaceTool.new()
	st_park.begin(Mesh.PRIMITIVE_TRIANGLES)
	var up := Vector3.UP
	var tree_xforms: Array[Transform3D] = []
	var rng := RandomNumberGenerator.new()
	rng.seed = 4242

	for pk in graph.parks:
		var ring: Array = pk["p"]
		if ring.size() < 3:
			continue
		var poly2 := PackedVector2Array()
		var min_x: float = 1e9; var max_x: float = -1e9
		var min_z: float = 1e9; var max_z: float = -1e9
		for pt in ring:
			var px: float = float(pt[0]); var pz: float = float(pt[1])
			poly2.append(Vector2(px, pz))
			min_x = minf(min_x, px); max_x = maxf(max_x, px)
			min_z = minf(min_z, pz); max_z = maxf(max_z, pz)
		var tris: PackedInt32Array = Geometry2D.triangulate_polygon(poly2)
		for t in range(0, tris.size(), 3):
			var pa: Vector2 = poly2[tris[t]]
			var pb: Vector2 = poly2[tris[t + 1]]
			var pc: Vector2 = poly2[tris[t + 2]]
			st_park.set_normal(up)
			st_park.set_uv(Vector2(pa.x * 0.08, pa.y * 0.08)); st_park.add_vertex(Vector3(pa.x, 0.05, pa.y))
			st_park.set_uv(Vector2(pc.x * 0.08, pc.y * 0.08)); st_park.add_vertex(Vector3(pc.x, 0.05, pc.y))
			st_park.set_uv(Vector2(pb.x * 0.08, pb.y * 0.08)); st_park.add_vertex(Vector3(pb.x, 0.05, pb.y))

		# Scatter lush park trees inside real park polygon!
		var samples: int = mini(65, maxi(6, int((max_x - min_x) * (max_z - min_z) / 380.0)))
		for _i in range(samples):
			var tx: float = rng.randf_range(min_x + 3.0, max_x - 3.0)
			var tz: float = rng.randf_range(min_z + 3.0, max_z - 3.0)
			if Geometry2D.is_point_in_polygon(Vector2(tx, tz), poly2):
				if not graph.is_point_on_roadway(Vector3(tx, 0.0, tz), 2.5):
					var sc: float = rng.randf_range(0.85, 1.35)
					tree_xforms.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * sc), Vector3(tx, 0.05, tz)))

	_commit_mesh("ManhattanParks", st_park, _grass_mat, false)

	# Render real Grab3D CC0 3D trees (Oak, Maple, Birch) + park perimeter hedges via batched MultiMeshInstance3D!
	if not tree_xforms.is_empty():
		var oak_xfs: Array[Transform3D] = []
		var maple_xfs: Array[Transform3D] = []
		var birch_xfs: Array[Transform3D] = []
		var hedge_xfs: Array[Transform3D] = []
		for i in range(tree_xforms.size()):
			var base_xf: Transform3D = tree_xforms[i]
			var yaw_r: float = rng.randf_range(0.0, TAU)
			var rot_xf := Transform3D(Basis(Vector3.UP, yaw_r), base_xf.origin)
			var sc_base: float = base_xf.basis.get_scale().x
			var kind: int = i % 3
			if kind == 0:
				oak_xfs.append(rot_xf.scaled_local(Vector3.ONE * (sc_base * 0.85)))
			elif kind == 1:
				maple_xfs.append(rot_xf.scaled_local(Vector3.ONE * (sc_base * 0.92)))
			else:
				birch_xfs.append(rot_xf.scaled_local(Vector3.ONE * (sc_base * 0.88)))
			if i % 3 == 0:
				var hoff := Vector3(rng.randf_range(-2.6, 2.6), 0.0, rng.randf_range(-2.6, 2.6))
				var hp: Vector3 = base_xf.origin + hoff
				if not graph.is_point_on_roadway(hp, 2.0):
					hedge_xfs.append(Transform3D(Basis(Vector3.UP, yaw_r), hp))
		_add_grab3d_multimesh("Grab3D_ParkOaks", "res://assets/models/grab3d/nature/oak-tree.glb", oak_xfs, 260.0)
		_add_grab3d_multimesh("Grab3D_ParkMaples", "res://assets/models/grab3d/nature/maple-tree.glb", maple_xfs, 260.0)
		_add_grab3d_multimesh("Grab3D_ParkBirches", "res://assets/models/grab3d/nature/birch-tree.glb", birch_xfs, 260.0)
		_add_grab3d_multimesh("Grab3D_ParkHedges", "res://assets/models/grab3d/nature/hedge-row.glb", hedge_xfs, 180.0)


func _extract_grab3d_mesh(res_path: String) -> Mesh:
	var packed: PackedScene = load(res_path)
	if packed == null:
		return null
	var inst: Node = packed.instantiate()
	var found: Mesh = null
	for n in inst.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi != null and mi.mesh != null:
			found = mi.mesh
			break
	if found == null and inst is MeshInstance3D:
		found = (inst as MeshInstance3D).mesh
	inst.free()
	return found


func _add_grab3d_multimesh(node_name: String, res_path: String, xforms: Array[Transform3D], vis_end: float = 175.0) -> void:
	if xforms.is_empty():
		return
	var mesh: Mesh = _extract_grab3d_mesh(res_path)
	if mesh == null:
		return
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = xforms.size()
	for i in range(xforms.size()):
		mm.set_instance_transform(i, xforms[i])
	var mmi := MultiMeshInstance3D.new()
	mmi.name = node_name
	mmi.multimesh = mm
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mmi.visibility_range_end = vis_end
	mmi.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_DISABLED
	add_child(mmi)


func _build_grab3d_nyc_streetscape() -> void:
	## Populate real Midtown Manhattan sidewalks with photorealistic CC0 Grab3D Urban Street Kit props:
	## fire hydrants, MTA-style bus shelters, trash cans, park benches, parking meters, mailboxes,
	## newspaper stands, street planters, bollards, subway entrances, newsstand kiosks, & sidewalk trees!
	## Every prop type renders in 1 batched MultiMeshInstance3D draw call -> locked 60 FPS across 9 cams.
	if graph == null or not graph.loaded:
		return

	var hydrant_xfs: Array[Transform3D] = []
	var shelter_xfs: Array[Transform3D] = []
	var trash_xfs: Array[Transform3D] = []
	var bench_xfs: Array[Transform3D] = []
	var meter_xfs: Array[Transform3D] = []
	var mailbox_xfs: Array[Transform3D] = []
	var newsbox_xfs: Array[Transform3D] = []
	var planter_xfs: Array[Transform3D] = []
	var bollard_xfs: Array[Transform3D] = []
	var kiosk_xfs: Array[Transform3D] = []
	var subway_xfs: Array[Transform3D] = []
	var st_tree_xfs: Array[Transform3D] = []

	var rng := RandomNumberGenerator.new()
	rng.seed = 20261203

	var try_place := func(arr: Array[Transform3D], pos: Vector3, yaw: float, sc: float = 1.0, clear_m: float = 0.72) -> bool:
		var p := Vector3(pos.x, 0.03, pos.z)
		if graph.is_point_on_roadway(p, clear_m):
			return false
		arr.append(Transform3D(Basis(Vector3.UP, yaw).scaled(Vector3.ONE * sc), p))
		return true

	for e_idx in range(graph.edges.size()):
		var ed: Dictionary = graph.edges[e_idx]
		var u: int = int(ed["u"])
		var v: int = int(ed["v"])
		var p_u: Vector3 = graph.nodes[u]["pos"]
		var p_v: Vector3 = graph.nodes[v]["pos"]
		var d_uv: Vector3 = p_v - p_u
		d_uv.y = 0.0
		var seg_l: float = d_uv.length()
		if seg_l < 30.0:
			continue
		d_uv = d_uv / seg_l
		var r_uv := Vector3(-d_uv.z, 0.0, d_uv.x)
		var hw: float = float(ed["width_m"]) * 0.5
		var is_ave: bool = is_dir_avenue(d_uv)
		var pad_u: float = graph.node_pad_radius[u] + 4.8
		var pad_v: float = graph.node_pad_radius[v] + 4.8
		if seg_l <= (pad_u + pad_v + 6.0):
			continue

		for side in [-1.0, 1.0]:
			var face_road_dir: Vector3 = -r_uv * side
			var yaw_face_road: float = atan2(face_road_dir.x, face_road_dir.z)
			var curb_tight: float = hw + 0.92
			var sidewalk_mid: float = hw + 1.85

			# Corner fire hydrants (classic NYC spacing near intersections!)
			if rng.randf() < 0.42:
				try_place.call(hydrant_xfs, p_u + d_uv * (pad_u + 1.8) + r_uv * (side * curb_tight), yaw_face_road, 1.0, 0.65)

			# Corner litter baskets & mailboxes
			if rng.randf() < 0.46:
				try_place.call(trash_xfs, p_v - d_uv * (pad_v + 1.5) + r_uv * (side * (curb_tight + 0.15)), yaw_face_road, 1.0, 0.65)
			if rng.randf() < 0.16:
				try_place.call(mailbox_xfs, p_u + d_uv * (pad_u + 3.6) + r_uv * (side * (curb_tight + 0.25)), yaw_face_road, 0.92, 0.70)

			# Newspaper boxes & corner bollards near busy avenue corners
			if is_ave and rng.randf() < 0.28:
				try_place.call(newsbox_xfs, p_v - d_uv * (pad_v + 3.8) + r_uv * (side * (curb_tight + 0.30)), yaw_face_road, 1.0, 0.70)
			if is_ave and rng.randf() < 0.22:
				var bp0: Vector3 = p_u + d_uv * (pad_u + 0.5) + r_uv * (side * curb_tight)
				try_place.call(bollard_xfs, bp0, yaw_face_road, 0.92, 0.55)
				try_place.call(bollard_xfs, bp0 + d_uv * 1.4, yaw_face_road, 0.92, 0.55)

			# Bus stop shelters along avenues (mid-block, facing the curb)
			if is_ave and seg_l >= 56.0 and rng.randf() < 0.22:
				try_place.call(shelter_xfs, p_u + d_uv * (seg_l * 0.52) + r_uv * (side * (sidewalk_mid + 0.45)), yaw_face_road, 0.95, 1.25)

			# Concrete street planters, benches & avenue sidewalk trees
			if seg_l >= 48.0:
				if is_ave and rng.randf() < 0.36:
					try_place.call(planter_xfs, p_u + d_uv * (seg_l * 0.32) + r_uv * (side * sidewalk_mid), yaw_face_road, 0.95, 0.90)
				if rng.randf() < 0.22:
					try_place.call(bench_xfs, p_u + d_uv * (seg_l * 0.64) + r_uv * (side * (sidewalk_mid + 0.2)), yaw_face_road, 1.0, 0.90)
				if not is_ave and rng.randf() < 0.38:
					# Crosstown curbside parking meters
					try_place.call(meter_xfs, p_u + d_uv * (seg_l * 0.40) + r_uv * (side * curb_tight), yaw_face_road, 0.95, 0.60)
					if seg_l >= 75.0:
						try_place.call(meter_xfs, p_u + d_uv * (seg_l * 0.65) + r_uv * (side * curb_tight), yaw_face_road, 0.95, 0.60)
				if is_ave and rng.randf() < 0.26:
					var st_t_pos: Vector3 = p_u + d_uv * (seg_l * 0.74) + r_uv * (side * (sidewalk_mid + 0.4))
					try_place.call(st_tree_xfs, st_t_pos, rng.randf_range(0.0, TAU), rng.randf_range(0.58, 0.78), 1.35)

			# Signature Midtown sidewalk kiosks & subway entrances (sparse, wide avenues only)
			if is_ave and seg_l >= 68.0 and side > 0.0:
				if rng.randf() < 0.08:
					try_place.call(kiosk_xfs, p_u + d_uv * (seg_l * 0.44) + r_uv * (side * (sidewalk_mid + 0.85)), yaw_face_road, 0.56, 1.55)
				elif rng.randf() < 0.06:
					var yaw_along: float = atan2(d_uv.x, d_uv.z)
					try_place.call(subway_xfs, p_u + d_uv * (seg_l * 0.28) + r_uv * (side * (sidewalk_mid + 0.95)), yaw_along, 0.34, 1.65)

	_add_grab3d_multimesh("Grab3D_FireHydrants", "res://assets/models/grab3d/city/fire-hydrant.glb", hydrant_xfs, 145.0)
	_add_grab3d_multimesh("Grab3D_BusShelters", "res://assets/models/grab3d/city/bus-stop-shelter.glb", shelter_xfs, 220.0)
	_add_grab3d_multimesh("Grab3D_TrashCans", "res://assets/models/grab3d/city/trash-can.glb", trash_xfs, 145.0)
	_add_grab3d_multimesh("Grab3D_ParkBenches", "res://assets/models/grab3d/city/park-bench.glb", bench_xfs, 160.0)
	_add_grab3d_multimesh("Grab3D_ParkingMeters", "res://assets/models/grab3d/city/parking-meter.glb", meter_xfs, 130.0)
	_add_grab3d_multimesh("Grab3D_Mailboxes", "res://assets/models/grab3d/city/mailbox.glb", mailbox_xfs, 145.0)
	_add_grab3d_multimesh("Grab3D_NewspaperStands", "res://assets/models/grab3d/city/newspaper-stand.glb", newsbox_xfs, 145.0)
	_add_grab3d_multimesh("Grab3D_StreetPlanters", "res://assets/models/grab3d/city/street-planter.glb", planter_xfs, 175.0)
	_add_grab3d_multimesh("Grab3D_Bollards", "res://assets/models/grab3d/city/bollard.glb", bollard_xfs, 125.0)
	_add_grab3d_multimesh("Grab3D_NewsKiosks", "res://assets/models/grab3d/buildings/newsstand-kiosk.glb", kiosk_xfs, 210.0)
	_add_grab3d_multimesh("Grab3D_SubwayEntrances", "res://assets/models/grab3d/buildings/subway-station-entrance.glb", subway_xfs, 220.0)
	_add_grab3d_multimesh("Grab3D_SidewalkTrees", "res://assets/models/grab3d/nature/birch-tree.glb", st_tree_xfs, 230.0)

	var total_props: int = (
		hydrant_xfs.size() + shelter_xfs.size() + trash_xfs.size() + bench_xfs.size()
		+ meter_xfs.size() + mailbox_xfs.size() + newsbox_xfs.size() + planter_xfs.size()
		+ bollard_xfs.size() + kiosk_xfs.size() + subway_xfs.size() + st_tree_xfs.size()
	)
	print("[WorldBuilder] Placed %d batched Grab3D NYC street props (%d hydrants, %d shelters, %d trash, %d meters, %d planters, %d benches, %d trees, %d subways)" % [
		total_props, hydrant_xfs.size(), shelter_xfs.size(), trash_xfs.size(),
		meter_xfs.size(), planter_xfs.size(), bench_xfs.size(), st_tree_xfs.size(), subway_xfs.size()
	])


func _build_signal_gantries() -> void:
	## Place authentic 4-corner NYC traffic signals with inward mast arms & shielded front-only lenses!
	## Batched with MultiMeshInstance3D (~14 GPU draw calls total for ALL 4-corner Midtown signals -> locked 60 FPS!)
	if graph == null or not graph.loaded:
		return

	var placed: Array[Vector3] = []
	var ave_d := Vector3(AVE_AXIS.x, 0.0, AVE_AXIS.y).normalized()  # Uptown along Avenues
	var st_d := Vector3(-ave_d.z, 0.0, ave_d.x)                     # Eastbound along Crosstown Streets

	var yaw_face_south: float = atan2(-ave_d.x, -ave_d.z) # +Z=-ave_d (faces Uptown cars), -X=-st_d (inward!)
	var yaw_face_north: float = atan2(ave_d.x, ave_d.z)   # +Z=+ave_d (faces Downtown cars), -X=+st_d (inward!)
	var yaw_face_west: float = atan2(-st_d.x, -st_d.z)    # +Z=-st_d (faces Eastbound cars), -X=+ave_d (inward!)
	var yaw_face_east: float = atan2(st_d.x, st_d.z)      # +Z=+st_d (faces Westbound cars), -X=-ave_d (inward!)

	var pole_xfs: Array[Transform3D] = []
	var arm_xfs: Array[Transform3D] = []
	var head_xfs: Array[Transform3D] = []
	var bezel_xfs: Array[Transform3D] = []
	var visor_xfs: Array[Transform3D] = []
	var ave_r_xfs: Array[Transform3D] = []; var ave_y_xfs: Array[Transform3D] = []; var ave_g_xfs: Array[Transform3D] = []
	var st_r_xfs: Array[Transform3D] = []; var st_y_xfs: Array[Transform3D] = []; var st_g_xfs: Array[Transform3D] = []
	var pbox_xfs: Array[Transform3D] = []
	var pave_w_xfs: Array[Transform3D] = []; var pave_d_xfs: Array[Transform3D] = []
	var pst_w_xfs: Array[Transform3D] = []; var pst_d_xfs: Array[Transform3D] = []

	var arm_local := Transform3D(Basis(Vector3.FORWARD, -PI * 0.5), Vector3(-2.6, 5.9, 0.0))
	var bezel_scale := Basis.IDENTITY.scaled(Vector3(0.44, 1.24, 0.05))
	var visor_side_scale := Basis.IDENTITY.scaled(Vector3(0.04, 1.24, 0.24))
	var pbox_scale := Basis.IDENTITY.scaled(Vector3(0.38, 0.40, 0.24))
	var plens_scale := Basis.IDENTITY.scaled(Vector3(0.13, 0.24, 0.04))

	var emit_post := func(pos: Vector3, yaw_rad: float, is_avenue: bool) -> void:
		var root_xf := Transform3D(Basis(Vector3.UP, yaw_rad), pos)
		pole_xfs.append(root_xf * Transform3D(Basis.IDENTITY, Vector3(0.0, 3.15, 0.0)))
		arm_xfs.append(root_xf * arm_local)

		var head_idx: int = 0
		for head_pos in [Vector3(-4.2, 5.65, 0.0), Vector3(-0.35, 3.15, 0.0)]:
			var h_world_xf: Transform3D = root_xf * Transform3D(Basis.IDENTITY, head_pos)
			head_xfs.append(h_world_xf)
			_signal_heads.append({
				"pos": h_world_xf.origin,
				"face_dir": root_xf.basis.z.normalized(),
				"is_avenue": is_avenue,
				"is_overhead": head_idx == 0,
			})
			head_idx += 1
			bezel_xfs.append(root_xf * Transform3D(bezel_scale, Vector3(head_pos.x, head_pos.y, 0.175)))
			# Left & right matte-black side visor shields physically block perpendicular 90-deg lens bleed!
			visor_xfs.append(root_xf * Transform3D(visor_side_scale, Vector3(head_pos.x - 0.22, head_pos.y, 0.28)))
			visor_xfs.append(root_xf * Transform3D(visor_side_scale, Vector3(head_pos.x + 0.22, head_pos.y, 0.28)))
			var r_xf: Transform3D = root_xf * Transform3D(Basis.IDENTITY, Vector3(head_pos.x, head_pos.y + 0.37, 0.205))
			var y_xf: Transform3D = root_xf * Transform3D(Basis.IDENTITY, Vector3(head_pos.x, head_pos.y, 0.205))
			var g_xf: Transform3D = root_xf * Transform3D(Basis.IDENTITY, Vector3(head_pos.x, head_pos.y - 0.37, 0.205))
			if is_avenue:
				ave_r_xfs.append(r_xf); ave_y_xfs.append(y_xf); ave_g_xfs.append(g_xf)
			else:
				st_r_xfs.append(r_xf); st_y_xfs.append(y_xf); st_g_xfs.append(g_xf)

		pbox_xfs.append(root_xf * Transform3D(pbox_scale, Vector3(0.0, 2.15, 0.16)))
		var pw_xf: Transform3D = root_xf * Transform3D(plens_scale, Vector3(-0.09, 2.15, 0.29))
		var pd_xf: Transform3D = root_xf * Transform3D(plens_scale, Vector3(0.09, 2.15, 0.29))
		if is_avenue:
			pave_w_xfs.append(pw_xf); pave_d_xfs.append(pd_xf)
		else:
			pst_w_xfs.append(pw_xf); pst_d_xfs.append(pd_xf)

	for nid in graph.signal_node_ids:
		var npos: Vector3 = graph.nodes[nid]["pos"]
		var too_close: bool = false
		for pp in placed:
			if pp.distance_squared_to(npos) < (36.0 * 36.0):
				too_close = true
				break
		if too_close:
			continue
		placed.append(npos)

		var r: float = graph.node_pad_radius[nid] + 0.85
		emit_post.call(npos + ave_d * r + st_d * r, yaw_face_south, true)
		emit_post.call(npos - ave_d * r - st_d * r, yaw_face_north, true)
		emit_post.call(npos - ave_d * r + st_d * r, yaw_face_west, false)
		emit_post.call(npos + ave_d * r - st_d * r, yaw_face_east, false)

	_add_sign_multimesh("Sig_Poles", _signal_pole_mesh, _pole_mat, pole_xfs)
	# Add real physical cylinder colliders to every NYC traffic-signal pole so vehicles cannot ghost through poles!
	var sig_col_body := StaticBody3D.new()
	sig_col_body.name = "SignalPoleColliders"
	sig_col_body.collision_layer = 1
	sig_col_body.collision_mask = 1
	var pole_cyl := CylinderShape3D.new()
	pole_cyl.radius = 0.22
	pole_cyl.height = 5.5
	for pxf in pole_xfs:
		var cs := CollisionShape3D.new()
		cs.shape = pole_cyl
		cs.position = Vector3(pxf.origin.x, 2.75, pxf.origin.z)
		sig_col_body.add_child(cs)
	add_child(sig_col_body)
	_add_sign_multimesh("Sig_Arms", _signal_arm_mesh, _pole_mat, arm_xfs)
	_add_sign_multimesh("Sig_Heads", _signal_head_mesh, _nyc_yellow_head_mat, head_xfs)
	_add_sign_multimesh("Sig_Bezels", _unit_box_mesh, _pole_mat, bezel_xfs)
	_add_sign_multimesh("Sig_Visors", _unit_box_mesh, _pole_mat, visor_xfs)
	_add_sign_multimesh("Sig_AveRed", _signal_bulb_mesh, _ave_red_mat, ave_r_xfs)
	_add_sign_multimesh("Sig_AveYel", _signal_bulb_mesh, _ave_yellow_mat, ave_y_xfs)
	_add_sign_multimesh("Sig_AveGrn", _signal_bulb_mesh, _ave_green_mat, ave_g_xfs)
	_add_sign_multimesh("Sig_StRed", _signal_bulb_mesh, _st_red_mat, st_r_xfs)
	_add_sign_multimesh("Sig_StYel", _signal_bulb_mesh, _st_yellow_mat, st_y_xfs)
	_add_sign_multimesh("Sig_StGrn", _signal_bulb_mesh, _st_green_mat, st_g_xfs)
	_add_sign_multimesh("Sig_PedBoxes", _unit_box_mesh, _pole_mat, pbox_xfs)
	_add_sign_multimesh("Sig_PedAveWalk", _unit_box_mesh, _ped_ave_walk_mat, pave_w_xfs)
	_add_sign_multimesh("Sig_PedAveDont", _unit_box_mesh, _ped_ave_dont_mat, pave_d_xfs)
	_add_sign_multimesh("Sig_PedStWalk", _unit_box_mesh, _ped_st_walk_mat, pst_w_xfs)
	_add_sign_multimesh("Sig_PedStDont", _unit_box_mesh, _ped_st_dont_mat, pst_d_xfs)


func _build_gis_road_signs() -> void:
	## Place batched, GIS-accurate NYC DOT road signs (Speed Limit 25, One Way, Do Not Enter, Stop, Ped Crossing)!
	## Uses MultiMeshInstance3D -> ALL ~700 Midtown road signs render in ONLY 7 GPU draw calls (locked 60 FPS)!
	if graph == null or not graph.loaded:
		return

	var pole_xforms: Array[Transform3D] = []
	var speed_xforms: Array[Transform3D] = []
	var ow_r_xforms: Array[Transform3D] = []
	var ow_l_xforms: Array[Transform3D] = []
	var stop_xforms: Array[Transform3D] = []
	var dne_xforms: Array[Transform3D] = []
	var ped_xforms: Array[Transform3D] = []

	var add_sign := func(target: Array[Transform3D], pos: Vector3, face_dir: Vector3, sign_y: float, add_pole: bool = true) -> void:
		var fd := Vector3(face_dir.x, 0.0, face_dir.z)
		if fd.length() < 0.05:
			return
		fd = fd.normalized()
		var yaw: float = atan2(fd.x, fd.z)
		var xf := Transform3D(Basis(Vector3.UP, yaw), Vector3(pos.x, sign_y, pos.z))
		target.append(xf)
		if add_pole:
			pole_xforms.append(Transform3D(Basis.IDENTITY, Vector3(pos.x - fd.x * 0.05, sign_y * 0.52, pos.z - fd.z * 0.05)))

	for ed in graph.edges:
		var u: int = int(ed["u"])
		var v: int = int(ed["v"])
		var p_u: Vector3 = graph.nodes[u]["pos"]
		var p_v: Vector3 = graph.nodes[v]["pos"]
		var d_uv: Vector3 = p_v - p_u
		d_uv.y = 0.0
		var seg_l: float = d_uv.length()
		if seg_l < 24.0:
			continue
		d_uv = d_uv / seg_l
		var r_uv := Vector3(-d_uv.z, 0.0, d_uv.x)
		var hw: float = float(ed["width_m"]) * 0.5
		var curb_off: float = hw + 1.25
		var oneway: int = int(ed["oneway"])

		# 1. SPEED LIMIT 25 signs along real Manhattan blocks (right-hand curb facing oncoming legal drivers!)
		if seg_l >= 48.0:
			if oneway == 0 or oneway == 1:
				var sp_pos: Vector3 = p_u + d_uv * (seg_l * 0.36) + r_uv * curb_off
				add_sign.call(speed_xforms, sp_pos, -d_uv, 2.55, true)
			if oneway == 0 or oneway == -1:
				var sp_pos2: Vector3 = p_v - d_uv * (seg_l * 0.36) - r_uv * curb_off
				add_sign.call(speed_xforms, sp_pos2, d_uv, 2.55, true)

		# 2. ONE WAY arrows & DO NOT ENTER signs for every real NYC one-way street!
		if oneway != 0:
			var flow_d: Vector3 = d_uv if oneway == 1 else -d_uv
			var flow_r := Vector3(-flow_d.z, 0.0, flow_d.x)
			var enter_nid: int = u if oneway == 1 else v
			var exit_nid: int = v if oneway == 1 else u
			var enter_pos: Vector3 = graph.nodes[enter_nid]["pos"]
			var exit_pos: Vector3 = graph.nodes[exit_nid]["pos"]
			var pad_in: float = graph.node_pad_radius[enter_nid] + 2.4
			var pad_out: float = graph.node_pad_radius[exit_nid] + 2.4

			# ONE WAY sign at entry corner facing cross-traffic on the left/right so drivers know street flow!
			# Facing +flow_r (looking toward left side of street): arrow pointing RIGHT goes along +flow_d!
			var ow_pos: Vector3 = enter_pos + flow_d * pad_in + flow_r * curb_off
			add_sign.call(ow_r_xforms, ow_pos, -flow_r, 2.85, true)
			var ow_pos2: Vector3 = enter_pos + flow_d * pad_in - flow_r * curb_off
			add_sign.call(ow_l_xforms, ow_pos2, flow_r, 2.85, true)

			# DO NOT ENTER sign at exit corner facing wrong-way approaching drivers!
			var dne_pos: Vector3 = exit_pos - flow_d * pad_out - flow_r * curb_off
			add_sign.call(dne_xforms, dne_pos, flow_d, 2.50, true)

		# 3. PEDESTRIAN CROSSING diamond signs approaching crosswalks on long avenues & streets!
		if seg_l >= 62.0:
			var flow_p: Vector3 = -d_uv if oneway == -1 else d_uv
			var flow_pr := Vector3(-flow_p.z, 0.0, flow_p.x)
			var dst_n: int = u if oneway == -1 else v
			var dst_pos: Vector3 = graph.nodes[dst_n]["pos"]
			var ped_pos: Vector3 = dst_pos - flow_p * (graph.node_pad_radius[dst_n] + 15.0) + flow_pr * curb_off
			add_sign.call(ped_xforms, ped_pos, -flow_p, 2.50, true)

		# 4. STOP signs at unsignalized Manhattan intersections (or side-street approaches)!
		for end_i in range(2):
			var nid: int = v if end_i == 0 else u
			if bool(graph.nodes[nid]["signal"]):
				continue
			var app_d: Vector3 = d_uv if end_i == 0 else -d_uv
			var legal: bool = (oneway == 0) or (end_i == 0 and oneway == 1) or (end_i == 1 and oneway == -1)
			if not legal:
				continue
			var app_r := Vector3(-app_d.z, 0.0, app_d.x)
			var st_pos: Vector3 = graph.nodes[nid]["pos"] - app_d * (graph.node_pad_radius[nid] + 3.2) + app_r * curb_off
			add_sign.call(stop_xforms, st_pos, -app_d, 2.40, true)

	# Commit all 7 batched MultiMeshInstance3D layers!
	_add_sign_multimesh("SignPosts", _sign_post_mesh, _sign_pole_mat, pole_xforms)
	_add_sign_panel_multimesh("Signs_SpeedLimit25", Vector2(0.72, 0.90), _sign_speed_mat, speed_xforms, _sign_back_mat)
	_add_sign_panel_multimesh("Signs_OneWayRight", Vector2(1.05, 0.40), _sign_ow_right_mat, ow_r_xforms, _sign_back_mat)
	_add_sign_panel_multimesh("Signs_OneWayLeft", Vector2(1.05, 0.40), _sign_ow_left_mat, ow_l_xforms, _sign_back_mat)
	_add_sign_panel_multimesh("Signs_Stop", Vector2(0.86, 0.86), _sign_stop_mat, stop_xforms, _make_alpha_back_mat("res://assets/textures/sign_stop.png"))
	_add_sign_panel_multimesh("Signs_DoNotEnter", Vector2(0.80, 0.80), _sign_dne_mat, dne_xforms, _sign_back_mat)
	_add_sign_panel_multimesh("Signs_PedCrossing", Vector2(0.82, 0.82), _sign_ped_mat, ped_xforms, _make_alpha_back_mat("res://assets/textures/sign_ped_crossing.png"))
	print("[WorldBuilder] Placed %d NYC road signs (%d Speed25, %d OneWay, %d DoNotEnter, %d Stop, %d PedX)" % [
		pole_xforms.size(), speed_xforms.size(), ow_r_xforms.size() + ow_l_xforms.size(),
		dne_xforms.size(), stop_xforms.size(), ped_xforms.size()
	])


func _make_alpha_back_mat(tex_path: String) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_texture = _load_tex(tex_path)
	m.albedo_color = Color(0.05, 0.05, 0.06)
	m.emission_enabled = true
	m.emission = Color(0.38, 0.40, 0.44)
	m.emission_energy_multiplier = 1.0
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	m.alpha_scissor_threshold = 0.5
	return m


func _add_sign_multimesh(node_name: String, mesh: Mesh, mat: Material, xforms: Array[Transform3D]) -> void:
	if xforms.is_empty():
		return
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = xforms.size()
	for i in range(xforms.size()):
		mm.set_instance_transform(i, xforms[i])
	var mmi := MultiMeshInstance3D.new()
	mmi.name = node_name
	mmi.multimesh = mm
	mmi.material_override = mat
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mmi)


func _add_sign_panel_multimesh(node_name: String, panel_size: Vector2, front_mat: Material, xforms: Array[Transform3D], back_mat: Material) -> void:
	if xforms.is_empty():
		return
	var qm := QuadMesh.new()
	qm.size = panel_size
	_add_sign_multimesh(node_name, qm, front_mat, xforms)
	# Metallic backing plate rotated 180 deg so signs look solid from behind without mirrored text!
	var back_xforms: Array[Transform3D] = []
	for xf in xforms:
		back_xforms.append(xf.rotated_local(Vector3.UP, PI).translated_local(Vector3(0.0, 0.0, 0.015)))
	_add_sign_multimesh(node_name + "_Back", qm, back_mat, back_xforms)


func _commit_mesh(mesh_name: String, st: SurfaceTool, mat: Material, shadows: bool = false) -> void:
	var m: ArrayMesh = st.commit()
	if m == null or m.get_surface_count() == 0:
		return
	var mi := MeshInstance3D.new()
	mi.name = mesh_name
	mi.mesh = m
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadows else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)


# ============================================================================
# REAL GRAPH-ROUTED NPC VEHICLES & CROSSWALK PEDESTRIANS
# ============================================================================

func _spawn_npc_pools() -> void:
	if graph == null or not graph.loaded:
		return

	var car_specs: Array[Dictionary] = [
		{"model": "res://assets/models/vehicles/car-taxi.glb",   "len": 4.7, "w": 1.9, "h": 1.55, "spd": 11.5, "aggr": 0.72, "taxi": true},
		{"model": "res://assets/models/vehicles/car-taxi.glb",   "len": 4.7, "w": 1.9, "h": 1.55, "spd": 12.2, "aggr": 0.78, "taxi": true},
		{"model": "res://assets/models/vehicles/car-taxi.glb",   "len": 4.7, "w": 1.9, "h": 1.55, "spd": 11.2, "aggr": 0.68, "taxi": true},
		{"model": "res://assets/models/vehicles/bus-city.glb",   "len": 9.6, "w": 2.4, "h": 3.0,  "spd": 8.4,  "aggr": 0.15, "bus": true},
		{"model": "res://assets/models/vehicles/car-police.glb", "len": 4.8, "w": 1.95,"h": 1.55, "spd": 12.8, "aggr": 0.65, "police": true},
		{"model": "res://assets/models/vehicles/car-pickup.glb", "len": 5.3, "w": 2.05,"h": 1.95, "spd": 9.8,  "aggr": 0.30, "delivery": true},
		{"model": "res://assets/models/vehicles/car-suv.glb",    "len": 4.9, "w": 2.0, "h": 1.75, "spd": 11.0, "aggr": 0.45},
		{"model": "res://assets/models/vehicles/car1.gltf",      "len": 4.6, "w": 1.9, "h": 1.48, "spd": 10.6, "aggr": 0.35},
		{"model": "res://assets/models/vehicles/car2.gltf",      "len": 4.6, "w": 1.9, "h": 1.48, "spd": 11.0, "aggr": 0.42},
		{"model": "res://assets/models/vehicles/car5.gltf",      "len": 4.6, "w": 1.9, "h": 1.48, "spd": 10.8, "aggr": 0.40},
		{"model": "res://assets/models/vehicles/car6.gltf",      "len": 4.6, "w": 1.9, "h": 1.48, "spd": 11.2, "aggr": 0.48},
	]
	var center_node: int = graph.get_poi_by_id("rockefeller").get("node_id", 0)
	var center_pos: Vector3 = graph.nodes[center_node]["pos"]

	var nearby_edges: Array[int] = []
	for e in graph.edges:
		var ep: Vector3 = e["pts"][0]
		if ep.distance_to(center_pos) < 380.0 and float(e["length_m"]) > 22.0:
			nearby_edges.append(int(e["id"]))
	if nearby_edges.is_empty():
		for i in range(graph.edges.size()):
			nearby_edges.append(i)

	for i in range(32):
		var spec: Dictionary = car_specs[i % car_specs.size()]
		var car: TrafficCar = TrafficCarScript.new()
		car.name = "NYCPoolCar_%d" % i
		car.model_path = spec["model"]
		car.vehicle_length = spec["len"]
		car.vehicle_width = spec["w"]
		car.vehicle_height = spec["h"]
		car.base_cruise_speed = spec["spd"] * _pool_rng.randf_range(0.88, 1.08)
		car.aggression = spec["aggr"]
		car.is_taxi = spec.get("taxi", false)
		car.is_bus = spec.get("bus", false)
		car.is_police = spec.get("police", false)
		car.is_delivery = spec.get("delivery", false)
		car.world_ref = self
		car.graph_ref = graph
		var e_idx: int = nearby_edges[(i * 7) % nearby_edges.size()]
		var ed: Dictionary = graph.edges[e_idx]
		car.start_edge_idx = e_idx
		car.start_dir_sign = int(ed["oneway"]) if int(ed["oneway"]) != 0 else (1 if i % 2 == 0 else -1)
		car.lane_idx = i % 3
		add_child(car)
		_traffic_cars.append(car)

	# 24 Photorealistic Rigged Grab3D CC0 NYC Pedestrians (Walk + Run clips, true 1.68..1.83m real-world height!)
	var ped_models: Array[Dictionary] = [
		{"path": "res://assets/models/grab3d/characters/business-woman.glb", "scale": 0.97, "yaw": 0.0, "anim": "walk", "spd": 1.56},
		{"path": "res://assets/models/grab3d/characters/man-in-t-shirt.glb", "scale": 1.02, "yaw": 0.0, "anim": "walk", "spd": 1.62},
		{"path": "res://assets/models/grab3d/characters/teen-girl.glb",      "scale": 0.94, "yaw": 0.0, "anim": "walk", "spd": 1.52},
		{"path": "res://assets/models/grab3d/characters/hiker.glb",          "scale": 1.01, "yaw": 0.0, "anim": "walk", "spd": 1.58},
		{"path": "res://assets/models/grab3d/characters/guitarist.glb",      "scale": 1.02, "yaw": 0.0, "anim": "walk", "spd": 1.54},
		{"path": "res://assets/models/grab3d/characters/judge.glb",          "scale": 1.00, "yaw": 0.0, "anim": "walk", "spd": 1.44},
		{"path": "res://assets/models/grab3d/characters/mechanic.glb",       "scale": 1.03, "yaw": 0.0, "anim": "walk", "spd": 1.60},
		{"path": "res://assets/models/grab3d/characters/female-pilot.glb",   "scale": 0.98, "yaw": 0.0, "anim": "walk", "spd": 1.58},
	]
	var near_sigs: Array[int] = _get_signal_nodes_near(center_pos, 220.0)
	if near_sigs.is_empty():
		near_sigs = graph.signal_node_ids
	# Sort intersections closest to spawn first so Rockefeller Ctr / W 49th St & 6th Ave are bustling right away!
	near_sigs.sort_custom(func(a: int, b: int) -> bool:
		return graph.nodes[a]["pos"].distance_squared_to(center_pos) < graph.nodes[b]["pos"].distance_squared_to(center_pos)
	)

	for i in range(24):
		var spec: Dictionary = ped_models[i % ped_models.size()]
		var p: NPCWalker = NPCWalkerScript.new()
		p.name = "NYCPoolPed_%d" % i
		p.model_path = spec["path"]
		p.model_scale = float(spec["scale"]) * _pool_rng.randf_range(0.95, 1.05)
		p.model_yaw_offset_deg = spec["yaw"]
		p.preferred_anim = spec["anim"]
		p.walk_speed = spec["spd"] * _pool_rng.randf_range(0.90, 1.12)
		p.city_roamer = true
		p.is_animal = false
		p.world_ref = self
		p.graph_ref = graph
		var bucket_n: int = mini(near_sigs.size(), 8) if i < 12 else near_sigs.size()
		p.inter_node_id = near_sigs[i % bucket_n]
		add_child(p)
		_pedestrians.append(p)

	# 10 Animated NYC Street Animals (sidewalk & crosswalk dogs/foxes, true ~0.72m dog height)
	for j in range(10):
		var an: NPCWalker = NPCWalkerScript.new()
		an.name = "NYCStreetAnimal_%d" % j
		an.model_path = "res://assets/models/animals/Fox.glb"
		an.model_scale = _pool_rng.randf_range(0.0082, 0.0102)
		an.model_yaw_offset_deg = 0.0
		an.preferred_anim = "Walk"
		an.walk_speed = _pool_rng.randf_range(1.65, 2.05)
		an.collider_radius = 0.28
		an.collider_height = 0.72
		an.city_roamer = true
		an.is_animal = true
		an.world_ref = self
		an.graph_ref = graph
		var ab_n: int = mini(near_sigs.size(), 8) if j < 6 else near_sigs.size()
		an.inter_node_id = near_sigs[(j * 2 + 1) % ab_n]
		add_child(an)
		_pedestrians.append(an)

	active_vehicle_count = _traffic_cars.size()
	active_ped_count = 24
	active_animal_count = 10


func _get_signal_nodes_near(pos: Vector3, radius: float) -> Array[int]:
	var out: Array[int] = []
	var r2: float = radius * radius
	for nid in graph.signal_node_ids:
		if graph.nodes[nid]["pos"].distance_squared_to(pos) <= r2:
			out.append(nid)
	return out


func respawn_traffic_car(car: TrafficCar) -> void:
	## Respawn `car` legally on a clear, one-way-compliant Manhattan street ahead of the Tesla!
	if player_car == null or not is_instance_valid(player_car) or graph == null or not graph.loaded:
		return
	var ppos: Vector3 = player_car.global_position
	var pfwd: Vector3 = player_car.global_transform.basis.z
	pfwd.y = 0.0
	pfwd = pfwd.normalized() if pfwd.length() > 0.1 else Vector3(0.0, 0.0, 1.0)
	var lead_pos: Vector3 = ppos + pfwd * 120.0

	for _attempt in range(10):
		var nid: int = graph.find_nearest_node(lead_pos + Vector3(_pool_rng.randf_range(-140.0, 140.0), 0.0, _pool_rng.randf_range(-140.0, 140.0)))
		var npos: Vector3 = graph.nodes[nid]["pos"]
		if npos.distance_to(ppos) < 58.0 or graph.adj[nid].is_empty():
			continue
		var legal_nbs: Array[Dictionary] = []
		for nb in graph.adj[nid]:
			if bool(nb["legal"]) and float(graph.edges[int(nb["edge_idx"])]["length_m"]) > 24.0:
				legal_nbs.append(nb)
		if legal_nbs.is_empty():
			continue
		# Ensure no other traffic car is already sitting near this spawn point
		var clear: bool = true
		for other in _traffic_cars:
			if other != car and is_instance_valid(other) and other.global_position.distance_to(npos) < 22.0:
				clear = false
				break
		if not clear:
			continue
		var nb: Dictionary = legal_nbs[_pool_rng.randi() % legal_nbs.size()]
		car.recycle_to_edge(int(nb["edge_idx"]), int(nb["dir_sign"]), _pool_rng.randi() % 3)
		return


func _recycle_entity_pools() -> void:
	if player_car == null or not is_instance_valid(player_car) or graph == null or not graph.loaded:
		return
	var ppos: Vector3 = player_car.global_position
	var pfwd: Vector3 = player_car.global_transform.basis.z
	pfwd.y = 0.0
	pfwd = pfwd.normalized() if pfwd.length() > 0.1 else Vector3(0.0, 0.0, 1.0)
	var lead_pos: Vector3 = ppos + pfwd * 110.0

	# Recycle traffic cars beyond 220m onto LEGAL, clear Manhattan streets ahead of the Tesla
	for car in _traffic_cars:
		if not is_instance_valid(car):
			continue
		if car.global_position.distance_to(ppos) > 220.0:
			respawn_traffic_car(car)

	# Recycle pedestrians beyond 145m onto real Manhattan signalized intersections ahead of the Tesla!
	var cand_sigs: Array[int] = _get_signal_nodes_near(lead_pos, 150.0)
	if not cand_sigs.is_empty():
		for p in _pedestrians:
			if not is_instance_valid(p):
				continue
			if p.global_position.distance_to(ppos) > 145.0:
				var nid: int = cand_sigs[_pool_rng.randi() % cand_sigs.size()]
				if graph.nodes[nid]["pos"].distance_to(ppos) > 42.0:
					p.recycle_to_intersection(nid)


func _update_player_location_label() -> void:
	if player_car == null or not is_instance_valid(player_car) or graph == null or not graph.loaded:
		return
	var nid: int = graph.find_nearest_node(player_car.global_position)
	var sts: Array = graph.nodes[nid].get("streets", [])
	if sts.size() >= 2:
		current_street_name = "%s & %s" % [sts[0], sts[1]]
	elif sts.size() == 1:
		current_street_name = str(sts[0])
	# Nearest POI neighborhood label
	var best_poi: String = "Midtown Manhattan"
	var best_d: float = 1e9
	for poi in graph.pois:
		var d: float = player_car.global_position.distance_to(poi["pos"])
		if d < best_d:
			best_d = d
			best_poi = str(poi["name"])
	current_neighborhood = "Near %s (%.0fm)" % [best_poi, best_d]


# ============================================================================
# TRAFFIC SIGNALS, QUERIES, LIGHTING & AI DIRECTOR
# ============================================================================

func get_pedestrians() -> Array[NPCWalker]:
	return _pedestrians


func get_animals() -> Array[NPCWalker]:
	return _animals


func get_traffic_cars() -> Array[TrafficCar]:
	return _traffic_cars


func is_dir_avenue(dir: Vector3) -> bool:
	var d2 := Vector2(dir.x, dir.z)
	if d2.length() < 0.05:
		return true
	return absf(d2.normalized().dot(AVE_AXIS)) > 0.65


func is_green_for_dir(dir: Vector3) -> bool:
	var ave: bool = is_dir_avenue(dir)
	return (signal_timer < 11.0) if ave else (signal_timer >= 14.0 and signal_timer < 25.0)


func can_pedestrian_cross_ns() -> bool:
	# Crossing a crosstown street (walking along avenue axis) -> WALK when avenues have green!
	return signal_timer < 9.5


func can_pedestrian_cross_ew() -> bool:
	# Crossing an avenue (walking along crosstown street axis) -> WALK when crosstown streets have green!
	return signal_timer >= 14.0 and signal_timer < 23.5


func should_stop_for_light(pos: Vector3, dir: Vector3) -> bool:
	if is_green_for_dir(dir) or graph == null or not graph.loaded:
		return false
	var nid: int = graph.find_nearest_node(pos + dir * 13.0, false)
	if not bool(graph.nodes[nid]["signal"]):
		return false
	var inter: Vector3 = graph.nodes[nid]["pos"]
	var to_inter: Vector3 = inter - pos
	to_inter.y = 0.0
	var fwd_dist: float = to_inter.dot(dir)
	var lat_dist: float = absf(to_inter.cross(dir).y)
	return fwd_dist > 6.8 and fwd_dist < 24.0 and lat_dist < 8.5


func get_upcoming_signal_state(pos: Vector3, dir: Vector3) -> int:
	## Ground-truth signal state for FSD v3.0 vision-only Traffic Light Head training:
	## 0 = Green or no signal in stop zone, 1 = Yellow in stop zone, 2 = Red in stop zone!
	if graph == null or not graph.loaded:
		return 0
	var nid: int = graph.find_nearest_node(pos + dir * 14.0, false)
	if not bool(graph.nodes[nid]["signal"]):
		return 0
	var inter: Vector3 = graph.nodes[nid]["pos"]
	var to_inter: Vector3 = inter - pos
	to_inter.y = 0.0
	var fwd_dist: float = to_inter.dot(dir)
	var lat_dist: float = absf(to_inter.cross(dir).y)
	if fwd_dist <= 6.8 or fwd_dist >= 26.0 or lat_dist >= 8.5:
		return 0
	var ave: bool = is_dir_avenue(dir)
	if ave:
		if signal_timer < 11.0:
			return 0
		elif signal_timer < 14.0:
			return 1
		return 2
	else:
		if signal_timer >= 14.0 and signal_timer < 25.0:
			return 0
		elif signal_timer >= 25.0:
			return 1
		return 2


func get_intersection_signals_for_training(pos: Vector3, dir: Vector3) -> Dictionary:
	## Returns BOTH our facing signal heads (overhead + pole-side, sorted best-first) AND all nearby
	## distractor heads (the other 3 cross-street & opposite poles!) for hard-negative multi-signal training.
	var empty := {"own_heads": [], "distractor_heads": [], "state": 0}
	if _signal_heads.is_empty():
		return empty
	var d2d := Vector3(dir.x, 0.0, dir.z)
	if d2d.length() < 0.05:
		return empty
	d2d = d2d.normalized()
	var ave: bool = is_dir_avenue(d2d)
	var cur_state: int = 0
	if ave:
		cur_state = 0 if signal_timer < 11.0 else (1 if signal_timer < 14.0 else 2)
	else:
		cur_state = 0 if (signal_timer >= 14.0 and signal_timer < 25.0) else (1 if signal_timer >= 25.0 else 2)

	var own_scored: Array[Dictionary] = []
	var distractors: Array[Vector3] = []
	for sh in _signal_heads:
		var spos: Vector3 = sh["pos"]
		var dp: Vector3 = spos - pos
		var dz: float = dp.x * d2d.x + dp.z * d2d.z
		if dz < 3.5 or dz > 48.0:
			continue
		var lat: float = absf(dp.x * (-d2d.z) + dp.z * d2d.x)
		if lat > 18.0:
			continue
		var fdir: Vector3 = sh["face_dir"]
		var is_ours: bool = (bool(sh["is_avenue"]) == ave) and (fdir.dot(-d2d) >= 0.72) and (lat <= 11.5)
		if is_ours:
			var score: float = dz + lat * 1.3 - (3.5 if bool(sh["is_overhead"]) else 0.0)
			own_scored.append({"pos": spos, "score": score, "dist_m": dz, "is_overhead": bool(sh["is_overhead"])})
		else:
			distractors.append(spos)

	own_scored.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return float(a["score"]) < float(b["score"]))
	var own_positions: Array[Vector3] = []
	for item in own_scored:
		own_positions.append(item["pos"])
	return {"own_heads": own_positions, "distractor_heads": distractors, "state": cur_state}


func get_upcoming_signal_localization(pos: Vector3, dir: Vector3) -> Dictionary:
	## Exact 3D world position & state of the active upcoming traffic-signal head facing the Tesla!
	## Used ONLY during offline v5 dataset collection to supervise spatial TL localization (u, v).
	var empty := {"visible": false, "world_pos": Vector3.ZERO, "state": 0, "dist_m": 99.0}
	if _signal_heads.is_empty():
		return empty
	var d2d := Vector3(dir.x, 0.0, dir.z)
	if d2d.length() < 0.05:
		return empty
	d2d = d2d.normalized()
	var ave: bool = is_dir_avenue(d2d)
	var cur_state: int = 0
	if ave:
		cur_state = 0 if signal_timer < 11.0 else (1 if signal_timer < 14.0 else 2)
	else:
		cur_state = 0 if (signal_timer >= 14.0 and signal_timer < 25.0) else (1 if signal_timer >= 25.0 else 2)

	var best_score: float = 1e9
	var best_pos: Vector3 = Vector3.ZERO
	var best_dist: float = 99.0
	var found: bool = false
	for sh in _signal_heads:
		if bool(sh["is_avenue"]) != ave:
			continue
		var fdir: Vector3 = sh["face_dir"]
		# Signal face_dir points TOWARD approaching traffic -> opposite of car travel dir
		if fdir.dot(-d2d) < 0.72:
			continue
		var spos: Vector3 = sh["pos"]
		var dp: Vector3 = spos - pos
		var dz: float = dp.x * d2d.x + dp.z * d2d.z
		if dz < 7.0 or dz > 42.0:
			continue
		var lat: float = absf(dp.x * (-d2d.z) + dp.z * d2d.x)
		if lat > 11.0:
			continue
		# Prefer overhead mast-arm heads near road center over side poles
		var score: float = dz + lat * 1.4 - (4.0 if bool(sh["is_overhead"]) else 0.0)
		if score < best_score:
			best_score = score
			best_pos = spos
			best_dist = dz
			found = true
	if not found:
		return empty
	return {"visible": true, "world_pos": best_pos, "state": cur_state, "dist_m": best_dist}


func is_running_red_light(pos: Vector3, dir: Vector3) -> bool:
	## True ONLY when the signal for `dir` is SOLID RED (not green or yellow!) AND the car
	## has actually crossed past the crosswalk stop line into the intersection box (fwd_dist < 6.8m).
	if graph == null or not graph.loaded:
		return false
	var ave: bool = is_dir_avenue(dir)
	var is_solid_red: bool = (signal_timer >= 14.0) if ave else (signal_timer < 14.0)
	if not is_solid_red:
		return false
	var nid: int = graph.find_nearest_node(pos + dir * 3.0, false)
	if not bool(graph.nodes[nid]["signal"]):
		return false
	var inter: Vector3 = graph.nodes[nid]["pos"]
	var to_inter: Vector3 = inter - pos
	to_inter.y = 0.0
	var fwd_dist: float = to_inter.dot(dir)
	var lat_dist: float = absf(to_inter.cross(dir).y)
	return fwd_dist > -3.5 and fwd_dist < 6.5 and lat_dist < 7.5


func get_nearby_vehicle_count(pos: Vector3, radius: float = 55.0) -> int:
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


func _init_shared_assets() -> void:
	_ave_red_mat = _make_signal_lens_mat(Color(1.0, 0.03, 0.02), false)
	_ave_yellow_mat = _make_signal_lens_mat(Color(1.0, 0.76, 0.0), false)
	_ave_green_mat = _make_signal_lens_mat(Color(0.02, 1.0, 0.24), true)
	_st_red_mat = _make_signal_lens_mat(Color(1.0, 0.03, 0.02), true)
	_st_yellow_mat = _make_signal_lens_mat(Color(1.0, 0.76, 0.0), false)
	_st_green_mat = _make_signal_lens_mat(Color(0.02, 1.0, 0.24), false)
	_ped_ave_walk_mat = _make_emissive_mat(Color(0.2, 0.22, 0.25), Color(0.95, 0.98, 1.0), 7.0)
	_ped_ave_dont_mat = _make_emissive_mat(Color(0.2, 0.07, 0.02), Color(1.0, 0.34, 0.06), 0.0)
	_ped_st_walk_mat = _make_emissive_mat(Color(0.2, 0.22, 0.25), Color(0.95, 0.98, 1.0), 0.0)
	_ped_st_dont_mat = _make_emissive_mat(Color(0.2, 0.07, 0.02), Color(1.0, 0.34, 0.06), 7.0)
	_streetlamp_bulb_mat = _make_emissive_mat(Color(1.0, 0.94, 0.80), Color(1.0, 0.86, 0.62), 1.0)

	_road_tw_mat = StandardMaterial3D.new()
	_road_tw_mat.albedo_color = Color(1.35, 1.35, 1.35)
	_road_tw_mat.albedo_texture = _load_tex("res://assets/textures/road_4lane_albedo.png")
	_road_tw_mat.roughness = 0.86
	_road_tw_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_road_ow_mat = StandardMaterial3D.new()
	_road_ow_mat.albedo_color = Color(1.35, 1.35, 1.35)
	_road_ow_mat.albedo_texture = _load_tex("res://assets/textures/road_oneway_albedo.png")
	_road_ow_mat.roughness = 0.86
	_road_ow_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_asphalt_mat = StandardMaterial3D.new()
	_asphalt_mat.albedo_color = Color(0.11, 0.115, 0.125)
	_asphalt_mat.roughness = 0.88
	_asphalt_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_paint_white_mat = StandardMaterial3D.new()
	_paint_white_mat.albedo_color = Color(0.94, 0.95, 0.97)
	_paint_white_mat.roughness = 0.65
	_paint_white_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_sidewalk_mat = StandardMaterial3D.new()
	_sidewalk_mat.albedo_texture = _load_tex("res://assets/textures/sidewalk_albedo.png")
	_sidewalk_mat.normal_enabled = true
	_sidewalk_mat.normal_texture = _load_tex("res://assets/textures/sidewalk_normal.png")
	_sidewalk_mat.roughness = 0.86
	_sidewalk_mat.uv1_scale = Vector3(360.0, 360.0, 1.0)

	_glass_mat = StandardMaterial3D.new()
	_glass_mat.albedo_texture = _load_tex("res://assets/textures/building_glass_albedo.png")
	_glass_mat.roughness_texture = _load_tex("res://assets/textures/building_glass_roughness.png")
	_glass_mat.metallic = 0.42
	_glass_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_limestone_mat = StandardMaterial3D.new()
	_limestone_mat.albedo_texture = _load_tex("res://assets/textures/building_concrete_albedo.png")
	_limestone_mat.roughness_texture = _load_tex("res://assets/textures/building_concrete_roughness.png")
	_limestone_mat.metallic = 0.08
	_limestone_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_brick_mat = StandardMaterial3D.new()
	_brick_mat.albedo_texture = _load_tex("res://assets/textures/nyc_brick_albedo.png")
	_brick_mat.roughness_texture = _load_tex("res://assets/textures/nyc_brick_roughness.png")
	_brick_mat.metallic = 0.05
	_brick_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_roof_mat = StandardMaterial3D.new()
	_roof_mat.albedo_color = Color(0.24, 0.26, 0.30)
	_roof_mat.roughness = 0.88
	_roof_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_spire_mat = _make_emissive_mat(Color(0.86, 0.89, 0.94), Color(0.95, 0.96, 1.0), 1.6)
	_spire_mat.metallic = 0.65
	_spire_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	_grass_mat = StandardMaterial3D.new()
	_grass_mat.albedo_texture = _load_tex("res://assets/textures/grass_albedo.png")
	_grass_mat.roughness = 0.90
	_grass_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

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
	_leaf_mat.albedo_color = Color(0.18, 0.38, 0.15)
	_leaf_mat.roughness = 0.84

	_sign_pole_mat = StandardMaterial3D.new()
	_sign_pole_mat.albedo_color = Color(0.55, 0.58, 0.62)
	_sign_pole_mat.metallic = 0.78
	_sign_pole_mat.roughness = 0.32

	_sign_back_mat = StandardMaterial3D.new()
	_sign_back_mat.albedo_color = Color(0.46, 0.49, 0.53)
	_sign_back_mat.metallic = 0.65
	_sign_back_mat.roughness = 0.40

	_sign_speed_mat = _make_sign_mat("res://assets/textures/sign_speed_25.png", false)
	_sign_ow_right_mat = _make_sign_mat("res://assets/textures/sign_oneway_right.png", false)
	_sign_ow_left_mat = _make_sign_mat("res://assets/textures/sign_oneway_left.png", false)
	_sign_stop_mat = _make_sign_mat("res://assets/textures/sign_stop.png", true)
	_sign_dne_mat = _make_sign_mat("res://assets/textures/sign_do_not_enter.png", false)
	_sign_ped_mat = _make_sign_mat("res://assets/textures/sign_ped_crossing.png", true)

	_unit_box_mesh = BoxMesh.new(); _unit_box_mesh.size = Vector3.ONE
	_signal_pole_mesh = CylinderMesh.new()
	_signal_pole_mesh.top_radius = 0.12; _signal_pole_mesh.bottom_radius = 0.16; _signal_pole_mesh.height = 6.3; _signal_pole_mesh.radial_segments = 7
	_signal_arm_mesh = CylinderMesh.new()
	_signal_arm_mesh.top_radius = 0.08; _signal_arm_mesh.bottom_radius = 0.10; _signal_arm_mesh.height = 5.4; _signal_arm_mesh.radial_segments = 7
	_signal_head_mesh = BoxMesh.new(); _signal_head_mesh.size = Vector3(0.50, 1.34, 0.34)
	_signal_bulb_mesh = QuadMesh.new()
	_signal_bulb_mesh.size = Vector2(0.36, 0.36)
	_sign_post_mesh = CylinderMesh.new()
	_sign_post_mesh.top_radius = 0.042; _sign_post_mesh.bottom_radius = 0.048; _sign_post_mesh.height = 2.65; _sign_post_mesh.radial_segments = 6
	_trunk_mesh = CylinderMesh.new()
	_trunk_mesh.top_radius = 0.18; _trunk_mesh.bottom_radius = 0.28; _trunk_mesh.height = 3.2; _trunk_mesh.radial_segments = 7
	_leaf_mesh = SphereMesh.new()
	_leaf_mesh.radius = 2.1; _leaf_mesh.height = 3.2; _leaf_mesh.radial_segments = 9; _leaf_mesh.rings = 5


func _setup_ai_director() -> void:
	_dir_http = HTTPRequest.new()
	_dir_http.name = "AIDirectorHTTP"
	_dir_http.timeout = 10.0
	add_child(_dir_http)
	_dir_http.request_completed.connect(_on_director_response)


func _poll_ai_director() -> void:
	var ppos: Vector3 = player_car.global_position
	var imu: Dictionary = player_car.call("get_imu_dict") if player_car.has_method("get_imu_dict") else {}
	var payload := {
		"zone": current_neighborhood,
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
	ai_speed_mult = clampf(float(parsed.get("speed_mult", 1.0)), 0.70, 1.30)
	ai_aggression_boost = clampf(float(parsed.get("aggression_boost", 0.1)), -0.2, 0.45)
	ai_jaywalk_prob = clampf(float(parsed.get("jaywalk_prob", 0.14)), 0.05, 0.35)
	ai_ped_speed_mult = clampf(float(parsed.get("ped_speed_mult", 1.05)), 0.85, 1.4)
	ai_d1_summary = "%s (%.0fms): cabs=%s • peds=%s" % [
		str(parsed.get("d1_model", "d1-omni")), float(parsed.get("d1_latency_ms", 0.0)),
		str(parsed.get("cab_mode", "normal")), str(parsed.get("ped_mode", "crosswalk"))
	]
	ai_gemma_summary = "%s: %s" % [str(parsed.get("gemma_model", "gemma4")), str(parsed.get("scenario_title", "Midtown"))]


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
		_sun_light.rotation_degrees = Vector3(-26.0, 38.0, 0.0)
		_sun_light.light_color = Color(1.0, 0.87, 0.70)
		_sun_light.light_energy = 1.65
		_sky_mat.sky_top_color = Color(0.16, 0.34, 0.66)
		_sky_mat.sky_horizon_color = Color(0.92, 0.68, 0.48)
		_sky_mat.ground_bottom_color = Color(0.14, 0.16, 0.19)
		_sky_mat.ground_horizon_color = Color(0.65, 0.55, 0.46)
		env.ambient_light_energy = 0.65
		env.fog_enabled = true
		env.fog_light_color = Color(0.84, 0.74, 0.64)
		env.fog_density = 0.00095
	elif idx == 1:
		_sun_light.rotation_degrees = Vector3(-58.0, 26.0, 0.0)
		_sun_light.light_color = Color(1.0, 0.97, 0.92)
		_sun_light.light_energy = 1.85
		_sky_mat.sky_top_color = Color(0.15, 0.44, 0.84)
		_sky_mat.sky_horizon_color = Color(0.70, 0.84, 0.96)
		_sky_mat.ground_bottom_color = Color(0.18, 0.20, 0.22)
		_sky_mat.ground_horizon_color = Color(0.58, 0.66, 0.74)
		env.ambient_light_energy = 0.74
		env.fog_enabled = true
		env.fog_light_color = Color(0.76, 0.86, 0.95)
		env.fog_density = 0.00075
	else:
		night_mode = true
		# Realistic brightly-lit Midtown Manhattan nightlife (streetlamps + urban skyglow so all 8 FSD cams see curbs & peds!)
		_sun_light.rotation_degrees = Vector3(-32.0, -35.0, 0.0)
		_sun_light.light_color = Color(0.68, 0.76, 0.96)
		_sun_light.light_energy = 0.78
		_sky_mat.sky_top_color = Color(0.03, 0.05, 0.14)
		_sky_mat.sky_horizon_color = Color(0.20, 0.24, 0.38)
		_sky_mat.ground_bottom_color = Color(0.08, 0.09, 0.13)
		_sky_mat.ground_horizon_color = Color(0.20, 0.22, 0.30)
		env.ambient_light_energy = 0.62
		env.fog_enabled = true
		env.fog_light_color = Color(0.16, 0.19, 0.30)
		env.fog_density = 0.00095

	if _spire_mat != null:
		_spire_mat.emission_energy_multiplier = 4.5 if night_mode else 1.4
	if player_car != null and is_instance_valid(player_car) and player_car.has_method("set_headlights_mode"):
		player_car.call("set_headlights_mode", idx)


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
	_sun_light.directional_shadow_max_distance = 110.0
	add_child(_sun_light)


func _update_traffic_signals() -> void:
	var ave_state: int = 2
	var st_state: int = 0
	if signal_timer < 11.0:
		ave_state = 2; st_state = 0
	elif signal_timer < 14.0:
		ave_state = 1; st_state = 0
	elif signal_timer < 25.0:
		ave_state = 0; st_state = 2
	else:
		ave_state = 0; st_state = 1

	# Saturated unshaded lens colors (no ACES white-clipping!): vivid Red/Yellow/Green when lit, charcoal when off!
	_ave_red_mat.albedo_color = Color(1.0, 0.03, 0.02) if ave_state == 0 else Color(0.06, 0.02, 0.02)
	_ave_yellow_mat.albedo_color = Color(1.0, 0.76, 0.0) if ave_state == 1 else Color(0.06, 0.05, 0.01)
	_ave_green_mat.albedo_color = Color(0.02, 1.0, 0.24) if ave_state == 2 else Color(0.01, 0.06, 0.02)
	_st_red_mat.albedo_color = Color(1.0, 0.03, 0.02) if st_state == 0 else Color(0.06, 0.02, 0.02)
	_st_yellow_mat.albedo_color = Color(1.0, 0.76, 0.0) if st_state == 1 else Color(0.06, 0.05, 0.01)
	_st_green_mat.albedo_color = Color(0.02, 1.0, 0.24) if st_state == 2 else Color(0.01, 0.06, 0.02)
	_ave_red_mat.emission_energy_multiplier = 1.45 if ave_state == 0 else 0.0
	_ave_yellow_mat.emission_energy_multiplier = 1.45 if ave_state == 1 else 0.0
	_ave_green_mat.emission_energy_multiplier = 1.45 if ave_state == 2 else 0.0
	_st_red_mat.emission_energy_multiplier = 1.45 if st_state == 0 else 0.0
	_st_yellow_mat.emission_energy_multiplier = 1.45 if st_state == 1 else 0.0
	_st_green_mat.emission_energy_multiplier = 1.45 if st_state == 2 else 0.0

	var ped_ave_walk: bool = can_pedestrian_cross_ns()
	var ped_st_walk: bool = can_pedestrian_cross_ew()
	var flash_on: bool = (int(Time.get_ticks_msec() / 320) % 2) == 0
	var ave_flashing: bool = (signal_timer >= 9.5 and signal_timer < 14.0)
	var st_flashing: bool = (signal_timer >= 23.5 and signal_timer < 28.0)

	_ped_ave_walk_mat.emission_energy_multiplier = 7.0 if ped_ave_walk else 0.05
	_ped_ave_dont_mat.emission_energy_multiplier = (7.0 if flash_on else 0.2) if ave_flashing else (0.05 if ped_ave_walk else 7.0)
	_ped_st_walk_mat.emission_energy_multiplier = 7.0 if ped_st_walk else 0.05
	_ped_st_dont_mat.emission_energy_multiplier = (7.0 if flash_on else 0.2) if st_flashing else (0.05 if ped_st_walk else 7.0)


func _make_signal_lens_mat(lit_col: Color, initially_lit: bool) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = lit_col if initially_lit else Color(0.05, 0.05, 0.06)
	m.emission_enabled = true
	m.emission = lit_col
	m.emission_energy_multiplier = 1.45 if initially_lit else 0.0
	return m


func _make_emissive_mat(base: Color, glow: Color, energy: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = base
	m.roughness = 0.2
	m.emission_enabled = true
	m.emission = glow
	m.emission_energy_multiplier = energy
	return m


func _make_sign_mat(tex_path: String, alpha_scissor: bool = false) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	var t := _load_tex(tex_path)
	m.albedo_texture = t
	m.roughness = 0.35
	m.metallic = 0.05
	# Subtle retroreflective sheen so road signs stay legible at night & in skyscraper shadows!
	m.emission_enabled = true
	m.emission_texture = t
	m.emission_energy_multiplier = 0.22
	if alpha_scissor:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		m.alpha_scissor_threshold = 0.5
	return m


func _load_tex(path: String) -> Texture2D:
	var res := load(path)
	if res is Texture2D:
		return res
	return null
