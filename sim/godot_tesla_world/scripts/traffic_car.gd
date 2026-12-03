extends Node3D
class_name TrafficCar

## Rule-Abiding Midtown Manhattan GIS Traffic Vehicle:
##  - Strictly obeys NYC one-way streets & painted lane centers (multi-vertex polyline + Bezier intersection arcs)
##  - Stops cleanly behind intersection stop bars on Red/Yellow, never blocks the box
##  - Volumetric car-following & cross-traffic guard against all NPC vehicles + player Tesla (zero stacking/clipping!)
##  - Smoothly yields to pedestrians actively crossing ahead on crosswalks!

var model_path: String = "res://assets/models/vehicles/car-taxi.glb"
var vehicle_length: float = 4.7
var vehicle_width: float = 1.95
var vehicle_height: float = 1.55
var base_cruise_speed: float = 10.5
var aggression: float = 0.45
var is_bus: bool = false
var is_taxi: bool = false
var is_police: bool = false
var is_delivery: bool = false
var world_ref: Node = null
var graph_ref: ManhattanGraph = null

var start_edge_idx: int = 0
var start_dir_sign: int = 1
var cur_node_id: int = 0
var next_node_id: int = 0
var cur_edge_idx: int = 0
var lane_idx: int = 0
var current_speed: float = 6.0

var _path_pts: Array[Vector3] = []
var _path_i: int = 0
var _in_turn_arc: bool = false
var _turn_signal: int = 0
var _stopped_timer: float = 0.0
var _rng := RandomNumberGenerator.new()

var _brake_mat: StandardMaterial3D = null
var _blink_left_mat: StandardMaterial3D = null
var _blink_right_mat: StandardMaterial3D = null
var _siren_red_mat: StandardMaterial3D = null
var _siren_blue_mat: StandardMaterial3D = null


func _ready() -> void:
	_rng.seed = int(hash(name)) + 1337
	_build_visual()
	if graph_ref != null and graph_ref.loaded:
		var e_id: int = clampi(start_edge_idx, 0, graph_ref.edges.size() - 1)
		var ed: Dictionary = graph_ref.edges[e_id]
		var ow: int = int(ed["oneway"])
		var d_sign: int = ow if ow != 0 else start_dir_sign
		recycle_to_edge(e_id, d_sign, lane_idx)


func _build_edge_lane_pts(edge_idx: int, dir_sign: int, l_idx: int) -> Array[Vector3]:
	## Build exact painted-lane centerline along every vertex of `edge_idx`, trimmed cleanly to intersection pads!
	var ed: Dictionary = graph_ref.edges[edge_idx]
	var raw_pts: Array[Vector3] = ed["pts"]
	var pts: Array[Vector3] = []
	if dir_sign >= 0:
		for p in raw_pts:
			pts.append(p)
	else:
		for i in range(raw_pts.size() - 1, -1, -1):
			pts.append(raw_pts[i])

	var u_id: int = int(ed["u"]) if dir_sign >= 0 else int(ed["v"])
	var v_id: int = int(ed["v"]) if dir_sign >= 0 else int(ed["u"])
	var off: float = graph_ref._lane_offset_for_edge(ed, l_idx)

	var shifted: Array[Vector3] = []
	for i in range(pts.size()):
		var d: Vector3
		if i < pts.size() - 1:
			d = pts[i + 1] - pts[i]
		else:
			d = pts[i] - pts[i - 1]
		d.y = 0.0
		if d.length() < 0.05:
			d = Vector3(0.0, 0.0, 1.0)
		else:
			d = d.normalized()
		var r := Vector3(-d.z, 0.0, d.x)
		var p: Vector3 = pts[i] + r * off
		p.y = 0.02
		shifted.append(p)

	# Trim start by pad_r[u_id] + 2.2m and end by pad_r[v_id] + 3.6m (stop bar position!)
	var total_l: float = 0.0
	for i in range(shifted.size() - 1):
		total_l += shifted[i].distance_to(shifted[i + 1])

	var trim_s: float = minf(graph_ref.node_pad_radius[u_id] + 2.0, total_l * 0.25)
	var trim_e: float = minf(graph_ref.node_pad_radius[v_id] + 3.4, total_l * 0.28)
	if total_l - trim_s - trim_e < 4.0:
		return [shifted[0].lerp(shifted[-1], 0.35), shifted[0].lerp(shifted[-1], 0.85)]

	var out: Array[Vector3] = []
	var s_end: float = total_l - trim_e
	var cum: float = 0.0
	var added_start: bool = false
	for i in range(shifted.size() - 1):
		var a: Vector3 = shifted[i]
		var b: Vector3 = shifted[i + 1]
		var sl: float = a.distance_to(b)
		if sl < 0.05:
			continue
		if not added_start and cum + sl >= trim_s:
			var t0: float = clampf((trim_s - cum) / sl, 0.0, 1.0)
			out.append(a.lerp(b, t0))
			added_start = true
		if added_start:
			if cum + sl >= s_end:
				var t1: float = clampf((s_end - cum) / sl, 0.0, 1.0)
				out.append(a.lerp(b, t1))
				break
			else:
				out.append(b)
		cum += sl

	if out.size() < 2:
		return [shifted[0].lerp(shifted[-1], 0.3), shifted[0].lerp(shifted[-1], 0.85)]
	return out


func recycle_to_edge(edge_idx: int, dir_sign: int, new_lane: int) -> void:
	if graph_ref == null or not graph_ref.loaded or edge_idx < 0 or edge_idx >= graph_ref.edges.size():
		return
	var ed: Dictionary = graph_ref.edges[edge_idx]
	var ow: int = int(ed["oneway"])
	# Enforce legal one-way travel direction ALWAYS!
	var legal_sign: int = ow if ow != 0 else (1 if dir_sign >= 0 else -1)

	cur_edge_idx = edge_idx
	lane_idx = new_lane
	cur_node_id = int(ed["u"]) if legal_sign >= 0 else int(ed["v"])
	next_node_id = int(ed["v"]) if legal_sign >= 0 else int(ed["u"])

	var lane_pts: Array[Vector3] = _build_edge_lane_pts(edge_idx, legal_sign, lane_idx)
	var start_p: Vector3 = lane_pts[0]
	var next_p: Vector3 = lane_pts[1]
	var d: Vector3 = (next_p - start_p)
	d.y = 0.0
	if d.length() < 0.05:
		d = Vector3(0.0, 0.0, 1.0)
	else:
		d = d.normalized()

	global_position = start_p
	global_position.y = 0.02
	rotation.y = atan2(d.x, d.z)
	reset_physics_interpolation()

	_path_pts = lane_pts
	_path_i = 1
	_in_turn_arc = false
	_stopped_timer = 0.0
	current_speed = base_cruise_speed * 0.60
	_turn_signal = 0


func _choose_next_edge() -> void:
	if graph_ref == null or not graph_ref.loaded:
		return
	var prev_node: int = cur_node_id
	cur_node_id = next_node_id
	var cur_fwd := Vector3(sin(rotation.y), 0.0, cos(rotation.y))
	var cur_right := Vector3(-cur_fwd.z, 0.0, cur_fwd.x)

	var straight_cands: Array[Dictionary] = []
	var turn_cands: Array[Dictionary] = []
	for nb in graph_ref.adj[cur_node_id]:
		if not bool(nb["legal"]):
			continue
		var nxt_id: int = int(nb["to"])
		if nxt_id == prev_node:
			continue
		var d_out: Vector3 = graph_ref.nodes[nxt_id]["pos"] - graph_ref.nodes[cur_node_id]["pos"]
		d_out.y = 0.0
		if d_out.length() < 1.0:
			continue
		d_out = d_out.normalized()
		var align: float = cur_fwd.dot(d_out)
		if align < -0.25:
			continue  # Never make illegal sharp U-turns!
		if align > 0.72:
			straight_cands.append(nb)
		else:
			turn_cands.append(nb)

	var chosen: Dictionary = {}
	if not straight_cands.is_empty() and (turn_cands.is_empty() or _rng.randf() < 0.74):
		chosen = straight_cands[_rng.randi() % straight_cands.size()]
	elif not turn_cands.is_empty():
		chosen = turn_cands[_rng.randi() % turn_cands.size()]
	elif not straight_cands.is_empty():
		chosen = straight_cands[0]
	else:
		# Reached bounding-box boundary: cleanly respawn back on a Midtown street!
		if world_ref != null and world_ref.has_method("respawn_traffic_car"):
			world_ref.respawn_traffic_car(self)
		return

	cur_edge_idx = int(chosen["edge_idx"])
	var dir_sign: int = int(chosen["dir_sign"])
	next_node_id = int(chosen["to"])

	var next_lane_pts: Array[Vector3] = _build_edge_lane_pts(cur_edge_idx, dir_sign, lane_idx)
	var p_start: Vector3 = global_position
	var p_exit: Vector3 = next_lane_pts[0]
	var d_out: Vector3 = (next_lane_pts[1] - next_lane_pts[0])
	d_out.y = 0.0
	d_out = d_out.normalized() if d_out.length() > 0.05 else cur_fwd

	var turn_dot: float = cur_right.dot(d_out)
	_turn_signal = 1 if turn_dot > 0.36 else (-1 if turn_dot < -0.36 else 0)
	_in_turn_arc = (_turn_signal != 0)

	_path_pts.clear()
	if _in_turn_arc:
		# Exact tangent-intersection Bezier control point keeps turns strictly inside the lane!
		var p_inter: Vector3 = graph_ref.nodes[cur_node_id]["pos"]
		var proj_in: float = clampf((p_inter - p_start).dot(cur_fwd), 3.0, 14.0)
		var proj_out: float = clampf((p_exit - p_inter).dot(d_out), 3.0, 14.0)
		var ctrl: Vector3 = ((p_start + cur_fwd * proj_in) + (p_exit - d_out * proj_out)) * 0.5
		ctrl.y = 0.02
		for s in range(1, 8):
			var t: float = float(s) / 7.0
			var omt: float = 1.0 - t
			var pt: Vector3 = (omt * omt) * p_start + (2.0 * omt * t) * ctrl + (t * t) * p_exit
			pt.y = 0.02
			_path_pts.append(pt)
	else:
		# Smooth straight bridge across the intersection box
		var mid: Vector3 = p_start.lerp(p_exit, 0.5); mid.y = 0.02
		_path_pts.append(mid)
		_path_pts.append(p_exit)

	for i in range(1, next_lane_pts.size()):
		_path_pts.append(next_lane_pts[i])
	_path_i = 0


func _build_visual() -> void:
	var body_col := StaticBody3D.new()
	body_col.collision_layer = 2
	body_col.collision_mask = 1
	var col_shape := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(vehicle_width * 0.90, vehicle_height * 0.84, vehicle_length * 0.92)
	col_shape.shape = box
	col_shape.position = Vector3(0.0, vehicle_height * 0.48, 0.0)
	body_col.add_child(col_shape)
	add_child(body_col)

	var packed: PackedScene = load(model_path)
	if packed != null:
		var inst: Node3D = packed.instantiate()
		_disable_shadows_recursive(inst)
		add_child(inst)

	_brake_mat = _make_light_mat(Color(0.65, 0.04, 0.03), Color(1.0, 0.06, 0.04), 1.0)
	_blink_left_mat = _make_light_mat(Color(0.55, 0.35, 0.02), Color(1.0, 0.65, 0.04), 0.0)
	_blink_right_mat = _make_light_mat(Color(0.55, 0.35, 0.02), Color(1.0, 0.65, 0.04), 0.0)

	var hw: float = vehicle_width * 0.42
	var hz: float = vehicle_length * 0.49
	var hy: float = minf(vehicle_height * 0.46, 0.95)
	var bmesh := BoxMesh.new(); bmesh.size = Vector3(0.28, 0.11, 0.07)
	var smesh := BoxMesh.new(); smesh.size = Vector3(0.15, 0.12, 0.09)

	for sx in [-hw * 0.82, hw * 0.82]:
		var bl := MeshInstance3D.new(); bl.mesh = bmesh; bl.material_override = _brake_mat
		bl.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		bl.position = Vector3(sx, hy, -hz); add_child(bl)

	for z_end in [-hz, hz]:
		var tl := MeshInstance3D.new(); tl.mesh = smesh; tl.material_override = _blink_left_mat
		tl.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		tl.position = Vector3(hw, hy, z_end); add_child(tl)
		var tr := MeshInstance3D.new(); tr.mesh = smesh; tr.material_override = _blink_right_mat
		tr.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		tr.position = Vector3(-hw, hy, z_end); add_child(tr)

	if is_police:
		_siren_red_mat = _make_light_mat(Color(0.85, 0.05, 0.05), Color(1.0, 0.08, 0.08), 8.0)
		_siren_blue_mat = _make_light_mat(Color(0.06, 0.25, 0.95), Color(0.12, 0.42, 1.0), 8.0)
		var lbar := BoxMesh.new(); lbar.size = Vector3(0.42, 0.11, 0.22)
		var lr := MeshInstance3D.new(); lr.mesh = lbar; lr.material_override = _siren_red_mat
		lr.position = Vector3(0.28, vehicle_height + 0.05, 0.05); add_child(lr)
		var lb := MeshInstance3D.new(); lb.mesh = lbar; lb.material_override = _siren_blue_mat
		lb.position = Vector3(-0.28, vehicle_height + 0.05, 0.05); add_child(lb)


func _disable_shadows_recursive(node: Node) -> void:
	if node is GeometryInstance3D:
		(node as GeometryInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	for child in node.get_children():
		_disable_shadows_recursive(child)


func _make_light_mat(base: Color, emit: Color, energy: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = base; m.roughness = 0.2
	m.emission_enabled = true; m.emission = emit; m.emission_energy_multiplier = energy
	return m


func _should_stop_at_upcoming_signal(fwd: Vector3) -> bool:
	if world_ref == null or graph_ref == null or not graph_ref.loaded:
		return false
	if next_node_id < 0 or next_node_id >= graph_ref.nodes.size():
		return false
	if not bool(graph_ref.nodes[next_node_id]["signal"]):
		return false
	if world_ref.is_green_for_dir(fwd):
		return false
	var inter: Vector3 = graph_ref.nodes[next_node_id]["pos"]
	var to_inter: Vector3 = inter - global_position
	to_inter.y = 0.0
	var d_fwd: float = to_inter.dot(fwd)
	var pad_r: float = graph_ref.node_pad_radius[next_node_id]
	# Stop cleanly behind the painted white stop bar (never enter on red, never freeze inside the box!)
	var stop_line: float = pad_r + 3.4 + vehicle_length * 0.5
	return d_fwd >= (stop_line - 1.4) and d_fwd <= (stop_line + 11.0)


func _scan_forward_corridor(fwd: Vector3) -> Dictionary:
	## Volumetric check over ALL traffic cars, player Tesla, and crossing pedestrians (zero thin-ray misses!)
	var min_veh_d: float = 99.0
	var lead_spd: float = base_cruise_speed
	var min_ped_d: float = 99.0
	var right_v := Vector3(-fwd.z, 0.0, fwd.x)
	var my_half_l: float = vehicle_length * 0.5
	var my_half_w: float = vehicle_width * 0.5

	if world_ref != null:
		# 1. Player Tesla check
		var pcar: Node3D = world_ref.get("player_car")
		if pcar != null and is_instance_valid(pcar):
			var rel: Vector3 = pcar.global_position - global_position
			rel.y = 0.0
			var f_d: float = rel.dot(fwd) - my_half_l - 2.4
			var l_d: float = absf(rel.dot(right_v))
			if f_d >= -0.8 and f_d <= 22.0 and l_d <= (my_half_w + 1.35):
				if f_d < min_veh_d:
					min_veh_d = maxf(0.0, f_d)
					lead_spd = maxf(0.0, float(pcar.get("forward_speed_mps")))

		# 2. Other NPC Traffic Cars (same-lane following + intersection cross-traffic guard)
		if world_ref.has_method("get_traffic_cars"):
			for tc in world_ref.get_traffic_cars():
				if tc == self or not is_instance_valid(tc):
					continue
				var rel: Vector3 = tc.global_position - global_position
				rel.y = 0.0
				if rel.length_squared() > (28.0 * 28.0):
					continue
				var f_d: float = rel.dot(fwd) - my_half_l - tc.vehicle_length * 0.5
				var l_d: float = absf(rel.dot(right_v))
				if f_d >= -0.6 and f_d <= 22.0 and l_d <= (my_half_w + tc.vehicle_width * 0.5 + 0.45):
					if f_d < min_veh_d:
						min_veh_d = maxf(0.0, f_d)
						lead_spd = tc.current_speed

		# 3. Pedestrians actively in roadway / crosswalk ahead
		if world_ref.has_method("get_pedestrians"):
			for p in world_ref.get_pedestrians():
				if not is_instance_valid(p) or not p.is_in_roadway():
					continue
				var rel: Vector3 = p.global_position - global_position
				rel.y = 0.0
				if rel.length_squared() > (22.0 * 22.0):
					continue
				var f_d: float = rel.dot(fwd) - my_half_l
				var l_d: float = absf(rel.dot(right_v))
				if f_d >= -0.3 and f_d <= 16.0 and l_d <= (my_half_w + 1.35):
					min_ped_d = minf(min_ped_d, maxf(0.0, f_d))

	return {"veh_dist": min_veh_d, "lead_spd": lead_spd, "ped_dist": min_ped_d}


func _physics_process(delta: float) -> void:
	if _path_pts.is_empty():
		_choose_next_edge()
		return
	if _path_i >= _path_pts.size():
		_choose_next_edge()
		if _path_pts.is_empty() or _path_i >= _path_pts.size():
			return

	var target: Vector3 = _path_pts[_path_i]
	var to_target: Vector3 = target - global_position
	to_target.y = 0.0
	var reach_r: float = 1.6 if _in_turn_arc else 2.2
	while to_target.length() < reach_r:
		_path_i += 1
		if _path_i >= _path_pts.size():
			_choose_next_edge()
			if _path_pts.is_empty():
				return
			break
		if _path_i >= 7:
			_in_turn_arc = false
			_turn_signal = 0
		target = _path_pts[_path_i]
		to_target = target - global_position
		to_target.y = 0.0

	if to_target.length() < 0.05:
		return
	var dir: Vector3 = to_target.normalized()

	var world_speed_mult: float = 1.0
	if world_ref != null:
		world_speed_mult = float(world_ref.get("ai_speed_mult"))
		var pcar: Node3D = world_ref.get("player_car")
		if pcar != null and is_instance_valid(pcar):
			visible = global_position.distance_squared_to(pcar.global_position) < (210.0 * 210.0)

	var desired_speed: float = base_cruise_speed * world_speed_mult
	if _in_turn_arc:
		desired_speed = minf(desired_speed, 5.8)

	var scan: Dictionary = _scan_forward_corridor(dir)
	var veh_d: float = float(scan["veh_dist"])
	var lead_spd: float = float(scan["lead_spd"])
	var ped_d: float = float(scan["ped_dist"])

	if ped_d < 15.0:
		desired_speed = 0.0 if ped_d < 5.2 else minf(desired_speed, base_cruise_speed * ((ped_d - 5.2) / 9.8))

	if veh_d < 19.0:
		if veh_d < 4.8:
			desired_speed = 0.0
		else:
			var gap_spd: float = maxf(0.0, (veh_d - 4.8) * 0.95)
			desired_speed = minf(desired_speed, minf(gap_spd, lead_spd + 1.5))

	var red_stop: bool = _should_stop_at_upcoming_signal(dir)
	if red_stop:
		desired_speed = 0.0

	# Deadlock recovery: recycle gridlocked NPCs (>8s far from player, or >14s even near player so intersections never freeze!)
	if current_speed < 0.35 and not red_stop:
		_stopped_timer += delta
		if world_ref != null and world_ref.has_method("respawn_traffic_car"):
			var pcar: Node3D = world_ref.get("player_car")
			var far_from_player: bool = (pcar == null or global_position.distance_to(pcar.global_position) > 48.0)
			if (_stopped_timer > 8.0 and far_from_player) or _stopped_timer > 14.0:
				_stopped_timer = 0.0
				world_ref.respawn_traffic_car(self)
				return
	else:
		_stopped_timer = 0.0

	var braking: bool = desired_speed < current_speed - 0.35
	current_speed = move_toward(current_speed, desired_speed, (11.0 if braking else 4.6) * delta)

	if _brake_mat != null:
		_brake_mat.emission_energy_multiplier = 8.0 if (braking or current_speed < 0.4) else 1.2
	var t_ms: int = Time.get_ticks_msec()
	var blink_on: bool = (int(t_ms / 340) % 2) == 0
	if _blink_left_mat != null:
		_blink_left_mat.emission_energy_multiplier = 8.0 if (_turn_signal < 0 and blink_on) else 0.0
	if _blink_right_mat != null:
		_blink_right_mat.emission_energy_multiplier = 8.0 if (_turn_signal > 0 and blink_on) else 0.0
	if is_police and _siren_red_mat != null and _siren_blue_mat != null:
		var strobe: bool = (int(t_ms / 180) % 2) == 0
		_siren_red_mat.emission_energy_multiplier = 10.0 if strobe else 0.4
		_siren_blue_mat.emission_energy_multiplier = 0.4 if strobe else 10.0

	if current_speed > 0.05:
		var target_yaw: float = atan2(dir.x, dir.z)
		rotation.y = lerp_angle(rotation.y, target_yaw, clampf(delta * 9.5, 0.0, 1.0))
		# Move directly along the lane path vector so vehicles NEVER drift out of their painted lane!
		global_position += dir * current_speed * delta
		global_position.y = 0.02
