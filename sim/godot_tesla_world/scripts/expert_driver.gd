extends Node
class_name ExpertDriver

## Real Midtown Manhattan GIS A* Navigation Expert & Volumetric Safety Teacher:
##  - Routes Start -> Destination over the official NYC Open Data street network via directed A*
##  - Feeds live turn-by-turn nav_cmd (-1=Left, 0=Straight, +1=Right) to both Expert and 8-Cam Rust FSD!
##  - Zero-blind-spot volumetric pedestrian + swept turn crosswalk corridor + traffic signal compliance
##  - Precision lane-centered Pure Pursuit + DAgger perturbation generator!

const WHEELBASE_M: float = 2.89
const WAYPOINT_DISTS: Array[float] = [2.5, 5.0, 8.0, 11.5, 15.5, 20.0, 25.0, 30.0]

var car: VehicleBody3D = null
var world_ref: Node = null
var graph: ManhattanGraph = null

# Active A* Navigation State (shared with ManhattanNavMap & TeslaHUD!)
var start_node_id: int = 0
var destination_node_id: int = 0
var destination_name: String = "Times Square"
var nav_route_pts: Array[Vector3] = []
var nav_turns: Array[Dictionary] = []
var nav_node_ids: Array[int] = []
var nav_edge_ids: Array[int] = []
var remaining_dist_m: float = 0.0
var next_turn_text: String = "Follow Midtown Route"
var arrived_count: int = 0

var lane_idx: int = 0
var next_nav_cmd: int = 0   # -1=left, 0=straight, +1=right
var forced_nav_cmd: int = 99 # 99 = follow A* navigation route!

var _route_i: int = 0
var _rng := RandomNumberGenerator.new()

# Forward & Rear physics raycast fans (catches static geometry/buildings/curbs + NPC vehicles)
var _rays_fwd: Array[RayCast3D] = []
var _rays_rear: Array[RayCast3D] = []
var _ray_nose: RayCast3D = null
var _stuck_timer: float = 0.0
var _total_stopped_timer: float = 0.0
var needs_unstuck_teleport: bool = false

# Pre-turn lane-change guidance from ManhattanGraph
var nav_lane_changes: Array[Dictionary] = []
var active_lane_change_dir: int = 0   # -1 = changing left, 0 = none, +1 = changing right
var next_turn_dist_m: float = 60.0    # Exact map distance to upcoming Left/Right turn (for FSD v3.0!)
var is_current_road_twoway: bool = false
var front_close_blocked: bool = false
var front_close_block_side: float = 0.0 # <0 = blocked left, >0 = blocked right

# DAgger recovery perturbation state
var dagger_noise_enabled: bool = false
var _noise_cd: float = 2.6
var _noise_timer: float = 0.0
var _noise_steer: float = 0.0
var is_perturbing: bool = false

# Live expert diagnostics
var last_lane_error_m: float = 0.0
var last_hazard: bool = false
var last_red_light: bool = false
var last_pedestrian_ahead: bool = false
var last_pedestrian_dist_m: float = 99.0
var last_obstacle_type: String = "none"
var last_obstacle_dist_m: float = 99.0
var last_target_speed_mps: float = 0.0
var last_waypoints_ego: Array[Vector2] = []


func setup(tesla_car: VehicleBody3D, world: Node) -> void:
	car = tesla_car
	world_ref = world
	graph = world.get("graph") as ManhattanGraph if world != null else null
	_rng.seed = 20261202
	_build_sensor_rays()
	if graph != null and graph.loaded:
		var ts_poi: Dictionary = graph.get_poi_by_id("times_square")
		destination_node_id = int(ts_poi.get("node_id", 0))
		destination_name = str(ts_poi.get("name", "Times Square"))
	sync_from_car()


func _build_sensor_rays() -> void:
	var specs: Array[Dictionary] = [
		{"pos": Vector3(0.0, 0.75, 2.35),  "target": Vector3(0.0, 0.0, 26.0)},
		{"pos": Vector3(0.75, 0.75, 2.30), "target": Vector3(0.45, 0.0, 24.0)},
		{"pos": Vector3(-0.75, 0.75, 2.30),"target": Vector3(-0.45, 0.0, 24.0)},
		{"pos": Vector3(0.85, 0.75, 2.15), "target": Vector3(2.8, 0.0, 14.0)},
		{"pos": Vector3(-0.85, 0.75, 2.15),"target": Vector3(-2.8, 0.0, 14.0)},
	]
	for s in specs:
		var r := RayCast3D.new()
		r.position = s["pos"]
		r.target_position = s["target"]
		r.collision_mask = 2
		r.exclude_parent = true
		r.enabled = true
		car.add_child(r)
		_rays_fwd.append(r)

	# Close frontal static+vehicle nose ray (layer 1 | 2) to detect wall/building/bumper deadlocks for Reverse!
	_ray_nose = RayCast3D.new()
	_ray_nose.position = Vector3(0.0, 0.72, 2.38)
	_ray_nose.target_position = Vector3(0.0, 0.0, 4.2)
	_ray_nose.collision_mask = 1 | 2
	_ray_nose.exclude_parent = true
	_ray_nose.enabled = true
	car.add_child(_ray_nose)

	# Rear safety fan (layer 1 | 2) so Autonomous Reverse NEVER backs into a car, pole, building, or pedestrian!
	var rear_specs: Array[Dictionary] = [
		{"pos": Vector3(0.0, 0.72, -2.40),   "target": Vector3(0.0, 0.0, -10.0)},
		{"pos": Vector3(0.72, 0.72, -2.35),  "target": Vector3(0.55, 0.0, -9.0)},
		{"pos": Vector3(-0.72, 0.72, -2.35), "target": Vector3(-0.55, 0.0, -9.0)},
	]
	for rs in rear_specs:
		var rr := RayCast3D.new()
		rr.position = rs["pos"]
		rr.target_position = rs["target"]
		rr.collision_mask = 1 | 2
		rr.exclude_parent = true
		rr.enabled = true
		car.add_child(rr)
		_rays_rear.append(rr)


func get_rear_clearance_m() -> float:
	## Exact clear distance behind the rear bumper (buildings, cars, and pedestrians).
	if car == null:
		return 0.0
	var min_d: float = 12.0
	for rr in _rays_rear:
		if rr.is_colliding():
			var hp: Vector3 = rr.get_collision_point()
			var d: float = car.global_position.distance_to(hp) - 2.40
			min_d = minf(min_d, maxf(0.0, d))
	if world_ref != null:
		var inv_xf: Transform3D = car.global_transform.affine_inverse()
		if world_ref.has_method("get_pedestrians"):
			for w in world_ref.get_pedestrians():
				if not is_instance_valid(w):
					continue
				var lp: Vector3 = inv_xf * w.global_position
				if lp.z < -2.0 and lp.z > -12.0 and absf(lp.x) < 1.85:
					min_d = minf(min_d, maxf(0.0, -lp.z - 2.40))
		if world_ref.has_method("get_traffic_cars"):
			for tc in world_ref.get_traffic_cars():
				if not is_instance_valid(tc):
					continue
				var lp: Vector3 = inv_xf * tc.global_position
				if lp.z < -2.2 and lp.z > -14.0 and absf(lp.x) < 2.2:
					min_d = minf(min_d, maxf(0.0, -lp.z - 4.4))
	return min_d


func set_destination_node(node_id: int, label: String) -> void:
	if graph == null or not graph.loaded:
		return
	destination_node_id = clampi(node_id, 0, graph.nodes.size() - 1)
	destination_name = label
	forced_nav_cmd = 99
	_recompute_route_from_car()


func _pick_next_landmark_destination() -> void:
	if graph == null or not graph.loaded:
		return
	var cur_pos: Vector3 = car.global_position if car != null else Vector3.ZERO
	# During DAgger collection, pick diverse Midtown signalized intersections 160-480m away so routes pack rich Left & Right turns!
	if dagger_noise_enabled and not graph.signal_node_ids.is_empty():
		var best_nid: int = -1
		var best_turns: int = -1
		var s_nid: int = graph.find_nearest_node(cur_pos)
		for _try in range(14):
			var cand: int = graph.signal_node_ids[_rng.randi() % graph.signal_node_ids.size()]
			var d: float = cur_pos.distance_to(graph.nodes[cand]["pos"])
			if d < 160.0 or d > 520.0 or cand == destination_node_id:
				continue
			var r: Dictionary = graph.compute_route(s_nid, cand, lane_idx)
			var n_turns: int = 0
			for t in r.get("turns", []):
				if int(t["cmd"]) != 0:
					n_turns += 1
			if n_turns > best_turns:
				best_turns = n_turns
				best_nid = cand
		if best_nid >= 0:
			destination_node_id = best_nid
			var sts: Array = graph.nodes[best_nid].get("streets", [])
			destination_name = ("%s & %s" % [sts[0], sts[1]]) if sts.size() >= 2 else "Midtown Turn Route"
			_recompute_route_from_car()
			return

	if graph.pois.is_empty():
		return
	var cands: Array[Dictionary] = []
	for poi in graph.pois:
		if int(poi["node_id"]) != destination_node_id and cur_pos.distance_to(poi["pos"]) > 220.0:
			cands.append(poi)
	if cands.is_empty():
		cands = graph.pois
	var chosen: Dictionary = cands[_rng.randi() % cands.size()]
	destination_node_id = int(chosen["node_id"])
	destination_name = str(chosen["name"])
	_recompute_route_from_car()


func sync_from_car() -> void:
	if car == null or graph == null or not graph.loaded:
		return
	_recompute_route_from_car()


func _rebuild_route_from_current_segment() -> void:
	## Backward-compatible hook when user presses 1/2/3 manual turn override keys.
	if forced_nav_cmd in [-1, 0, 1]:
		next_nav_cmd = forced_nav_cmd


func _recompute_route_from_car() -> void:
	if car == null or graph == null or not graph.loaded:
		return
	var fwd: Vector3 = car.global_transform.basis.z
	fwd.y = 0.0
	if fwd.length() > 0.05:
		fwd = fwd.normalized()
	start_node_id = graph.find_nearest_node_for_heading(car.global_position, fwd)
	if start_node_id == destination_node_id:
		_pick_next_landmark_destination()
		return

	var res: Dictionary = graph.compute_route(start_node_id, destination_node_id, lane_idx, fwd)
	if res.is_empty() or res["polyline"].size() < 2:
		return

	# Prepend car's current position cleanly into raw_pts[0] ONLY when raw_pts[0] is ahead of the car!
	var raw_pts: Array[Vector3] = res["polyline"]
	var car_p := Vector3(car.global_position.x, 0.02, car.global_position.z)
	var to_first: Vector3 = raw_pts[0] - car_p
	to_first.y = 0.0
	var d_start: float = to_first.length()
	var stitched: Array[Vector3] = []
	var added_n: int = 0
	if d_start > 3.0 and d_start < 120.0 and (fwd.length_squared() < 0.01 or to_first.normalized().dot(fwd) > -0.15):
		var steps: int = maxi(1, int(ceilf(d_start / 2.5)))
		for k in range(steps):
			stitched.append(car_p.lerp(raw_pts[0], float(k) / float(steps)))
		added_n = stitched.size()
	stitched.append_array(raw_pts)
	nav_route_pts = stitched
	nav_turns = res["turns"]
	if added_n > 0:
		for t in nav_turns:
			t["poly_idx"] = int(t.get("poly_idx", 0)) + added_n
	nav_lane_changes = res.get("lane_changes", [])
	if added_n > 0:
		for lc in nav_lane_changes:
			lc["poly_idx"] = int(lc.get("poly_idx", 0)) + added_n
	nav_node_ids = res["node_ids"]
	nav_edge_ids = res["edge_ids"]
	_advance_route_index()
	_update_navigation_guidance()


func compute_fresh_spawn_transform() -> Transform3D:
	## Pick a clean drivable Midtown Manhattan street spawn for unstuck recovery!
	if graph == null or not graph.loaded or graph.pois.is_empty():
		return Transform3D.IDENTITY
	var poi: Dictionary = graph.pois[_rng.randi() % graph.pois.size()]
	var sp: Dictionary = graph.get_spawn_transform_near_poi(str(poi["id"]))
	return sp.get("transform", Transform3D.IDENTITY)


func _advance_route_index() -> void:
	if car == null or nav_route_pts.is_empty():
		return
	var pos: Vector3 = car.global_position
	pos.y = 0.0
	var best_i: int = 0
	var best_d2: float = 1e18
	for i in range(nav_route_pts.size()):
		var p: Vector3 = nav_route_pts[i]
		p.y = 0.0
		var d2: float = pos.distance_squared_to(p)
		if d2 < best_d2:
			best_d2 = d2
			best_i = i
	_route_i = best_i


func _update_navigation_guidance() -> void:
	if car == null or nav_route_pts.is_empty():
		return
	# Compute remaining route distance
	var rem: float = 0.0
	for i in range(_route_i, nav_route_pts.size() - 1):
		rem += nav_route_pts[i].distance_to(nav_route_pts[i + 1])
	remaining_dist_m = rem

	var car_pos: Vector3 = car.global_position
	var fwd: Vector3 = car.global_transform.basis.z
	fwd.y = 0.0
	fwd = fwd.normalized() if fwd.length() > 0.1 else Vector3(0.0, 0.0, 1.0)

	var chosen_cmd: int = 0
	var turn_str: String = "Continue straight toward %s (%.0fm)" % [destination_name, rem]

	# Step A: Check if we are CURRENTLY executing a turn along the route (LATCH nav_cmd all the way through the 90° arc!)
	var active_turn: Dictionary = {}
	var active_dist: float = 0.0
	for t in nav_turns:
		var tc: int = int(t["cmd"])
		if tc == 0:
			continue
		var pidx: int = int(t.get("poly_idx", 0))
		var tpos: Vector3 = t["pos"]
		var out_d: Vector3 = t.get("out_dir", fwd)
		var dist_to_inter: float = Vector2(car_pos.x, car_pos.z).distance_to(Vector2(tpos.x, tpos.z))
		var aligned_out: float = fwd.dot(out_d)

		# Mid-turn latch: within the Bezier arc window (poly_idx-2 .. poly_idx+11) AND still turning onto out_dir!
		if _route_i >= pidx - 2 and _route_i <= pidx + 11 and (aligned_out < 0.91 or dist_to_inter < 14.5):
			active_turn = t
			active_dist = dist_to_inter
			break

	# Step B: Otherwise find the NEXT upcoming turn ahead along the polyline (_route_i <= poly_idx)
	if active_turn.is_empty():
		for t in nav_turns:
			var pidx: int = int(t.get("poly_idx", 0))
			if pidx < _route_i:
				continue
			# Compute exact arc distance along nav_route_pts from _route_i to pidx
			var arc_d: float = 0.0
			var end_k: int = mini(pidx, nav_route_pts.size() - 1)
			for k in range(_route_i, end_k):
				arc_d += nav_route_pts[k].distance_to(nav_route_pts[k + 1])
			var tc: int = int(t["cmd"])
			if tc != 0:
				active_turn = t
				active_dist = arc_d
				break
			elif active_turn.is_empty():
				active_turn = t
				active_dist = arc_d

	next_turn_dist_m = 60.0
	if not active_turn.is_empty():
		var tc: int = int(active_turn["cmd"])
		var sname: String = str(active_turn["street_name"])
		if tc != 0:
			next_turn_dist_m = clampf(active_dist, 0.0, 60.0)
		# Latch Left/Right command from 38m BEFORE intersection all the way THROUGH the turn!
		# Extra 10m lead gives FSD room to merge toward the closest turn lane & slow to ~16 km/h smoothly.
		if tc != 0 and active_dist <= 38.0:
			chosen_cmd = tc
		if tc < 0:
			turn_str = "← Turn Left onto %s (%.0fm)" % [sname, active_dist] if active_dist > 12.0 else "← TURNING LEFT onto %s" % sname
		elif tc > 0:
			turn_str = "→ Turn Right onto %s (%.0fm)" % [sname, active_dist] if active_dist > 12.0 else "→ TURNING RIGHT onto %s" % sname
		else:
			turn_str = "↑ Continue onto %s (%.0fm)" % [sname, active_dist]

	# Step C: Geometric safeguard — ONLY trigger if the A* route ITSELF bends >= 36 deg ahead
	# (never fire a false turn command just because the car is laterally offset on a straight multi-lane street!)
	if chosen_cmd == 0 and nav_route_pts.size() >= 4:
		var i_near: int = clampi(_route_i, 0, nav_route_pts.size() - 2)
		var d_near: Vector3 = nav_route_pts[i_near + 1] - nav_route_pts[i_near]
		d_near.y = 0.0
		if d_near.length() > 0.2:
			d_near = d_near.normalized()
			var acc_s: float = 0.0
			var far_idx: int = i_near + 1
			while far_idx < nav_route_pts.size() - 1 and acc_s < 22.0:
				acc_s += nav_route_pts[far_idx].distance_to(nav_route_pts[far_idx + 1])
				far_idx += 1
			var d_far: Vector3 = nav_route_pts[far_idx] - nav_route_pts[maxi(i_near + 1, far_idx - 1)]
			d_far.y = 0.0
			if d_far.length() > 0.2:
				d_far = d_far.normalized()
				var cross_y: float = d_near.x * d_far.z - d_near.z * d_far.x
				var dot_v: float = clampf(d_near.dot(d_far), -1.0, 1.0)
				var bend_deg: float = rad_to_deg(acos(dot_v))
				if bend_deg >= 36.0:
					chosen_cmd = 1 if cross_y > 0.0 else -1
					turn_str = ("→ Turn Right along route toward %s" if chosen_cmd > 0 else "← Turn Left along route toward %s") % destination_name

	# Step D: Pre-turn / mid-block lane-change guidance (fires Left/Right blinker BEFORE changing lanes!)
	active_lane_change_dir = 0
	for lc in nav_lane_changes:
		var ps: int = int(lc.get("poly_start", 0))
		var pe: int = int(lc.get("poly_end", 0))
		if _route_i >= ps - 5 and _route_i <= pe + 1:
			active_lane_change_dir = int(lc.get("dir", 0))
			if chosen_cmd == 0:
				var side_lbl: String = "Right" if active_lane_change_dir > 0 else "Left"
				turn_str = "⇄ Merging %s into turn lane • %s" % [side_lbl, turn_str]
			break

	# Close frontal blockage check (for Autonomous Reverse trigger!)
	front_close_blocked = false
	front_close_block_side = 0.0
	if _ray_nose != null and _ray_nose.is_colliding():
		var nd: float = car.global_position.distance_to(_ray_nose.get_collision_point()) - 2.38
		if nd < 3.4:
			front_close_blocked = true
	if not front_close_blocked and last_obstacle_dist_m < 3.4 and last_obstacle_type == "vehicle":
		front_close_blocked = true

	next_nav_cmd = forced_nav_cmd if (forced_nav_cmd in [-1, 0, 1]) else chosen_cmd
	next_turn_text = turn_str


func is_going_wrong_way() -> bool:
	## True when ego heading opposes the legal A* route direction (>110 deg) OR crosses left of a two-way centerline.
	if car == null or nav_route_pts.size() < 2:
		return false
	var fwd: Vector3 = car.global_transform.basis.z
	fwd.y = 0.0
	if fwd.length() < 0.1:
		return false
	fwd = fwd.normalized()
	var ri: int = clampi(_route_i, 0, nav_route_pts.size() - 2)
	var seg: Vector3 = nav_route_pts[ri + 1] - nav_route_pts[ri]
	seg.y = 0.0
	if seg.length() > 0.1 and fwd.dot(seg.normalized()) < -0.35:
		return true
	# Two-way double-yellow centerline crossing check: signed lateral offset relative to street center
	if is_current_road_twoway and graph != null and graph.loaded and not nav_edge_ids.is_empty():
		var p2 := Vector2(car.global_position.x, car.global_position.z)
		var best_d2: float = 1e18
		var best_signed_lat: float = 0.0
		var best_tw: bool = false
		for eid in nav_edge_ids:
			var ed_c: Dictionary = graph.edges[int(eid)]
			var pts_c: Array[Vector3] = ed_c["pts"]
			for k in range(pts_c.size() - 1):
				var a := Vector2(pts_c[k].x, pts_c[k].z)
				var b := Vector2(pts_c[k + 1].x, pts_c[k + 1].z)
				var ab: Vector2 = b - a
				var l2: float = ab.length_squared()
				if l2 < 1e-4:
					continue
				var t: float = clampf((p2 - a).dot(ab) / l2, 0.0, 1.0)
				var proj: Vector2 = a + ab * t
				var d2: float = p2.distance_squared_to(proj)
				if d2 < best_d2:
					best_d2 = d2
					best_tw = (int(ed_c["oneway"]) == 0)
					# Align street tangent with car's legal route direction
					var d_vec: Vector2 = ab / sqrt(l2)
					if d_vec.dot(Vector2(seg.x, seg.z).normalized()) < 0.0:
						d_vec = -d_vec
					# Right-hand perpendicular in Godot XZ (+right = (-dz, dx))
					var r_vec := Vector2(-d_vec.y, d_vec.x)
					best_signed_lat = (p2 - proj).dot(r_vec)
		if best_tw and best_signed_lat < -0.65:
			return true
	return false


func compute_lane_error_m() -> float:
	if car == null:
		return 0.0
	_advance_route_index()
	if nav_route_pts.size() < 2:
		return 0.0
	var pos := Vector2(car.global_position.x, car.global_position.z)
	var i0: int = maxi(0, _route_i - 2)
	var i1: int = mini(nav_route_pts.size() - 2, _route_i + 2)
	var best_d: float = 1e9
	for i in range(i0, i1 + 1):
		var a := Vector2(nav_route_pts[i].x, nav_route_pts[i].z)
		var b := Vector2(nav_route_pts[i + 1].x, nav_route_pts[i + 1].z)
		var ab: Vector2 = b - a
		var len2: float = ab.length_squared()
		var proj: Vector2 = a
		if len2 > 1e-5:
			proj = a + ab * clampf((pos - a).dot(ab) / len2, 0.0, 1.0)
		best_d = minf(best_d, pos.distance_to(proj))
	return best_d


func sample_ego_waypoints() -> Array[Vector2]:
	var out: Array[Vector2] = []
	if car == null or nav_route_pts.size() < 2:
		for dist in WAYPOINT_DISTS:
			out.append(Vector2(0.0, dist))
		return out

	_advance_route_index()
	var inv_xf: Transform3D = car.global_transform.affine_inverse()

	var cum_pts: Array[Vector3] = [nav_route_pts[_route_i]]
	var cum_s: Array[float] = [0.0]
	var total_s: float = 0.0
	for i in range(_route_i + 1, nav_route_pts.size()):
		total_s += cum_pts[-1].distance_to(nav_route_pts[i])
		cum_pts.append(nav_route_pts[i])
		cum_s.append(total_s)
		if total_s > 36.0:
			break

	for target_s in WAYPOINT_DISTS:
		var world_pt: Vector3 = cum_pts[-1]
		if target_s <= total_s:
			for k in range(1, cum_s.size()):
				if cum_s[k] >= target_s:
					var denom: float = maxf(cum_s[k] - cum_s[k - 1], 1e-4)
					var frac: float = (target_s - cum_s[k - 1]) / denom
					world_pt = cum_pts[k - 1].lerp(cum_pts[k], frac)
					break
		var local_pt: Vector3 = inv_xf * world_pt
		out.append(Vector2(-local_pt.x, maxf(0.5, local_pt.z)))
	return out


func _should_stop_for_signal_smooth() -> bool:
	if world_ref == null or car == null:
		return false
	var fwd: Vector3 = car.global_transform.basis.z
	fwd.y = 0.0
	if fwd.length() < 0.1:
		return false
	fwd = fwd.normalized()
	if world_ref.has_method("should_stop_for_light"):
		return world_ref.should_stop_for_light(car.global_position, fwd)
	return false


func _distance_along_route_to_point(pt: Vector3, max_corridor_m: float, lateral_thresh_m: float) -> float:
	if nav_route_pts.size() < 2 or car == null:
		return 99.0
	var pt2 := Vector2(pt.x, pt.z)
	var car2 := Vector2(car.global_position.x, car.global_position.z)
	var cum_s: float = 0.0
	var start_idx: int = maxi(0, _route_i)
	var prev_p := Vector2(nav_route_pts[start_idx].x, nav_route_pts[start_idx].z)
	for i in range(start_idx + 1, nav_route_pts.size()):
		var cur_p := Vector2(nav_route_pts[i].x, nav_route_pts[i].z)
		var seg: Vector2 = cur_p - prev_p
		var seg_len: float = seg.length()
		if seg_len > 1e-4:
			var t: float = clampf((pt2 - prev_p).dot(seg) / (seg_len * seg_len), 0.0, 1.0)
			var proj: Vector2 = prev_p + seg * t
			if pt2.distance_to(proj) <= lateral_thresh_m:
				var arc_d: float = cum_s + t * seg_len - 2.35
				if arc_d >= -0.5:
					return maxf(0.0, arc_d)
		cum_s += seg_len
		prev_p = cur_p
		if cum_s > max_corridor_m:
			break
	var d_car: float = car2.distance_to(pt2) - 2.35
	if d_car < 2.2:
		var fwd_v: Vector3 = car.global_transform.basis.z
		fwd_v.y = 0.0
		if fwd_v.length() > 0.1 and (pt - car.global_position).dot(fwd_v.normalized()) > 0.3:
			return maxf(0.0, d_car)
	return 99.0


func _scan_volumetric_hazards() -> Dictionary:
	var ray_dist: float = 99.0
	for r in _rays_fwd:
		if r.is_colliding():
			var hit_pt: Vector3 = r.get_collision_point()
			var dist: float = car.global_position.distance_to(hit_pt) - 2.35
			ray_dist = minf(ray_dist, maxf(0.0, dist))

	var ped_dist: float = 99.0
	var veh_dist: float = 99.0
	var inv_xf: Transform3D = car.global_transform.affine_inverse()

	if world_ref != null:
		var walkers: Array = []
		if world_ref.has_method("get_pedestrians"):
			walkers.append_array(world_ref.get_pedestrians())
		for w in walkers:
			if not is_instance_valid(w) or w.is_flying:
				continue
			if not w.is_near_roadway_or_crossing():
				continue
			var p_now: Vector3 = w.global_position
			if p_now.distance_squared_to(car.global_position) > (32.0 * 32.0):
				continue
			var p_vel: Vector3 = w.current_velocity if w.get("current_velocity") != null else Vector3.ZERO
			var p_fut: Vector3 = p_now + p_vel * 1.4
			for probe in [p_now, p_fut]:
				var loc: Vector3 = inv_xf * probe
				var fwd: float = loc.z - 2.35
				var lat: float = absf(loc.x)
				if fwd >= -0.3 and fwd <= 24.0 and lat <= 2.35:
					ped_dist = minf(ped_dist, maxf(0.0, fwd))
				var route_d: float = _distance_along_route_to_point(probe, 24.0, 2.40)
				if route_d < ped_dist:
					ped_dist = route_d

		if world_ref.has_method("get_traffic_cars"):
			for tc in world_ref.get_traffic_cars():
				if not is_instance_valid(tc):
					continue
				var loc_c: Vector3 = inv_xf * tc.global_position
				var half_l: float = float(tc.vehicle_length) * 0.5
				var fwd_c: float = loc_c.z - 2.35 - half_l
				var lat_c: float = absf(loc_c.x)
				if fwd_c >= -0.5 and fwd_c <= 26.0 and lat_c <= 2.15:
					veh_dist = minf(veh_dist, maxf(0.0, fwd_c))
				else:
					var route_c: float = _distance_along_route_to_point(tc.global_position, 20.0, 2.25) - half_l
					if route_c >= -0.3 and route_c < veh_dist:
						veh_dist = maxf(0.0, route_c)

	var min_dist: float = minf(ray_dist, minf(ped_dist, veh_dist))
	var obs_type: String = "none"
	if ped_dist <= 24.0 and ped_dist <= min_dist + 2.5:
		obs_type = "pedestrian"
	elif veh_dist <= 24.0 and veh_dist <= ray_dist + 1.5:
		obs_type = "vehicle"
	elif ray_dist <= 24.0:
		obs_type = "cone"

	return {
		"ped_dist": ped_dist,
		"veh_dist": veh_dist,
		"ray_dist": ray_dist,
		"min_dist": min_dist,
		"obs_type": obs_type,
		"ped_ahead": ped_dist < 22.0,
	}


func step_expert(delta: float, apply_dagger_noise: bool = false) -> Dictionary:
	var lane_err: float = compute_lane_error_m()
	# Auto-reroute if drifted far off planned A* route OR arrived at destination!
	if nav_route_pts.size() < 2 or lane_err > 18.0:
		_recompute_route_from_car()
		lane_err = compute_lane_error_m()

	_update_navigation_guidance()
	if remaining_dist_m < 18.0 and nav_route_pts.size() >= 2:
		arrived_count += 1
		print("[ManhattanNav] Arrived at %s! Picking next Midtown destination..." % destination_name)
		_pick_next_landmark_destination()
		lane_err = compute_lane_error_m()

	last_lane_error_m = lane_err

	var wps: Array[Vector2] = sample_ego_waypoints()
	last_waypoints_ego = wps

	var fwd_speed: float = maxf(0.0, float(car.get("forward_speed_mps")))
	var max_steer_rad: float = float(car.get("max_steer_rad"))

	# 1. Precision Lane-Centered Pure Pursuit
	var curve_lat: float = absf(wps[3].x)
	var lookahead_m: float = clampf(4.6 + 0.30 * fwd_speed, 4.6, 8.8) if curve_lat > 1.8 else clampf(4.8 + 0.34 * fwd_speed, 4.8, 10.2)
	var target_wp: Vector2 = wps[1]
	for wp in wps:
		if wp.length() >= lookahead_m:
			target_wp = wp
			break
	var ld2: float = maxf(target_wp.length_squared(), 1.0)
	var kappa: float = (2.0 * target_wp.x) / ld2
	var near_lat: float = wps[0].x
	var wheel_rad: float = atan(WHEELBASE_M * kappa) + clampf(near_lat * 0.055, -0.09, 0.09)
	var clean_steer: float = clampf(wheel_rad / max_steer_rad, -1.0, 1.0)

	# 2. Target speed from curvature, traffic lights, and volumetric pedestrian/vehicle corridor
	var haz_scan: Dictionary = _scan_volumetric_hazards()
	var ped_dist: float = float(haz_scan["ped_dist"])
	var obs_dist: float = float(haz_scan["min_dist"])
	var obs_type: String = str(haz_scan["obs_type"])
	var ped_ahead: bool = bool(haz_scan["ped_ahead"])

	last_pedestrian_ahead = ped_ahead
	last_pedestrian_dist_m = ped_dist
	last_obstacle_dist_m = obs_dist

	var red_stop: bool = _should_stop_for_signal_smooth()
	last_red_light = red_stop
	last_obstacle_type = "red_light" if (red_stop and not ped_ahead) else obs_type

	var target_mps: float = 11.2 # ~40 km/h NYC Midtown cruise
	if curve_lat > 2.0 or absf(wps[2].x) > 1.4:
		target_mps = minf(target_mps, 5.6) # ~20 km/h crisp Manhattan cornering

	if red_stop:
		target_mps = 0.0

	if ped_dist < 22.0:
		if ped_dist < 6.8:
			target_mps = 0.0
		else:
			target_mps = minf(target_mps, 10.5 * ((ped_dist - 6.8) / (22.0 - 6.8)))

	if obs_dist < 24.0:
		if obs_dist < 6.5:
			target_mps = 0.0
		else:
			target_mps = minf(target_mps, 11.0 * ((obs_dist - 6.5) / (24.0 - 6.5)))

	# Stuck watchdog (never teleports during legitimate red-light or pedestrian yield!)
	if fwd_speed < 0.55:
		_total_stopped_timer += delta
		if not red_stop and not ped_ahead:
			_stuck_timer += delta
			if _stuck_timer > 4.0:
				needs_unstuck_teleport = true
				_stuck_timer = 0.0
				_total_stopped_timer = 0.0
		if _total_stopped_timer > 18.0:
			needs_unstuck_teleport = true
			_stuck_timer = 0.0
			_total_stopped_timer = 0.0
	else:
		_stuck_timer = maxf(0.0, _stuck_timer - delta * 2.5)
		_total_stopped_timer = maxf(0.0, _total_stopped_timer - delta * 3.0)

	var hazard: bool = red_stop or ped_ahead or (obs_dist < 16.5)
	last_hazard = hazard
	last_target_speed_mps = target_mps

	# 3. Silky Continuous EV Speed Controller (road-drag feedforward + proportional, ZERO bang-bang!)
	var err_v: float = target_mps - fwd_speed
	var clean_thr: float = 0.0
	var clean_brk: float = 0.0
	if target_mps <= 0.20:
		if fwd_speed < 0.8:
			clean_brk = 0.55
		else:
			clean_brk = clampf(0.22 + fwd_speed * 0.09, 0.22, 0.90)
	else:
		var ff_thr: float = clampf(target_mps * 0.0135, 0.0, 0.18)
		var u_spd: float = ff_thr + err_v * 0.11
		if u_spd >= 0.0:
			clean_thr = clampf(u_spd, 0.0, 0.78)
		elif u_spd < -0.05:
			clean_brk = clampf((-u_spd - 0.05) * 0.60, 0.0, 0.85)

	# Classify current route segment one-way vs two-way using exact segment distance BEFORE perturbation logic!
	is_current_road_twoway = false
	if graph != null and graph.loaded and not nav_edge_ids.is_empty():
		var p2_tw := Vector2(car.global_position.x, car.global_position.z)
		var best_ed_d: float = 1e18
		for eid in nav_edge_ids:
			var ed_c: Dictionary = graph.edges[int(eid)]
			var pts_c: Array[Vector3] = ed_c["pts"]
			for k in range(pts_c.size() - 1):
				var a := Vector2(pts_c[k].x, pts_c[k].z)
				var b := Vector2(pts_c[k + 1].x, pts_c[k + 1].z)
				var ab: Vector2 = b - a
				var l2: float = ab.length_squared()
				var proj: Vector2 = a + ab * clampf((p2_tw - a).dot(ab) / maxf(l2, 1e-4), 0.0, 1.0)
				var dc: float = p2_tw.distance_squared_to(proj)
				if dc < best_ed_d:
					best_ed_d = dc
					is_current_road_twoway = (int(ed_c["oneway"]) == 0)

	# 4. Gentle, realistic DAgger lane-offset perturbation (NEVER violently yanks car sideways or crosses double-yellow!)
	var act_steer: float = clean_steer
	is_perturbing = false
	if apply_dagger_noise and dagger_noise_enabled and curve_lat < 1.0 and next_nav_cmd == 0 and lane_err < 0.30 and not red_stop and not ped_ahead and obs_dist > 16.0 and fwd_speed > 5.0:
		if _noise_timer > 0.0:
			_noise_timer -= delta
			act_steer = clampf(clean_steer + _noise_steer, -0.35, 0.35)
			is_perturbing = true
		else:
			_noise_cd -= delta
			if _noise_cd <= 0.0:
				_noise_cd = _rng.randf_range(7.0, 11.0)
				_noise_timer = _rng.randf_range(0.20, 0.32)
				# On two-way streets, NEVER drift left into oncoming traffic across the double-yellow line!
				var sign_dir: float = 1.0 if is_current_road_twoway else (-1.0 if _rng.randf() < 0.5 else 1.0)
				_noise_steer = sign_dir * _rng.randf_range(0.08, 0.14)

	# Ground-truth upcoming traffic signal state (0=green/none, 1=yellow, 2=red) for v3.0 vision training
	var tl_state: int = 0
	if world_ref != null and world_ref.has_method("get_upcoming_signal_state"):
		var f_tl: Vector3 = car.global_transform.basis.z
		f_tl.y = 0.0
		if f_tl.length() > 0.1:
			tl_state = int(world_ref.get_upcoming_signal_state(car.global_position, f_tl.normalized()))

	# Coarse ego-frame map lookahead points at ~10m (wps[3]) and ~25m (wps[6])
	var gps_10m: Vector2 = wps[3] if wps.size() > 3 else Vector2(0.0, 10.0)
	var gps_25m: Vector2 = wps[6] if wps.size() > 6 else Vector2(0.0, 25.0)

	return {
		"act_steer": act_steer,
		"act_throttle": clean_thr,
		"act_brake": clean_brk,
		"clean_steer": clean_steer,
		"clean_throttle": clean_thr,
		"clean_brake": clean_brk,
		"target_speed_mps": target_mps,
		"hazard": hazard,
		"red_light": red_stop,
		"traffic_light_state": tl_state,
		"pedestrian_ahead": ped_ahead,
		"pedestrian_dist_m": snappedf(ped_dist, 0.1),
		"obstacle_type": obs_type,
		"lane_idx": lane_idx,
		"nav_cmd": next_nav_cmd,
		"dist_to_turn_m": snappedf(next_turn_dist_m, 0.1),
		"lane_change_dir": active_lane_change_dir,
		"is_two_way": is_current_road_twoway,
		"gps_10m": [snappedf(gps_10m.x, 0.01), snappedf(gps_10m.y, 0.01)],
		"gps_25m": [snappedf(gps_25m.x, 0.01), snappedf(gps_25m.y, 0.01)],
		"waypoints_ego": wps,
		"lane_error_m": lane_err,
		"is_perturbing": is_perturbing,
	}
