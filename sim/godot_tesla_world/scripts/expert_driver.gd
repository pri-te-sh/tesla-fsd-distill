extends Node
class_name ExpertDriver

## Grid-aware Manhattan Expert Autopilot & DAgger Recovery Trajectory Generator.
##  - Navigates the infinite 100m Manhattan grid with smooth lane centering & Bezier 90° turns
##  - Obeys live NYC traffic signals, yields to traffic cars / buses / pedestrians / cones
##  - Changes lanes around double-parked vehicles when the adjacent lane is clear
##  - Computes exact 8-waypoint ego-frame recovery trajectories [(lat_right, fwd_z)] for FSD v2 training
##  - Supports DAgger perturbation injection during automated dataset collection

const BLOCK_SPAN: float = 100.0
const WHEELBASE_M: float = 2.89
const DIRS: Array[Vector3] = [
	Vector3(0.0, 0.0, 1.0),   # 0: North (+Z)
	Vector3(1.0, 0.0, 0.0),   # 1: East (+X)
	Vector3(0.0, 0.0, -1.0),  # 2: South (-Z)
	Vector3(-1.0, 0.0, 0.0),  # 3: West (-X)
]
const DIR_GRID_STEP: Array[Vector2i] = [
	Vector2i(0, 1),
	Vector2i(1, 0),
	Vector2i(0, -1),
	Vector2i(-1, 0),
]
# In Godot (+Z forward, +Y up), right_vec = (-d.z, 0, d.x); positive offset = right-hand lanes!
const LANE_OFFSETS: Array[float] = [2.2, 5.5]
const WAYPOINT_DISTS: Array[float] = [2.5, 5.0, 8.0, 11.5, 15.5, 20.0, 25.0, 30.0]

var car: VehicleBody3D = null
var world_ref: Node = null

var grid_idx: Vector2i = Vector2i(0, 0)
var dir_idx: int = 0
var lane_idx: int = 0
var next_nav_cmd: int = 0  # -1=left, 0=straight, +1=right
var forced_nav_cmd: int = 99  # 99 = auto-route, else -1/0/+1

var _route_pts: Array[Vector3] = []
var _route_i: int = 0
var _rng := RandomNumberGenerator.new()

# Raycast fan attached to the car for obstacle & lane-change perception
var _rays_fwd: Array[RayCast3D] = []
var _ray_left: RayCast3D = null
var _ray_right: RayCast3D = null
var _blocked_timer: float = 0.0
var _lane_change_cd: float = 0.0
var _stuck_timer: float = 0.0
var _total_stopped_timer: float = 0.0
var needs_unstuck_teleport: bool = false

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
var last_obstacle_dist_m: float = 99.0
var last_target_speed_mps: float = 0.0
var last_waypoints_ego: Array[Vector2] = []


func setup(tesla_car: VehicleBody3D, world: Node) -> void:
	car = tesla_car
	world_ref = world
	_rng.seed = 20261202
	_build_sensor_rays()
	sync_from_car()


func _build_sensor_rays() -> void:
	# 5-ray forward fan (mask=2: NPC vehicles, pedestrians, animals, cones)
	var specs: Array[Dictionary] = [
		{"pos": Vector3(0.0, 0.75, 2.35),  "target": Vector3(0.0, 0.0, 28.0)},
		{"pos": Vector3(0.75, 0.75, 2.30), "target": Vector3(0.45, 0.0, 26.0)},
		{"pos": Vector3(-0.75, 0.75, 2.30),"target": Vector3(-0.45, 0.0, 26.0)},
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

	_ray_left = RayCast3D.new()
	_ray_left.position = Vector3(1.05, 0.75, 0.4)
	_ray_left.target_position = Vector3(4.0, 0.0, 9.0)
	_ray_left.collision_mask = 2
	_ray_left.exclude_parent = true
	_ray_left.enabled = true
	car.add_child(_ray_left)

	_ray_right = RayCast3D.new()
	_ray_right.position = Vector3(-1.05, 0.75, 0.4)
	_ray_right.target_position = Vector3(-4.0, 0.0, 9.0)
	_ray_right.collision_mask = 2
	_ray_right.exclude_parent = true
	_ray_right.enabled = true
	car.add_child(_ray_right)


func _right_vec(d_idx: int) -> Vector3:
	var d: Vector3 = DIRS[d_idx]
	return Vector3(-d.z, 0.0, d.x)


func _grid_pos(idx: Vector2i) -> Vector3:
	return Vector3(float(idx.x) * BLOCK_SPAN, 0.0, float(idx.y) * BLOCK_SPAN)


func sync_from_car() -> void:
	## Snap the expert planner cleanly to whichever Manhattan avenue/street the car is currently on.
	if car == null:
		return
	var pos: Vector3 = car.global_position
	var fwd: Vector3 = car.global_transform.basis.z
	fwd.y = 0.0
	if fwd.length() < 0.05:
		fwd = Vector3(0.0, 0.0, 1.0)
	else:
		fwd = fwd.normalized()

	# Pick cardinal direction best aligned with car forward
	var best_d: int = 0
	var best_dot: float = -2.0
	for i in range(4):
		var dt: float = fwd.dot(DIRS[i])
		if dt > best_dot:
			best_dot = dt
			best_d = i
	dir_idx = best_d

	var d: Vector3 = DIRS[dir_idx]
	var r: Vector3 = _right_vec(dir_idx)

	# Nearest road line perpendicular to travel, and next intersection ahead
	var cur_gx: int = int(round(pos.x / BLOCK_SPAN))
	var cur_gz: int = int(round(pos.z / BLOCK_SPAN))
	if dir_idx == 0:
		grid_idx = Vector2i(cur_gx, int(floor((pos.z + 12.0) / BLOCK_SPAN)) + 1)
	elif dir_idx == 2:
		grid_idx = Vector2i(cur_gx, int(ceil((pos.z - 12.0) / BLOCK_SPAN)) - 1)
	elif dir_idx == 1:
		grid_idx = Vector2i(int(floor((pos.x + 12.0) / BLOCK_SPAN)) + 1, cur_gz)
	else:
		grid_idx = Vector2i(int(ceil((pos.x - 12.0) / BLOCK_SPAN)) - 1, cur_gz)

	# Pick closest right-hand lane
	var road_origin: Vector3 = _grid_pos(grid_idx)
	var lat_right: float = (pos - road_origin).dot(r)
	lane_idx = 0 if absf(lat_right - LANE_OFFSETS[0]) <= absf(lat_right - LANE_OFFSETS[1]) else 1

	_choose_next_nav_cmd()
	_rebuild_route_from_current_segment()


func _choose_next_nav_cmd() -> void:
	if forced_nav_cmd in [-1, 0, 1]:
		next_nav_cmd = forced_nav_cmd
		return
	var pick: float = _rng.randf()
	if pick < 0.44:
		next_nav_cmd = 0       # Straight
	elif pick < 0.72:
		next_nav_cmd = 1       # Right turn
	else:
		next_nav_cmd = -1      # Left turn


func _rebuild_route_from_current_segment() -> void:
	## Build a continuous polyline covering: current segment -> intersection maneuver -> next block!
	var d_in: Vector3 = DIRS[dir_idx]
	var r_in: Vector3 = _right_vec(dir_idx)
	var inter_pos: Vector3 = _grid_pos(grid_idx)

	var p_pre_start: Vector3 = inter_pos - d_in * 88.0 + r_in * LANE_OFFSETS[lane_idx]
	var p_stop: Vector3 = inter_pos - d_in * 10.5 + r_in * LANE_OFFSETS[lane_idx]

	var chosen_dir: int = dir_idx
	if next_nav_cmd == 1:
		chosen_dir = (dir_idx + 3) % 4
	elif next_nav_cmd == -1:
		chosen_dir = (dir_idx + 1) % 4

	var d_out: Vector3 = DIRS[chosen_dir]
	var r_out: Vector3 = _right_vec(chosen_dir)
	var p_exit: Vector3 = inter_pos + d_out * 11.0 + r_out * LANE_OFFSETS[lane_idx]
	var next_grid: Vector2i = grid_idx + DIR_GRID_STEP[chosen_dir]
	var p_next_stop: Vector3 = _grid_pos(next_grid) - d_out * 10.5 + r_out * LANE_OFFSETS[lane_idx]

	_route_pts.clear()
	# Dense points along incoming straight (every ~4m) so lookahead sampling is super accurate
	for s in range(0, 20):
		var t: float = float(s) / 19.0
		_route_pts.append(p_pre_start.lerp(p_stop, t))

	if chosen_dir == dir_idx:
		for s in range(1, 6):
			_route_pts.append(p_stop.lerp(p_exit, float(s) / 5.0))
	else:
		var ctrl: Vector3 = inter_pos + r_in * (LANE_OFFSETS[lane_idx] * 0.42) + r_out * (LANE_OFFSETS[lane_idx] * 0.42)
		for s in range(1, 9):
			var t: float = float(s) / 8.0
			var omt: float = 1.0 - t
			_route_pts.append((omt * omt) * p_stop + (2.0 * omt * t) * ctrl + (t * t) * p_exit)

	for s in range(1, 20):
		_route_pts.append(p_exit.lerp(p_next_stop, float(s) / 19.0))

	_advance_route_index()


func _advance_route_index() -> void:
	if car == null or _route_pts.is_empty():
		return
	var pos: Vector3 = car.global_position
	pos.y = 0.0
	var best_i: int = 0
	var best_d2: float = 1e12
	for i in range(_route_pts.size()):
		var p: Vector3 = _route_pts[i]
		p.y = 0.0
		var d2: float = pos.distance_squared_to(p)
		if d2 < best_d2:
			best_d2 = d2
			best_i = i
	_route_i = best_i


func _check_intersection_advance() -> void:
	## Once we clear the current intersection onto the outgoing block, advance grid_idx & plan ahead!
	var inter_pos: Vector3 = _grid_pos(grid_idx)
	var chosen_dir: int = dir_idx
	if next_nav_cmd == 1:
		chosen_dir = (dir_idx + 3) % 4
	elif next_nav_cmd == -1:
		chosen_dir = (dir_idx + 1) % 4
	var d_out: Vector3 = DIRS[chosen_dir]
	var progress_past: float = (car.global_position - inter_pos).dot(d_out)
	if progress_past > 14.0:
		dir_idx = chosen_dir
		grid_idx = grid_idx + DIR_GRID_STEP[chosen_dir]
		_choose_next_nav_cmd()
		_rebuild_route_from_current_segment()


func _should_stop_for_signal_smooth() -> bool:
	if world_ref == null:
		return false
	var d: Vector3 = DIRS[dir_idx]
	var ns_moving: bool = absf(d.z) > absf(d.x)
	var st: float = float(world_ref.get("signal_timer"))
	var is_green: bool = (st < 10.5) if ns_moving else (st >= 14.0 and st < 24.5)
	if is_green:
		return false
	var inter_pos: Vector3 = _grid_pos(grid_idx)
	var to_inter: Vector3 = inter_pos - car.global_position
	to_inter.y = 0.0
	var fwd_dist: float = to_inter.dot(d)
	var lat_dist: float = absf(to_inter.dot(_right_vec(dir_idx)))
	return fwd_dist > 10.0 and fwd_dist < 22.0 and lat_dist < 8.0


func _min_forward_obstacle_dist() -> float:
	var min_d: float = 99.0
	for r in _rays_fwd:
		if r.is_colliding():
			var hit_pt: Vector3 = r.get_collision_point()
			var dist: float = car.global_position.distance_to(hit_pt) - 2.35
			min_d = minf(min_d, maxf(0.0, dist))
	return min_d


func _try_lane_change(force_ignore_cd: bool = false) -> bool:
	if _lane_change_cd > 0.0 and not force_ignore_cd:
		return false
	# Allow lane changes anywhere along the block outside the immediate intersection box
	var inter_pos: Vector3 = _grid_pos(grid_idx)
	var fwd_dist: float = (inter_pos - car.global_position).dot(DIRS[dir_idx])
	if fwd_dist < 14.0 or fwd_dist > 86.0:
		return false

	var new_lane: int = 1 - lane_idx
	var moving_left: bool = new_lane < lane_idx
	var side_ray: RayCast3D = _ray_left if moving_left else _ray_right
	if side_ray != null and side_ray.is_colliding():
		return false

	lane_idx = new_lane
	_lane_change_cd = 5.0
	_rebuild_route_from_current_segment()
	return true


func compute_fresh_spawn_transform() -> Transform3D:
	## Pick a clean mid-block Manhattan right-hand lane spawn for unstuck recovery during collection.
	var gx: int = _rng.randi_range(-2, 2)
	var gz: int = _rng.randi_range(-2, 2)
	var d_i: int = _rng.randi_range(0, 3)
	var l_i: int = _rng.randi_range(0, 1)
	var d: Vector3 = DIRS[d_i]
	var r: Vector3 = _right_vec(d_i)
	var inter_pos: Vector3 = _grid_pos(Vector2i(gx, gz))
	var spawn_pos: Vector3 = inter_pos - d * _rng.randf_range(44.0, 62.0) + r * LANE_OFFSETS[l_i]
	spawn_pos.y = 0.45
	var yaw: float = atan2(d.x, d.z)
	return Transform3D(Basis(Vector3.UP, yaw), spawn_pos)


func compute_lane_error_m() -> float:
	## Compute exact perpendicular lateral distance from the expert Manhattan lane polyline.
	if car == null:
		return 0.0
	_advance_route_index()
	if _route_pts.size() < 2:
		return 0.0
	var pos := Vector2(car.global_position.x, car.global_position.z)
	var i0: int = maxi(0, _route_i - 1)
	var i1: int = mini(_route_pts.size() - 2, _route_i + 1)
	var best_d: float = 1e9
	for i in range(i0, i1 + 1):
		var a := Vector2(_route_pts[i].x, _route_pts[i].z)
		var b := Vector2(_route_pts[i + 1].x, _route_pts[i + 1].z)
		var ab: Vector2 = b - a
		var len2: float = ab.length_squared()
		var proj: Vector2 = a
		if len2 > 1e-5:
			var t: float = clampf((pos - a).dot(ab) / len2, 0.0, 1.0)
			proj = a + ab * t
		best_d = minf(best_d, pos.distance_to(proj))
	return best_d


func sample_ego_waypoints() -> Array[Vector2]:
	## Sample 8 future ego-frame waypoints (x = lat_right, y = fwd_z) along the expert route!
	var out: Array[Vector2] = []
	if car == null or _route_pts.is_empty():
		for dist in WAYPOINT_DISTS:
			out.append(Vector2(0.0, dist))
		return out

	_advance_route_index()
	var inv_xf: Transform3D = car.global_transform.affine_inverse()

	# Walk forward along _route_pts from _route_i accumulating arc length
	var cum_pts: Array[Vector3] = []
	var cum_s: Array[float] = []
	var start_pt: Vector3 = _route_pts[_route_i]
	cum_pts.append(start_pt)
	cum_s.append(0.0)
	var total_s: float = 0.0
	for i in range(_route_i + 1, _route_pts.size()):
		var seg_len: float = cum_pts[-1].distance_to(_route_pts[i])
		total_s += seg_len
		cum_pts.append(_route_pts[i])
		cum_s.append(total_s)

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
		# Ego convention: lat_right = -local_x (positive right), fwd_z = +local_z (positive ahead)
		out.append(Vector2(-local_pt.x, maxf(0.5, local_pt.z)))

	return out


func step_expert(delta: float, apply_dagger_noise: bool = false) -> Dictionary:
	## Compute smooth Pure Pursuit + Speed PID expert controls & clean ground-truth training targets.
	if _lane_change_cd > 0.0:
		_lane_change_cd -= delta

	# If car drifted wildly off-route (e.g., collision or manual drive), re-sync cleanly
	var lane_err: float = compute_lane_error_m()
	if lane_err > 12.0:
		sync_from_car()
		lane_err = compute_lane_error_m()
	_check_intersection_advance()
	last_lane_error_m = lane_err

	var wps: Array[Vector2] = sample_ego_waypoints()
	last_waypoints_ego = wps

	var fwd_speed: float = maxf(0.0, float(car.get("forward_speed_mps")))
	var max_steer_rad: float = float(car.get("max_steer_rad"))

	# 1. Pure Pursuit steering on clean recovery trajectory
	var lookahead_m: float = clampf(5.5 + 0.42 * fwd_speed, 5.5, 13.5)
	var target_wp: Vector2 = wps[1]
	for wp in wps:
		if wp.length() >= lookahead_m:
			target_wp = wp
			break
	var ld2: float = maxf(target_wp.length_squared(), 1.0)
	var kappa: float = (2.0 * target_wp.x) / ld2
	var wheel_rad: float = atan(WHEELBASE_M * kappa)
	var clean_steer: float = clampf(wheel_rad / max_steer_rad, -1.0, 1.0)

	# 2. Target speed from geometry (curves), traffic signals, and forward obstacles
	var obs_dist: float = _min_forward_obstacle_dist()
	last_obstacle_dist_m = obs_dist
	var red_stop: bool = _should_stop_for_signal_smooth()
	last_red_light = red_stop

	# Detect upcoming intersection turn slowdown
	var inter_dist: float = (_grid_pos(grid_idx) - car.global_position).dot(DIRS[dir_idx])
	var approaching_turn: bool = (next_nav_cmd != 0) and (inter_dist < 28.0 and inter_dist > -14.0)
	var curve_lat: float = absf(wps[3].x)

	var target_mps: float = 12.2 # ~44 km/h NYC cruise
	if approaching_turn or curve_lat > 2.4:
		target_mps = minf(target_mps, 6.4) # ~23 km/h smooth cornering

	if red_stop:
		var stop_gap: float = maxf(0.0, inter_dist - 11.2)
		target_mps = minf(target_mps, clampf(stop_gap * 0.85, 0.0, 10.0))
		if stop_gap < 1.8:
			target_mps = 0.0

	if obs_dist < 24.0:
		if obs_dist < 6.8:
			target_mps = 0.0
		else:
			var ramp: float = (obs_dist - 6.8) / (24.0 - 6.8)
			target_mps = minf(target_mps, 11.5 * ramp)

	# Smart overtake around double-parked trucks/buses/cones when not at a red light
	if obs_dist < 14.5 and not red_stop:
		_blocked_timer += delta
		if _blocked_timer > 0.65:
			if _try_lane_change():
				_blocked_timer = 0.0
	else:
		_blocked_timer = maxf(0.0, _blocked_timer - delta * 2.0)

	# Stuck-vehicle watchdog (e.g. wedged behind an un-overtakable double-parked truck, bus, or curb)
	if fwd_speed < 0.55:
		_total_stopped_timer += delta
		if not red_stop:
			_stuck_timer += delta
			if _stuck_timer > 3.2:
				needs_unstuck_teleport = true
				_stuck_timer = 0.0
				_total_stopped_timer = 0.0
			elif _stuck_timer > 1.2 and obs_dist < 13.5:
				if _try_lane_change(true):
					_stuck_timer = 0.0
		if _total_stopped_timer > 15.0:
			needs_unstuck_teleport = true
			_stuck_timer = 0.0
			_total_stopped_timer = 0.0
	else:
		_stuck_timer = maxf(0.0, _stuck_timer - delta * 2.5)
		_total_stopped_timer = maxf(0.0, _total_stopped_timer - delta * 3.0)

	var hazard: bool = red_stop or (obs_dist < 15.5)
	last_hazard = hazard
	last_target_speed_mps = target_mps

	# 3. Smooth Speed PID -> mutually exclusive throttle / brake (no low-speed deadzone!)
	var err_v: float = target_mps - fwd_speed
	var clean_thr: float = 0.0
	var clean_brk: float = 0.0
	if target_mps <= 0.15:
		if fwd_speed < 0.8:
			clean_brk = 0.55
		else:
			clean_brk = clampf(0.25 + fwd_speed * 0.12, 0.25, 0.95)
	elif err_v < -0.55:
		clean_brk = clampf((-err_v) * 0.24, 0.14, 0.95)
	elif err_v > 0.10 and target_mps > 0.45:
		clean_thr = clampf(0.20 + err_v * 0.14, 0.20, 0.85)

	# 4. Optional DAgger perturbation (applied ONLY to actuator, NEVER to recorded ground truth!)
	var act_steer: float = clean_steer
	is_perturbing = false
	if apply_dagger_noise and dagger_noise_enabled and not approaching_turn and obs_dist > 14.0 and fwd_speed > 3.5:
		if _noise_timer > 0.0:
			_noise_timer -= delta
			act_steer = clampf(clean_steer + _noise_steer, -0.75, 0.75)
			is_perturbing = true
		else:
			_noise_cd -= delta
			if _noise_cd <= 0.0:
				_noise_cd = _rng.randf_range(2.2, 4.0)
				_noise_timer = _rng.randf_range(0.32, 0.55)
				var sign_dir: float = -1.0 if _rng.randf() < 0.5 else 1.0
				_noise_steer = sign_dir * _rng.randf_range(0.24, 0.48)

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
		"nav_cmd": next_nav_cmd,
		"waypoints_ego": wps,
		"lane_error_m": lane_err,
		"is_perturbing": is_perturbing,
	}
