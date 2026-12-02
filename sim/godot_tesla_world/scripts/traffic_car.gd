extends Node3D
class_name TrafficCar

## Infinite-grid Manhattan NPC vehicle with entity-pool recycling & LOD:
##  - Navigates any integer NYC intersection (gx, gz) -> (gx*100, gz*100) seamlessly!
##  - Curved Bezier turns, turn signals, brake lights, 4-way hazard double-parking,
##    MTA bus curb stops, NYPD red/blue flashing lightbars, and assertive cab overtaking.
##  - Supports instant zero-allocation recycling (`recycle_to`) when outside the player's active bubble!

const BLOCK_SPAN: float = 100.0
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
const LANE_OFFSETS: Array[float] = [2.2, 5.6]

var model_path: String = "res://assets/models/vehicles/car6.gltf"
var vehicle_length: float = 4.8
var vehicle_width: float = 2.0
var vehicle_height: float = 1.6
var base_cruise_speed: float = 11.5
var aggression: float = 0.45
var is_bus: bool = false
var is_taxi: bool = false
var is_police: bool = false
var is_delivery: bool = false
var world_ref: Node = null

# Infinite Manhattan intersection state
var grid_idx: Vector2i = Vector2i(0, 0)
var dir_idx: int = 0
var lane_idx: int = 0
var current_speed: float = 7.0
var _path_pts: Array[Vector3] = []
var _path_i: int = 0
var _turn_signal: int = 0
var _lane_change_cd: float = 0.0
var _curb_stop_timer: float = 0.0
var _curb_stop_cd: float = 14.0
var _rng := RandomNumberGenerator.new()

var _ray_front: RayCast3D = null
var _ray_left: RayCast3D = null
var _ray_right: RayCast3D = null
var _brake_mat: StandardMaterial3D = null
var _blink_left_mat: StandardMaterial3D = null
var _blink_right_mat: StandardMaterial3D = null
var _siren_red_mat: StandardMaterial3D = null
var _siren_blue_mat: StandardMaterial3D = null


func _ready() -> void:
	_rng.seed = int(hash(name)) + 1337
	_curb_stop_cd = _rng.randf_range(6.0, 24.0)
	_build_visual()
	_build_sensors()
	_plan_initial_segment()


func _right_vec(d_idx: int) -> Vector3:
	var d: Vector3 = DIRS[d_idx]
	return Vector3(-d.z, 0.0, d.x)


func _grid_pos(idx: Vector2i) -> Vector3:
	return Vector3(float(idx.x) * BLOCK_SPAN, 0.0, float(idx.y) * BLOCK_SPAN)


func recycle_to(start_world_pos: Vector3, next_inter: Vector2i, new_dir: int, new_lane: int) -> void:
	## Zero-allocation entity pool recycle into an active streamed chunk ahead of the player!
	global_position = start_world_pos
	reset_physics_interpolation()
	grid_idx = next_inter
	dir_idx = new_dir
	lane_idx = new_lane
	current_speed = base_cruise_speed * 0.75
	_turn_signal = 0
	_curb_stop_timer = 0.0
	_curb_stop_cd = _rng.randf_range(8.0, 26.0)
	_lane_change_cd = 2.0
	_plan_initial_segment()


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
	var bmesh := BoxMesh.new()
	bmesh.size = Vector3(0.28, 0.11, 0.07)
	var smesh := BoxMesh.new()
	smesh.size = Vector3(0.15, 0.12, 0.09)

	for sx in [-hw * 0.82, hw * 0.82]:
		var bl := MeshInstance3D.new()
		bl.mesh = bmesh
		bl.material_override = _brake_mat
		bl.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		bl.position = Vector3(sx, hy, -hz)
		add_child(bl)

	for z_end in [-hz, hz]:
		var tl := MeshInstance3D.new()
		tl.mesh = smesh
		tl.material_override = _blink_left_mat
		tl.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		tl.position = Vector3(hw, hy, z_end)
		add_child(tl)

		var tr := MeshInstance3D.new()
		tr.mesh = smesh
		tr.material_override = _blink_right_mat
		tr.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		tr.position = Vector3(-hw, hy, z_end)
		add_child(tr)

	if is_police:
		_siren_red_mat = _make_light_mat(Color(0.85, 0.05, 0.05), Color(1.0, 0.08, 0.08), 8.0)
		_siren_blue_mat = _make_light_mat(Color(0.06, 0.25, 0.95), Color(0.12, 0.42, 1.0), 8.0)
		var lbar := BoxMesh.new()
		lbar.size = Vector3(0.42, 0.11, 0.22)
		var lr := MeshInstance3D.new()
		lr.mesh = lbar
		lr.material_override = _siren_red_mat
		lr.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		lr.position = Vector3(0.28, vehicle_height + 0.05, 0.05)
		add_child(lr)
		var lb := MeshInstance3D.new()
		lb.mesh = lbar
		lb.material_override = _siren_blue_mat
		lb.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		lb.position = Vector3(-0.28, vehicle_height + 0.05, 0.05)
		add_child(lb)


func _disable_shadows_recursive(node: Node) -> void:
	if node is GeometryInstance3D:
		(node as GeometryInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	for child in node.get_children():
		_disable_shadows_recursive(child)


func _make_light_mat(base: Color, emit: Color, energy: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = base
	m.roughness = 0.2
	m.emission_enabled = true
	m.emission = emit
	m.emission_energy_multiplier = energy
	return m


func _build_sensors() -> void:
	_ray_front = RayCast3D.new()
	_ray_front.position = Vector3(0.0, 0.85, vehicle_length * 0.5 + 0.3)
	_ray_front.target_position = Vector3(0.0, 0.0, 17.0)
	_ray_front.collision_mask = 1 | 2
	_ray_front.enabled = true
	add_child(_ray_front)

	_ray_left = RayCast3D.new()
	_ray_left.position = Vector3(vehicle_width * 0.55, 0.85, 0.5)
	_ray_left.target_position = Vector3(3.6, 0.0, 8.5)
	_ray_left.collision_mask = 1 | 2
	_ray_left.enabled = true
	add_child(_ray_left)

	_ray_right = RayCast3D.new()
	_ray_right.position = Vector3(-vehicle_width * 0.55, 0.85, 0.5)
	_ray_right.target_position = Vector3(-3.6, 0.0, 8.5)
	_ray_right.collision_mask = 1 | 2
	_ray_right.enabled = true
	add_child(_ray_right)


func _plan_initial_segment() -> void:
	var d: Vector3 = DIRS[dir_idx]
	var r: Vector3 = _right_vec(dir_idx)
	var target_inter: Vector3 = _grid_pos(grid_idx)
	var stop_pt: Vector3 = target_inter - d * 11.0 + r * LANE_OFFSETS[lane_idx]
	_path_pts = [stop_pt]
	_path_i = 0
	rotation.y = atan2(d.x, d.z)


func _choose_next_intersection_maneuver() -> void:
	var straight_dir: int = dir_idx
	var right_dir: int = (dir_idx + 3) % 4
	var left_dir: int = (dir_idx + 1) % 4

	var pick: float = _rng.randf()
	var chosen_dir: int = straight_dir
	if pick > 0.78:
		chosen_dir = left_dir
	elif pick > 0.54:
		chosen_dir = right_dir

	var cur_inter: Vector3 = _grid_pos(grid_idx)
	var d_in: Vector3 = DIRS[dir_idx]
	var r_in: Vector3 = _right_vec(dir_idx)
	var d_out: Vector3 = DIRS[chosen_dir]
	var r_out: Vector3 = _right_vec(chosen_dir)

	var p_start: Vector3 = cur_inter - d_in * 10.0 + r_in * LANE_OFFSETS[lane_idx]
	var p_end: Vector3 = cur_inter + d_out * 10.5 + r_out * LANE_OFFSETS[lane_idx]
	var next_grid: Vector2i = grid_idx + DIR_GRID_STEP[chosen_dir]
	var p_next_stop: Vector3 = _grid_pos(next_grid) - d_out * 11.0 + r_out * LANE_OFFSETS[lane_idx]

	_path_pts.clear()
	if chosen_dir == dir_idx:
		_turn_signal = 0
		_path_pts.append(p_end)
		_path_pts.append(p_next_stop)
	else:
		_turn_signal = 1 if chosen_dir == right_dir else -1
		var ctrl: Vector3 = cur_inter + r_in * (LANE_OFFSETS[lane_idx] * 0.45) + r_out * (LANE_OFFSETS[lane_idx] * 0.45)
		for step in range(1, 6):
			var t: float = float(step) / 5.0
			var omt: float = 1.0 - t
			var pt: Vector3 = (omt * omt) * p_start + (2.0 * omt * t) * ctrl + (t * t) * p_end
			_path_pts.append(pt)
		_path_pts.append(p_next_stop)

	dir_idx = chosen_dir
	grid_idx = next_grid
	_path_i = 0


func _try_lane_change() -> void:
	if is_bus or _lane_change_cd > 0.0 or _path_pts.size() != 1:
		return
	var new_lane: int = 1 - lane_idx
	var moving_left: bool = new_lane < lane_idx
	var side_ray: RayCast3D = _ray_left if moving_left else _ray_right
	if side_ray != null and side_ray.is_colliding():
		return

	lane_idx = new_lane
	_lane_change_cd = 5.0
	_turn_signal = -1 if moving_left else 1
	var d: Vector3 = DIRS[dir_idx]
	var r: Vector3 = _right_vec(dir_idx)
	var cur_end: Vector3 = _grid_pos(grid_idx) - d * 11.0 + r * LANE_OFFSETS[lane_idx]
	var merge_pt: Vector3 = global_position + d * 14.0 + r * (LANE_OFFSETS[lane_idx] - LANE_OFFSETS[1 - lane_idx])
	_path_pts = [merge_pt, cur_end]
	_path_i = 0


func _maybe_trigger_nyc_curb_stop(delta: float, dist_to_inter: float) -> void:
	if _curb_stop_timer > 0.0:
		_curb_stop_timer -= delta
		if _curb_stop_timer <= 0.0:
			_turn_signal = 0
		return

	if _curb_stop_cd > 0.0:
		_curb_stop_cd -= delta
		return

	if lane_idx != 1 or dist_to_inter < 16.0 or dist_to_inter > 66.0:
		return

	var dp_rate: float = 0.22
	var bus_rate: float = 0.28
	if world_ref != null:
		dp_rate = float(world_ref.get("ai_double_park_rate"))
		bus_rate = float(world_ref.get("ai_bus_stop_rate"))

	if is_bus and _rng.randf() < bus_rate:
		_curb_stop_timer = _rng.randf_range(3.5, 5.5)
		_curb_stop_cd = _rng.randf_range(18.0, 32.0)
		_turn_signal = 2
	elif (is_taxi or is_delivery) and _rng.randf() < dp_rate:
		_curb_stop_timer = _rng.randf_range(4.0, 7.0)
		_curb_stop_cd = _rng.randf_range(20.0, 38.0)
		_turn_signal = 2
	else:
		_curb_stop_cd = 10.0


func _physics_process(delta: float) -> void:
	if _lane_change_cd > 0.0:
		_lane_change_cd -= delta

	if _path_i >= _path_pts.size():
		_choose_next_intersection_maneuver()
	if _path_pts.is_empty():
		return

	var target: Vector3 = _path_pts[_path_i]
	var to_target: Vector3 = target - global_position
	to_target.y = 0.0
	var dist_to_target: float = to_target.length()
	if dist_to_target < 2.2:
		_path_i += 1
		if _path_i >= _path_pts.size():
			_choose_next_intersection_maneuver()
		else:
			if _path_i == _path_pts.size() - 1 and _curb_stop_timer <= 0.0:
				_turn_signal = 0
		target = _path_pts[_path_i]
		to_target = target - global_position
		to_target.y = 0.0
		dist_to_target = to_target.length()

	var dir: Vector3 = to_target.normalized()
	var world_speed_mult: float = 1.0
	var world_aggr_boost: float = 0.0
	if world_ref != null:
		world_speed_mult = float(world_ref.get("ai_speed_mult"))
		world_aggr_boost = float(world_ref.get("ai_aggression_boost"))
		var pcar: Node3D = world_ref.get("player_car")
		if pcar != null and is_instance_valid(pcar):
			visible = global_position.distance_squared_to(pcar.global_position) < (135.0 * 135.0)

	_maybe_trigger_nyc_curb_stop(delta, dist_to_target)

	var eff_aggr: float = clampf(aggression + world_aggr_boost, 0.0, 1.0)
	var desired_speed: float = base_cruise_speed * world_speed_mult
	if _curb_stop_timer > 0.0:
		desired_speed = 0.0
	elif _path_pts.size() > 2 and _path_i < _path_pts.size() - 1:
		desired_speed = minf(desired_speed, 6.8)

	if _ray_front != null and _ray_front.is_colliding():
		var hit_dist: float = global_position.distance_to(_ray_front.get_collision_point()) - vehicle_length * 0.5
		var stop_gap: float = lerpf(5.8, 3.4, eff_aggr)
		if hit_dist < stop_gap:
			desired_speed = 0.0
			if eff_aggr > 0.40:
				_try_lane_change()
		elif hit_dist < 14.5:
			desired_speed = minf(desired_speed, base_cruise_speed * ((hit_dist - stop_gap) / (14.5 - stop_gap)))
			if hit_dist < 11.5 and eff_aggr > 0.30:
				_try_lane_change()

	if desired_speed > 0.0 and world_ref != null and world_ref.has_method("should_stop_for_light"):
		if world_ref.should_stop_for_light(global_position, dir):
			desired_speed = 0.0

	var braking: bool = desired_speed < current_speed - 0.35
	var accel_rate: float = 10.5 if braking else (4.2 + eff_aggr * 1.8)
	current_speed = move_toward(current_speed, desired_speed, accel_rate * delta)

	if _brake_mat != null:
		_brake_mat.emission_energy_multiplier = 8.0 if (braking or current_speed < 0.4) else 1.2
	var t_ms: int = Time.get_ticks_msec()
	var blink_on: bool = (int(t_ms / 340) % 2) == 0
	if _blink_left_mat != null:
		_blink_left_mat.emission_energy_multiplier = 8.0 if ((_turn_signal < 0 or _turn_signal == 2) and blink_on) else 0.0
	if _blink_right_mat != null:
		_blink_right_mat.emission_energy_multiplier = 8.0 if ((_turn_signal > 0 or _turn_signal == 2) and blink_on) else 0.0
	if is_police and _siren_red_mat != null and _siren_blue_mat != null:
		var strobe: bool = (int(t_ms / 180) % 2) == 0
		_siren_red_mat.emission_energy_multiplier = 10.0 if strobe else 0.4
		_siren_blue_mat.emission_energy_multiplier = 0.4 if strobe else 10.0

	if current_speed > 0.05:
		var target_yaw: float = atan2(dir.x, dir.z)
		rotation.y = lerp_angle(rotation.y, target_yaw, clampf(delta * 5.2, 0.0, 1.0))
		var forward := Vector3(sin(rotation.y), 0.0, cos(rotation.y))
		global_position += forward * current_speed * delta
