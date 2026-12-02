extends Node3D
class_name NPCWalker

## Infinite-grid NYC pedestrian & animal with spatial LOD & entity-pool recycling:
##  - Roams any integer Manhattan corner (gx, gz) -> (gx*100, gz*100) seamlessly!
##  - Supports zero-allocation `recycle_to_corner` / `recycle_to_loop` when outside player's bubble
##  - Automatic distance LOD: pauses skeletal AnimationPlayer & skips raycasts beyond 95m!

const BLOCK_SPAN: float = 100.0
const SIDEWALK_OFF: float = 9.4

var model_path: String = ""
var model_scale: float = 1.0
var model_yaw_offset_deg: float = 0.0
var model_y_offset: float = 0.0
var preferred_anim: String = "Walk"
var anim_speed: float = 1.0
var walk_speed: float = 1.55
var is_flying: bool = false
var is_animal: bool = false
var city_roamer: bool = false
var world_ref: Node = null

var waypoints: Array[Vector3] = []
var current_wp: int = 0

var corner_grid: Vector2i = Vector2i(0, 0)
var corner_sign: Vector2i = Vector2i(1, 1)
var _target_pos: Vector3 = Vector3.ZERO
var _pause_timer: float = 0.0
var _is_jaywalking: bool = false
var _rng := RandomNumberGenerator.new()

var add_collider: bool = true
var collider_radius: float = 0.35
var collider_height: float = 1.7
var _ray_front: RayCast3D = null
var _anim_player: AnimationPlayer = null
var _anim_name: String = ""


func _ready() -> void:
	_rng.seed = int(hash(name)) + 909
	_load_model()
	if add_collider and not is_flying:
		var sb := StaticBody3D.new()
		sb.collision_layer = 2
		sb.collision_mask = 1
		var cs := CollisionShape3D.new()
		var cap := CapsuleShape3D.new()
		cap.radius = collider_radius
		cap.height = collider_height
		cs.shape = cap
		cs.position = Vector3(0.0, collider_height * 0.5, 0.0)
		sb.add_child(cs)
		add_child(sb)

		_ray_front = RayCast3D.new()
		_ray_front.position = Vector3(0.0, 0.80, 0.4)
		_ray_front.target_position = Vector3(0.0, 0.0, 3.6)
		_ray_front.collision_mask = 1 | 2
		_ray_front.enabled = true
		add_child(_ray_front)

	if city_roamer:
		global_position = _corner_world_pos(corner_grid, corner_sign)
		_pick_next_city_destination()
	elif waypoints.size() > 0:
		global_position = waypoints[0]
		_target_pos = waypoints[mini(1, waypoints.size() - 1)]


func recycle_to_corner(g: Vector2i, s: Vector2i) -> void:
	city_roamer = true
	corner_grid = g
	corner_sign = s
	_pause_timer = 0.0
	_is_jaywalking = false
	global_position = _corner_world_pos(g, s)
	reset_physics_interpolation()
	_pick_next_city_destination()


func recycle_to_loop(new_wps: Array[Vector3]) -> void:
	city_roamer = false
	waypoints = new_wps
	current_wp = 1 % max(1, waypoints.size())
	if not waypoints.is_empty():
		global_position = waypoints[0]
		_target_pos = waypoints[current_wp]


func _corner_world_pos(g: Vector2i, s: Vector2i) -> Vector3:
	return Vector3(
		float(g.x) * BLOCK_SPAN + float(s.x) * SIDEWALK_OFF,
		0.08,
		float(g.y) * BLOCK_SPAN + float(s.y) * SIDEWALK_OFF
	)


func _pick_next_city_destination() -> void:
	var roll: float = _rng.randf()
	var jaywalk_prob: float = 0.18
	if world_ref != null:
		jaywalk_prob = float(world_ref.get("ai_jaywalk_prob"))

	_is_jaywalking = false
	if roll < 0.40:
		corner_sign.x = -corner_sign.x
		_target_pos = _corner_world_pos(corner_grid, corner_sign)
	elif roll < 0.80:
		corner_sign.y = -corner_sign.y
		_target_pos = _corner_world_pos(corner_grid, corner_sign)
	else:
		# Walk infinitely along Manhattan avenues & streets!
		var step: Vector2i = Vector2i(corner_sign.x, 0) if _rng.randf() < 0.5 else Vector2i(0, corner_sign.y)
		corner_grid += step
		if step.x != 0:
			corner_sign.x = -corner_sign.x
			if _rng.randf() < jaywalk_prob:
				corner_sign.y = -corner_sign.y
				_is_jaywalking = true
		else:
			corner_sign.y = -corner_sign.y
			if _rng.randf() < jaywalk_prob:
				corner_sign.x = -corner_sign.x
				_is_jaywalking = true
		_target_pos = _corner_world_pos(corner_grid, corner_sign)


func _load_model() -> void:
	if model_path.is_empty():
		return
	var packed: PackedScene = load(model_path)
	if packed == null:
		return
	var inst: Node3D = packed.instantiate()
	inst.scale = Vector3.ONE * model_scale
	inst.rotation_degrees.y = model_yaw_offset_deg
	inst.position.y = model_y_offset
	_disable_shadows_recursive(inst)
	add_child(inst)

	_anim_player = _find_anim_player(inst)
	if _anim_player != null:
		var anim_list: PackedStringArray = _anim_player.get_animation_list()
		var chosen: String = ""
		for candidate in [preferred_anim, "Walk", "walk", "Run", "run", "storkFly_B_", "horse_A_", "Anim_0"]:
			if anim_list.has(candidate):
				chosen = candidate
				break
		if chosen.is_empty() and anim_list.size() > 0:
			chosen = anim_list[0]
		if not chosen.is_empty():
			_anim_name = chosen
			var anim: Animation = _anim_player.get_animation(chosen)
			if anim != null:
				anim.loop_mode = Animation.LOOP_LINEAR
			_anim_player.speed_scale = anim_speed
			_anim_player.play(chosen)


func _disable_shadows_recursive(node: Node) -> void:
	if node is GeometryInstance3D:
		(node as GeometryInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	for child in node.get_children():
		_disable_shadows_recursive(child)


func _find_anim_player(node: Node) -> AnimationPlayer:
	if node is AnimationPlayer:
		return node
	for child in node.get_children():
		var found := _find_anim_player(child)
		if found != null:
			return found
	return null


func _physics_process(delta: float) -> void:
	if walk_speed <= 0.01:
		return

	# Spatial LOD: freeze far-away skeletal animation & raycasts (> 95m) to save CPU!
	var dist_ego: float = 999.0
	if world_ref != null:
		var pcar: Node3D = world_ref.get("player_car")
		if pcar != null and is_instance_valid(pcar):
			dist_ego = global_position.distance_to(pcar.global_position)

	var in_lod_range: bool = dist_ego < 82.0 or is_flying
	visible = in_lod_range
	if _anim_player != null and not _anim_name.is_empty():
		if in_lod_range and not _anim_player.is_playing():
			_anim_player.play(_anim_name)
		elif not in_lod_range and _anim_player.is_playing():
			_anim_player.pause()

	if _ray_front != null:
		_ray_front.enabled = in_lod_range

	if _pause_timer > 0.0:
		_pause_timer -= delta
		return

	if in_lod_range and _ray_front != null and _ray_front.is_colliding():
		return

	if not city_roamer:
		if waypoints.size() < 2:
			return
		_target_pos = waypoints[current_wp]

	var to_target: Vector3 = _target_pos - global_position
	if not is_flying:
		to_target.y = 0.0

	if to_target.length() < 0.85:
		if city_roamer:
			_pause_timer = _rng.randf_range(0.15, 2.0)
			_pick_next_city_destination()
		else:
			current_wp = (current_wp + 1) % waypoints.size()
		return

	var ai_ped_mult: float = 1.0
	if world_ref != null and not is_animal and not is_flying:
		ai_ped_mult = float(world_ref.get("ai_ped_speed_mult"))
	var hustle: float = 1.55 if (not is_flying and dist_ego < 11.0) else 1.0

	var eff_speed: float = walk_speed * ai_ped_mult * hustle * (1.28 if _is_jaywalking else 1.0)
	if _anim_player != null and in_lod_range:
		_anim_player.speed_scale = clampf(anim_speed * hustle * (1.2 if _is_jaywalking else 1.0), 0.8, 2.2)

	var dir: Vector3 = to_target.normalized()
	var target_yaw: float = atan2(dir.x, dir.z)
	rotation.y = lerp_angle(rotation.y, target_yaw, clampf(delta * 5.8, 0.0, 1.0))
	global_position += dir * eff_speed * delta
