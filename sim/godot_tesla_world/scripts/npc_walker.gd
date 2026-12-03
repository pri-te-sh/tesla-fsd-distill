extends Node3D
class_name NPCWalker

## Intelligent Midtown Manhattan Pedestrian Behavioral Brain:
##  - 4 clean states: WALK_SIDEWALK (strolling block-to-block off-road), WAIT_AT_CURB (1.85m up on sidewalk!),
##    CROSS_ZEBRA (brisk crossing along exact painted zebra stripes when WALK is white & traffic is clear),
##    and IDLE_SIDEWALK (brief natural corner pause).
##  - NEVER stands in the roadway, NEVER freezes mid-lane, looks both ways before stepping off the curb,
##    and maintains natural personal-space separation from other pedestrians!

enum PedState { WALK_SIDEWALK, WAIT_AT_CURB, CROSS_ZEBRA, IDLE_SIDEWALK }

var model_path: String = ""
var model_scale: float = 1.0
var model_yaw_offset_deg: float = 0.0
var model_y_offset: float = 0.0
var preferred_anim: String = "Walk"
var anim_speed: float = 1.0
var walk_speed: float = 1.55
var is_flying: bool = false
var is_animal: bool = false
var city_roamer: bool = true
var world_ref: Node = null
var graph_ref: ManhattanGraph = null

var inter_node_id: int = 0
var cur_edge_idx: int = -1
var cur_side_sign: float = 1.0  # -1.0 = left curb, +1.0 = right curb of cur_edge leaving inter_node_id
var state: int = PedState.IDLE_SIDEWALK

var _target_pos: Vector3 = Vector3.ZERO
var _cw_center: Vector3 = Vector3.ZERO
var _cw_is_avenue: bool = false
var _next_node_after_walk: int = 0
var _pause_timer: float = 0.0
var _wait_timer: float = 0.0
var current_velocity: Vector3 = Vector3.ZERO
var _rng := RandomNumberGenerator.new()

var add_collider: bool = true
var collider_radius: float = 0.34
var collider_height: float = 1.7
var _anim_player: AnimationPlayer = null
var _walk_anim: String = ""
var _run_anim: String = ""
var _idle_anim: String = ""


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

	recycle_to_intersection(inter_node_id)


func recycle_to_intersection(nid: int) -> void:
	inter_node_id = nid
	current_velocity = Vector3.ZERO
	_wait_timer = 0.0
	if graph_ref == null or not graph_ref.loaded or nid < 0 or nid >= graph_ref.nodes.size():
		return

	# Pick a real street arm leaving `nid` and spawn strictly 1.85m UP ON THE SIDEWALK CURB!
	var valid_arms: Array[Dictionary] = []
	for nb in graph_ref.adj[nid]:
		var cw: Dictionary = graph_ref.get_edge_crosswalk_curbs(int(nb["edge_idx"]), nid)
		if not cw.is_empty():
			valid_arms.append(cw)
	if valid_arms.is_empty():
		return

	var chosen: Dictionary = valid_arms[_rng.randi() % valid_arms.size()]
	cur_edge_idx = int(chosen["edge_idx"])
	cur_side_sign = -1.0 if _rng.randf() < 0.5 else 1.0
	var curb_pos: Vector3 = chosen["left_curb"] if cur_side_sign < 0.0 else chosen["right_curb"]
	# Slight natural sidewalk offset so pedestrians at the same corner don't stack on 1 point
	curb_pos += chosen["out_dir"] * _rng.randf_range(-0.6, 0.9)
	curb_pos.y = 0.04
	global_position = curb_pos
	reset_physics_interpolation()

	_pause_timer = _rng.randf_range(0.1, 1.0)
	state = PedState.IDLE_SIDEWALK
	_choose_next_action()


func is_in_roadway() -> bool:
	if is_flying or graph_ref == null or not graph_ref.loaded:
		return false
	if state == PedState.CROSS_ZEBRA:
		return graph_ref.is_point_on_roadway(global_position, 0.25)
	return graph_ref.is_point_on_roadway(global_position, -0.05)


func is_near_roadway_or_crossing() -> bool:
	if is_flying:
		return false
	return state == PedState.CROSS_ZEBRA or is_in_roadway()


func _choose_next_action() -> void:
	## Natural Midtown pedestrian decision: 58% stroll down a Manhattan sidewalk block, 42% cross at zebra crosswalk!
	if graph_ref == null or not graph_ref.loaded:
		return
	var roll: float = _rng.randf()

	# Option A: Walk naturally along the sidewalk to the next Manhattan intersection!
	if roll < 0.58 and cur_edge_idx >= 0:
		var sw: Dictionary = graph_ref.get_sidewalk_segment(cur_edge_idx, inter_node_id, cur_side_sign)
		if not sw.is_empty():
			_target_pos = sw["end"]
			_next_node_after_walk = int(sw["to_node_id"])
			state = PedState.WALK_SIDEWALK
			return

	# Option B: Prepare to cross the painted zebra crosswalk at the current intersection!
	var arms: Array[Dictionary] = []
	for nb in graph_ref.adj[inter_node_id]:
		var cw: Dictionary = graph_ref.get_edge_crosswalk_curbs(int(nb["edge_idx"]), inter_node_id)
		if not cw.is_empty():
			arms.append(cw)
	if arms.is_empty():
		state = PedState.IDLE_SIDEWALK
		_pause_timer = 1.0
		return

	# Prefer the crosswalk right next to our current sidewalk corner so we NEVER cut diagonally through asphalt!
	var best_cw: Dictionary = arms[0]
	var best_d: float = 1e9
	var best_side: float = 1.0
	for cw in arms:
		var dl: float = global_position.distance_to(cw["left_curb"])
		var dr: float = global_position.distance_to(cw["right_curb"])
		if dl < best_d:
			best_d = dl; best_cw = cw; best_side = -1.0
		if dr < best_d:
			best_d = dr; best_cw = cw; best_side = 1.0

	cur_edge_idx = int(best_cw["edge_idx"])
	cur_side_sign = -best_side  # Destination side after crossing!
	_cw_center = best_cw["cw_center"]
	_cw_is_avenue = bool(best_cw["is_avenue"])
	_target_pos = best_cw["right_curb"] if best_side < 0.0 else best_cw["left_curb"]
	_wait_timer = 0.0
	state = PedState.WAIT_AT_CURB


func _has_walk_signal() -> bool:
	if world_ref == null:
		return true
	# Crossing an AVENUE -> WALK is white when crosstown streets have GREEN (avenues have RED!)
	# Crossing a CROSSTOWN STREET -> WALK is white when avenues have GREEN (streets have RED!)
	if _cw_is_avenue:
		return world_ref.can_pedestrian_cross_ew()
	else:
		return world_ref.can_pedestrian_cross_ns()


func _is_crosswalk_safe_to_step_out() -> bool:
	## Look BOTH ways before stepping off the curb: never step into an approaching car!
	if world_ref == null:
		return true
	var pcar: Node3D = world_ref.get("player_car")
	if pcar != null and is_instance_valid(pcar):
		var to_cw: Vector3 = _cw_center - pcar.global_position
		to_cw.y = 0.0
		var d: float = to_cw.length()
		var spd: float = absf(float(pcar.get("forward_speed_mps")))
		if d < 22.0 and spd > 1.8:
			var pfwd: Vector3 = pcar.global_transform.basis.z
			pfwd.y = 0.0
			if pfwd.length() > 0.1 and to_cw.normalized().dot(pfwd.normalized()) > 0.45:
				return false
		if d < 6.5:
			return false

	if world_ref.has_method("get_traffic_cars"):
		for tc in world_ref.get_traffic_cars():
			if not is_instance_valid(tc):
				continue
			var to_cw: Vector3 = _cw_center - tc.global_position
			to_cw.y = 0.0
			var d: float = to_cw.length()
			if d < 20.0 and tc.current_speed > 1.6:
				var cfwd := Vector3(sin(tc.rotation.y), 0.0, cos(tc.rotation.y))
				if to_cw.normalized().dot(cfwd) > 0.45:
					return false
			if d < 6.0:
				return false
	return true


func _compute_crowd_separation() -> Vector3:
	if world_ref == null or not world_ref.has_method("get_pedestrians"):
		return Vector3.ZERO
	var push := Vector3.ZERO
	for other in world_ref.get_pedestrians():
		if other == self or not is_instance_valid(other):
			continue
		var diff: Vector3 = global_position - other.global_position
		diff.y = 0.0
		var d2: float = diff.length_squared()
		if d2 > 0.001 and d2 < 1.25:
			push += diff.normalized() * (1.12 - sqrt(d2))
	return push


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
		# Auto-detect exact Walk, Run, and Idle clips (supports Grab3D 'walk'/'run' & Quaternius rigs!)
		for a_name in anim_list:
			var low: String = a_name.to_lower()
			if _walk_anim.is_empty() and (a_name == preferred_anim or low.ends_with("|walk") or low == "walk"):
				_walk_anim = a_name
			if _run_anim.is_empty() and (low.ends_with("|run") or low == "run"):
				_run_anim = a_name
			if _idle_anim.is_empty() and (low.ends_with("|idle") or low == "idle"):
				_idle_anim = a_name
		if _walk_anim.is_empty():
			for a_name in anim_list:
				if "walk" in a_name.to_lower() or "run" in a_name.to_lower():
					_walk_anim = a_name
					break
		if _walk_anim.is_empty() and anim_list.size() > 0:
			_walk_anim = anim_list[0]
		for clip in [_walk_anim, _run_anim, _idle_anim]:
			if not clip.is_empty():
				var anim: Animation = _anim_player.get_animation(clip)
				if anim != null:
					anim.loop_mode = Animation.LOOP_LINEAR
		if not _idle_anim.is_empty():
			_anim_player.play(_idle_anim)
		elif not _walk_anim.is_empty():
			_anim_player.play(_walk_anim)
			_anim_player.seek(0.0, true)
			_anim_player.pause()


func _disable_shadows_recursive(node: Node) -> void:
	if node is GeometryInstance3D:
		(node as GeometryInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if node is MeshInstance3D:
		var mi: MeshInstance3D = node as MeshInstance3D
		if mi.mesh != null:
			var scount: int = mi.mesh.get_surface_count()
			# Subtle deterministic wardrobe & skin-tone variety across Midtown NYC commuters!
			var skin_palette: Array[Color] = [
				Color(0.92, 0.75, 0.63), Color(0.84, 0.64, 0.50), Color(0.71, 0.50, 0.36),
				Color(0.54, 0.36, 0.25), Color(0.36, 0.23, 0.16),
			]
			var outfit_palette: Array[Color] = [
				Color(0.14, 0.22, 0.38), Color(0.58, 0.14, 0.18), Color(0.16, 0.38, 0.28),
				Color(0.74, 0.54, 0.22), Color(0.24, 0.24, 0.28), Color(0.42, 0.20, 0.44),
				Color(0.84, 0.85, 0.88), Color(0.18, 0.42, 0.56), Color(0.64, 0.32, 0.18),
			]
			var chosen_skin: Color = skin_palette[int(hash(name)) % skin_palette.size()]
			var chosen_top: Color = outfit_palette[(int(hash(name)) / 3) % outfit_palette.size()]
			for s in range(scount):
				var orig: Material = mi.get_active_material(s)
				if orig is StandardMaterial3D:
					var dup: StandardMaterial3D = orig.duplicate() as StandardMaterial3D
					var mname: String = dup.resource_name.to_lower()
					# Fix alpha=0.0 from CC0 GLB export so characters are 100% solid opaque!
					dup.transparency = BaseMaterial3D.TRANSPARENCY_DISABLED
					dup.albedo_color.a = 1.0
					dup.roughness = maxf(dup.roughness, 0.55)
					# Only recolor untextured flat-shaded meshes; keep photorealistic Grab3D PBR textures intact!
					if dup.albedo_texture == null:
						if mname == "skin":
							dup.albedo_color = chosen_skin
						elif mname in ["shirt", "sweater", "jacket", "top", "dress", "coat", "main"] and _rng.randf() < 0.65:
							dup.albedo_color = chosen_top
					mi.set_surface_override_material(s, dup)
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


func _set_walking_anim(walking: bool, speed_mult: float = 1.0) -> void:
	if _anim_player == null:
		return
	if walking:
		var use_run: bool = speed_mult >= 1.48 and not _run_anim.is_empty()
		var clip: String = _run_anim if use_run else _walk_anim
		if not clip.is_empty():
			_anim_player.speed_scale = clampf(anim_speed * (speed_mult * 0.72 if use_run else speed_mult), 0.85, 2.0)
			if _anim_player.current_animation != clip or not _anim_player.is_playing():
				_anim_player.play(clip, 0.18)
	else:
		if not _idle_anim.is_empty():
			_anim_player.speed_scale = 1.0
			if _anim_player.current_animation != _idle_anim or not _anim_player.is_playing():
				_anim_player.play(_idle_anim, 0.22)
		elif _anim_player.is_playing():
			_anim_player.pause()


func _physics_process(delta: float) -> void:
	var dist_ego: float = 999.0
	if world_ref != null:
		var pcar: Node3D = world_ref.get("player_car")
		if pcar != null and is_instance_valid(pcar):
			dist_ego = global_position.distance_to(pcar.global_position)

	var in_lod: bool = dist_ego < 82.0
	visible = in_lod
	if not in_lod:
		_set_walking_anim(false)
		return

	if state == PedState.IDLE_SIDEWALK:
		current_velocity = Vector3.ZERO
		_set_walking_anim(false)
		_pause_timer -= delta
		if _pause_timer <= 0.0:
			_choose_next_action()
		return

	if state == PedState.WAIT_AT_CURB:
		current_velocity = Vector3.ZERO
		_set_walking_anim(false)
		# Face across the crosswalk while waiting politely on the sidewalk
		var look_d: Vector3 = _target_pos - global_position
		look_d.y = 0.0
		if look_d.length() > 0.1:
			rotation.y = lerp_angle(rotation.y, atan2(look_d.x, look_d.z), clampf(delta * 5.0, 0.0, 1.0))

		_wait_timer += delta
		if _has_walk_signal() and _is_crosswalk_safe_to_step_out():
			state = PedState.CROSS_ZEBRA
			return
		# If waiting too long and we'd rather just stroll down the sidewalk instead of standing forever:
		if _wait_timer > 13.0:
			_wait_timer = 0.0
			_choose_next_action()
		return

	# Active movement states: WALK_SIDEWALK or CROSS_ZEBRA!
	var to_target: Vector3 = _target_pos - global_position
	to_target.y = 0.0
	var dist_rem: float = to_target.length()
	if dist_rem < 0.70:
		current_velocity = Vector3.ZERO
		if state == PedState.WALK_SIDEWALK:
			inter_node_id = _next_node_after_walk
			# Flip cur_side_sign because walking along edge from u->v means our side relative to leaving v is opposite!
			cur_side_sign = -cur_side_sign
		state = PedState.IDLE_SIDEWALK
		_pause_timer = _rng.randf_range(0.35, 1.8)
		return

	var dir: Vector3 = to_target / dist_rem
	var speed_mult: float = 1.0
	if state == PedState.CROSS_ZEBRA:
		# Hustle briskly across the crosswalk — NEVER pause or block the lane!
		var urgent: bool = (not _has_walk_signal()) or (dist_ego < 15.0)
		speed_mult = 1.60 if urgent else 1.25
	else:
		# On sidewalk: blend subtle personal-space crowd separation
		var sep: Vector3 = _compute_crowd_separation()
		if sep.length() > 0.05:
			dir = (dir + sep * 0.45).normalized()

	var eff_speed: float = walk_speed * speed_mult
	_set_walking_anim(true, speed_mult)
	rotation.y = lerp_angle(rotation.y, atan2(dir.x, dir.z), clampf(delta * 7.0, 0.0, 1.0))
	current_velocity = dir * eff_speed
	global_position += current_velocity * delta
	global_position.y = 0.03
