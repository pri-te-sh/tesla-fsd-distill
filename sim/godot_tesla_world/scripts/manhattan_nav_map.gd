extends Control
class_name ManhattanNavMap

## Interactive Tesla-Style Midtown Manhattan GIS Vector Map:
##  - Renders all 2,832 real DoITT Manhattan building footprints (height-shaded!), 12 parks, 530 streets, 10 landmarks
##  - Compact live auto-centering minimap (bottom-left) OR Full-Screen Interactive Map ([M] key or click!)
##  - Click ANY street/intersection or landmark pin to set Destination -> live A* turn-by-turn routing!
##  - Shift+Click anywhere on the map to relocate Start point cleanly to that street!

signal destination_selected(node_id: int, label: String)
signal start_selected(node_id: int, label: String)
signal toggle_expand_requested()

var graph: ManhattanGraph = null
var car: Node3D = null
var expert: Node = null

var expanded: bool = false
var _map_center: Vector2 = Vector2(200.0, 50.0)  # World (x, z)
var _zoom_px_per_m: float = 0.42
var _dragging: bool = false
var _last_mouse := Vector2.ZERO
var _hover_world := Vector2.ZERO
var _hover_poi_name: String = ""

# Cached PackedVector2Arrays of building footprints in world (x, z) for super-fast 60 FPS canvas drawing
var _bldg_polys: Array[PackedVector2Array] = []
var _bldg_colors: Array[Color] = []
var _park_polys: Array[PackedVector2Array] = []


func setup(g: ManhattanGraph, tesla_car: Node3D, exp_node: Node) -> void:
	graph = g
	car = tesla_car
	expert = exp_node
	_cache_gis_polygons()
	set_expanded(false)


func _cache_gis_polygons() -> void:
	_bldg_polys.clear()
	_bldg_colors.clear()
	_park_polys.clear()
	if graph == null or not graph.loaded:
		return
	for b in graph.buildings:
		var ring: Array = b["p"]
		if ring.size() < 3:
			continue
		var pv := PackedVector2Array()
		for pt in ring:
			pv.append(Vector2(float(pt[0]), float(pt[1])))
		_bldg_polys.append(pv)
		var h: float = float(b["h"])
		var t: float = clampf((h - 15.0) / 240.0, 0.0, 1.0)
		var col := Color(0.11 + 0.14 * t, 0.15 + 0.17 * t, 0.22 + 0.24 * t, 0.92)
		if b.has("name"):
			col = Color(0.32, 0.56, 0.85, 0.96)
		_bldg_colors.append(col)

	for pk in graph.parks:
		var ring: Array = pk["p"]
		if ring.size() < 3:
			continue
		var pv := PackedVector2Array()
		for pt in ring:
			pv.append(Vector2(float(pt[0]), float(pt[1])))
		_park_polys.append(pv)


func set_expanded(is_exp: bool) -> void:
	expanded = is_exp
	if expanded:
		_map_center = Vector2(220.0, 100.0)
		_zoom_px_per_m = 0.30
	else:
		_zoom_px_per_m = 0.52
	queue_redraw()


func _world_to_screen(wx: float, wz: float) -> Vector2:
	# North (+Z) is UP (-screen_y); East (-X) is RIGHT (+screen_x); West (+X) is LEFT (-screen_x)!
	var half: Vector2 = size * 0.5
	var sx: float = half.x - (wx - _map_center.x) * _zoom_px_per_m
	var sy: float = half.y - (wz - _map_center.y) * _zoom_px_per_m
	return Vector2(sx, sy)


func _screen_to_world(sp: Vector2) -> Vector2:
	var half: Vector2 = size * 0.5
	var wx: float = _map_center.x - (sp.x - half.x) / maxf(_zoom_px_per_m, 0.02)
	var wz: float = _map_center.y - (sp.y - half.y) / maxf(_zoom_px_per_m, 0.02)
	return Vector2(wx, wz)


func _process(_delta: float) -> void:
	if not expanded and car != null and is_instance_valid(car):
		_map_center = _map_center.lerp(Vector2(car.global_position.x, car.global_position.z), 0.15)
	queue_redraw()


func _gui_input(event: InputEvent) -> void:
	if graph == null or not graph.loaded:
		return
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed and expanded:
			_zoom_px_per_m = clampf(_zoom_px_per_m * 1.15, 0.16, 2.2)
			accept_event()
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed and expanded:
			_zoom_px_per_m = clampf(_zoom_px_per_m / 1.15, 0.16, 2.2)
			accept_event()
		elif mb.button_index == MOUSE_BUTTON_RIGHT:
			_dragging = mb.pressed and expanded
			_last_mouse = mb.position
			accept_event()
		elif mb.button_index == MOUSE_BUTTON_LEFT and mb.pressed:
			if not expanded:
				# Clicking the compact minimap expands it!
				toggle_expand_requested.emit()
				accept_event()
				return
			var wpt: Vector2 = _screen_to_world(mb.position)
			var w3 := Vector3(wpt.x, 0.0, wpt.y)
			# Check if clicked near a named landmark POI first
			var best_nid: int = graph.find_nearest_node(w3)
			var label: String = _node_label(best_nid)
			for poi in graph.pois:
				var pscr: Vector2 = _world_to_screen(float(poi["x"]), float(poi["z"]))
				if pscr.distance_to(mb.position) < 18.0:
					best_nid = int(poi["node_id"])
					label = str(poi["name"])
					break
			if mb.shift_pressed:
				start_selected.emit(best_nid, label)
			else:
				destination_selected.emit(best_nid, label)
			accept_event()
	elif event is InputEventMouseMotion:
		var mm: InputEventMouseMotion = event
		if _dragging and expanded:
			var d: Vector2 = mm.position - _last_mouse
			_last_mouse = mm.position
			_map_center.x += d.x / maxf(_zoom_px_per_m, 0.02)
			_map_center.y += d.y / maxf(_zoom_px_per_m, 0.02)
			accept_event()
		elif expanded:
			_hover_world = _screen_to_world(mm.position)
			_hover_poi_name = ""
			for poi in graph.pois:
				if _world_to_screen(float(poi["x"]), float(poi["z"])).distance_to(mm.position) < 18.0:
					_hover_poi_name = str(poi["name"])
					break


func _node_label(nid: int) -> String:
	if graph == null or nid < 0 or nid >= graph.nodes.size():
		return "Manhattan"
	var sts: Array = graph.nodes[nid].get("streets", [])
	if sts.size() >= 2:
		return "%s & %s" % [sts[0], sts[1]]
	if sts.size() == 1:
		return str(sts[0])
	return "Intersection #%d" % nid


func _draw() -> void:
	# Sleek dark Tesla map canvas background
	draw_rect(Rect2(Vector2.ZERO, size), Color(0.04, 0.055, 0.085, 0.94), true)
	draw_rect(Rect2(Vector2.ZERO, size), Color(0.24, 0.42, 0.68, 0.70), false, 1.5)

	if graph == null or not graph.loaded:
		return

	var clip_rect := Rect2(Vector2(-40, -40), size + Vector2(80, 80))

	# 1. Real NYC Parks (Bryant Park, Central Park South, etc.)
	for pk in _park_polys:
		var sp := PackedVector2Array()
		var any_in: bool = false
		for v in pk:
			var s: Vector2 = _world_to_screen(v.x, v.y)
			sp.append(s)
			if clip_rect.has_point(s):
				any_in = true
		if any_in and sp.size() >= 3:
			draw_colored_polygon(sp, Color(0.11, 0.34, 0.20, 0.85))

	# 2. Real 2,832 Midtown Manhattan Buildings (height-shaded!)
	for bi in range(_bldg_polys.size()):
		var bpoly: PackedVector2Array = _bldg_polys[bi]
		var p0s: Vector2 = _world_to_screen(bpoly[0].x, bpoly[0].y)
		if not clip_rect.has_point(p0s):
			continue
		var sp := PackedVector2Array()
		for v in bpoly:
			sp.append(_world_to_screen(v.x, v.y))
		if sp.size() >= 3:
			draw_colored_polygon(sp, _bldg_colors[bi])

	# 3. Real CSCL Street Network
	var road_w: float = clampf(_zoom_px_per_m * 7.5, 1.2, 6.5)
	var road_col := Color(0.28, 0.34, 0.44, 0.90)
	for ed in graph.edges:
		var pts: Array[Vector3] = ed["pts"]
		var a: Vector2 = _world_to_screen(pts[0].x, pts[0].z)
		var b: Vector2 = _world_to_screen(pts[-1].x, pts[-1].z)
		if not clip_rect.has_point(a) and not clip_rect.has_point(b):
			continue
		var w_scale: float = 1.35 if bool(ed["is_avenue"]) else 0.95
		draw_line(a, b, road_col, road_w * w_scale, true)

	# 4. Active A* Navigation Route (Glowing Tesla Autopilot Electric Blue!)
	if expert != null and expert.get("nav_route_pts") != null:
		var rpts: Array = expert.get("nav_route_pts")
		if rpts.size() >= 2:
			var sp_route := PackedVector2Array()
			for rp in rpts:
				sp_route.append(_world_to_screen(rp.x, rp.z))
			draw_polyline(sp_route, Color(0.10, 0.56, 1.0, 0.38), clampf(road_w * 2.1, 5.0, 12.0), true)
			draw_polyline(sp_route, Color(0.22, 0.78, 1.0, 0.96), clampf(road_w * 1.15, 2.8, 6.0), true)

			# Start pin (green) & Destination pin (red)
			var dst_s: Vector2 = sp_route[-1]
			if clip_rect.has_point(dst_s):
				draw_circle(dst_s, 7.5, Color(1.0, 0.24, 0.24, 0.95))
				draw_circle(dst_s, 3.2, Color(1.0, 1.0, 1.0, 1.0))

	# 5. Landmark Pins & Labels
	var font: Font = ThemeDB.fallback_font
	for poi in graph.pois:
		var ps: Vector2 = _world_to_screen(float(poi["x"]), float(poi["z"]))
		if not clip_rect.has_point(ps):
			continue
		var is_dest: bool = (expert != null and str(expert.get("destination_name")) == str(poi["name"]))
		var pin_col := Color(1.0, 0.30, 0.26) if is_dest else Color(0.98, 0.80, 0.26)
		draw_circle(ps, 4.5 if expanded else 3.2, pin_col)
		if expanded or is_dest:
			draw_string(font, ps + Vector2(7.0, 4.0), str(poi["name"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11 if expanded else 10, Color(0.94, 0.97, 1.0))

	# 6. Live Tesla Ego Chevron (Glowing Cyan Arrow!)
	if car != null and is_instance_valid(car):
		var cs: Vector2 = _world_to_screen(car.global_position.x, car.global_position.z)
		var fwd: Vector3 = car.global_transform.basis.z
		# Screen heading: sx = -wx, sy = -wz
		var sdir := Vector2(-fwd.x, -fwd.z).normalized()
		var sright := Vector2(-sdir.y, sdir.x)
		var sz: float = 9.5 if expanded else 8.0
		var chevron := PackedVector2Array([
			cs + sdir * sz,
			cs - sdir * (sz * 0.65) + sright * (sz * 0.68),
			cs - sdir * (sz * 0.32),
			cs - sdir * (sz * 0.65) - sright * (sz * 0.68),
		])
		draw_circle(cs, sz * 1.45, Color(0.14, 0.76, 1.0, 0.22))
		draw_colored_polygon(chevron, Color(0.24, 0.92, 1.0, 1.0))

	# 7. Corner Header / Controls Hint
	var hdr: String = "MIDTOWN MANHATTAN NAV MAP  •  Click = Set Destination  •  Shift+Click = Teleport Start  •  Scroll = Zoom  •  [M] Close" if expanded else "MIDTOWN MANHATTAN  [M] Expand"
	draw_rect(Rect2(Vector2(0, 0), Vector2(size.x, 22)), Color(0.03, 0.045, 0.075, 0.86), true)
	draw_string(font, Vector2(8, 15), hdr, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(0.76, 0.88, 1.0))
	if expanded and not _hover_poi_name.is_empty():
		draw_string(font, Vector2(10, size.y - 10), "Click to navigate to: %s" % _hover_poi_name, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(0.98, 0.86, 0.34))
