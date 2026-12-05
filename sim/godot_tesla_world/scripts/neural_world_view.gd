extends Control
class_name NeuralWorldView

## Live Team-Blue "Tesla FSD Neural World View" (100% Neural Network Predictions — ZERO Simulator Ground Truth!)
##
## Renders directly from the ONNX neural network's own outputs every frame:
##   - `car.last_bev_occ` (6 x 32 x 32 packed uint8 probabilities, covering 40m x 40m ego frame):
##       ch 0: Drivable Roadway       (Team-Blue slate surface)
##       ch 1: Curbs & Sidewalks      (crisp luminous steel-blue border)
##       ch 2: Double-Yellow Divider  (golden amber road marking)
##       ch 3: Crosswalks             (bright ice-white zebra bars)
##       ch 4: Vehicles               (connected-peak Team-Blue 3D-style vehicle capsules)
##       ch 5: Pedestrians            (pulsing coral-amber walker rings)
##   - `car._ap_predicted_wps`        (8 predicted ego waypoints -> glowing Team-Blue path ribbon)
##   - `car.last_tl_class` / probs    (camera-only vision traffic light state: GRN / YEL / RED)
##   - `car._ap_hazard_prob`          (physical obstacle hazard probability)
##
## Click or press [N] to toggle Compact <-> Expanded Tesla FSD World View mode.

signal toggle_expand_requested()

var car: TeslaModelY = null
var expanded: bool = false
var _pulse_t: float = 0.0
var _font: Font = null


func setup(tesla_car: TeslaModelY) -> void:
	car = tesla_car
	_font = ThemeDB.fallback_font
	mouse_filter = Control.MOUSE_FILTER_STOP
	tooltip_text = "Click or press [N] to expand Tesla FSD Neural World View (100% Neural BEV — Zero Sim GT)"


func _gui_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.pressed and mb.button_index == MOUSE_BUTTON_LEFT:
			toggle_expand_requested.emit()
			accept_event()


func _process(delta: float) -> void:
	_pulse_t += delta
	queue_redraw()


func _ego_to_canvas(dx_right: float, dz_fwd: float, map_rect: Rect2) -> Vector2:
	# Exact inverse of bev_rasterizer.py: x in [-20, 20] -> left..right, z in [32, -8] -> top..bottom
	var u: float = clampf((dx_right + 20.0) / 40.0, 0.0, 1.0)
	var v: float = clampf((32.0 - dz_fwd) / 40.0, 0.0, 1.0)
	return Vector2(map_rect.position.x + u * map_rect.size.x, map_rect.position.y + v * map_rect.size.y)


func _extract_clusters(bev: PackedByteArray, ch: int, gsz: int, thresh: float, min_dist_cells: float) -> Array[Dictionary]:
	## Greedy local-peak non-maximum suppression directly on the neural BEV probability map!
	var plane_off: int = ch * gsz * gsz
	var cands: Array[Dictionary] = []
	for r in range(gsz):
		var row_off: int = plane_off + r * gsz
		for c in range(gsz):
			var p: float = float(bev[row_off + c]) / 255.0
			if p < thresh:
				continue
			# Keep local maxima (or plateau corners) inside 3x3 neighborhood
			var is_peak: bool = true
			for dr in range(-1, 2):
				var nr: int = r + dr
				if nr < 0 or nr >= gsz:
					continue
				for dc in range(-1, 2):
					var nc: int = c + dc
					if nc < 0 or nc >= gsz or (dr == 0 and dc == 0):
						continue
					var np_val: float = float(bev[plane_off + nr * gsz + nc]) / 255.0
					if np_val > p + 0.015:
						is_peak = false
						break
				if not is_peak:
					break
			if is_peak:
				# Compute soft centroid & spread in 3x3 window for smooth sub-cell positioning
				var wsum: float = 0.0
				var rsum: float = 0.0
				var csum: float = 0.0
				for dr in range(-1, 2):
					var nr: int = r + dr
					if nr < 0 or nr >= gsz:
						continue
					for dc in range(-1, 2):
						var nc: int = c + dc
						if nc < 0 or nc >= gsz:
							continue
						var wv: float = float(bev[plane_off + nr * gsz + nc]) / 255.0
						if wv >= thresh * 0.65:
							wsum += wv
							rsum += float(nr) * wv
							csum += float(nc) * wv
				var cr: float = (rsum / wsum) if wsum > 0.0 else float(r)
				var cc: float = (csum / wsum) if wsum > 0.0 else float(c)
				cands.append({"r": cr, "c": cc, "p": p})

	cands.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return float(a["p"]) > float(b["p"]))
	var kept: Array[Dictionary] = []
	var min_d2: float = min_dist_cells * min_dist_cells
	for cand in cands:
		var too_close: bool = false
		for k in kept:
			var dr: float = float(cand["r"]) - float(k["r"])
			var dc: float = float(cand["c"]) - float(k["c"])
			if dr * dr + dc * dc < min_d2:
				too_close = true
				break
		if not too_close:
			kept.append(cand)
			if kept.size() >= 10:
				break
	return kept


func _draw() -> void:
	var rect := Rect2(Vector2.ZERO, size)
	var font: Font = _font if _font != null else ThemeDB.fallback_font
	var hdr_h: float = 24.0
	var ftr_h: float = 20.0
	var pad: float = 4.0

	# Deep obsidian Tesla-style backdrop
	draw_rect(rect, Color(0.024, 0.042, 0.078, 0.96), true)

	# Header strip
	var has_v4: bool = (car != null and car.last_bev_occ.size() == 6 * 32 * 32)
	var hdr_txt: String = "NEURAL WORLD VIEW  •  8-CAM BEV (0% SIM GT)" if expanded else "NEURAL WORLD VIEW • 0% SIM GT"
	draw_string(font, Vector2(8, 16), hdr_txt, HORIZONTAL_ALIGNMENT_LEFT, size.x - 76, 11 if expanded else 10, Color(0.32, 0.78, 1.0))
	draw_string(font, Vector2(size.x - 66, 16), "[N] %s" % ("Min" if expanded else "Max"), HORIZONTAL_ALIGNMENT_RIGHT, 58, 10, Color(0.56, 0.68, 0.82))

	# Square BEV world canvas centered between header & footer
	var avail_w: float = maxf(64.0, size.x - pad * 2.0)
	var avail_h: float = maxf(64.0, size.y - hdr_h - ftr_h - pad)
	var side: float = minf(avail_w, avail_h)
	var map_rect := Rect2(
		Vector2((size.x - side) * 0.5, hdr_h + (avail_h - side) * 0.5),
		Vector2(side, side)
	)
	draw_rect(map_rect, Color(0.018, 0.032, 0.060, 1.0), true)

	# Ego origin in canvas (x=0, z=0) -> u=0.5, v=0.80
	var ego_pt: Vector2 = _ego_to_canvas(0.0, 0.0, map_rect)
	var px_per_m: float = map_rect.size.x / 40.0

	# Subtle 10m / 20m / 30m range rings + subtle forward perspective lines
	for dist_m in [10.0, 20.0, 30.0]:
		draw_arc(ego_pt, dist_m * px_per_m, -PI * 0.94, -PI * 0.06, 36, Color(0.16, 0.34, 0.56, 0.24), 1.0)
		var lbl_pt: Vector2 = _ego_to_canvas(0.0, dist_m, map_rect)
		if lbl_pt.y > map_rect.position.y + 10.0:
			draw_string(font, Vector2(map_rect.position.x + 5.0, lbl_pt.y + 3.0), "%dm" % int(dist_m), HORIZONTAL_ALIGNMENT_LEFT, 30, 9, Color(0.36, 0.52, 0.70, 0.65))

	# 1. Draw the 6-Channel Neural-Predicted BEV Occupancy World!
	var veh_count: int = 0
	var ped_count: int = 0
	if has_v4:
		var bev: PackedByteArray = car.last_bev_occ
		var gsz: int = car.last_bev_size
		var cell_w: float = map_rect.size.x / float(gsz)
		var cell_h: float = map_rect.size.y / float(gsz)
		var stride_ch: int = gsz * gsz

		for r in range(gsz):
			var cy: float = map_rect.position.y + float(r) * cell_h
			var row_i: int = r * gsz
			for c in range(gsz):
				var idx: int = row_i + c
				var p_road: float = float(bev[idx]) / 255.0
				var p_curb: float = float(bev[stride_ch + idx]) / 255.0
				var p_dyel: float = float(bev[2 * stride_ch + idx]) / 255.0
				var p_cwk: float = float(bev[3 * stride_ch + idx]) / 255.0
				var p_veh: float = float(bev[4 * stride_ch + idx]) / 255.0
				var p_ped: float = float(bev[5 * stride_ch + idx]) / 255.0

				var cell_rect := Rect2(map_rect.position.x + float(c) * cell_w, cy, cell_w + 0.6, cell_h + 0.6)

				if p_road > 0.26:
					var a0: float = clampf((p_road - 0.20) * 1.10, 0.0, 0.88)
					draw_rect(cell_rect, Color(0.08, 0.17, 0.30, a0), true)
				if p_curb > 0.28:
					var a1: float = clampf((p_curb - 0.22) * 1.15, 0.0, 0.92)
					draw_rect(cell_rect, Color(0.28, 0.54, 0.82, a1), true)
				if p_cwk > 0.30:
					var a3: float = clampf((p_cwk - 0.25) * 1.15, 0.0, 0.86)
					draw_rect(cell_rect, Color(0.84, 0.93, 1.0, a3), true)
				if p_dyel > 0.28:
					var a2: float = clampf((p_dyel - 0.22) * 1.25, 0.0, 0.96)
					draw_rect(cell_rect, Color(0.98, 0.80, 0.16, a2), true)
				if p_veh > 0.25:
					draw_rect(cell_rect, Color(0.10, 0.68, 1.0, clampf(p_veh * 0.42, 0.0, 0.42)), true)
				if p_ped > 0.24:
					draw_rect(cell_rect, Color(1.0, 0.42, 0.22, clampf(p_ped * 0.50, 0.0, 0.50)), true)

		# Extract neural object capsules directly from predicted BEV channels 4 & 5!
		var veh_peaks: Array[Dictionary] = _extract_clusters(bev, 4, gsz, 0.42, 2.6)
		veh_count = veh_peaks.size()
		for vp in veh_peaks:
			var vr: float = float(vp["r"])
			var vc: float = float(vp["c"])
			var vp_prob: float = float(vp["p"])
			var center := Vector2(
				map_rect.position.x + (vc + 0.5) * cell_w,
				map_rect.position.y + (vr + 0.5) * cell_h
			)
			# Skip self-echo right on ego car body
			if center.distance_to(ego_pt) < px_per_m * 2.2:
				continue
			var bw: float = maxf(8.0, 2.0 * px_per_m)
			var bl: float = maxf(16.0, 4.4 * px_per_m)
			var body_r := Rect2(center.x - bw * 0.5, center.y - bl * 0.5, bw, bl)
			# Subtle cyan outer halo + crisp Team-Blue vehicle capsule + windshield accent
			draw_rect(body_r.grow(2.5), Color(0.14, 0.72, 1.0, 0.26 * vp_prob), true)
			draw_rect(body_r, Color(0.16, 0.74, 1.0, 0.88), true)
			draw_rect(body_r, Color(0.74, 0.94, 1.0, 0.92), false, 1.2)
			var glass_r := Rect2(center.x - bw * 0.36, center.y - bl * 0.26, bw * 0.72, bl * 0.26)
			draw_rect(glass_r, Color(0.05, 0.16, 0.30, 0.85), true)

		var ped_peaks: Array[Dictionary] = _extract_clusters(bev, 5, gsz, 0.36, 1.8)
		ped_count = ped_peaks.size()
		var pulse: float = 0.5 + 0.5 * sin(_pulse_t * 6.0)
		for pp in ped_peaks:
			var pr: float = float(pp["r"])
			var pc: float = float(pp["c"])
			var center_p := Vector2(
				map_rect.position.x + (pc + 0.5) * cell_w,
				map_rect.position.y + (pr + 0.5) * cell_h
			)
			var rad: float = maxf(4.0, 0.85 * px_per_m)
			draw_arc(center_p, rad + 2.5 + pulse * 2.0, 0.0, TAU, 18, Color(1.0, 0.44, 0.22, 0.55), 1.4)
			draw_circle(center_p, rad, Color(1.0, 0.46, 0.22, 0.94))
			draw_circle(center_p, rad * 0.45, Color(1.0, 0.90, 0.80, 0.95))
	else:
		# Standby message before FSD v4.0 is engaged
		var msg: String = "Press [P] to engage FSD v4.0\nLive 8-Cam Neural BEV World"
		draw_string(font, Vector2(map_rect.position.x + 12.0, map_rect.position.y + map_rect.size.y * 0.42), msg, HORIZONTAL_ALIGNMENT_CENTER, map_rect.size.x - 24.0, 11, Color(0.46, 0.64, 0.84, 0.85))

	# 2. Glowing Team-Blue Predicted 8-Waypoint Trajectory Ribbon (100% neural output!)
	if car != null and car.autopilot_enabled and car._ap_predicted_wps.size() >= 2:
		var path_pts := PackedVector2Array()
		path_pts.append(_ego_to_canvas(0.0, 2.2, map_rect))
		for wp in car._ap_predicted_wps:
			path_pts.append(_ego_to_canvas(wp.x, wp.y, map_rect))
		var haz_hi: bool = car._ap_hazard_prob >= 0.55
		var glow_col := Color(1.0, 0.34, 0.20, 0.32) if haz_hi else Color(0.10, 0.62, 1.0, 0.32)
		var core_col := Color(1.0, 0.46, 0.24, 0.96) if haz_hi else Color(0.32, 0.86, 1.0, 0.96)
		draw_polyline(path_pts, glow_col, 9.0 if expanded else 6.0, true)
		draw_polyline(path_pts, core_col, 3.0 if expanded else 2.2, true)
		for i in range(1, path_pts.size()):
			draw_circle(path_pts[i], 2.5 if expanded else 1.8, Color(0.86, 0.97, 1.0, 0.92))

	# 3. Ego Tesla Model Y Juniper Silhouette at (x=0, z=0) + Forward FOV Cone
	var cone_l: Vector2 = _ego_to_canvas(-9.0, 16.0, map_rect)
	var cone_r: Vector2 = _ego_to_canvas(9.0, 16.0, map_rect)
	draw_colored_polygon(PackedVector2Array([ego_pt, cone_l, cone_r]), Color(0.14, 0.64, 1.0, 0.09))

	var ew: float = maxf(9.0, 2.05 * px_per_m)
	var el: float = maxf(18.0, 4.75 * px_per_m)
	var ego_r := Rect2(ego_pt.x - ew * 0.5, ego_pt.y - el * 0.5, ew, el)
	draw_rect(ego_r.grow(3.0), Color(0.14, 0.62, 1.0, 0.28), true)
	draw_rect(ego_r, Color(0.92, 0.96, 1.0, 0.96), true)
	draw_rect(ego_r, Color(0.24, 0.76, 1.0, 1.0), false, 1.6)
	# Windshield & glass roof silhouette
	draw_rect(Rect2(ego_pt.x - ew * 0.34, ego_pt.y - el * 0.22, ew * 0.68, el * 0.46), Color(0.08, 0.16, 0.28, 0.90), true)

	# 4. Vision-Only Neural Traffic Light Pillar (top-right inside BEV canvas — ZERO simulator signal oracle!)
	if car != null and car.autopilot_enabled:
		var pill_w: float = 22.0 if expanded else 18.0
		var pill_h: float = 54.0 if expanded else 44.0
		var pill_r := Rect2(map_rect.end.x - pill_w - 6.0, map_rect.position.y + 6.0, pill_w, pill_h)
		draw_rect(pill_r, Color(0.04, 0.06, 0.10, 0.92), true)
		draw_rect(pill_r, Color(0.26, 0.44, 0.68, 0.75), false, 1.0)
		var tlc: int = car.last_tl_class
		var bulb_rad: float = 5.2 if expanded else 4.0
		var bx: float = pill_r.position.x + pill_w * 0.5
		var bys: Array[float] = [
			pill_r.position.y + pill_h * 0.20,
			pill_r.position.y + pill_h * 0.50,
			pill_r.position.y + pill_h * 0.80,
		]
		# Top=Red (tlc=2), Mid=Yellow (tlc=1), Bot=Green (tlc=0)
		draw_circle(Vector2(bx, bys[0]), bulb_rad, Color(1.0, 0.22, 0.18, 1.0) if tlc == 2 else Color(0.26, 0.10, 0.10, 0.55))
		draw_circle(Vector2(bx, bys[1]), bulb_rad, Color(1.0, 0.80, 0.14, 1.0) if tlc == 1 else Color(0.26, 0.22, 0.08, 0.55))
		draw_circle(Vector2(bx, bys[2]), bulb_rad, Color(0.18, 0.95, 0.52, 1.0) if tlc == 0 else Color(0.08, 0.24, 0.14, 0.55))

	# Crisp frame border around BEV canvas
	draw_rect(map_rect, Color(0.22, 0.52, 0.86, 0.65), false, 1.2)

	# Compact legend & live neural object counts footer
	var fy: float = size.y - 6.0
	var ftr_txt: String = "Road • Curb • Yellow • Veh:%d • Ped:%d  |  40m×40m BEV" % [veh_count, ped_count] if expanded else "Rd • Curb • Yel • Veh:%d • Ped:%d" % [veh_count, ped_count]
	draw_string(font, Vector2(8, fy), ftr_txt, HORIZONTAL_ALIGNMENT_LEFT, size.x - 16, 10 if expanded else 9, Color(0.68, 0.80, 0.94))
