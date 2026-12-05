extends Control
class_name NeuralWorldView

## Live Team-Blue "Tesla FSD Neural World View" (100% Neural Network Predictions — ZERO Simulator Ground Truth!)
##
## Supports FSD v5.0 (12 x 48 x 48 Geometric BEV + Motion Forecasting) and backward-compatible FSD v4.0 (6 x 32 x 32):
##   FSD v5.0 channels (40m x 40m ego frame, x in [-20, 20] right, z in [-8, 32] forward):
##       ch 0: Drivable Roadway       (Team-Blue slate surface)
##       ch 1: Curbs & Sidewalks      (luminous steel-blue border)
##       ch 2: Double-Yellow Divider  (golden amber centerline)
##       ch 3: White Lane Lines       (crisp ice-white dashed dividers)
##       ch 4: Crosswalks             (bright silver-white zebra bars)
##       ch 5: Vehicles               (velocity-oriented Team-Blue vehicle capsules)
##       ch 6: Pedestrians            (pulsing coral-orange person markers)
##       ch 7: Animals                (pulsing vivid violet-magenta animal markers)
##       ch 8: Future Vehicles +1.5s  (translucent sky-cyan predicted trajectory sweep)
##       ch 9: Future Ped/An +1.5s    (translucent warm-amber predicted crossing trail)
##       ch 10: Vel X (right, m/s)    (encoded (v/15 + 1)*127.5 -> predicted motion vectors!)
##       ch 11: Vel Z (fwd, m/s)      (encoded (v/15 + 1)*127.5 -> predicted motion vectors!)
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
	tooltip_text = "Click or press [N] to expand Tesla FSD Neural World View (100% Neural BEV + Motion — Zero Sim GT)"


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
	# Exact inverse of bev_v5_rasterizer.py: x in [-20, 20] -> left..right, z in [32, -8] -> top..bottom
	var u: float = clampf((dx_right + 20.0) / 40.0, 0.0, 1.0)
	var v: float = clampf((32.0 - dz_fwd) / 40.0, 0.0, 1.0)
	return Vector2(map_rect.position.x + u * map_rect.size.x, map_rect.position.y + v * map_rect.size.y)


func _sample_vel_mps(bev: PackedByteArray, occ_ch: int, r_f: float, c_f: float, gsz: int) -> Vector2:
	## Sample weighted neural actor velocity (vx_right, vz_fwd) in m/s from v5 channels 10 & 11.
	var stride: int = gsz * gsz
	var occ_off: int = occ_ch * stride
	var vx_off: int = 10 * stride
	var vz_off: int = 11 * stride
	var rc: int = clampi(int(round(r_f)), 0, gsz - 1)
	var cc: int = clampi(int(round(c_f)), 0, gsz - 1)
	var wsum: float = 0.0
	var vx_sum: float = 0.0
	var vz_sum: float = 0.0
	for dr in range(-1, 2):
		var nr: int = rc + dr
		if nr < 0 or nr >= gsz:
			continue
		for dc in range(-1, 2):
			var nc: int = cc + dc
			if nc < 0 or nc >= gsz:
				continue
			var idx: int = nr * gsz + nc
			var w: float = maxf(0.05, float(bev[occ_off + idx]) / 255.0)
			var vx: float = ((float(bev[vx_off + idx]) - 127.5) / 127.5) * 15.0
			var vz: float = ((float(bev[vz_off + idx]) - 127.5) / 127.5) * 15.0
			wsum += w
			vx_sum += vx * w
			vz_sum += vz * w
	if wsum <= 0.0:
		return Vector2.ZERO
	return Vector2(vx_sum / wsum, vz_sum / wsum)


func _draw_motion_arrow(origin: Vector2, vel_mps: Vector2, px_per_m: float, col: Color, horizon_s: float = 1.5, line_w: float = 2.0) -> void:
	var spd: float = vel_mps.length()
	if spd < 0.45:
		return
	# Canvas +X is right (+vx), Canvas -Y is forward (+vz)
	var delta_px := Vector2(vel_mps.x * horizon_s * px_per_m, -vel_mps.y * horizon_s * px_per_m)
	var len_px: float = delta_px.length()
	if len_px < 4.0:
		return
	var tip: Vector2 = origin + delta_px
	# Soft outer glow + crisp shaft
	draw_line(origin, tip, Color(col.r, col.g, col.b, col.a * 0.35), line_w + 2.6, true)
	draw_line(origin, tip, col, line_w, true)
	# Arrowhead
	var dir_px: Vector2 = delta_px / len_px
	var perp: Vector2 = Vector2(-dir_px.y, dir_px.x)
	var head_len: float = clampf(len_px * 0.32, 4.5, 8.5)
	var head_w: float = head_len * 0.55
	var p1: Vector2 = tip - dir_px * head_len + perp * head_w
	var p2: Vector2 = tip - dir_px * head_len - perp * head_w
	draw_colored_polygon(PackedVector2Array([tip, p1, p2]), col)


func _draw_oriented_vehicle(center: Vector2, bw: float, bl: float, angle_rad: float, prob: float) -> void:
	## Draw a clean rotated Team-Blue vehicle capsule (angle_rad = 0 means pointing UP / +Z forward).
	var fwd := Vector2(sin(angle_rad), -cos(angle_rad))
	var right := Vector2(cos(angle_rad), sin(angle_rad))
	var hw: float = bw * 0.5
	var hl: float = bl * 0.5
	var pts := PackedVector2Array([
		center + fwd * hl - right * hw,
		center + fwd * hl + right * hw,
		center - fwd * hl + right * hw,
		center - fwd * hl - right * hw,
	])
	var halo_hw: float = hw + 2.2
	var halo_hl: float = hl + 2.2
	var halo_pts := PackedVector2Array([
		center + fwd * halo_hl - right * halo_hw,
		center + fwd * halo_hl + right * halo_hw,
		center - fwd * halo_hl + right * halo_hw,
		center - fwd * halo_hl - right * halo_hw,
	])
	draw_colored_polygon(halo_pts, Color(0.14, 0.74, 1.0, 0.24 * prob))
	draw_colored_polygon(pts, Color(0.16, 0.76, 1.0, 0.90))
	var outline := PackedVector2Array([pts[0], pts[1], pts[2], pts[3], pts[0]])
	draw_polyline(outline, Color(0.76, 0.95, 1.0, 0.94), 1.2, true)
	# Windshield accent toward the front (+fwd)
	var g_hw: float = bw * 0.36
	var g_pts := PackedVector2Array([
		center + fwd * (hl * 0.58) - right * g_hw,
		center + fwd * (hl * 0.58) + right * g_hw,
		center + fwd * (hl * 0.06) + right * g_hw,
		center + fwd * (hl * 0.06) - right * g_hw,
	])
	draw_colored_polygon(g_pts, Color(0.05, 0.16, 0.30, 0.88))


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
			if kept.size() >= 12:
				break
	return kept


func _draw() -> void:
	var rect := Rect2(Vector2.ZERO, size)
	var font: Font = _font if _font != null else ThemeDB.fallback_font
	var hdr_h: float = 24.0
	var ftr_h: float = 20.0
	var pad: float = 4.0

	# Deep obsidian Tesla-style backdrop
	draw_rect(rect, Color(0.022, 0.038, 0.072, 0.96), true)

	var has_v5: bool = (car != null and car.last_bev_channels == 12 and car.last_bev_size == 48 and car.last_bev_occ.size() == 12 * 48 * 48)
	var has_v4: bool = (not has_v5) and (car != null and car.last_bev_occ.size() == 6 * 32 * 32)

	# Header strip
	var hdr_txt: String = ""
	if has_v5:
		hdr_txt = "NEURAL WORLD VIEW  •  48×48 GEO-BEV + MOTION (0% SIM GT)" if expanded else "NEURAL WORLD • GEO-BEV + MOTION"
	else:
		hdr_txt = "NEURAL WORLD VIEW  •  8-CAM BEV (0% SIM GT)" if expanded else "NEURAL WORLD VIEW • 0% SIM GT"
	draw_string(font, Vector2(8, 16), hdr_txt, HORIZONTAL_ALIGNMENT_LEFT, size.x - 74, 11 if expanded else 10, Color(0.32, 0.80, 1.0))
	draw_string(font, Vector2(size.x - 64, 16), "[N] %s" % ("Min" if expanded else "Max"), HORIZONTAL_ALIGNMENT_RIGHT, 56, 10, Color(0.56, 0.68, 0.82))

	# Square BEV world canvas centered between header & footer
	var avail_w: float = maxf(64.0, size.x - pad * 2.0)
	var avail_h: float = maxf(64.0, size.y - hdr_h - ftr_h - pad)
	var side: float = minf(avail_w, avail_h)
	var map_rect := Rect2(
		Vector2((size.x - side) * 0.5, hdr_h + (avail_h - side) * 0.5),
		Vector2(side, side)
	)
	draw_rect(map_rect, Color(0.016, 0.028, 0.056, 1.0), true)

	# Ego origin in canvas (x=0, z=0) -> u=0.5, v=0.80
	var ego_pt: Vector2 = _ego_to_canvas(0.0, 0.0, map_rect)
	var px_per_m: float = map_rect.size.x / 40.0

	# Subtle 10m / 20m / 30m range rings
	for dist_m in [10.0, 20.0, 30.0]:
		draw_arc(ego_pt, dist_m * px_per_m, -PI * 0.94, -PI * 0.06, 36, Color(0.16, 0.34, 0.56, 0.24), 1.0)
		var lbl_pt: Vector2 = _ego_to_canvas(0.0, dist_m, map_rect)
		if lbl_pt.y > map_rect.position.y + 10.0:
			draw_string(font, Vector2(map_rect.position.x + 5.0, lbl_pt.y + 3.0), "%dm" % int(dist_m), HORIZONTAL_ALIGNMENT_LEFT, 30, 9, Color(0.36, 0.52, 0.70, 0.65))

	var veh_count: int = 0
	var ped_count: int = 0
	var animal_count: int = 0
	var pulse: float = 0.5 + 0.5 * sin(_pulse_t * 6.0)

	if has_v5:
		# ==========================================================================
		# FSD v5.0: 12 x 48 x 48 Geometric BEV + White Lanes + Animals + Motion!
		# ==========================================================================
		var bev: PackedByteArray = car.last_bev_occ
		var gsz: int = 48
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
				var p_wlane: float = float(bev[3 * stride_ch + idx]) / 255.0
				var p_cwk: float = float(bev[4 * stride_ch + idx]) / 255.0
				var p_veh: float = float(bev[5 * stride_ch + idx]) / 255.0
				var p_ped: float = float(bev[6 * stride_ch + idx]) / 255.0
				var p_an: float = float(bev[7 * stride_ch + idx]) / 255.0
				var p_fveh: float = float(bev[8 * stride_ch + idx]) / 255.0
				var p_fped: float = float(bev[9 * stride_ch + idx]) / 255.0

				var cell_rect := Rect2(map_rect.position.x + float(c) * cell_w, cy, cell_w + 0.55, cell_h + 0.55)

				if p_road > 0.25:
					draw_rect(cell_rect, Color(0.08, 0.17, 0.30, clampf((p_road - 0.18) * 1.10, 0.0, 0.88)), true)
				if p_curb > 0.28:
					draw_rect(cell_rect, Color(0.28, 0.54, 0.82, clampf((p_curb - 0.22) * 1.15, 0.0, 0.90)), true)
				if p_cwk > 0.28:
					draw_rect(cell_rect, Color(0.80, 0.90, 0.98, clampf((p_cwk - 0.22) * 1.10, 0.0, 0.84)), true)
				if p_wlane > 0.28:
					draw_rect(cell_rect, Color(0.95, 0.98, 1.0, clampf((p_wlane - 0.22) * 1.30, 0.0, 0.95)), true)
				if p_dyel > 0.26:
					draw_rect(cell_rect, Color(0.98, 0.80, 0.16, clampf((p_dyel - 0.20) * 1.30, 0.0, 0.98)), true)
				# +1.5s Predicted Future Trajectory Sweeps (drawn beneath current actors!)
				if p_fveh > 0.26:
					draw_rect(cell_rect, Color(0.22, 0.86, 1.0, clampf((p_fveh - 0.22) * 0.44, 0.0, 0.34)), true)
				if p_fped > 0.26:
					draw_rect(cell_rect, Color(1.0, 0.72, 0.22, clampf((p_fped - 0.22) * 0.50, 0.0, 0.38)), true)
				# Soft current actor probability glow
				if p_veh > 0.26:
					draw_rect(cell_rect, Color(0.12, 0.70, 1.0, clampf(p_veh * 0.42, 0.0, 0.42)), true)
				if p_ped > 0.24:
					draw_rect(cell_rect, Color(1.0, 0.44, 0.22, clampf(p_ped * 0.50, 0.0, 0.50)), true)
				if p_an > 0.24:
					draw_rect(cell_rect, Color(0.86, 0.30, 1.0, clampf(p_an * 0.55, 0.0, 0.55)), true)

		# 1a. Velocity-oriented Vehicles + Glowing Cyan +1.5s Motion Arrows (ch 5 + ch 10/11)
		var veh_peaks: Array[Dictionary] = _extract_clusters(bev, 5, gsz, 0.40, 3.2)
		for vp in veh_peaks:
			var vr: float = float(vp["r"])
			var vc: float = float(vp["c"])
			var vp_prob: float = float(vp["p"])
			var center := Vector2(
				map_rect.position.x + (vc + 0.5) * cell_w,
				map_rect.position.y + (vr + 0.5) * cell_h
			)
			if center.distance_to(ego_pt) < px_per_m * 2.2:
				continue
			veh_count += 1
			var vel_v: Vector2 = _sample_vel_mps(bev, 5, vr, vc, gsz)
			var spd_v: float = vel_v.length()
			var ang: float = atan2(vel_v.x, vel_v.y) if spd_v > 0.8 else 0.0
			var bw: float = maxf(7.5, 2.0 * px_per_m)
			var bl: float = maxf(15.0, 4.4 * px_per_m)
			_draw_oriented_vehicle(center, bw, bl, ang, vp_prob)
			if spd_v >= 0.7:
				_draw_motion_arrow(center, vel_v, px_per_m, Color(0.32, 0.94, 1.0, 0.95), 1.5, 2.1 if expanded else 1.6)

		# 1b. Pedestrians + Glowing Warm-Amber +1.5s Walking Arrows (ch 6 + ch 10/11)
		var ped_peaks: Array[Dictionary] = _extract_clusters(bev, 6, gsz, 0.36, 2.2)
		ped_count = ped_peaks.size()
		for pp in ped_peaks:
			var pr: float = float(pp["r"])
			var pc: float = float(pp["c"])
			var center_p := Vector2(
				map_rect.position.x + (pc + 0.5) * cell_w,
				map_rect.position.y + (pr + 0.5) * cell_h
			)
			var vel_p: Vector2 = _sample_vel_mps(bev, 6, pr, pc, gsz)
			if vel_p.length() >= 0.45:
				_draw_motion_arrow(center_p, vel_p, px_per_m, Color(1.0, 0.78, 0.24, 0.95), 1.5, 1.8 if expanded else 1.4)
			var rad: float = maxf(3.8, 0.80 * px_per_m)
			draw_arc(center_p, rad + 2.2 + pulse * 1.8, 0.0, TAU, 18, Color(1.0, 0.44, 0.22, 0.58), 1.3)
			draw_circle(center_p, rad, Color(1.0, 0.46, 0.22, 0.95))
			draw_circle(center_p, rad * 0.42, Color(1.0, 0.92, 0.82, 0.95))

		# 1c. Street Animals + Glowing Magenta +1.5s Motion Arrows (ch 7 + ch 10/11)
		var an_peaks: Array[Dictionary] = _extract_clusters(bev, 7, gsz, 0.36, 2.2)
		animal_count = an_peaks.size()
		for ap in an_peaks:
			var ar: float = float(ap["r"])
			var ac: float = float(ap["c"])
			var center_a := Vector2(
				map_rect.position.x + (ac + 0.5) * cell_w,
				map_rect.position.y + (ar + 0.5) * cell_h
			)
			var vel_a: Vector2 = _sample_vel_mps(bev, 7, ar, ac, gsz)
			if vel_a.length() >= 0.40:
				_draw_motion_arrow(center_a, vel_a, px_per_m, Color(0.95, 0.46, 1.0, 0.95), 1.5, 1.8 if expanded else 1.4)
			var rad_a: float = maxf(3.6, 0.76 * px_per_m)
			# Diamond + pulsing violet ring to distinguish animals visually from people
			draw_arc(center_a, rad_a + 2.2 + pulse * 1.8, 0.0, TAU, 16, Color(0.88, 0.32, 1.0, 0.65), 1.4)
			var d_pts := PackedVector2Array([
				center_a + Vector2(0.0, -rad_a * 1.25),
				center_a + Vector2(rad_a * 1.15, 0.0),
				center_a + Vector2(0.0, rad_a * 1.25),
				center_a + Vector2(-rad_a * 1.15, 0.0),
			])
			draw_colored_polygon(d_pts, Color(0.86, 0.30, 1.0, 0.96))
			draw_circle(center_a, rad_a * 0.38, Color(1.0, 0.90, 1.0, 0.95))

	elif has_v4:
		# Backward-compatible FSD v4.0 (6 x 32 x 32 BEV)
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
					draw_rect(cell_rect, Color(0.08, 0.17, 0.30, clampf((p_road - 0.20) * 1.10, 0.0, 0.88)), true)
				if p_curb > 0.28:
					draw_rect(cell_rect, Color(0.28, 0.54, 0.82, clampf((p_curb - 0.22) * 1.15, 0.0, 0.92)), true)
				if p_cwk > 0.30:
					draw_rect(cell_rect, Color(0.84, 0.93, 1.0, clampf((p_cwk - 0.25) * 1.15, 0.0, 0.86)), true)
				if p_dyel > 0.28:
					draw_rect(cell_rect, Color(0.98, 0.80, 0.16, clampf((p_dyel - 0.22) * 1.25, 0.0, 0.96)), true)
				if p_veh > 0.25:
					draw_rect(cell_rect, Color(0.10, 0.68, 1.0, clampf(p_veh * 0.42, 0.0, 0.42)), true)
				if p_ped > 0.24:
					draw_rect(cell_rect, Color(1.0, 0.42, 0.22, clampf(p_ped * 0.50, 0.0, 0.50)), true)

		var veh_peaks: Array[Dictionary] = _extract_clusters(bev, 4, gsz, 0.42, 2.6)
		for vp in veh_peaks:
			var center := Vector2(map_rect.position.x + (float(vp["c"]) + 0.5) * cell_w, map_rect.position.y + (float(vp["r"]) + 0.5) * cell_h)
			if center.distance_to(ego_pt) < px_per_m * 2.2:
				continue
			veh_count += 1
			_draw_oriented_vehicle(center, maxf(8.0, 2.0 * px_per_m), maxf(16.0, 4.4 * px_per_m), 0.0, float(vp["p"]))

		var ped_peaks: Array[Dictionary] = _extract_clusters(bev, 5, gsz, 0.36, 1.8)
		ped_count = ped_peaks.size()
		for pp in ped_peaks:
			var center_p := Vector2(map_rect.position.x + (float(pp["c"]) + 0.5) * cell_w, map_rect.position.y + (float(pp["r"]) + 0.5) * cell_h)
			var rad: float = maxf(4.0, 0.85 * px_per_m)
			draw_arc(center_p, rad + 2.5 + pulse * 2.0, 0.0, TAU, 18, Color(1.0, 0.44, 0.22, 0.55), 1.4)
			draw_circle(center_p, rad, Color(1.0, 0.46, 0.22, 0.94))
			draw_circle(center_p, rad * 0.45, Color(1.0, 0.90, 0.80, 0.95))
	else:
		var msg: String = "Press [P] to engage FSD v5.0\nLive 48×48 Geo-BEV + Motion"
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
	draw_rect(Rect2(ego_pt.x - ew * 0.34, ego_pt.y - el * 0.22, ew * 0.68, el * 0.46), Color(0.08, 0.16, 0.28, 0.90), true)

	# 4. Vision-Only Neural Traffic Light Pillar + Spatial Lock Badge (ZERO simulator oracle!)
	if car != null and car.autopilot_enabled:
		var pill_w: float = 22.0 if expanded else 18.0
		var pill_h: float = 54.0 if expanded else 44.0
		var pill_r := Rect2(map_rect.end.x - pill_w - 6.0, map_rect.position.y + 6.0, pill_w, pill_h)
		draw_rect(pill_r, Color(0.04, 0.06, 0.10, 0.92), true)
		var locked: bool = has_v5 and car.last_tl_vis_prob >= 0.42
		draw_rect(pill_r, Color(0.32, 0.88, 1.0, 0.95) if locked else Color(0.26, 0.44, 0.68, 0.75), false, 1.3 if locked else 1.0)
		var tlc: int = car.last_tl_class
		var bulb_rad: float = 5.2 if expanded else 4.0
		var bx: float = pill_r.position.x + pill_w * 0.5
		var bys: Array[float] = [
			pill_r.position.y + pill_h * 0.20,
			pill_r.position.y + pill_h * 0.50,
			pill_r.position.y + pill_h * 0.80,
		]
		draw_circle(Vector2(bx, bys[0]), bulb_rad, Color(1.0, 0.22, 0.18, 1.0) if tlc == 2 else Color(0.26, 0.10, 0.10, 0.55))
		draw_circle(Vector2(bx, bys[1]), bulb_rad, Color(1.0, 0.80, 0.14, 1.0) if tlc == 1 else Color(0.26, 0.22, 0.08, 0.55))
		draw_circle(Vector2(bx, bys[2]), bulb_rad, Color(0.18, 0.95, 0.52, 1.0) if tlc == 0 else Color(0.08, 0.24, 0.14, 0.55))
		if locked:
			draw_string(font, Vector2(pill_r.position.x - 10.0, pill_r.end.y + 11.0), "LOCK", HORIZONTAL_ALIGNMENT_CENTER, pill_w + 18.0, 8, Color(0.38, 0.92, 1.0, 0.92))

	# Crisp frame border around BEV canvas
	draw_rect(map_rect, Color(0.22, 0.52, 0.86, 0.65), false, 1.2)

	# Compact legend & live neural object counts footer
	var fy: float = size.y - 6.0
	var ftr_txt: String = ""
	if has_v5:
		ftr_txt = (
			"Road • WLane • Yel • Veh:%d • Ped:%d • An:%d  |  +1.5s Motion" % [veh_count, ped_count, animal_count]
			if expanded else
			"Rd • WLn • Yel • V:%d • P:%d • A:%d" % [veh_count, ped_count, animal_count]
		)
	else:
		ftr_txt = (
			"Road • Curb • Yellow • Veh:%d • Ped:%d  |  40m×40m BEV" % [veh_count, ped_count]
			if expanded else
			"Rd • Curb • Yel • Veh:%d • Ped:%d" % [veh_count, ped_count]
		)
	draw_string(font, Vector2(8, fy), ftr_txt, HORIZONTAL_ALIGNMENT_LEFT, size.x - 16, 10 if expanded else 9, Color(0.68, 0.80, 0.94))
