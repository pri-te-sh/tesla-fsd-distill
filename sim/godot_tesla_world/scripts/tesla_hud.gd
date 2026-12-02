extends CanvasLayer
class_name TeslaHUD

## Sleek Tesla HW4 9-Camera + Real-Time 6-DOF Physics Telemetry HUD:
##  - Right Side Dock:
##      1) Live 3x3 Tesla 9-Camera Wall (Front Main, Wide, Bumper, L/R Pillar, L/R Repeater, Rear, Cabin)
##      2) Live 2D G-Force Circle + Long/Lat/Vert/Peak G
##      3) Live Braking Pressure, Regen kW, Decel m/s^2, Est. Stop Distance, ABS
##      4) Live Jerk (m/s^3) comfort meter, Side-to-Side Momentum, Yaw Rate, Slip, Roll/Pitch, 4-Wheel Grip
##      5) Live AI NYC City Director & Autopilot Decision Telemetry
##  - Bottom-Center: Tesla Instrument Cluster (Speed, Gear, Steer/Power/Brake bars, REC/AP badges)
##  - Top-Left: Controls & Live FPS / Lighting / NYC Zone status

const GForceMeterScript = preload("res://scripts/g_force_meter.gd")

const CAM_LABELS: Dictionary = {
	"front_main": "FRONT MAIN",
	"front_wide": "FRONT WIDE",
	"front_bumper": "FRONT BUMPER",
	"left_pillar": "L-PILLAR",
	"right_pillar": "R-PILLAR",
	"left_repeater": "L-REPEATER",
	"right_repeater": "R-REPEATER",
	"rear": "REAR CAM",
	"cabin": "CABIN CAM",
}

var car: TeslaModelY = null
var world: WorldBuilder = null

var _cam_rects: Dictionary = {}
var _speed_label: Label
var _mph_label: Label
var _gear_label: Label
var _mode_badge: Label
var _rec_badge: Label
var _info_label: Label
var _director_label: Label
var _decision_label: Label
var _steer_bar: ProgressBar
var _throttle_bar: ProgressBar
var _brake_bar: ProgressBar
var _help_panel: PanelContainer

# Right-side real physics & IMU telemetry widgets
var _g_meter: GForceMeter
var _g_text: Label
var _brake_phys_text: Label
var _jerk_text: Label
var _jerk_bar: ProgressBar
var _momentum_text: Label
var _grip_text: Label


func setup(tesla_car: TeslaModelY, world_builder: WorldBuilder) -> void:
	car = tesla_car
	world = world_builder
	_build_ui()


func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		var k: InputEventKey = event
		if k.keycode == KEY_H and _help_panel != null:
			_help_panel.visible = not _help_panel.visible
		elif k.keycode == KEY_L and world != null:
			world.cycle_lighting_preset()


func _make_card_style(bg: Color = Color(0.05, 0.07, 0.11, 0.84), border: Color = Color(0.24, 0.32, 0.45, 0.55), radius: int = 10) -> StyleBoxFlat:
	var s := StyleBoxFlat.new()
	s.bg_color = bg
	s.border_color = border
	s.border_width_left = 1
	s.border_width_right = 1
	s.border_width_top = 1
	s.border_width_bottom = 1
	s.corner_radius_top_left = radius
	s.corner_radius_top_right = radius
	s.corner_radius_bottom_left = radius
	s.corner_radius_bottom_right = radius
	s.content_margin_left = 10
	s.content_margin_right = 10
	s.content_margin_top = 7
	s.content_margin_bottom = 7
	return s


func _build_ui() -> void:
	var root := Control.new()
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(root)

	# --- TOP-LEFT: Controls, FPS & NYC AI Director Status ---
	_help_panel = PanelContainer.new()
	_help_panel.add_theme_stylebox_override("panel", _make_card_style())
	_help_panel.position = Vector2(16, 16)
	_help_panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_help_panel)

	var hv := VBoxContainer.new()
	hv.add_theme_constant_override("separation", 3)
	_help_panel.add_child(hv)

	var title := Label.new()
	title.text = "TESLA MODEL Y JUNIPER (HW4)  •  NYC MANHATTAN"
	title.add_theme_font_size_override("font_size", 13)
	title.add_theme_color_override("font_color", Color(0.94, 0.97, 1.0))
	hv.add_child(title)

	var keys_lbl := Label.new()
	keys_lbl.text = (
		"W/S or ↑/↓ : Drive / Reverse   |   A/D or ←/→ : Steer   |   Space : Brake\n"
		+ "C : View   |   V : Toggle 9-Cams   |   L : Lighting   |   H : Help\n"
		+ "P : Neural FSD v2   |   E : Expert Driver   |   1/2/3/0 : Nav (L/S/R/Auto)\n"
		+ "K : Record 9-Cam+IMU   |   R : Respawn   |   F : Flip"
	)
	keys_lbl.add_theme_font_size_override("font_size", 11)
	keys_lbl.add_theme_color_override("font_color", Color(0.72, 0.79, 0.88))
	hv.add_child(keys_lbl)

	_info_label = Label.new()
	_info_label.text = "View: Chase Cam  •  NYC Golden Hour  •  60 FPS"
	_info_label.add_theme_font_size_override("font_size", 11)
	_info_label.add_theme_color_override("font_color", Color(0.40, 0.80, 1.0))
	hv.add_child(_info_label)

	_director_label = Label.new()
	_director_label.text = "System 1 (d1-omni:600m): initializing...\nSystem 2 (gemma4:e2b): Midtown Manhattan Flow"
	_director_label.add_theme_font_size_override("font_size", 12)
	_director_label.add_theme_color_override("font_color", Color(0.98, 0.82, 0.34))
	_director_label.custom_minimum_size = Vector2(460, 0)
	_director_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	hv.add_child(_director_label)

	# --- RIGHT DOCK: 9-Camera Suite + Real-Time Vehicle Dynamics / G-Force / Jerk ---
	var right_dock := PanelContainer.new()
	right_dock.add_theme_stylebox_override("panel", _make_card_style(Color(0.045, 0.06, 0.10, 0.88), Color(0.26, 0.36, 0.52, 0.65), 14))
	right_dock.anchor_left = 1.0
	right_dock.anchor_right = 1.0
	right_dock.anchor_top = 0.0
	right_dock.anchor_bottom = 0.0
	right_dock.offset_left = -520
	right_dock.offset_right = -14
	right_dock.offset_top = 14
	right_dock.offset_bottom = 860
	right_dock.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(right_dock)

	var rv := VBoxContainer.new()
	rv.add_theme_constant_override("separation", 9)
	right_dock.add_child(rv)

	# Section 1: 9-Camera Grid (3x3)
	var cam_hdr := Label.new()
	cam_hdr.text = "TESLA HW4 9-CAMERA LIVE SUITE"
	cam_hdr.add_theme_font_size_override("font_size", 14)
	cam_hdr.add_theme_color_override("font_color", Color(0.48, 0.82, 1.0))
	rv.add_child(cam_hdr)

	var cam_grid := GridContainer.new()
	cam_grid.columns = 3
	cam_grid.add_theme_constant_override("h_separation", 7)
	cam_grid.add_theme_constant_override("v_separation", 6)
	rv.add_child(cam_grid)

	for cname in TeslaModelY.CAMERA_NAMES:
		cam_grid.add_child(_make_cam_tile(cname, CAM_LABELS.get(cname, cname.to_upper()), Vector2(156, 106)))

	# Divider
	var sep1 := HSeparator.new()
	rv.add_child(sep1)

	# Section 2: Real-Time 6-DOF Physics, G-Force & Momentum Telemetry
	var phys_hdr := Label.new()
	phys_hdr.text = "REAL-TIME VEHICLE DYNAMICS & IMU TELEMETRY"
	phys_hdr.add_theme_font_size_override("font_size", 14)
	phys_hdr.add_theme_color_override("font_color", Color(0.48, 0.82, 1.0))
	rv.add_child(phys_hdr)

	var g_row := HBoxContainer.new()
	g_row.add_theme_constant_override("separation", 14)
	rv.add_child(g_row)

	_g_meter = GForceMeterScript.new()
	g_row.add_child(_g_meter)

	var g_stats := VBoxContainer.new()
	g_stats.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	g_stats.alignment = BoxContainer.ALIGNMENT_CENTER
	g_stats.add_theme_constant_override("separation", 6)
	g_row.add_child(g_stats)

	_g_text = Label.new()
	_g_text.text = "Long G:  +0.00 G\nLat  G:  +0.00 G\nVert G:  +1.00 G\nTotal :   0.00 G (Pk 0.00)"
	_g_text.add_theme_font_size_override("font_size", 14)
	_g_text.add_theme_color_override("font_color", Color(0.92, 0.96, 1.0))
	g_stats.add_child(_g_text)

	_brake_phys_text = Label.new()
	_brake_phys_text.text = "Brake: 0% | Regen: 0 kW\nDecel: 0.0 m/s² | Stop: 0.0 m"
	_brake_phys_text.add_theme_font_size_override("font_size", 13)
	_brake_phys_text.add_theme_color_override("font_color", Color(0.98, 0.64, 0.46))
	g_stats.add_child(_brake_phys_text)

	# Jerk & Ride Comfort Meter (key Autopilot smoothness signal!)
	_jerk_text = Label.new()
	_jerk_text.text = "Jerk: 0.0 m/s³ (Long 0.0 | Lat 0.0) — SMOOTH"
	_jerk_text.add_theme_font_size_override("font_size", 14)
	_jerk_text.add_theme_color_override("font_color", Color(0.45, 0.92, 0.65))
	rv.add_child(_jerk_text)

	_jerk_bar = _make_bar(0.0, 10.0, 0.0, Color(0.24, 0.85, 0.55), 13)
	rv.add_child(_jerk_bar)

	# Momentum, Yaw, Slip & Attitude
	_momentum_text = Label.new()
	_momentum_text.text = (
		"Lat Momentum: +0 kg·m/s   |  Fwd: +0 kg·m/s\n"
		+ "Yaw Rate: +0.0°/s  |  Slip: +0.0°  |  Roll/Pitch: 0.0°/0.0°"
	)
	_momentum_text.add_theme_font_size_override("font_size", 13)
	_momentum_text.add_theme_color_override("font_color", Color(0.82, 0.89, 0.96))
	rv.add_child(_momentum_text)

	_grip_text = Label.new()
	_grip_text.text = "Grip  FL:100%  FR:100%  RL:100%  RR:100%  |  ABS: OFF"
	_grip_text.add_theme_font_size_override("font_size", 13)
	_grip_text.add_theme_color_override("font_color", Color(0.68, 0.84, 0.98))
	rv.add_child(_grip_text)

	var sep2 := HSeparator.new()
	rv.add_child(sep2)

	# Autopilot Vision Model Readout
	_decision_label = Label.new()
	_decision_label.text = "Autopilot: Press [P] to engage  |  [K] to record 9-Cam + IMU"
	_decision_label.add_theme_font_size_override("font_size", 13)
	_decision_label.add_theme_color_override("font_color", Color(0.76, 0.85, 0.94))
	_decision_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	rv.add_child(_decision_label)

	# --- BOTTOM-LEFT/CENTER: Tesla Instrument Cluster Pill ---
	var cluster := PanelContainer.new()
	cluster.add_theme_stylebox_override("panel", _make_card_style(Color(0.05, 0.07, 0.11, 0.86), Color(0.28, 0.45, 0.75, 0.65), 16))
	cluster.anchor_left = 0.0
	cluster.anchor_right = 0.0
	cluster.anchor_top = 1.0
	cluster.anchor_bottom = 1.0
	cluster.offset_left = 18
	cluster.offset_right = 490
	cluster.offset_top = -124
	cluster.offset_bottom = -16
	cluster.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(cluster)

	var ch := HBoxContainer.new()
	ch.add_theme_constant_override("separation", 16)
	ch.alignment = BoxContainer.ALIGNMENT_CENTER
	cluster.add_child(ch)

	var speed_box := VBoxContainer.new()
	speed_box.alignment = BoxContainer.ALIGNMENT_CENTER
	speed_box.custom_minimum_size = Vector2(114, 0)
	ch.add_child(speed_box)

	_gear_label = Label.new()
	_gear_label.text = "P  R  N  [D]"
	_gear_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_gear_label.add_theme_font_size_override("font_size", 11)
	_gear_label.add_theme_color_override("font_color", Color(0.55, 0.65, 0.78))
	speed_box.add_child(_gear_label)

	_speed_label = Label.new()
	_speed_label.text = "0"
	_speed_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_speed_label.add_theme_font_size_override("font_size", 38)
	_speed_label.add_theme_color_override("font_color", Color(0.96, 0.98, 1.0))
	speed_box.add_child(_speed_label)

	_mph_label = Label.new()
	_mph_label.text = "km/h  (0 mph)"
	_mph_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_mph_label.add_theme_font_size_override("font_size", 11)
	_mph_label.add_theme_color_override("font_color", Color(0.62, 0.70, 0.80))
	speed_box.add_child(_mph_label)

	var bars_box := VBoxContainer.new()
	bars_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	bars_box.alignment = BoxContainer.ALIGNMENT_CENTER
	bars_box.add_theme_constant_override("separation", 5)
	ch.add_child(bars_box)

	var badge_row := HBoxContainer.new()
	badge_row.add_theme_constant_override("separation", 10)
	bars_box.add_child(badge_row)

	_mode_badge = Label.new()
	_mode_badge.text = "● MANUAL DRIVE"
	_mode_badge.add_theme_font_size_override("font_size", 12)
	_mode_badge.add_theme_color_override("font_color", Color(0.32, 0.86, 0.56))
	badge_row.add_child(_mode_badge)

	_rec_badge = Label.new()
	_rec_badge.text = ""
	_rec_badge.add_theme_font_size_override("font_size", 12)
	_rec_badge.add_theme_color_override("font_color", Color(1.0, 0.34, 0.32))
	badge_row.add_child(_rec_badge)

	_steer_bar = _make_labeled_bar(bars_box, "STEER", -1.0, 1.0, 0.0, Color(0.28, 0.62, 1.0))
	_throttle_bar = _make_labeled_bar(bars_box, "POWER", 0.0, 1.0, 0.0, Color(0.18, 0.82, 0.52))
	_brake_bar = _make_labeled_bar(bars_box, "BRAKE", 0.0, 1.0, 0.0, Color(0.95, 0.28, 0.25))


func _make_bar(min_v: float, max_v: float, init_v: float, fill_col: Color, h: int = 10) -> ProgressBar:
	var bar := ProgressBar.new()
	bar.min_value = min_v
	bar.max_value = max_v
	bar.value = init_v
	bar.show_percentage = false
	bar.custom_minimum_size = Vector2(180, h)
	bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL

	var bg := StyleBoxFlat.new()
	bg.bg_color = Color(0.12, 0.15, 0.21, 0.9)
	bg.corner_radius_top_left = 4
	bg.corner_radius_top_right = 4
	bg.corner_radius_bottom_left = 4
	bg.corner_radius_bottom_right = 4
	bar.add_theme_stylebox_override("background", bg)

	var fg := StyleBoxFlat.new()
	fg.bg_color = fill_col
	fg.corner_radius_top_left = 4
	fg.corner_radius_top_right = 4
	fg.corner_radius_bottom_left = 4
	fg.corner_radius_bottom_right = 4
	bar.add_theme_stylebox_override("fill", fg)
	return bar


func _make_labeled_bar(parent: VBoxContainer, label_text: String, min_v: float, max_v: float, init_v: float, fill_col: Color) -> ProgressBar:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	parent.add_child(row)
	var lbl := Label.new()
	lbl.text = label_text
	lbl.custom_minimum_size = Vector2(44, 0)
	lbl.add_theme_font_size_override("font_size", 10)
	lbl.add_theme_color_override("font_color", Color(0.68, 0.74, 0.82))
	row.add_child(lbl)
	var bar := _make_bar(min_v, max_v, init_v, fill_col, 10)
	row.add_child(bar)
	return bar


func _make_cam_tile(cam_name: String, title: String, sz: Vector2) -> Control:
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 1)
	var lbl := Label.new()
	lbl.text = title
	lbl.add_theme_font_size_override("font_size", 11)
	lbl.add_theme_color_override("font_color", Color(0.78, 0.86, 0.95))
	box.add_child(lbl)

	var tr := TextureRect.new()
	tr.custom_minimum_size = sz
	tr.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	tr.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
	tr.mouse_filter = Control.MOUSE_FILTER_IGNORE
	if car != null:
		tr.texture = car.get_camera_texture(cam_name)
	box.add_child(tr)
	_cam_rects[cam_name] = tr
	return box


func _process(_delta: float) -> void:
	if car == null:
		return

	for cname in _cam_rects.keys():
		var tr: TextureRect = _cam_rects[cname]
		if tr.texture == null:
			tr.texture = car.get_camera_texture(cname)

	# Speed & Gear
	var kmh: float = car.speed_kmh
	var mph: float = kmh * 0.621371
	_speed_label.text = "%d" % int(round(kmh))
	_mph_label.text = "km/h  (%d mph)" % int(round(mph))
	match car.gear_str:
		"P": _gear_label.text = "[P]  R  N  D"
		"R": _gear_label.text = "P  [R]  N  D"
		_:   _gear_label.text = "P  R  N  [D]"

	_steer_bar.value = car.current_steer_norm
	_throttle_bar.value = car.current_throttle
	_brake_bar.value = car.current_brake

	if car.autopilot_enabled:
		_mode_badge.text = "● %s" % car.autopilot_status
		_mode_badge.add_theme_color_override("font_color", Color(0.28, 0.68, 1.0))
	elif car.expert_enabled:
		_mode_badge.text = "● %s" % car.autopilot_status
		_mode_badge.add_theme_color_override("font_color", Color(0.24, 0.92, 0.56))
	else:
		_mode_badge.text = "● %s" % car.autopilot_status
		_mode_badge.add_theme_color_override("font_color", Color(0.72, 0.80, 0.90))

	if car.recording_enabled:
		_rec_badge.text = "● REC (%d)" % car.recorded_frames
	else:
		_rec_badge.text = ("Saved: %d" % car.recorded_frames) if car.recorded_frames > 0 else ""

	# --- Update Right-Side Live 6-DOF Physics / IMU / G-Force Telemetry ---
	if _g_meter != null:
		_g_meter.update_g(car.g_lat, car.g_long, car.g_total, car.g_history)

	_g_text.text = "Long G: %+.2f G\nLat  G: %+.2f G\nVert G: %+.2f G\nTotal :  %.2f G (Pk %.2f)" % [
		car.g_long, car.g_lat, car.g_vert, car.g_total, car.peak_g_total
	]
	_brake_phys_text.text = "Brake: %d%% | Regen: %.0f kW\nDecel: %.1f m/s² | Stop: %.1f m" % [
		int(round(car.brake_pressure_pct)), car.regen_power_kw, car.decel_mps2, car.est_stop_dist_m
	]

	var comfort: String = "SMOOTH"
	var j_col := Color(0.32, 0.90, 0.58)
	if car.jerk_total > 5.5:
		comfort = "HARSH"
		j_col = Color(1.0, 0.30, 0.28)
	elif car.jerk_total > 2.4:
		comfort = "FIRM"
		j_col = Color(1.0, 0.78, 0.22)
	_jerk_text.text = "Jerk: %.1f m/s³ (Lon %+.1f | Lat %+.1f) — %s" % [
		car.jerk_total, car.jerk_long, car.jerk_lat, comfort
	]
	_jerk_text.add_theme_color_override("font_color", j_col)
	_jerk_bar.value = clampf(car.jerk_total, 0.0, 10.0)

	_momentum_text.text = (
		"Lat Momentum: %+d kg·m/s  |  Fwd: %+d kg·m/s\n"
		+ "Yaw: %+.1f°/s  |  Slip: %+.1f°  |  Roll/Pitch: %+.1f°/%+.1f°"
	) % [
		int(round(car.lateral_momentum)),
		int(round(car.forward_momentum)),
		car.yaw_rate_deg,
		car.slip_angle_deg,
		car.body_roll_deg,
		car.body_pitch_deg,
	]

	_grip_text.text = "Grip  FL:%d%%  FR:%d%%  RL:%d%%  RR:%d%%  |  ABS: %s" % [
		int(round(car.wheel_grip[0] * 100.0)),
		int(round(car.wheel_grip[1] * 100.0)),
		int(round(car.wheel_grip[2] * 100.0)),
		int(round(car.wheel_grip[3] * 100.0)),
		"ACTIVE!" if car.abs_active else "OFF",
	]

	if world != null:
		var mem_mb: float = float(OS.get_static_memory_usage()) / (1024.0 * 1024.0)
		_info_label.text = "Block (%d,%d) • %d Chunks • Pool %dc/%dp/%da • %.0f MB • %d FPS" % [
			world.current_chunk.x,
			world.current_chunk.y,
			world.loaded_chunk_count,
			world.active_vehicle_count,
			world.active_ped_count,
			world.active_animal_count,
			mem_mb,
			Engine.get_frames_per_second(),
		]
		_director_label.text = "S1 %s\nS2 %s" % [world.ai_d1_summary, world.ai_gemma_summary]

	if car.last_decision.size() > 0:
		var ans: Dictionary = car.last_decision.get("answers", {})
		var ctrl: Dictionary = car.last_decision.get("controls", {})
		var st_ch: String = str(ans.get("steering", {}).get("choice", "?"))
		var pd_ch: String = str(ans.get("pedal", {}).get("choice", "?"))
		var haz: float = float(ans.get("hazard", {}).get("noul", 0.0)) * 100.0
		var tgt_kmh: float = float(car.last_decision.get("target_speed_kmh", 0.0))
		var c_str: float = float(ctrl.get("steer", 0.0))
		var c_thr: float = float(ctrl.get("throttle", 0.0)) * 100.0
		var c_brk: float = float(ctrl.get("brake", 0.0)) * 100.0
		var nav_str: String = "AUTO"
		if car.expert != null:
			var nc: int = car.expert.next_nav_cmd
			nav_str = "← LEFT" if nc < 0 else ("→ RIGHT" if nc > 0 else "↑ STRAIGHT")
		_decision_label.text = "%s (%.1fms) | Nav: %s | Tgt: %.0f km/h\n%s | %s | Haz %.0f%% | Steer %+.2f Thr %.0f%% Brk %.0f%%" % [
			str(car.last_decision.get("model", "fsd_v2")),
			car.last_latency_ms, nav_str, tgt_kmh, st_ch, pd_ch, haz, c_str, c_thr, c_brk
		]
