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
const ManhattanNavMapScript = preload("res://scripts/manhattan_nav_map.gd")
const NeuralWorldViewScript = preload("res://scripts/neural_world_view.gd")
const TLReticleOverlayScript = preload("res://scripts/tl_reticle_overlay.gd")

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

# Interactive Midtown Manhattan Navigation Map & Turn-by-Turn Banner
var _nav_banner: PanelContainer
var _nav_turn_label: Label
var _nav_dest_label: Label
var _nav_map: ManhattanNavMap
var _map_overlay: PanelContainer
var _map_poi_box: VBoxContainer
var _map_expanded: bool = false

# Live Team-Blue Tesla FSD Neural World View (100% Neural BEV Predictions — Zero Sim GT!)
var _neural_world_panel: PanelContainer
var _neural_world_view: Control
var _neural_world_expanded: bool = false

# Turn signal HUD arrows, Live Model Selector & One-Click FSD Issue Reporter button + toast
var _sig_left_lbl: Label
var _sig_right_lbl: Label
var _model_btn: Button
var _model_modal: PanelContainer
var _model_list_box: VBoxContainer
var _model_file_dialog: FileDialog
var _report_btn: Button
var _loop_btn: Button
var _retrain_btn: Button
var _retrain_style_idle: StyleBoxFlat
var _retrain_style_ready: StyleBoxFlat
var _report_toast_panel: PanelContainer
var _report_toast_lbl: Label

# Top-center AI Mistake Penalty & Improvement Scoreboard
var _score_card: PanelContainer
var _score_main_lbl: Label
var _score_sub_lbl: Label
var _score_flash_panel: PanelContainer
var _score_flash_lbl: Label
var _odo_label: Label
var _imu_ui_timer: float = 0.0
var _mono_font: SystemFont = null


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
		elif k.keycode == KEY_M:
			_toggle_expanded_map()
		elif k.keycode == KEY_N:
			_toggle_expanded_neural_world()
		elif k.keycode == KEY_K:
			_toggle_model_selector()
		elif k.keycode == KEY_ESCAPE and _model_modal != null and _model_modal.visible:
			_model_modal.visible = false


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
		+ "M : Nav Map   |   N : Neural World   |   K : Switch FSD Model   |   C : View   |   L : Light\n"
		+ "P : Engage FSD   |   E : Expert Driver   |   V : 9-Cams   |   1/2/3/0 : Nav (L/S/R/Auto)\n"
		+ "B : Report   |   G : Feedback Loop   |   T : Retrain   |   [ / ] : Blinkers"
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

	_mono_font = SystemFont.new()
	_mono_font.font_names = PackedStringArray(["SF Mono", "Menlo", "Monaco", "Courier New", "monospace"])

	_g_text = Label.new()
	_g_text.text = "Long G: +0.00 G\nLat  G: +0.00 G\nVert G: +1.00 G\nTotal :  0.00 G (Pk 0.00)"
	_g_text.add_theme_font_override("font", _mono_font)
	_g_text.add_theme_font_size_override("font_size", 13)
	_g_text.add_theme_color_override("font_color", Color(0.92, 0.96, 1.0))
	g_stats.add_child(_g_text)

	_brake_phys_text = Label.new()
	_brake_phys_text.text = "Brake:  0% | Regen:  0 kW\nDecel: 0.0 m/s² | Stop: 0.0 m"
	_brake_phys_text.add_theme_font_override("font", _mono_font)
	_brake_phys_text.add_theme_font_size_override("font_size", 12)
	_brake_phys_text.add_theme_color_override("font_color", Color(0.98, 0.64, 0.46))
	g_stats.add_child(_brake_phys_text)

	# Jerk & Ride Comfort Meter (key Autopilot smoothness signal!)
	_jerk_text = Label.new()
	_jerk_text.text = "Jerk: 0.0 m/s³ (Lon +0.0 | Lat +0.0) — SMOOTH"
	_jerk_text.add_theme_font_override("font", _mono_font)
	_jerk_text.add_theme_font_size_override("font_size", 13)
	_jerk_text.add_theme_color_override("font_color", Color(0.45, 0.92, 0.65))
	rv.add_child(_jerk_text)

	_jerk_bar = _make_bar(0.0, 10.0, 0.0, Color(0.24, 0.85, 0.55), 13)
	rv.add_child(_jerk_bar)

	# Momentum, Yaw, Slip & Attitude
	_momentum_text = Label.new()
	_momentum_text.text = (
		"Lat Mom:    +0 kg·m/s | Fwd:     +0 kg·m/s\n"
		+ "Yaw: +0.0°/s | Slip: +0.0° | R/P: +0.0°/+0.0°"
	)
	_momentum_text.add_theme_font_override("font", _mono_font)
	_momentum_text.add_theme_font_size_override("font_size", 12)
	_momentum_text.add_theme_color_override("font_color", Color(0.82, 0.89, 0.96))
	rv.add_child(_momentum_text)

	_grip_text = Label.new()
	_grip_text.text = "Grip  FL:100%  FR:100%  RL:100%  RR:100%  |  ABS: OFF"
	_grip_text.add_theme_font_override("font", _mono_font)
	_grip_text.add_theme_font_size_override("font_size", 12)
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
	cluster.offset_top = -144
	cluster.offset_bottom = -16
	cluster.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(cluster)

	var cluster_v := VBoxContainer.new()
	cluster_v.add_theme_constant_override("separation", 4)
	cluster.add_child(cluster_v)

	var ch := HBoxContainer.new()
	ch.add_theme_constant_override("separation", 16)
	ch.alignment = BoxContainer.ALIGNMENT_CENTER
	cluster_v.add_child(ch)

	var speed_box := VBoxContainer.new()
	speed_box.alignment = BoxContainer.ALIGNMENT_CENTER
	speed_box.custom_minimum_size = Vector2(138, 0)
	ch.add_child(speed_box)

	var gear_sig_row := HBoxContainer.new()
	gear_sig_row.alignment = BoxContainer.ALIGNMENT_CENTER
	gear_sig_row.add_theme_constant_override("separation", 8)
	speed_box.add_child(gear_sig_row)

	_sig_left_lbl = Label.new()
	_sig_left_lbl.text = "◀"
	_sig_left_lbl.add_theme_font_size_override("font_size", 16)
	_sig_left_lbl.add_theme_color_override("font_color", Color(0.20, 0.25, 0.30, 0.55))
	gear_sig_row.add_child(_sig_left_lbl)

	_gear_label = Label.new()
	_gear_label.text = "P  R  N  [D]"
	_gear_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_gear_label.add_theme_font_size_override("font_size", 11)
	_gear_label.add_theme_color_override("font_color", Color(0.55, 0.65, 0.78))
	gear_sig_row.add_child(_gear_label)

	_sig_right_lbl = Label.new()
	_sig_right_lbl.text = "▶"
	_sig_right_lbl.add_theme_font_size_override("font_size", 16)
	_sig_right_lbl.add_theme_color_override("font_color", Color(0.20, 0.25, 0.30, 0.55))
	gear_sig_row.add_child(_sig_right_lbl)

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

	var odo_sep := HSeparator.new()
	cluster_v.add_child(odo_sep)

	_odo_label = Label.new()
	_odo_label.text = "ODO  TRAIN: 0.00 mi  •  TEST: 0.00 mi  •  NEW: +0.00 mi  •  TRIP: 0.00 mi"
	_odo_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_odo_label.add_theme_font_size_override("font_size", 11)
	_odo_label.add_theme_color_override("font_color", Color(0.74, 0.86, 0.96))
	cluster_v.add_child(_odo_label)

	# --- BOTTOM-CENTER: Live FSD Model Switcher + Feedback & One-Click Retrain Stack ---
	_model_btn = Button.new()
	_model_btn.text = "◈ Model: FSD v5.2 ▾ [K]"
	_model_btn.tooltip_text = "Hot-swap between FSD v5.2, v4.0, v3.0, v2.3–v2.0 or load any custom .onnx file live!"
	_model_btn.anchor_left = 0.0
	_model_btn.anchor_right = 0.0
	_model_btn.anchor_top = 1.0
	_model_btn.anchor_bottom = 1.0
	_model_btn.offset_left = 502
	_model_btn.offset_right = 720
	_model_btn.offset_top = -188
	_model_btn.offset_bottom = -150
	_model_btn.add_theme_font_size_override("font_size", 12)
	_model_btn.add_theme_color_override("font_color", Color(0.84, 0.96, 1.0))
	var mdl_norm := _make_card_style(Color(0.05, 0.16, 0.28, 0.94), Color(0.14, 0.72, 0.98, 0.92), 9)
	var mdl_hov := _make_card_style(Color(0.08, 0.24, 0.42, 0.98), Color(0.32, 0.84, 1.0, 1.0), 9)
	_model_btn.add_theme_stylebox_override("normal", mdl_norm)
	_model_btn.add_theme_stylebox_override("hover", mdl_hov)
	_model_btn.add_theme_stylebox_override("pressed", mdl_hov)
	_model_btn.focus_mode = Control.FOCUS_NONE
	_model_btn.pressed.connect(_toggle_model_selector)
	root.add_child(_model_btn)

	_retrain_btn = Button.new()
	_retrain_btn.text = "⚡ Retrain Model [T]"
	_retrain_btn.tooltip_text = "One-click retrain on all collected reports & live feedback in Terminal, then auto-relaunch simulator!"
	_retrain_btn.anchor_left = 0.0
	_retrain_btn.anchor_right = 0.0
	_retrain_btn.anchor_top = 1.0
	_retrain_btn.anchor_bottom = 1.0
	_retrain_btn.offset_left = 502
	_retrain_btn.offset_right = 720
	_retrain_btn.offset_top = -144
	_retrain_btn.offset_bottom = -106
	_retrain_btn.add_theme_font_size_override("font_size", 12)
	_retrain_btn.add_theme_color_override("font_color", Color(1.0, 0.96, 0.86))
	_retrain_style_idle = _make_card_style(Color(0.10, 0.16, 0.30, 0.92), Color(0.32, 0.56, 0.96, 0.85), 9)
	_retrain_style_ready = _make_card_style(Color(0.56, 0.34, 0.04, 0.95), Color(1.0, 0.78, 0.24, 1.0), 9)
	var ret_hov := _make_card_style(Color(0.72, 0.44, 0.06, 0.98), Color(1.0, 0.88, 0.42, 1.0), 9)
	_retrain_btn.add_theme_stylebox_override("normal", _retrain_style_idle)
	_retrain_btn.add_theme_stylebox_override("hover", ret_hov)
	_retrain_btn.add_theme_stylebox_override("pressed", ret_hov)
	_retrain_btn.focus_mode = Control.FOCUS_NONE
	_retrain_btn.pressed.connect(func():
		if car != null:
			car.launch_one_click_retrain()
	)
	root.add_child(_retrain_btn)

	_report_btn = Button.new()
	_report_btn.text = "⚑ Report FSD [B]"
	_report_btn.tooltip_text = "Snapshot 20 frames (pre+post) + screenshot labeled with Expert Teacher for next training run!"
	_report_btn.anchor_left = 0.0
	_report_btn.anchor_right = 0.0
	_report_btn.anchor_top = 1.0
	_report_btn.anchor_bottom = 1.0
	_report_btn.offset_left = 502
	_report_btn.offset_right = 720
	_report_btn.offset_top = -100
	_report_btn.offset_bottom = -62
	_report_btn.add_theme_font_size_override("font_size", 12)
	_report_btn.add_theme_color_override("font_color", Color(1.0, 0.94, 0.90))
	var rep_normal := _make_card_style(Color(0.55, 0.14, 0.14, 0.92), Color(1.0, 0.42, 0.32, 0.85), 9)
	var rep_hover := _make_card_style(Color(0.72, 0.18, 0.18, 0.96), Color(1.0, 0.56, 0.40, 1.0), 9)
	var rep_press := _make_card_style(Color(0.85, 0.26, 0.16, 1.0), Color(1.0, 0.78, 0.45, 1.0), 9)
	_report_btn.add_theme_stylebox_override("normal", rep_normal)
	_report_btn.add_theme_stylebox_override("hover", rep_hover)
	_report_btn.add_theme_stylebox_override("pressed", rep_press)
	_report_btn.focus_mode = Control.FOCUS_NONE
	_report_btn.pressed.connect(func():
		if car != null:
			car.report_fsd_issue("")
	)
	root.add_child(_report_btn)

	_loop_btn = Button.new()
	_loop_btn.text = "⟳ Loop: ON (+0)"
	_loop_btn.tooltip_text = "Continuous Feedback Loop [G]: auto-collects FSD/Teacher data & auto-rescues when stuck!"
	_loop_btn.anchor_left = 0.0
	_loop_btn.anchor_right = 0.0
	_loop_btn.anchor_top = 1.0
	_loop_btn.anchor_bottom = 1.0
	_loop_btn.offset_left = 502
	_loop_btn.offset_right = 720
	_loop_btn.offset_top = -56
	_loop_btn.offset_bottom = -18
	_loop_btn.add_theme_font_size_override("font_size", 12)
	_loop_btn.add_theme_color_override("font_color", Color(0.84, 1.0, 0.92))
	var lp_on := _make_card_style(Color(0.06, 0.24, 0.16, 0.92), Color(0.22, 0.86, 0.54, 0.85), 9)
	var lp_hov := _make_card_style(Color(0.10, 0.34, 0.22, 0.96), Color(0.32, 0.96, 0.64, 1.0), 9)
	_loop_btn.add_theme_stylebox_override("normal", lp_on)
	_loop_btn.add_theme_stylebox_override("hover", lp_hov)
	_loop_btn.add_theme_stylebox_override("pressed", lp_hov)
	_loop_btn.focus_mode = Control.FOCUS_NONE
	_loop_btn.pressed.connect(func():
		if car != null:
			car.toggle_live_feedback_loop()
	)
	root.add_child(_loop_btn)

	_report_toast_panel = PanelContainer.new()
	_report_toast_panel.add_theme_stylebox_override("panel", _make_card_style(Color(0.06, 0.16, 0.10, 0.94), Color(0.24, 0.88, 0.52, 0.90), 10))
	_report_toast_panel.anchor_left = 0.0
	_report_toast_panel.anchor_right = 0.0
	_report_toast_panel.anchor_top = 1.0
	_report_toast_panel.anchor_bottom = 1.0
	_report_toast_panel.offset_left = 18
	_report_toast_panel.offset_right = 720
	_report_toast_panel.offset_top = -234
	_report_toast_panel.offset_bottom = -196
	_report_toast_panel.visible = false
	_report_toast_panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_report_toast_panel)

	_report_toast_lbl = Label.new()
	_report_toast_lbl.text = ""
	_report_toast_lbl.add_theme_font_size_override("font_size", 12)
	_report_toast_lbl.add_theme_color_override("font_color", Color(0.84, 1.0, 0.90))
	_report_toast_panel.add_child(_report_toast_lbl)

	# --- TOP-CENTER: Live AI Mistake Penalty & Improvement Scoreboard ---
	_score_card = PanelContainer.new()
	_score_card.add_theme_stylebox_override("panel", _make_card_style(Color(0.05, 0.075, 0.12, 0.88), Color(0.32, 0.54, 0.86, 0.70), 10))
	_score_card.position = Vector2(452, 16)
	_score_card.custom_minimum_size = Vector2(296, 0)
	_score_card.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_score_card)

	var scv := VBoxContainer.new()
	scv.add_theme_constant_override("separation", 2)
	_score_card.add_child(scv)

	_score_main_lbl = Label.new()
	_score_main_lbl.text = "AI SCORE: +0  |  IMP: +0  |  PEN: -0"
	_score_main_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_score_main_lbl.add_theme_font_size_override("font_size", 12)
	_score_main_lbl.add_theme_color_override("font_color", Color(0.42, 0.94, 0.66))
	scv.add_child(_score_main_lbl)

	_score_sub_lbl = Label.new()
	_score_sub_lbl.text = "Mistakes: Ped 0 • Car 0 • Curb 0 • Red 0 • Stk 0"
	_score_sub_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_score_sub_lbl.add_theme_font_size_override("font_size", 11)
	_score_sub_lbl.add_theme_color_override("font_color", Color(0.76, 0.84, 0.92))
	scv.add_child(_score_sub_lbl)

	_score_flash_panel = PanelContainer.new()
	_score_flash_panel.add_theme_stylebox_override("panel", _make_card_style(Color(0.10, 0.05, 0.06, 0.92), Color(1.0, 0.36, 0.30, 0.90), 8))
	_score_flash_panel.position = Vector2(452, 74)
	_score_flash_panel.custom_minimum_size = Vector2(296, 0)
	_score_flash_panel.visible = false
	_score_flash_panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_score_flash_panel)

	_score_flash_lbl = Label.new()
	_score_flash_lbl.text = ""
	_score_flash_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_score_flash_lbl.add_theme_font_size_override("font_size", 11)
	_score_flash_lbl.add_theme_color_override("font_color", Color(1.0, 0.88, 0.86))
	_score_flash_panel.add_child(_score_flash_lbl)

	# --- TOP-LEFT (BELOW HELP): Tesla Turn-by-Turn Manhattan Navigation Pill ---
	_nav_banner = PanelContainer.new()
	_nav_banner.add_theme_stylebox_override("panel", _make_card_style(Color(0.04, 0.08, 0.16, 0.92), Color(0.22, 0.68, 1.0, 0.78), 12))
	_nav_banner.position = Vector2(16, 198)
	_nav_banner.custom_minimum_size = Vector2(360, 0)
	_nav_banner.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_nav_banner)

	var nbv := VBoxContainer.new()
	nbv.add_theme_constant_override("separation", 2)
	_nav_banner.add_child(nbv)

	_nav_turn_label = Label.new()
	_nav_turn_label.text = "↑ Computing Midtown Manhattan Route..."
	_nav_turn_label.add_theme_font_size_override("font_size", 14)
	_nav_turn_label.add_theme_color_override("font_color", Color(0.32, 0.86, 1.0))
	nbv.add_child(_nav_turn_label)

	_nav_dest_label = Label.new()
	_nav_dest_label.text = "Destination: Times Square  •  Press [M] for Interactive Map"
	_nav_dest_label.add_theme_font_size_override("font_size", 11)
	_nav_dest_label.add_theme_color_override("font_color", Color(0.84, 0.90, 0.96))
	nbv.add_child(_nav_dest_label)

	# --- MIDDLE-LEFT: Live Midtown Manhattan GIS Minimap (Click or press [M] to expand!) ---
	_map_overlay = PanelContainer.new()
	_map_overlay.add_theme_stylebox_override("panel", _make_card_style(Color(0.03, 0.045, 0.075, 0.95), Color(0.26, 0.56, 0.92, 0.80), 12))
	_map_overlay.position = Vector2(16, 256)
	_map_overlay.size = Vector2(280, 206)
	_map_overlay.clip_contents = true
	root.add_child(_map_overlay)

	var map_hbox := HBoxContainer.new()
	map_hbox.add_theme_constant_override("separation", 10)
	map_hbox.clip_contents = true
	_map_overlay.add_child(map_hbox)

	_nav_map = ManhattanNavMapScript.new()
	_nav_map.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_nav_map.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_nav_map.clip_contents = true
	_nav_map.mouse_filter = Control.MOUSE_FILTER_STOP
	map_hbox.add_child(_nav_map)

	_map_poi_box = VBoxContainer.new()
	_map_poi_box.custom_minimum_size = Vector2(215, 0)
	_map_poi_box.add_theme_constant_override("separation", 6)
	_map_poi_box.visible = false
	map_hbox.add_child(_map_poi_box)

	var poi_hdr := Label.new()
	poi_hdr.text = "NYC DESTINATIONS"
	poi_hdr.add_theme_font_size_override("font_size", 13)
	poi_hdr.add_theme_color_override("font_color", Color(0.45, 0.84, 1.0))
	_map_poi_box.add_child(poi_hdr)

	if world != null and world.graph != null and world.graph.loaded:
		_nav_map.setup(world.graph, car, car.expert if car != null else null)
		_nav_map.destination_selected.connect(_on_map_destination_selected)
		_nav_map.start_selected.connect(_on_map_start_selected)
		_nav_map.toggle_expand_requested.connect(_toggle_expanded_map)
		for poi in world.graph.pois:
			var btn := Button.new()
			btn.text = "%s" % str(poi["name"])
			btn.tooltip_text = str(poi["subtitle"])
			btn.alignment = HORIZONTAL_ALIGNMENT_LEFT
			btn.add_theme_font_size_override("font_size", 12)
			var p_nid: int = int(poi["node_id"])
			var p_name: String = str(poi["name"])
			btn.pressed.connect(func(): _on_map_destination_selected(p_nid, p_name))
			_map_poi_box.add_child(btn)

	var close_btn := Button.new()
	close_btn.text = "Close Map [M]"
	close_btn.add_theme_font_size_override("font_size", 12)
	close_btn.pressed.connect(_toggle_expanded_map)
	_map_poi_box.add_child(close_btn)

	# --- LOWER-LEFT: Live Team-Blue Tesla FSD Neural World View (Click or press [N] to expand!) ---
	_neural_world_panel = PanelContainer.new()
	_neural_world_panel.add_theme_stylebox_override("panel", _make_card_style(Color(0.025, 0.045, 0.085, 0.95), Color(0.18, 0.64, 1.0, 0.85), 12))
	_neural_world_panel.position = Vector2(16, 472)
	_neural_world_panel.size = Vector2(280, 270)
	_neural_world_panel.clip_contents = true
	root.add_child(_neural_world_panel)

	_neural_world_view = NeuralWorldViewScript.new()
	_neural_world_view.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_neural_world_view.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_neural_world_view.setup(car)
	_neural_world_view.toggle_expand_requested.connect(_toggle_expanded_neural_world)
	_neural_world_panel.add_child(_neural_world_view)

	# --- CENTER MODAL: Live Team-Blue FSD Model Selector ([K] or click Model pill!) ---
	_model_modal = PanelContainer.new()
	_model_modal.add_theme_stylebox_override("panel", _make_card_style(Color(0.035, 0.055, 0.095, 0.97), Color(0.16, 0.72, 0.98, 0.92), 14))
	_model_modal.anchor_left = 0.5
	_model_modal.anchor_right = 0.5
	_model_modal.anchor_top = 0.5
	_model_modal.anchor_bottom = 0.5
	_model_modal.offset_left = -310
	_model_modal.offset_right = 310
	_model_modal.offset_top = -270
	_model_modal.offset_bottom = 270
	_model_modal.visible = false
	root.add_child(_model_modal)

	var mv := VBoxContainer.new()
	mv.add_theme_constant_override("separation", 8)
	_model_modal.add_child(mv)

	var m_hdr_row := HBoxContainer.new()
	mv.add_child(m_hdr_row)

	var m_title := Label.new()
	m_title.text = "TESLA FSD MODEL SELECTOR  •  LIVE ZERO-COPY HOT-SWAP"
	m_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	m_title.add_theme_font_size_override("font_size", 14)
	m_title.add_theme_color_override("font_color", Color(0.28, 0.82, 1.0))
	m_hdr_row.add_child(m_title)

	var m_close := Button.new()
	m_close.text = "✕ Close [K]"
	m_close.focus_mode = Control.FOCUS_NONE
	m_close.add_theme_font_size_override("font_size", 12)
	m_close.pressed.connect(func(): _model_modal.visible = false)
	m_hdr_row.add_child(m_close)

	var m_sub := Label.new()
	m_sub.text = "Select any released ONNX model to drive the Model Y live in zero-copy Rust, or browse for a custom .onnx file."
	m_sub.add_theme_font_size_override("font_size", 11)
	m_sub.add_theme_color_override("font_color", Color(0.70, 0.78, 0.88))
	m_sub.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	mv.add_child(m_sub)

	var m_scroll := ScrollContainer.new()
	m_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	m_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	mv.add_child(m_scroll)

	_model_list_box = VBoxContainer.new()
	_model_list_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_model_list_box.add_theme_constant_override("separation", 6)
	m_scroll.add_child(_model_list_box)

	var m_foot := HBoxContainer.new()
	m_foot.add_theme_constant_override("separation", 8)
	mv.add_child(m_foot)

	var browse_btn := Button.new()
	browse_btn.text = "📂 Load Custom .onnx File..."
	browse_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	browse_btn.focus_mode = Control.FOCUS_NONE
	browse_btn.add_theme_font_size_override("font_size", 12)
	browse_btn.add_theme_color_override("font_color", Color(0.86, 0.96, 1.0))
	browse_btn.add_theme_stylebox_override("normal", _make_card_style(Color(0.06, 0.18, 0.30, 0.94), Color(0.20, 0.74, 1.0, 0.88), 8))
	browse_btn.add_theme_stylebox_override("hover", _make_card_style(Color(0.10, 0.28, 0.46, 0.98), Color(0.38, 0.86, 1.0, 1.0), 8))
	browse_btn.pressed.connect(func():
		if _model_file_dialog != null:
			_model_file_dialog.popup_centered_ratio(0.62)
	)
	m_foot.add_child(browse_btn)

	_model_file_dialog = FileDialog.new()
	_model_file_dialog.file_mode = FileDialog.FILE_MODE_OPEN_FILE
	_model_file_dialog.access = FileDialog.ACCESS_FILESYSTEM
	_model_file_dialog.title = "Select an FSD ONNX Model (.onnx)"
	_model_file_dialog.filters = PackedStringArray(["*.onnx ; ONNX Neural Model"])
	_model_file_dialog.file_selected.connect(func(sel_path: String):
		if car != null:
			var res: Dictionary = car.switch_fsd_model(sel_path, sel_path.get_file().get_basename(), "custom:" + sel_path.get_file())
			if bool(res.get("ok", false)):
				_rebuild_model_selector_list()
				_model_modal.visible = false
	)
	root.add_child(_model_file_dialog)


func _toggle_model_selector() -> void:
	if _model_modal == null:
		return
	_model_modal.visible = not _model_modal.visible
	if _model_modal.visible:
		_rebuild_model_selector_list()
		_model_modal.move_to_front()


func _rebuild_model_selector_list() -> void:
	if _model_list_box == null or car == null:
		return
	for ch in _model_list_box.get_children():
		ch.queue_free()
	var models: Array[Dictionary] = car.get_available_fsd_models()
	if models.is_empty():
		var empty_l := Label.new()
		empty_l.text = "No .onnx models found in models/ or artifacts/. Click 'Load Custom .onnx File...' below."
		empty_l.add_theme_font_size_override("font_size", 12)
		empty_l.add_theme_color_override("font_color", Color(1.0, 0.65, 0.40))
		empty_l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		_model_list_box.add_child(empty_l)
		return

	for m in models:
		var m_path: String = str(m.get("path", ""))
		var m_id: String = str(m.get("id", ""))
		var m_short: String = str(m.get("short", m_id))
		var is_active: bool = (m_path == car.active_model_path)
		var btn := Button.new()
		btn.alignment = HORIZONTAL_ALIGNMENT_LEFT
		btn.focus_mode = Control.FOCUS_NONE
		btn.text = "%s%s   [%s]\n%s" % [
			"● ACTIVE  " if is_active else "○ ",
			str(m.get("label", m_short)),
			str(m.get("badge", "")),
			str(m.get("desc", m_path.get_file())),
		]
		btn.add_theme_font_size_override("font_size", 12)
		btn.add_theme_color_override("font_color", Color(0.95, 0.99, 1.0) if is_active else Color(0.80, 0.88, 0.96))
		var bg_c: Color = Color(0.06, 0.22, 0.36, 0.96) if is_active else Color(0.055, 0.085, 0.14, 0.92)
		var bd_c: Color = Color(0.20, 0.80, 1.0, 1.0) if is_active else Color(0.24, 0.34, 0.48, 0.70)
		btn.add_theme_stylebox_override("normal", _make_card_style(bg_c, bd_c, 9))
		btn.add_theme_stylebox_override("hover", _make_card_style(Color(0.09, 0.26, 0.44, 0.98), Color(0.36, 0.86, 1.0, 1.0), 9))
		btn.add_theme_stylebox_override("pressed", _make_card_style(Color(0.12, 0.32, 0.52, 1.0), Color(0.50, 0.92, 1.0, 1.0), 9))
		btn.pressed.connect(func():
			var res: Dictionary = car.switch_fsd_model(m_path, m_short, m_id)
			if bool(res.get("ok", false)):
				_rebuild_model_selector_list()
				_model_modal.visible = false
		)
		_model_list_box.add_child(btn)


func _toggle_expanded_neural_world() -> void:
	if _neural_world_panel == null or _neural_world_view == null:
		return
	_neural_world_expanded = not _neural_world_expanded
	_neural_world_view.expanded = _neural_world_expanded
	if _neural_world_expanded:
		_neural_world_panel.position = Vector2(16, 200)
		_neural_world_panel.size = Vector2(540, 540)
		_neural_world_panel.move_to_front()
	else:
		_neural_world_panel.position = Vector2(16, 472)
		_neural_world_panel.size = Vector2(280, 270)


func _toggle_expanded_map() -> void:
	if _map_overlay == null or _nav_map == null:
		return
	_map_expanded = not _map_expanded
	_nav_map.set_expanded(_map_expanded)
	_map_poi_box.visible = _map_expanded
	if _map_expanded:
		var vp_sz: Vector2 = get_viewport().get_visible_rect().size
		_map_overlay.position = Vector2(36, 36)
		_map_overlay.size = Vector2(maxf(720.0, vp_sz.x - 72.0), maxf(540.0, vp_sz.y - 72.0))
	else:
		_map_overlay.position = Vector2(16, 256)
		_map_overlay.size = Vector2(280, 206)


func _on_map_destination_selected(node_id: int, label: String) -> void:
	if car != null and car.expert != null:
		car.expert.set_destination_node(node_id, label)
		if _map_expanded:
			_toggle_expanded_map()


func _on_map_start_selected(node_id: int, _label: String) -> void:
	if car != null and car.has_method("teleport_to_graph_node"):
		car.teleport_to_graph_node(node_id)
		if _map_expanded:
			_toggle_expanded_map()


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
	if cam_name == "front_main":
		var reticle := TLReticleOverlayScript.new()
		reticle.set_anchors_preset(Control.PRESET_FULL_RECT)
		reticle.setup(car)
		tr.add_child(reticle)
	box.add_child(tr)
	_cam_rects[cam_name] = tr
	return box


func _nz(v: float, eps: float = 0.005) -> float:
	return 0.0 if absf(v) < eps else v


func _process(delta: float) -> void:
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

	# Digital Dual Odometer (Training Miles vs. Testing Miles + Retrain-Ready indicator!)
	if _odo_label != null:
		var new_reps: int = maxi(0, car.bug_report_count - car.odo_last_trained_reports)
		var retrain_ready: bool = (car.odo_pending_feedback_miles >= 1.5) or (new_reps >= 15)
		var ready_tag: String = "  ⚡RETRAIN READY" if retrain_ready else ""
		_odo_label.text = "ODO  TRAIN: %.2f mi  |  TEST: %.2f mi  |  NEW: +%.2f mi  |  TRIP: %.2f%s" % [
			car.odo_training_miles,
			car.odo_testing_fsd_miles,
			car.odo_pending_feedback_miles,
			car.odo_trip_miles,
			ready_tag,
		]
		_odo_label.add_theme_color_override("font_color", Color(1.0, 0.82, 0.32) if retrain_ready else Color(0.74, 0.86, 0.96))

	if car.auto_reverse_active:
		_mode_badge.text = "⟲ AUTO-REVERSE [R] (clearing obstacle)"
		_mode_badge.add_theme_color_override("font_color", Color(0.32, 0.92, 1.0))
	elif car.auto_teacher_rescue_active:
		_mode_badge.text = "⚡ AUTO-TEACHER RESCUE (driving + learning)"
		_mode_badge.add_theme_color_override("font_color", Color(1.0, 0.78, 0.20))
	elif car.autopilot_enabled:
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

	# Live green Tesla turn-signal HUD arrows (synced with 3D exterior amber blinkers)
	if _sig_left_lbl != null and _sig_right_lbl != null:
		var l_on: bool = (car.turn_signal_dir < 0) and car.turn_signal_blink_on
		var r_on: bool = (car.turn_signal_dir > 0) and car.turn_signal_blink_on
		_sig_left_lbl.add_theme_color_override("font_color", Color(0.16, 0.96, 0.44, 1.0) if l_on else Color(0.20, 0.25, 0.30, 0.45))
		_sig_right_lbl.add_theme_color_override("font_color", Color(0.16, 0.96, 0.44, 1.0) if r_on else Color(0.20, 0.25, 0.30, 0.45))

	# One-click Retrain, Issue Reporter, & Feedback Loop button states
	if _retrain_btn != null:
		var new_reps_r: int = maxi(0, car.bug_report_count - car.odo_last_trained_reports)
		var ready_r: bool = (car.odo_pending_feedback_miles >= 1.5) or (new_reps_r >= 15)
		_retrain_btn.add_theme_stylebox_override("normal", _retrain_style_ready if ready_r else _retrain_style_idle)
		if car._retrain_launching:
			_retrain_btn.text = "⚡ Launching Retrain..."
		elif ready_r:
			_retrain_btn.text = "⚡ Retrain NOW [T] (+%.1fmi)" % car.odo_pending_feedback_miles
		else:
			_retrain_btn.text = "⚡ Retrain Model [T]"
	if _report_btn != null:
		if car.bug_report_count > 0:
			_report_btn.text = "⚑ Report FSD [B] (%d)" % car.bug_report_count
		else:
			_report_btn.text = "⚑ Report FSD [B]"
	if _model_btn != null:
		var lbl_s: String = car.active_model_label if not car.active_model_label.is_empty() else "Select Model"
		_model_btn.text = "◈ Model: %s ▾ [K]" % lbl_s
	if _loop_btn != null:
		if car.auto_teacher_rescue_active:
			_loop_btn.text = "⚡ RESCUE #%d (+%d)" % [car.auto_rescue_count, car.live_feedback_frames]
			_loop_btn.add_theme_color_override("font_color", Color(1.0, 0.88, 0.35))
		elif car.live_feedback_enabled:
			var r_str: String = (" • %dr" % car.auto_rescue_count) if car.auto_rescue_count > 0 else ""
			_loop_btn.text = "⟳ Loop: ON (+%d%s)" % [car.live_feedback_frames, r_str]
			_loop_btn.add_theme_color_override("font_color", Color(0.84, 1.0, 0.92))
		else:
			_loop_btn.text = "⟳ Loop: OFF (%d)" % car.live_feedback_frames
			_loop_btn.add_theme_color_override("font_color", Color(0.65, 0.70, 0.76))
	if _report_toast_panel != null and _report_toast_lbl != null:
		if car.bug_report_toast_timer > 0.0 and not car.bug_report_toast_text.is_empty():
			_report_toast_panel.visible = true
			_report_toast_lbl.text = car.bug_report_toast_text
		else:
			_report_toast_panel.visible = false

	# Live AI Mistake Penalty & Improvement Scoreboard
	if _score_main_lbl != null and _score_sub_lbl != null:
		var fix_tag: String = (" | Fix %.0f%%" % car.last_retrain_improvement_pct) if car.last_retrain_improvement_pct >= 0.0 else ""
		_score_main_lbl.text = "AI SCORE: %+d | IMP +%d | PEN -%d%s" % [
			car.fsd_score, car.fsd_improvement_score, car.fsd_penalty_score, fix_tag
		]
		var sc_col: Color = Color(0.32, 0.94, 0.58) if car.fsd_score >= 0 else Color(1.0, 0.36, 0.32)
		_score_main_lbl.add_theme_color_override("font_color", sc_col)
		var mc: Dictionary = car.mistake_counts
		_score_sub_lbl.text = "Mistakes: Ped %d • Car %d • Curb %d • Red %d • Stk %d" % [
			int(mc.get("pedestrian", 0)),
			int(mc.get("vehicle", 0)),
			int(mc.get("curb", 0)),
			int(mc.get("red_light", 0)),
			int(mc.get("stuck", 0)) + int(mc.get("off_route", 0)),
		]
	if _score_flash_panel != null and _score_flash_lbl != null:
		if car.score_event_timer > 0.0 and not car.score_event_text.is_empty():
			_score_flash_panel.visible = true
			_score_flash_lbl.text = car.score_event_text
			_score_flash_lbl.add_theme_color_override("font_color", car.score_event_color)
		else:
			_score_flash_panel.visible = false

	# --- Update Right-Side Live 6-DOF Physics / IMU / G-Force Telemetry ---
	# Smooth 60 FPS G-meter graphic + calm 10 Hz monospace text refresh (zero flicker!)
	if _g_meter != null:
		_g_meter.update_g(car.g_lat, car.g_long, car.g_total, car.g_history)

	_imu_ui_timer += delta
	if _imu_ui_timer >= 0.10:
		_imu_ui_timer = 0.0
		var gl: float = _nz(car.g_long, 0.008)
		var ga: float = _nz(car.g_lat, 0.008)
		var gv: float = _nz(car.g_vert, 0.008)
		var gt: float = _nz(car.g_total, 0.008)
		var jl: float = _nz(car.jerk_long, 0.08)
		var ja: float = _nz(car.jerk_lat, 0.08)
		var jt: float = _nz(car.jerk_total, 0.08)
		var lat_m: int = 0 if absf(car.lateral_momentum) < 15.0 else int(round(car.lateral_momentum))
		var fwd_m: int = 0 if absf(car.forward_momentum) < 15.0 else int(round(car.forward_momentum))

		_g_text.text = "Long G: %+.2f G\nLat  G: %+.2f G\nVert G: %+.2f G\nTotal :  %.2f G (Pk %.2f)" % [
			gl, ga, gv, gt, car.peak_g_total
		]
		var brk_pct: int = 0 if car.speed_kmh < 0.35 and not car.autopilot_enabled and not car.expert_enabled else int(round(car.brake_pressure_pct))
		_brake_phys_text.text = "Brake: %2d%% | Regen: %2.0f kW\nDecel: %.1f m/s² | Stop: %.1f m" % [
			brk_pct, car.regen_power_kw, _nz(car.decel_mps2, 0.08), _nz(car.est_stop_dist_m, 0.08)
		]

		var comfort: String = "SMOOTH"
		var j_col := Color(0.32, 0.90, 0.58)
		if jt > 5.5:
			comfort = "HARSH"
			j_col = Color(1.0, 0.30, 0.28)
		elif jt > 2.4:
			comfort = "FIRM"
			j_col = Color(1.0, 0.78, 0.22)
		_jerk_text.text = "Jerk: %.1f m/s³ (Lon %+.1f | Lat %+.1f) — %s" % [jt, jl, ja, comfort]
		_jerk_text.add_theme_color_override("font_color", j_col)
		_jerk_bar.value = clampf(jt, 0.0, 10.0)

		_momentum_text.text = (
			"Lat Mom: %+5d kg·m/s | Fwd: %+6d kg·m/s\n"
			+ "Yaw: %+.1f°/s | Slip: %+.1f° | R/P: %+.1f°/%+.1f°"
		) % [
			lat_m,
			fwd_m,
			_nz(car.yaw_rate_deg, 0.08),
			_nz(car.slip_angle_deg, 0.08),
			_nz(car.body_roll_deg, 0.08),
			_nz(car.body_pitch_deg, 0.08),
		]

		_grip_text.text = "Grip  FL:%3d%% FR:%3d%% RL:%3d%% RR:%3d%% | ABS: %s" % [
			int(round(car.wheel_grip[0] * 100.0)),
			int(round(car.wheel_grip[1] * 100.0)),
			int(round(car.wheel_grip[2] * 100.0)),
			int(round(car.wheel_grip[3] * 100.0)),
			"ACTIVE!" if car.abs_active else "OFF",
		]

	if world != null:
		var mem_mb: float = float(OS.get_static_memory_usage()) / (1024.0 * 1024.0)
		_info_label.text = "%s • %s • %d Bldgs • %dc/%dp • %.0f MB • %d FPS" % [
			world.current_street_name,
			world.current_neighborhood,
			world.loaded_chunk_count,
			world.active_vehicle_count,
			world.active_ped_count,
			mem_mb,
			Engine.get_frames_per_second(),
		]
		_director_label.text = "%s\n%s" % [world.ai_d1_summary, world.ai_gemma_summary]

	if car.expert != null and _nav_turn_label != null and _nav_dest_label != null:
		_nav_turn_label.text = car.expert.next_turn_text
		_nav_dest_label.text = "Dest: %s (%.0fm remaining)  •  Press [M] for Full Map" % [
			car.expert.destination_name, car.expert.remaining_dist_m
		]
		if _nav_map != null and _nav_map.expert == null:
			_nav_map.expert = car.expert

	if car.expert != null:
		var lane_err_m: float = car.expert.last_lane_error_m
		var ped_tag: String = "PED %.1fm!" % car.expert.last_pedestrian_dist_m if car.expert.last_pedestrian_ahead else ("RED STOP" if car.expert.last_red_light else "CLEAR")
		var nav_str: String = "← LEFT" if car.expert.next_nav_cmd < 0 else ("→ RIGHT" if car.expert.next_nav_cmd > 0 else "↑ STRAIGHT")
		if car.last_decision.size() > 0 and car.autopilot_enabled:
			var ans: Dictionary = car.last_decision.get("answers", {})
			var ctrl: Dictionary = car.last_decision.get("controls", {})
			var st_ch: String = str(ans.get("steering", {}).get("choice", "?"))
			var pd_ch: String = str(ans.get("pedal", {}).get("choice", "?"))
			var haz: float = float(ans.get("hazard", {}).get("noul", 0.0)) * 100.0
			var tgt_kmh: float = float(car.last_decision.get("target_speed_kmh", 0.0))
			var c_str: float = float(ctrl.get("steer", 0.0))
			var c_thr: float = float(ctrl.get("throttle", 0.0)) * 100.0
			var c_brk: float = float(ctrl.get("brake", 0.0)) * 100.0
			var tl_tag: String = ""
			if car.last_decision.has("tl_class"):
				var tlc: int = int(car.last_decision.get("tl_class", 0))
				var tlp: float = float(car.last_decision.get("tl_red_prob", 0.0)) if tlc == 2 else (float(car.last_decision.get("tl_yellow_prob", 0.0)) if tlc == 1 else float(car.last_decision.get("tl_green_prob", 1.0)))
				var loc_tag: String = ("@" if car.last_tl_vis_prob >= 0.42 else "")
				tl_tag = " | TL%s:%s %.0f%%" % [loc_tag, ["GRN", "YEL", "RED"][clampi(tlc, 0, 2)], tlp * 100.0]
			_decision_label.text = "%s (%.1fms) | %s | Lane %.2fm%s\n%s | %s | Haz %.0f%% | Tgt %.0f | St %+.2f Thr %.0f%% Brk %.0f%%" % [
				str(car.last_decision.get("model", "fsd_v3")),
				car.last_latency_ms, nav_str, lane_err_m, tl_tag if not tl_tag.is_empty() else (" | " + ped_tag), st_ch, pd_ch, haz, tgt_kmh, c_str, c_thr, c_brk
			]
		else:
			_decision_label.text = "%s | Nav: %s | Lane L%d (Err %.2fm) | Corridor: %s\nTarget: %.0f km/h | Obs: %.1fm (%s)" % [
				car.autopilot_status, nav_str, car.expert.lane_idx, lane_err_m, ped_tag,
				car.expert.last_target_speed_mps * 3.6, car.expert.last_obstacle_dist_m, car.expert.last_obstacle_type
			]
