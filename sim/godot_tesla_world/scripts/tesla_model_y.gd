extends VehicleBody3D
class_name TeslaModelY

## Real 2025/2026 Tesla Model Y (Juniper HW4) VehicleBody3D with:
##  - Full 9-Camera Tesla Vision Suite:
##      front_main, front_wide, front_bumper,
##      left_pillar, right_pillar, left_repeater, right_repeater, rear, cabin
##  - Real 6-DOF Physics & IMU Engine:
##      Longitudinal/Lateral/Vertical G-Force, Peak G, Jerk (m/s^3),
##      Lateral & Longitudinal Momentum, Yaw Rate, Slip Angle, Roll/Pitch,
##      Brake Force/Regen kW, Est. Stopping Distance, 4-Wheel Traction & ABS
##  - Live HTTP Autopilot bridge (P key) & 9-Camera + IMU Dataset Recorder (K key)

const MODEL_Y_SCENE = preload("res://assets/models/tesla_model_y_juniper.glb")
const ExpertDriverScript = preload("res://scripts/expert_driver.gd")

const CAMERA_NAMES: Array[String] = [
	"front_main",
	"front_wide",
	"front_bumper",
	"left_pillar",
	"right_pillar",
	"left_repeater",
	"right_repeater",
	"rear",
	"cabin",
]
const FSD_CAMERAS: Array[String] = [
	"front_wide",
	"front_main",
	"front_bumper",
	"left_pillar",
	"right_pillar",
	"left_repeater",
	"right_repeater",
	"rear",
]
const CAM_CAPTURE_SIZE := Vector2i(128, 96)
const FSD_CAPTURE_SIZE := Vector2i(224, 168)
const GRAVITY: float = 9.80665

@export var max_engine_force: float = 7400.0
@export var max_reverse_force: float = 4200.0
@export var max_brake_force: float = 280.0
@export var regen_brake_force: float = 44.0
@export var max_steer_rad: float = 0.48
@export var max_speed_kmh: float = 155.0
@export var autopilot_url: String = "http://127.0.0.1:8785/decide"

var world_ref: Node = null
var spawn_transform: Transform3D

# --- Live Drive & Controls Telemetry ---
var speed_kmh: float = 0.0
var forward_speed_mps: float = 0.0
var lateral_speed_mps: float = 0.0
var current_steer_norm: float = 0.0 # -1 (left) .. +1 (right)
var current_throttle: float = 0.0
var current_brake: float = 0.0
var gear_str: String = "D"

# --- Live 6-DOF IMU / Physics / Dynamics Telemetry (read by HUD & Autopilot!) ---
var g_long: float = 0.0       # +G accel, -G braking
var g_lat: float = 0.0        # +G right load (left turn), -G left load (right turn)
var g_vert: float = 1.0       # 1.0G flat road, >1.0 compression, <1.0 crest/bump
var g_total: float = 0.0      # sqrt(g_long^2 + g_lat^2)
var peak_g_total: float = 0.0
var accel_long_mps2: float = 0.0
var accel_lat_mps2: float = 0.0
var jerk_long: float = 0.0    # m/s^3 longitudinal jerk
var jerk_lat: float = 0.0     # m/s^3 lateral jerk
var jerk_total: float = 0.0   # m/s^3 total horizontal jerk
var lateral_momentum: float = 0.0   # kg*m/s side-to-side momentum
var forward_momentum: float = 0.0   # kg*m/s longitudinal momentum
var yaw_rate_deg: float = 0.0       # deg/s
var slip_angle_deg: float = 0.0     # deg
var body_roll_deg: float = 0.0      # deg
var body_pitch_deg: float = 0.0     # deg
var brake_pressure_pct: float = 0.0 # 0..100%
var regen_power_kw: float = 0.0     # kW regenerative braking power
var drive_power_kw: float = 0.0     # kW motor output
var decel_mps2: float = 0.0
var est_stop_dist_m: float = 0.0
var abs_active: bool = false
var wheel_grip: Array[float] = [1.0, 1.0, 1.0, 1.0] # FL, FR, RL, RR
var g_history: Array[Vector2] = []  # Ring buffer of (g_lat, g_long) for GG-diagram trail!

var _prev_world_vel: Vector3 = Vector3.ZERO
var _prev_accel_long: float = 0.0
var _prev_accel_lat: float = 0.0
var _wheels: Array[VehicleWheel3D] = []
var _imu_ready: bool = false

# --- Autopilot Bridge State ---
var autopilot_enabled: bool = false
var expert_enabled: bool = false
var autopilot_status: String = "MANUAL"
var last_decision: Dictionary = {}
var last_latency_ms: float = 0.0
var _ap_http: HTTPRequest = null
var _ap_busy: bool = false
var _ap_timer: float = 0.0
var _ap_steer_cmd: float = 0.0
var _ap_throttle_cmd: float = 0.0
var _ap_brake_cmd: float = 0.0
var _ap_reset_hidden: bool = true
var _ap_predicted_wps: Array[Vector2] = []
var _ap_hazard_prob: float = 0.0
var last_bev_occ: PackedByteArray = PackedByteArray()  # Neural-predicted BEV occupancy (0..255), ZERO sim GT!
var last_bev_size: int = 32
var last_bev_channels: int = 6
var last_tl_class: int = 0
var last_tl_probs: Array[float] = [1.0, 0.0, 0.0]
var last_tl_uv: Vector2 = Vector2(0.5, 0.25)
var last_tl_vis_prob: float = 0.0
var neural_world_expanded: bool = false
var _rust_fsd: Variant = null
var use_rust_native_fsd: bool = false
var _force_http_backend: bool = false
var active_model_id: String = ""
var active_model_label: String = "No Model"
var active_model_path: String = ""
var active_model_caps: String = ""
var _cli_requested_model: String = ""

# --- Expert Manhattan Driver & DAgger / Eval Modes ---
var expert: ExpertDriver = null
var _last_expert_info: Dictionary = {}
var _fsd_ribbon_mesh: ImmediateMesh = null
var _fsd_ribbon_mat: StandardMaterial3D = null
var _fsd_ribbon_inst: MeshInstance3D = null

var _cli_collect_target: int = 0
var _cli_collect_seq_id: int = 0
var _cli_dagger_r2: bool = false
var _cli_collect_twoway: bool = false
var _cli_collect_v3: bool = false
var _cli_dagger_v3: bool = false
var _cli_collect_v4: bool = false
var _cli_dagger_v4: bool = false
var _cli_collect_v5: bool = false
var _cli_dagger_v5: bool = false
var _cli_collect_tl_focus: bool = false
var _cli_collect_nav_rel: bool = false
var _cli_dagger_v5_2: bool = false
var _cli_twoway_idx: int = 0
var _cli_last_rotate_frame: int = -1
var _cli_r2_stuck_t: float = 0.0
var _cli_eval_duration_s: float = 0.0
var _cli_eval_target_miles: float = 0.0
var _cli_eval_elapsed_s: float = 0.0
var _cli_eval_dist_m: float = 0.0
var _cli_eval_fsd_dist_m: float = 0.0
var _cli_eval_rescue_dist_m: float = 0.0
var _cli_eval_prev_pos: Vector3 = Vector3.ZERO
var _cli_eval_lane_err_sum: float = 0.0
var _cli_eval_samples: int = 0
var _cli_eval_ow_samples: int = 0
var _cli_eval_ow_err_sum: float = 0.0
var _cli_eval_ow_dep: int = 0
var _cli_eval_tw_samples: int = 0
var _cli_eval_tw_err_sum: float = 0.0
var _cli_eval_tw_dep: int = 0
var _cli_eval_ww_samples: int = 0
var _cli_eval_next_light_mi: float = 0.70
var _cli_eval_rev_triggers: int = 0
var _cli_eval_was_rev: bool = false
var _cli_eval_rescue_triggers: int = 0
var _cli_eval_was_rescue: bool = false
var _cli_eval_latencies: Array[float] = []
var _cli_eval_collisions: int = 0
var _cli_eval_ped_collisions: int = 0
var _cli_eval_ped_yields: int = 0
var _cli_eval_lane_dep_samples: int = 0
var _cli_eval_col_cd: float = 0.0
var _cli_eval_ped_cd: float = 0.0
var _cli_eval_min_obs_m: float = 99.0
var _cli_eval_min_ped_m: float = 99.0
var _cli_eval_is_expert: bool = false
var _cli_demo_dir: String = ""
var _cli_demo_timer: float = 0.0
var _cli_demo_idx: int = 0

# --- Dataset Recorder State ---
var recording_enabled: bool = false
var recorded_frames: int = 0
var _rec_timer: float = 0.0
var _rec_run_id: String = ""
var _rec_dir: String = ""
var _fsd_v2_dir: String = ""

# --- 9 Autopilot Cameras (staggered for locked 60 FPS; V key toggles live PiP feeds!) ---
var live_cameras_enabled: bool = true
var cam_viewports: Dictionary = {}
var cam_cameras: Dictionary = {}
var cam_mounts: Dictionary = {}
var _cam_frame_counter: int = 0

# --- Viewer Cameras ---
var view_cam: Camera3D = null
var view_mode: int = 0
const VIEW_MODES: Array[String] = [
	"Chase Cam",
	"Close Hero",
	"Hood Main Cam",
	"Driver POV",
	"NYC Bird's-Eye",
]
var _orbit_yaw: float = 0.0
var _orbit_pitch: float = 0.0
var _dragging_orbit: bool = false
var _smooth_cam_pos: Vector3 = Vector3.ZERO
var _smooth_cam_look: Vector3 = Vector3.ZERO

# Physics-safe teleport flags (applied inside _integrate_forces)
var _pending_reset_spawn: bool = false
var _pending_upright_inplace: bool = false
var _pending_custom_teleport: bool = false
var _pending_teleport_xform: Transform3D = Transform3D.IDENTITY
var _pending_dest_node: int = -1
var _pending_dest_name: String = ""
var _need_expert_resync: bool = false
var _consecutive_stopped_recorded: int = 0
var _skipped_stationary_gap: bool = false
var _post_teleport_skip: int = 0

var _headlights: Array[SpotLight3D] = []
var _headlight_fill: OmniLight3D = null

# --- Animated Amber Turn Signals (Front DRL, Rear Juniper Blades, Fender Repeaters, Side Mirrors) ---
var turn_signal_dir: int = 0          # -1 = Left, 0 = Off, +1 = Right
var turn_signal_blink_on: bool = false
var turn_signal_manual: int = 0       # Manual override via [ (Left) / ] (Right)
var _blinker_phase: float = 0.0
var _blinker_left_mat: StandardMaterial3D = null
var _blinker_right_mat: StandardMaterial3D = null
var _blinker_left_nodes: Array[MeshInstance3D] = []
var _blinker_right_nodes: Array[MeshInstance3D] = []
var _blinker_left_light: OmniLight3D = null
var _blinker_right_light: OmniLight3D = null
var _lane_sig_dir: int = 0
var _lane_sig_hold_t: float = 0.0
var _steer_sig_accum_t: float = 0.0
var _prev_expert_lane_idx: int = -1

# --- One-Click / Hotkey FSD Issue Snapshot Reporter ([B] key or HUD Button) ---
var _bug_dir: String = ""
var bug_report_count: int = 0
var bug_report_toast_text: String = ""
var bug_report_toast_timer: float = 0.0
var _bug_ring_buf: Array[Dictionary] = []
var _bug_buf_timer: float = 0.0
var _bug_post_remaining: int = 0
var _bug_active_report_id: String = ""
var _bug_active_reason: String = ""
var _bug_active_seq_id: int = 0
var _bug_active_frame_idx: int = 0
const BUG_RING_MAX_FRAMES: int = 12
const BUG_POST_FRAMES: int = 8

# --- Self-Healing Auto-Stuck Detection + Expert Teacher Rescue + Continuous Live Feedback Loop ---
var auto_rescue_enabled: bool = true
var auto_teacher_rescue_active: bool = false
var auto_rescue_count: int = 0
var auto_rescue_reason: String = ""
var _stuck_clear_t: float = 0.0
var _stuck_any_t: float = 0.0
var _off_route_t: float = 0.0
var _wrong_way_t: float = 0.0
var _rescue_elapsed_t: float = 0.0
var _rescue_wedged_t: float = 0.0
var _rescue_cooldown_t: float = 0.0
var _bug_recording_rescue: bool = false

var live_feedback_enabled: bool = true
var live_feedback_frames: int = 0
var _live_fb_dir: String = ""
var _live_fb_timer: float = 0.0
var _live_fb_seq_id: int = 20000
var _live_fb_frame_idx: int = 0
var _live_fb_stopped_cnt: int = 0
var _live_fb_gap: bool = false
var _live_fb_cruise_t: float = 0.0
var _live_fb_burst_rem: int = 0

# --- Live AI Mistake Penalty & Improvement Scoring System ---
var fsd_score: int = 0
var fsd_improvement_score: int = 0
var fsd_penalty_score: int = 0
var mistake_counts: Dictionary = {
	"pedestrian": 0,
	"vehicle": 0,
	"curb": 0,
	"red_light": 0,
	"stuck": 0,
	"off_route": 0,
	"wrong_way": 0,
}
var improved_counts: Dictionary = {
	"pedestrian": 0,
	"turn": 0,
	"red_light": 0,
	"lane": 0,
}
var score_event_text: String = ""
var score_event_color: Color = Color(0.32, 0.92, 0.58)
var score_event_timer: float = 0.0
var last_retrain_improvement_pct: float = -1.0

var _pen_ped_cd: float = 0.0
var _pen_car_cd: float = 0.0
var _pen_curb_cd: float = 0.0
var _pen_red_cd: float = 0.0
var _pen_ww_cd: float = 0.0
var _curb_off_t: float = 0.0
var _rew_ped_cd: float = 0.0
var _rew_red_cd: float = 0.0
var _rew_in_turn: bool = false
var _rew_turn_had_mistake: bool = false
var _rew_clean_dist_m: float = 0.0
var _rew_prev_pos: Vector3 = Vector3.ZERO
var _bug_active_penalty_w: float = 3.0

# --- Autonomous Reverse / 3-Point Unstuck Maneuver & White Backup Lights ---
var auto_reverse_active: bool = false
var _auto_rev_phase: int = 0          # 0=off, 1=reversing, 2=braking_to_stop
var _auto_rev_elapsed: float = 0.0
var _auto_rev_dist_m: float = 0.0
var _auto_rev_start_pos: Vector3 = Vector3.ZERO
var _auto_rev_steer: float = 0.0      # counter-steer norm (-1..+1)
var _auto_rev_block_t: float = 0.0
var _auto_rev_cd: float = 0.0
var _rev_light_nodes: Array[MeshInstance3D] = []
var _rev_glow: OmniLight3D = null

# --- Real Persistent Dual Odometer (Training Miles vs. Testing Miles) ---
const METERS_PER_MILE: float = 1609.344
var _odo_path: String = ""
var odo_training_miles: float = 0.0
var odo_pending_feedback_miles: float = 0.0
var odo_testing_fsd_miles: float = 0.0
var odo_testing_expert_miles: float = 0.0
var odo_manual_miles: float = 0.0
var odo_trip_miles: float = 0.0
var odo_training_rounds: int = 0
var odo_last_trained_reports: int = 0
var odo_last_trained_fb_frames: int = 0
var _odo_prev_pos: Vector3 = Vector3.ZERO
var _odo_save_timer: float = 0.0
var _retrain_launching: bool = false


func _ready() -> void:
	name = "TeslaModelY"
	collision_layer = 1
	collision_mask = 1 | 2
	mass = 1980.0
	center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	center_of_mass = Vector3(0.0, -0.22, 0.05)
	linear_damp = 0.11
	angular_damp = 0.78

	spawn_transform = global_transform

	_build_chassis_and_wheels()
	_build_headlight_beams()
	_build_turn_signal_lights()
	_build_nine_tesla_cameras()
	_build_viewer_camera()
	_build_fsd_path_ribbon()
	_setup_autopilot_http()
	_setup_recorder_dir()
	_setup_expert_driver()
	_parse_cli_automation_args()
	_setup_rust_fsd_engine()


func _build_chassis_and_wheels() -> void:
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(1.92, 1.05, 4.72)
	col.shape = box
	col.position = Vector3(0.0, 0.90, 0.0)
	add_child(col)

	var body_inst: Node3D = MODEL_Y_SCENE.instantiate()
	body_inst.name = "ModelYJuniperMesh"
	# Put car exterior on Visual Layer 2 so the 8 exterior SubViewport cameras skip rendering it!
	_set_layer_recursive(body_inst, 2)
	add_child(body_inst)

	var wheel_specs: Array[Dictionary] = [
		{"name": "WheelFL", "pos": Vector3(0.84, 0.44, 1.445), "steer": true},
		{"name": "WheelFR", "pos": Vector3(-0.84, 0.44, 1.445), "steer": true},
		{"name": "WheelRL", "pos": Vector3(0.84, 0.44, -1.445), "steer": false},
		{"name": "WheelRR", "pos": Vector3(-0.84, 0.44, -1.445), "steer": false},
	]
	_wheels.clear()
	for spec in wheel_specs:
		var w := VehicleWheel3D.new()
		w.name = spec["name"]
		w.position = spec["pos"]
		w.use_as_steering = spec["steer"]
		w.use_as_traction = true
		w.wheel_radius = 0.355
		w.wheel_rest_length = 0.14
		w.suspension_travel = 0.18
		w.suspension_stiffness = 55.0
		w.suspension_max_force = 22000.0
		w.damping_compression = 4.2
		w.damping_relaxation = 4.8
		w.wheel_friction_slip = 2.85
		w.wheel_roll_influence = 0.025
		add_child(w)
		_wheels.append(w)


func _set_layer_recursive(node: Node, layer_mask: int) -> void:
	if node is VisualInstance3D:
		(node as VisualInstance3D).layers = layer_mask
	for child in node.get_children():
		_set_layer_recursive(child, layer_mask)


func _build_headlight_beams() -> void:
	# Wide Tesla Matrix LED forward beams + night cornering fill (AUTO-OFF in daylight so cameras never blow out white!)
	for sx in [-0.66, 0.66]:
		var spot := SpotLight3D.new()
		spot.position = Vector3(sx, 0.72, 2.42)
		spot.rotation_degrees = Vector3(-6.0, 180.0, 0.0)
		spot.light_color = Color(0.96, 0.98, 1.0)
		spot.light_energy = 0.0
		spot.spot_range = 80.0
		spot.spot_angle = 54.0
		spot.spot_attenuation = 0.90
		spot.shadow_enabled = false
		add_child(spot)
		_headlights.append(spot)
	_headlight_fill = OmniLight3D.new()
	_headlight_fill.position = Vector3(0.0, 2.2, 4.5)
	_headlight_fill.light_color = Color(0.92, 0.94, 1.0)
	_headlight_fill.light_energy = 0.0
	_headlight_fill.omni_range = 22.0
	_headlight_fill.omni_attenuation = 1.2
	_headlight_fill.shadow_enabled = false
	add_child(_headlight_fill)
	set_headlights_mode(0)


func set_headlights_mode(lighting_idx: int) -> void:
	## 0=Golden Hour (soft DRL/low beam), 1=Midtown Noon (OFF — zero white glare!), 2=Manhattan Night (full Matrix LED!)
	var spot_e: float = 0.0
	var fill_e: float = 0.0
	if lighting_idx == 0:
		spot_e = 1.8
		fill_e = 0.0
	elif lighting_idx == 2:
		spot_e = 11.0
		fill_e = 1.3
	for sp in _headlights:
		sp.light_energy = spot_e
		sp.visible = spot_e > 0.05
	if _headlight_fill != null:
		_headlight_fill.light_energy = fill_e
		_headlight_fill.visible = fill_e > 0.05


func _build_turn_signal_lights() -> void:
	## Authentic Tesla Model Y Juniper exterior amber turn signals (front corners, rear wrap-around
	## blades, fender Autopilot repeater pods, and side mirror accents) on Layer 2 (invisible to FSD cams).
	_blinker_left_mat = StandardMaterial3D.new()
	_blinker_left_mat.albedo_color = Color(0.28, 0.14, 0.02)
	_blinker_left_mat.roughness = 0.22
	_blinker_left_mat.metallic = 0.15
	_blinker_left_mat.emission_enabled = true
	_blinker_left_mat.emission = Color(1.0, 0.54, 0.02)
	_blinker_left_mat.emission_energy_multiplier = 0.0

	_blinker_right_mat = _blinker_left_mat.duplicate() as StandardMaterial3D

	# In Godot vehicle local coords: +X = Left, -X = Right, +Z = Front, -Z = Rear, +Y = Up
	for side_dir in [-1, 1]:
		var sx: float = 1.0 if side_dir < 0 else -1.0
		var mat: StandardMaterial3D = _blinker_left_mat if side_dir < 0 else _blinker_right_mat
		var tag: String = "L" if side_dir < 0 else "R"

		var strips: Array[Dictionary] = [
			# Flush rear Juniper amber LED turn bar tucked cleanly into lower rear taillight housing
			{"name": "RearTurnBar_" + tag, "pos": Vector3(sx * 0.60, 0.905, -2.315), "rot": Vector3(4.0, -sx * 14.0, 0.0), "size": Vector3(0.28, 0.038, 0.042)},
			# Front swept amber DRL turn wing flush with front bumper corner
			{"name": "FrontTurnWing_" + tag, "pos": Vector3(sx * 0.64, 0.618, 2.240), "rot": Vector3(-12.0, sx * 22.0, 0.0), "size": Vector3(0.26, 0.038, 0.045)},
			# Fender Autopilot repeater amber flasher strip (flush on fender pod)
			{"name": "FenderRepeaterTurn_" + tag, "pos": Vector3(sx * 0.955, 0.782, 0.96), "rot": Vector3(0.0, 0.0, 0.0), "size": Vector3(0.026, 0.028, 0.145)},
			# Side mirror outer amber accent
			{"name": "MirrorTurn_" + tag, "pos": Vector3(sx * 1.06, 1.055, 0.635), "rot": Vector3(0.0, sx * 10.0, 0.0), "size": Vector3(0.075, 0.022, 0.042)},
		]
		for sp in strips:
			var mi := MeshInstance3D.new()
			mi.name = sp["name"]
			var bm := BoxMesh.new()
			bm.size = sp["size"]
			mi.mesh = bm
			mi.material_override = mat
			mi.position = sp["pos"]
			mi.rotation_degrees = sp["rot"]
			mi.layers = 2
			mi.visible = false
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(mi)
			if side_dir < 0:
				_blinker_left_nodes.append(mi)
			else:
				_blinker_right_nodes.append(mi)

		var glow := OmniLight3D.new()
		glow.name = "BlinkerGlow_" + tag
		glow.position = Vector3(sx * 0.88, 0.88, -2.52)
		glow.light_color = Color(1.0, 0.56, 0.04)
		glow.light_energy = 0.0
		glow.omni_range = 3.8
		glow.shadow_enabled = false
		add_child(glow)
		if side_dir < 0:
			_blinker_left_light = glow
		else:
			_blinker_right_light = glow

	# Flush white LED Reverse Backup Lights on rear liftgate (Layer 2, illuminated in [R]!)
	var rev_mat := StandardMaterial3D.new()
	rev_mat.albedo_color = Color(0.96, 0.98, 1.0)
	rev_mat.emission_enabled = true
	rev_mat.emission = Color(0.94, 0.97, 1.0)
	rev_mat.emission_energy_multiplier = 7.0
	for sx in [-1.0, 1.0]:
		var rm := MeshInstance3D.new()
		rm.name = "ReverseLight_" + ("L" if sx > 0 else "R")
		var rbox := BoxMesh.new()
		rbox.size = Vector3(0.20, 0.030, 0.036)
		rm.mesh = rbox
		rm.material_override = rev_mat
		rm.position = Vector3(sx * 0.42, 0.885, -2.322)
		rm.layers = 2
		rm.visible = false
		rm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(rm)
		_rev_light_nodes.append(rm)
	_rev_glow = OmniLight3D.new()
	_rev_glow.name = "ReverseGlow"
	_rev_glow.position = Vector3(0.0, 0.86, -2.56)
	_rev_glow.light_color = Color(0.92, 0.96, 1.0)
	_rev_glow.light_energy = 0.0
	_rev_glow.omni_range = 4.5
	_rev_glow.shadow_enabled = false
	add_child(_rev_glow)


func _update_turn_signals(delta: float) -> void:
	if _lane_sig_hold_t > 0.0:
		_lane_sig_hold_t = maxf(0.0, _lane_sig_hold_t - delta)
		if _lane_sig_hold_t <= 0.0:
			_lane_sig_dir = 0

	# 1. Explicit pre-turn / mid-block lane change from ManhattanGraph (fires ~20m BEFORE shifting!)
	var route_lc_dir: int = 0
	if expert != null:
		route_lc_dir = expert.active_lane_change_dir
		if _prev_expert_lane_idx >= 0 and expert.lane_idx != _prev_expert_lane_idx:
			_lane_sig_dir = 1 if expert.lane_idx > _prev_expert_lane_idx else -1
			_lane_sig_hold_t = 2.4
		_prev_expert_lane_idx = expert.lane_idx

	# 2. Predictive lane-change detection from FSD or Expert trajectory ribbon on straight blocks!
	var nav_c: int = expert.next_nav_cmd if expert != null else 0
	var pred_shift_dir: int = 0
	var active_wps: Array[Vector2] = []
	if autopilot_enabled and not auto_teacher_rescue_active and _ap_predicted_wps.size() >= 5:
		active_wps = _ap_predicted_wps
	elif expert != null and expert.last_waypoints_ego.size() >= 5:
		active_wps = expert.last_waypoints_ego

	if nav_c == 0 and active_wps.size() >= 5 and speed_kmh > 3.5:
		var avg_mid_lat: float = (active_wps[2].x + active_wps[3].x) * 0.5
		var far_lat: float = active_wps[4].x
		if absf(avg_mid_lat) >= 0.72 or absf(far_lat) >= 1.15:
			pred_shift_dir = 1 if (avg_mid_lat if absf(avg_mid_lat) >= 0.72 else far_lat) > 0.0 else -1
			_lane_sig_dir = pred_shift_dir
			_lane_sig_hold_t = maxf(_lane_sig_hold_t, 1.4)

	# 3. Sustained steering / lateral lane move while driving (catches manual & smooth FSD lane switches!)
	if speed_kmh > 4.0 and absf(current_steer_norm) >= 0.065:
		_steer_sig_accum_t += delta
		if _steer_sig_accum_t >= 0.14:
			_lane_sig_dir = 1 if current_steer_norm > 0.0 else -1
			_lane_sig_hold_t = maxf(_lane_sig_hold_t, 1.25)
	elif absf(current_steer_norm) < 0.04:
		_steer_sig_accum_t = 0.0

	# 4. Priority: Manual ([ / ]) -> Active Turn (nav_cmd) -> Route Lane Change -> Predicted / Steer Shift
	var desired: int = 0
	if turn_signal_manual != 0:
		desired = turn_signal_manual
	elif nav_c != 0:
		desired = -1 if nav_c < 0 else 1
	elif route_lc_dir != 0:
		desired = route_lc_dir
	elif pred_shift_dir != 0:
		desired = pred_shift_dir
	elif _lane_sig_dir != 0:
		desired = _lane_sig_dir

	if desired != turn_signal_dir:
		turn_signal_dir = desired
		_blinker_phase = 0.0 # Immediately illuminate on activation!

	if turn_signal_dir != 0:
		_blinker_phase = fmod(_blinker_phase + delta, 0.68)
		turn_signal_blink_on = _blinker_phase < 0.36
	else:
		_blinker_phase = 0.0
		turn_signal_blink_on = false

	var left_on: bool = (turn_signal_dir < 0) and turn_signal_blink_on
	var right_on: bool = (turn_signal_dir > 0) and turn_signal_blink_on
	for n in _blinker_left_nodes:
		n.visible = left_on
	for n in _blinker_right_nodes:
		n.visible = right_on
	if _blinker_left_mat != null:
		_blinker_left_mat.albedo_color = Color(1.0, 0.62, 0.06) if left_on else Color(0.24, 0.12, 0.02)
		_blinker_left_mat.emission_energy_multiplier = 8.2 if left_on else 0.0
	if _blinker_right_mat != null:
		_blinker_right_mat.albedo_color = Color(1.0, 0.62, 0.06) if right_on else Color(0.24, 0.12, 0.02)
		_blinker_right_mat.emission_energy_multiplier = 8.2 if right_on else 0.0
	if _blinker_left_light != null:
		_blinker_left_light.light_energy = 2.8 if left_on else 0.0
	if _blinker_right_light != null:
		_blinker_right_light.light_energy = 2.8 if right_on else 0.0

	# Update white Reverse Backup Lights whenever in [R]
	var rev_on: bool = auto_reverse_active or gear_str == "R"
	for rn in _rev_light_nodes:
		rn.visible = rev_on
	if _rev_glow != null:
		_rev_glow.light_energy = 2.4 if rev_on else 0.0


func _build_nine_tesla_cameras() -> void:
	# Authentic 2025/2026 Tesla Model Y Juniper HW4 9-Camera Suite:
	#  1. front_main      - Windshield narrow/main forward
	#  2. front_wide      - Windshield wide-angle intersection/traffic light
	#  3. front_bumper    - Juniper low front bumper camera
	#  4. left_pillar     - Left B-pillar forward-left cross-traffic
	#  5. right_pillar    - Right B-pillar forward-right cross-traffic
	#  6. left_repeater   - Left fender repeater looking REARWARD-LEFT (blind spot!)
	#  7. right_repeater  - Right fender repeater looking REARWARD-RIGHT (blind spot!)
	#  8. rear            - Rear liftgate backup camera
	#  9. cabin           - Interior overhead driver-monitoring camera
	var cam_specs: Array[Dictionary] = [
		{"name": "front_main",     "pos": Vector3(0.0, 1.48, 0.92),    "rot": Vector3(-1.5, 180.0, 0.0), "fov": 52.0},
		{"name": "front_wide",     "pos": Vector3(0.0, 1.50, 0.96),    "rot": Vector3(-2.0, 180.0, 0.0), "fov": 112.0},
		{"name": "front_bumper",   "pos": Vector3(0.0, 0.54, 2.54),    "rot": Vector3(-7.0, 180.0, 0.0), "fov": 118.0},
		{"name": "left_pillar",    "pos": Vector3(1.12, 1.34, 0.28),   "rot": Vector3(-2.0, 234.0, 0.0), "fov": 82.0},
		{"name": "right_pillar",   "pos": Vector3(-1.12, 1.34, 0.28),  "rot": Vector3(-2.0, 126.0, 0.0), "fov": 82.0},
		{"name": "left_repeater",  "pos": Vector3(1.12, 0.90, 0.96),   "rot": Vector3(-2.0, -34.0, 0.0), "fov": 86.0},
		{"name": "right_repeater", "pos": Vector3(-1.12, 0.90, 0.96),  "rot": Vector3(-2.0, 34.0, 0.0),  "fov": 86.0},
		{"name": "rear",           "pos": Vector3(0.0, 0.96, -2.58),   "rot": Vector3(-4.0, 0.0, 0.0),   "fov": 106.0},
		{"name": "cabin",          "pos": Vector3(0.0, 1.40, 0.58),    "rot": Vector3(-18.0, 0.0, 0.0),  "fov": 92.0},
	]

	for spec in cam_specs:
		var cname: String = spec["name"]
		var mount := Marker3D.new()
		mount.name = "Mount_" + cname
		mount.position = spec["pos"]
		mount.rotation_degrees = spec["rot"]
		add_child(mount)
		cam_mounts[cname] = mount

		var is_fsd_cam: bool = FSD_CAMERAS.has(cname)
		var vp := SubViewport.new()
		vp.name = "VP_" + cname
		vp.size = FSD_CAPTURE_SIZE if is_fsd_cam else CAM_CAPTURE_SIZE
		vp.render_target_update_mode = SubViewport.UPDATE_ONCE
		vp.msaa_3d = Viewport.MSAA_DISABLED
		vp.positional_shadow_atlas_size = 0
		vp.scaling_3d_scale = 1.0 if is_fsd_cam else 0.75
		add_child(vp)

		var cam := Camera3D.new()
		cam.name = "Cam_" + cname
		cam.fov = spec["fov"]
		cam.near = 0.12 if cname == "cabin" else 0.25
		cam.far = 140.0 if is_fsd_cam else 92.0
		# Only cabin camera renders the car mesh (Layer 2); exterior cameras render Layer 1 only!
		cam.cull_mask = (1 | 2) if cname == "cabin" else 1
		cam.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
		cam.current = true
		vp.add_child(cam)

		cam_viewports[cname] = vp
		cam_cameras[cname] = cam


func _build_viewer_camera() -> void:
	view_cam = Camera3D.new()
	view_cam.name = "MainViewerCamera"
	view_cam.fov = 62.0
	view_cam.near = 0.15
	view_cam.far = 360.0
	view_cam.cull_mask = 1 | 2
	view_cam.current = true
	view_cam.top_level = true
	view_cam.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
	add_child(view_cam)
	_smooth_cam_pos = global_position + Vector3(0.0, 3.2, -7.8)
	_smooth_cam_look = global_position + Vector3(0.0, 1.1, 4.0)


func _setup_autopilot_http() -> void:
	_ap_http = HTTPRequest.new()
	_ap_http.name = "AutopilotHTTP"
	_ap_http.timeout = 3.0
	add_child(_ap_http)
	_ap_http.request_completed.connect(_on_autopilot_response)


func _setup_recorder_dir() -> void:
	var proj_dir: String = ProjectSettings.globalize_path("res://")
	var repo_dir: String = proj_dir.path_join("../..").simplify_path()
	_rec_dir = repo_dir.path_join("data/godot_sim")
	_fsd_v2_dir = repo_dir.path_join("data/godot_fsd_v2_3_midtown")
	_bug_dir = repo_dir.path_join("data/fsd_bug_reports")
	_live_fb_dir = repo_dir.path_join("data/fsd_live_feedback")
	_odo_path = repo_dir.path_join("data/fsd_odometer.json")
	_load_odometer()
	_rec_run_id = "nyc_%d" % int(Time.get_unix_time_from_system())
	# Restore persisted FSD issue report count & live feedback frame count across sessions
	var idx_path: String = _bug_dir.path_join("reports_index.jsonl")
	if FileAccess.file_exists(idx_path):
		var f := FileAccess.open(idx_path, FileAccess.READ)
		if f != null:
			var cnt: int = 0
			while not f.eof_reached():
				if not f.get_line().strip_edges().is_empty():
					cnt += 1
			f.close()
			bug_report_count = cnt
	var fb_path: String = _live_fb_dir.path_join("manifest.jsonl")
	if FileAccess.file_exists(fb_path):
		var f2 := FileAccess.open(fb_path, FileAccess.READ)
		if f2 != null:
			var cnt2: int = 0
			while not f2.eof_reached():
				if not f2.get_line().strip_edges().is_empty():
					cnt2 += 1
			f2.close()
			live_feedback_frames = cnt2
			_live_fb_seq_id = 20000 + cnt2 + 1
	# Load latest verified Mistake-Fix Improvement % from last retraining audit (if any)
	var imp_path: String = _bug_dir.path_join("improvement_log.jsonl")
	if FileAccess.file_exists(imp_path):
		var f3 := FileAccess.open(imp_path, FileAccess.READ)
		if f3 != null:
			var last_line: String = ""
			while not f3.eof_reached():
				var ln: String = f3.get_line().strip_edges()
				if not ln.is_empty():
					last_line = ln
			f3.close()
			if not last_line.is_empty():
				var parsed: Variant = JSON.parse_string(last_line)
				if typeof(parsed) == TYPE_DICTIONARY and parsed.has("improvement_score_pct"):
					last_retrain_improvement_pct = float(parsed["improvement_score_pct"])


func _setup_expert_driver() -> void:
	expert = ExpertDriverScript.new()
	expert.name = "ExpertDriver"
	add_child(expert)
	expert.setup(self, world_ref)


func _resolve_model_file(rel_repo_path: String, standalone_filename: String) -> String:
	var proj_dir: String = ProjectSettings.globalize_path("res://")
	var p_standalone: String = proj_dir.path_join("models").path_join(standalone_filename).simplify_path()
	if FileAccess.file_exists(p_standalone):
		return p_standalone
	var p_repo: String = proj_dir.path_join(rel_repo_path).simplify_path()
	if FileAccess.file_exists(p_repo):
		return p_repo
	return ""


func get_available_fsd_models() -> Array[Dictionary]:
	## Discover all installed FSD ONNX models across both standalone release (`res://models/`) and repo (`../../artifacts/`).
	var catalog: Array[Dictionary] = [
		{
			"id": "v5.2",
			"aliases": ["v5", "v5.2", "fsd_v5", "5"],
			"label": "FSD v5.2 · Nav Geo-BEV + Causal Pedals",
			"short": "FSD v5.2",
			"badge": "LATEST · 95.7% AUTO · 0% WRONG-WAY",
			"desc": "8-Cam 360° · 9.2 MB · 12×48×48 Geo-BEV + Motion + Nav FiLM + 4-Sig TL Lock-On (12.5 ms CPU)",
			"repo": "../../artifacts/fsd_v5/tesla_fsd_v5_8cam_fp16.onnx",
			"file": "tesla_fsd_v5_8cam_fp16.onnx",
		},
		{
			"id": "v4.0",
			"aliases": ["v4", "v4.0", "fsd_v4", "4"],
			"label": "FSD v4.0 · Neural World View (6×32×32)",
			"short": "FSD v4.0",
			"badge": "6.0 ms · 94.1% AUTO",
			"desc": "8-Cam 360° · 9.9 MB · Live 6×32×32 BEV World Decoder + Native 80×224 TL CNN (166 FPS CPU)",
			"repo": "../../artifacts/fsd_v4/tesla_fsd_v4_8cam_fp16.onnx",
			"file": "tesla_fsd_v4_8cam_fp16.onnx",
		},
		{
			"id": "v3.0",
			"aliases": ["v3", "v3.0", "fsd_v3", "3"],
			"label": "FSD v3.0 · Pure End-to-End Neural",
			"short": "FSD v3.0",
			"badge": "5.95 ms · 0.88 m LANE",
			"desc": "8-Cam 360° · 7.0 MB · CoordConv + 360° Self-Attention + Direct Controls & Vision TL (168 FPS CPU)",
			"repo": "../../artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx",
			"file": "tesla_fsd_v3_8cam_fp16.onnx",
		},
		{
			"id": "v2.3",
			"aliases": ["v2.3", "fsd_v2_3"],
			"label": "FSD v2.3 · Midtown GIS Hybrid",
			"short": "FSD v2.3",
			"badge": "5.62 ms · PURE PURSUIT",
			"desc": "8-Cam 360° · 5.3 MB · 8-Waypoint Temporal Planner + Rust Pure Pursuit (178 FPS CPU)",
			"repo": "../../artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx",
			"file": "tesla_fsd_v2_3_8cam_fp16.onnx",
		},
		{
			"id": "v2.2",
			"aliases": ["v2.2", "fsd_v2_2"],
			"label": "FSD v2.2 · 360° Co-Trained",
			"short": "FSD v2.2",
			"badge": "5.45 ms · 82% REAL W1",
			"desc": "8-Cam 360° · 5.3 MB · Sim + Multi-City Real Co-Trained 8-WP Planner (183 FPS CPU)",
			"repo": "../../artifacts/fsd_v2/tesla_fsd_v2_2_8cam_fp16.onnx",
			"file": "tesla_fsd_v2_2_8cam_fp16.onnx",
		},
		{
			"id": "v2.1",
			"aliases": ["v2.1", "fsd_v2_1"],
			"label": "FSD v2.1 · 4-Cam Co-Trained",
			"short": "FSD v2.1",
			"badge": "3.95 ms · 253 FPS",
			"desc": "4-Cam Front/Pillar · 4.1 MB · Lightweight Co-Trained 8-WP Planner (253 FPS CPU)",
			"repo": "../../artifacts/fsd_v2/tesla_fsd_v2_1_cotrain_fp16.onnx",
			"file": "tesla_fsd_v2_1_cotrain_fp16.onnx",
		},
		{
			"id": "v2.0",
			"aliases": ["v2", "v2.0", "fsd_v2"],
			"label": "FSD v2.0 · Fastest 4-Cam Baseline",
			"short": "FSD v2.0",
			"badge": "3.53 ms · 283 FPS",
			"desc": "4-Cam Front/Pillar · 4.1 MB · Ultra-Fast 256-d GRU Temporal Planner (283 FPS CPU)",
			"repo": "../../artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx",
			"file": "tesla_fsd_v2_fp16.onnx",
		},
	]
	var out: Array[Dictionary] = []
	var seen_paths: Dictionary = {}
	for entry in catalog:
		var resolved: String = _resolve_model_file(str(entry["repo"]), str(entry["file"]))
		if not resolved.is_empty():
			var item: Dictionary = entry.duplicate()
			item["path"] = resolved
			out.append(item)
			seen_paths[resolved] = true

	# Auto-discover any extra custom *.onnx dropped into sim/godot_tesla_world/models/
	var models_dir: String = ProjectSettings.globalize_path("res://models").simplify_path()
	if DirAccess.dir_exists_absolute(models_dir):
		var da := DirAccess.open(models_dir)
		if da != null:
			da.list_dir_begin()
			var fn: String = da.get_next()
			while not fn.is_empty():
				if not da.current_is_dir() and fn.to_lower().ends_with(".onnx"):
					var full_p: String = models_dir.path_join(fn).simplify_path()
					if not seen_paths.has(full_p):
						out.append({
							"id": "custom:" + fn,
							"aliases": [fn],
							"label": "Custom · " + fn,
							"short": fn.get_basename().left(16),
							"badge": "CUSTOM .ONNX",
							"desc": "User model loaded from models/" + fn,
							"path": full_p,
						})
				fn = da.get_next()
			da.list_dir_end()
	return out


func switch_fsd_model(model_path: String, display_label: String = "", model_id: String = "custom") -> Dictionary:
	## Live hot-swap the active ONNX model inside the zero-copy Rust GDExtension (zero restart required!).
	if _force_http_backend:
		return {"ok": false, "error": "HTTP fallback mode active"}
	if not ClassDB.class_exists(&"RustFsdEngine"):
		bug_report_toast_text = "Rust GDExtension not loaded — run ./run_sim.sh (Mac/Linux) or run_sim.bat (Windows)!"
		bug_report_toast_timer = 5.0
		return {"ok": false, "error": "RustFsdEngine GDExtension unavailable"}
	if not FileAccess.file_exists(model_path):
		bug_report_toast_text = "Model file not found: %s" % model_path.get_file()
		bug_report_toast_timer = 4.0
		return {"ok": false, "error": "File not found: " + model_path}
	if _rust_fsd == null:
		_rust_fsd = ClassDB.instantiate(&"RustFsdEngine")
	if _rust_fsd == null:
		return {"ok": false, "error": "Failed to instantiate RustFsdEngine"}

	var ok: bool = bool(_rust_fsd.call("load_model", model_path, 0, "cpu"))
	if not ok:
		var err_s: String = str(_rust_fsd.call("get_last_error")) if _rust_fsd.has_method("get_last_error") else "Unknown ORT load error"
		bug_report_toast_text = "Failed to load %s: %s" % [model_path.get_file(), err_s]
		bug_report_toast_timer = 5.5
		push_error("[TeslaModelY] Model switch failed: %s" % err_s)
		return {"ok": false, "error": err_s}

	use_rust_native_fsd = true
	_ap_reset_hidden = true
	last_bev_occ = PackedByteArray()
	last_tl_vis_prob = 0.0
	last_tl_class = 0
	last_tl_probs = [1.0, 0.0, 0.0]
	_ap_predicted_wps.clear()
	last_decision.clear()

	var n_cams: int = int(_rust_fsd.call("get_num_cameras")) if _rust_fsd.has_method("get_num_cameras") else 4
	var is_v5: bool = bool(_rust_fsd.call("is_v5_model")) if _rust_fsd.has_method("is_v5_model") else false
	var is_v4: bool = bool(_rust_fsd.call("is_v4_model")) if _rust_fsd.has_method("is_v4_model") else false
	var is_v3: bool = bool(_rust_fsd.call("is_v3_model")) if _rust_fsd.has_method("is_v3_model") else false
	var tag_str: String = "v5.2 GEO-BEV + MOTION" if is_v5 else ("v4.0 WORLD VIEW" if is_v4 else ("v3.0 PURE E2E" if is_v3 else "v2 PURE PURSUIT"))

	active_model_id = model_id
	active_model_path = model_path
	active_model_label = display_label if not display_label.is_empty() else model_path.get_file().get_basename()
	active_model_caps = "%d-Cam · %s" % [n_cams, tag_str]
	if autopilot_enabled:
		autopilot_status = "FSD %s (%s)" % [active_model_label, tag_str]

	bug_report_toast_text = "✓ Switched Tesla FSD -> %s (%s) — press [P] to drive!" % [active_model_label, active_model_caps]
	bug_report_toast_timer = 4.2
	print("[TeslaModelY] Native Rust FSD %s GDExtension active (%s, %d-cam, %s) — zero HTTP/JPEG/Python!" % [
		tag_str, str(_rust_fsd.call("get_provider_name")), n_cams, model_path.get_file()
	])
	return {"ok": true, "label": active_model_label, "caps": active_model_caps}


func _setup_rust_fsd_engine() -> void:
	## Load the zero-copy native Rust GDExtension (`RustFsdEngine`) with requested `--model=` or best installed FSD model!
	if _force_http_backend:
		return
	if not ClassDB.class_exists(&"RustFsdEngine"):
		push_warning("[TeslaModelY] RustFsdEngine GDExtension not present for this OS — run ./run_sim.sh or run_sim.bat.")
		return
	var models: Array[Dictionary] = get_available_fsd_models()
	# Honor CLI --model=<id|path> if provided!
	if not _cli_requested_model.is_empty():
		var req_low: String = _cli_requested_model.to_lower()
		for m in models:
			var aliases: Array = m.get("aliases", [])
			if str(m["id"]).to_lower() == req_low or aliases.has(req_low) or str(m["path"]).get_file().to_lower() == req_low:
				switch_fsd_model(str(m["path"]), str(m["short"]), str(m["id"]))
				return
		if FileAccess.file_exists(_cli_requested_model):
			switch_fsd_model(_cli_requested_model, _cli_requested_model.get_file().get_basename(), "custom")
			return
		push_warning("[TeslaModelY] Requested --model=%s not found; falling back to default." % _cli_requested_model)

	if models.is_empty():
		return
	var first_m: Dictionary = models[0]
	switch_fsd_model(str(first_m["path"]), str(first_m["short"]), str(first_m["id"]))


func _build_fsd_path_ribbon() -> void:
	## Glowing blue Tesla FSD driving path ribbon rendered on Layer 2 (visible to Viewer, invisible to FSD cams!)
	_fsd_ribbon_mesh = ImmediateMesh.new()
	_fsd_ribbon_mat = StandardMaterial3D.new()
	_fsd_ribbon_mat.albedo_color = Color(0.12, 0.65, 1.0, 0.72)
	_fsd_ribbon_mat.emission_enabled = true
	_fsd_ribbon_mat.emission = Color(0.10, 0.60, 1.0)
	_fsd_ribbon_mat.emission_energy_multiplier = 2.6
	_fsd_ribbon_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_fsd_ribbon_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	_fsd_ribbon_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED

	_fsd_ribbon_inst = MeshInstance3D.new()
	_fsd_ribbon_inst.name = "FSDPathRibbon"
	_fsd_ribbon_inst.mesh = _fsd_ribbon_mesh
	_fsd_ribbon_inst.material_override = _fsd_ribbon_mat
	_fsd_ribbon_inst.layers = 2 # Exterior FSD cams only see Layer 1 -> ribbon never leaks into model vision!
	_fsd_ribbon_inst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_fsd_ribbon_inst)


func _update_fsd_path_ribbon(wps_ego: Array[Vector2], hazard_prob: float) -> void:
	if _fsd_ribbon_mesh == null:
		return
	_fsd_ribbon_mesh.clear_surfaces()
	if wps_ego.size() < 2 or (not autopilot_enabled and not expert_enabled):
		return

	if auto_teacher_rescue_active:
		_fsd_ribbon_mat.albedo_color = Color(0.16, 0.96, 0.56, 0.82)
		_fsd_ribbon_mat.emission = Color(0.14, 0.92, 0.52)
	elif hazard_prob >= 0.55:
		_fsd_ribbon_mat.albedo_color = Color(1.0, 0.32, 0.18, 0.78)
		_fsd_ribbon_mat.emission = Color(1.0, 0.28, 0.14)
	elif expert_enabled:
		_fsd_ribbon_mat.albedo_color = Color(0.18, 0.92, 0.52, 0.70)
		_fsd_ribbon_mat.emission = Color(0.14, 0.88, 0.48)
	else:
		_fsd_ribbon_mat.albedo_color = Color(0.12, 0.65, 1.0, 0.76)
		_fsd_ribbon_mat.emission = Color(0.10, 0.62, 1.0)

	var pts: Array[Vector3] = [Vector3(0.0, 0.14, 2.35)]
	for wp in wps_ego:
		# Ego (lat_right, fwd_z) -> Godot car-local (-lat_right, y, fwd_z)
		pts.append(Vector3(-wp.x, 0.14, maxf(2.4, wp.y)))

	_fsd_ribbon_mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLE_STRIP)
	var half_w: float = 0.62
	for i in range(pts.size()):
		var p: Vector3 = pts[i]
		var tangent: Vector3
		if i < pts.size() - 1:
			tangent = (pts[i + 1] - p).normalized()
		else:
			tangent = (p - pts[i - 1]).normalized()
		var side := Vector3(-tangent.z, 0.0, tangent.x) * half_w
		_fsd_ribbon_mesh.surface_add_vertex(p - side)
		_fsd_ribbon_mesh.surface_add_vertex(p + side)
	_fsd_ribbon_mesh.surface_end()


func _parse_cli_automation_args() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--collect-fsd="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				Engine.time_scale = 2.0
				expert_enabled = true
				expert.dagger_noise_enabled = true
				recording_enabled = true
				autopilot_status = "EXPERT DAgger COLLECT"
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				print("[FSD-COLLECT] Starting automated DAgger collection target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--collect-twoway="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_collect_twoway = true
				Engine.time_scale = 2.0
				expert_enabled = true
				expert.dagger_noise_enabled = true
				recording_enabled = true
				autopilot_status = "TWO-WAY + GRAB3D EXPERT COLLECT"
				var proj_tw: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_tw.path_join("../../data/godot_fsd_v2_3_twoway").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				# Start right on Bryant Park / W 42nd St two-way corridor toward Grand Central!
				if world_ref != null and world_ref.get("graph") != null:
					var g_tw: ManhattanGraph = world_ref.get("graph")
					var sp_tw: Dictionary = g_tw.get_spawn_transform_near_poi("bryant_park")
					if sp_tw.has("transform"):
						_pending_teleport_xform = sp_tw["transform"]
						_pending_custom_teleport = true
					var gct: Dictionary = g_tw.get_poi_by_id("grand_central")
					if not gct.is_empty():
						expert.set_destination_node(int(gct["node_id"]), str(gct["name"]))
				print("[FSD-TWOWAY] Starting Two-Way + Grab3D Expert collection target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--collect-v3="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_collect_v3 = true
				Engine.time_scale = 2.0
				expert_enabled = true
				expert.dagger_noise_enabled = true
				recording_enabled = true
				autopilot_status = "FSD v3.0 EXPERT COLLECT"
				var proj_v3: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_v3.path_join("../../data/godot_fsd_v3_midtown").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_v3: ManhattanGraph = world_ref.get("graph")
					var sp_v3: Dictionary = g_v3.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_v3.has("transform"):
						_pending_teleport_xform = sp_v3["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_v3.has("dst_node_id"):
						_pending_dest_node = int(sp_v3["dst_node_id"])
						_pending_dest_name = str(sp_v3["dst_name"])
				print("[FSD-v3-COLLECT] Starting clean FSD v3.0 8-cam + 14-dim map + signal collection target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--collect-nav-rel="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_collect_nav_rel = true
				_cli_collect_v5 = true
				_cli_collect_v4 = true
				_cli_collect_v3 = true
				Engine.time_scale = 2.0
				expert_enabled = true
				expert.dagger_noise_enabled = true
				recording_enabled = true
				autopilot_status = "FSD v5.2 NAV + RELIABILITY COLLECT"
				var proj_nr: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_nr.path_join("../../data/godot_fsd_v5_nav_rel").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_nr: ManhattanGraph = world_ref.get("graph")
					var sp_nr: Dictionary = g_nr.get_spawn_transform_for_route("empire_state", "herald_sq")
					if sp_nr.has("transform"):
						_pending_teleport_xform = sp_nr["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_nr.has("dst_node_id"):
						_pending_dest_node = int(sp_nr["dst_node_id"])
						_pending_dest_name = str(sp_nr["dst_name"])
				print("[FSD-v5.2-COLLECT] Starting Nav+Reliability+Traffic+TwoWay collection target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--dagger-v5-2="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_dagger_v5_2 = true
				_cli_dagger_v5 = true
				_cli_dagger_v4 = true
				_cli_dagger_v3 = true
				_cli_dagger_r2 = true
				Engine.time_scale = 1.5
				autopilot_enabled = true
				_ap_reset_hidden = true
				recording_enabled = true
				autopilot_status = "FSD v5.2 STUDENT DAGGER"
				var proj_dv52: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_dv52.path_join("../../data/godot_fsd_v5_dagger_r2").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_dv52: ManhattanGraph = world_ref.get("graph")
					var sp_dv52: Dictionary = g_dv52.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_dv52.has("transform"):
						_pending_teleport_xform = sp_dv52["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_dv52.has("dst_node_id"):
						_pending_dest_node = int(sp_dv52["dst_node_id"])
						_pending_dest_name = str(sp_dv52["dst_name"])
				print("[FSD-v5.2-DAGGER] Pure Neural v5.2 Student DAgger target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--collect-tl-focus="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_collect_tl_focus = true
				_cli_collect_v5 = true
				_cli_collect_v4 = true
				_cli_collect_v3 = true
				Engine.time_scale = 2.0
				expert_enabled = true
				expert.dagger_noise_enabled = true
				recording_enabled = true
				autopilot_status = "FSD v5.1 TRAFFIC-LIGHT MASTERY COLLECT"
				var proj_tl: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_tl.path_join("../../data/godot_fsd_v5_tl_focus").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_tl: ManhattanGraph = world_ref.get("graph")
					var sp_tl: Dictionary = g_tl.get_spawn_transform_for_route("rockefeller", "times_square")
					if sp_tl.has("transform"):
						_pending_teleport_xform = sp_tl["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_tl.has("dst_node_id"):
						_pending_dest_node = int(sp_tl["dst_node_id"])
						_pending_dest_name = str(sp_tl["dst_name"])
				print("[FSD-TL-COLLECT] Starting dedicated 4-signal Traffic-Light Mastery collection target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--collect-v5="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_collect_v5 = true
				_cli_collect_v4 = true
				_cli_collect_v3 = true
				Engine.time_scale = 2.0
				expert_enabled = true
				expert.dagger_noise_enabled = true
				recording_enabled = true
				autopilot_status = "FSD v5.0 GEO-BEV + MOTION COLLECT"
				var proj_v5: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_v5.path_join("../../data/godot_fsd_v5_midtown").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_v5: ManhattanGraph = world_ref.get("graph")
					var sp_v5: Dictionary = g_v5.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_v5.has("transform"):
						_pending_teleport_xform = sp_v5["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_v5.has("dst_node_id"):
						_pending_dest_node = int(sp_v5["dst_node_id"])
						_pending_dest_name = str(sp_v5["dst_name"])
				print("[FSD-v5-COLLECT] Starting FSD v5.0 8-cam + BEV velocity/motion + animals + 3D TL localization target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--dagger-v5="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_dagger_v5 = true
				_cli_dagger_v4 = true
				_cli_dagger_v3 = true
				_cli_dagger_r2 = true
				Engine.time_scale = 1.5
				autopilot_enabled = true
				_ap_reset_hidden = true
				recording_enabled = true
				autopilot_status = "FSD v5.0 STUDENT DAGGER"
				var proj_dv5: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_dv5.path_join("../../data/godot_fsd_v5_dagger").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_dv5: ManhattanGraph = world_ref.get("graph")
					var sp_dv5: Dictionary = g_dv5.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_dv5.has("transform"):
						_pending_teleport_xform = sp_dv5["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_dv5.has("dst_node_id"):
						_pending_dest_node = int(sp_dv5["dst_node_id"])
						_pending_dest_name = str(sp_dv5["dst_name"])
				print("[FSD-v5-DAGGER] Pure Neural v5.0 Student DAgger + Motion target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--collect-v4="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_collect_v4 = true
				_cli_collect_v3 = true
				Engine.time_scale = 2.0
				expert_enabled = true
				expert.dagger_noise_enabled = true
				recording_enabled = true
				autopilot_status = "FSD v4.0 BEV + R->G EXPERT COLLECT"
				var proj_v4: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_v4.path_join("../../data/godot_fsd_v4_midtown").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_v4: ManhattanGraph = world_ref.get("graph")
					var sp_v4: Dictionary = g_v4.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_v4.has("transform"):
						_pending_teleport_xform = sp_v4["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_v4.has("dst_node_id"):
						_pending_dest_node = int(sp_v4["dst_node_id"])
						_pending_dest_name = str(sp_v4["dst_name"])
				print("[FSD-v4-COLLECT] Starting FSD v4.0 8-cam + BEV actors + Red->Green collection target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--dagger-v4="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_dagger_v4 = true
				_cli_dagger_v3 = true
				_cli_dagger_r2 = true
				Engine.time_scale = 1.5
				autopilot_enabled = true
				_ap_reset_hidden = true
				recording_enabled = true
				autopilot_status = "FSD v4.0 STUDENT DAGGER"
				var proj_dv4: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_dv4.path_join("../../data/godot_fsd_v4_dagger").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_dv4: ManhattanGraph = world_ref.get("graph")
					var sp_dv4: Dictionary = g_dv4.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_dv4.has("transform"):
						_pending_teleport_xform = sp_dv4["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_dv4.has("dst_node_id"):
						_pending_dest_node = int(sp_dv4["dst_node_id"])
						_pending_dest_name = str(sp_dv4["dst_name"])
				print("[FSD-v4-DAGGER] Pure Neural v4.0 Student DAgger + BEV target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--dagger-v3="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_dagger_v3 = true
				_cli_dagger_r2 = true
				Engine.time_scale = 1.5
				autopilot_enabled = true
				_ap_reset_hidden = true
				recording_enabled = true
				autopilot_status = "FSD v3.0 STUDENT DAGGER"
				var proj_dv3: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_dv3.path_join("../../data/godot_fsd_v3_dagger").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				if world_ref != null and world_ref.get("graph") != null:
					var g_dv3: ManhattanGraph = world_ref.get("graph")
					var sp_dv3: Dictionary = g_dv3.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_dv3.has("transform"):
						_pending_teleport_xform = sp_dv3["transform"]
						_pending_custom_teleport = true
						_post_teleport_skip = 6
					if sp_dv3.has("dst_node_id"):
						_pending_dest_node = int(sp_dv3["dst_node_id"])
						_pending_dest_name = str(sp_dv3["dst_name"])
				print("[FSD-v3-DAGGER] Pure Neural v3.0 Student DAgger target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--dagger-r2="):
			_cli_collect_target = int(arg.split("=")[1])
			if _cli_collect_target > 0:
				_cli_dagger_r2 = true
				Engine.time_scale = 1.5
				autopilot_enabled = true
				_ap_reset_hidden = true
				recording_enabled = true
				autopilot_status = "STUDENT DAgger R2 COLLECT"
				var proj_d: String = ProjectSettings.globalize_path("res://")
				_fsd_v2_dir = proj_d.path_join("../../data/godot_fsd_v2_3_r2").simplify_path()
				DirAccess.make_dir_recursive_absolute(_fsd_v2_dir.path_join("frames"))
				print("[FSD-DAGGER-R2] Student-in-the-loop DAgger target=%d -> %s" % [_cli_collect_target, _fsd_v2_dir])
		elif arg.begins_with("--eval-fsd="):
			_cli_eval_duration_s = float(arg.split("=")[1])
			if _cli_eval_duration_s > 0.0:
				_cli_eval_prev_pos = global_position
				autopilot_enabled = true
				_ap_reset_hidden = true
				autopilot_status = "FSD v2 CLOSED-LOOP EVAL"
				_ap_timer = 0.20
				print("[FSD-EVAL] Starting closed-loop autonomous evaluation for %.1fs" % _cli_eval_duration_s)
		elif arg.begins_with("--eval-miles="):
			_cli_eval_target_miles = float(arg.split("=")[1])
			if _cli_eval_target_miles > 0.0:
				_cli_eval_duration_s = 1200.0
				Engine.time_scale = 1.5
				autopilot_enabled = true
				_ap_reset_hidden = true
				autopilot_status = "FSD 2-MILE CITY TEST"
				_ap_timer = 0.20
				# Start on Bryant Park / W 42nd St (two-way!) aligned cleanly toward Grand Central!
				if world_ref != null and world_ref.get("graph") != null:
					var g_ev: ManhattanGraph = world_ref.get("graph")
					var sp_ev: Dictionary = g_ev.get_spawn_transform_for_route("bryant_park", "grand_central")
					if sp_ev.has("transform"):
						_pending_teleport_xform = sp_ev["transform"]
						_pending_custom_teleport = true
						_cli_eval_prev_pos = sp_ev["transform"].origin
					if sp_ev.has("dst_node_id"):
						_pending_dest_node = int(sp_ev["dst_node_id"])
						_pending_dest_name = str(sp_ev["dst_name"])
				else:
					_cli_eval_prev_pos = global_position
				print("[FSD-EVAL] Starting %.2f-mile Midtown city test (1.5x sim speed, one-way + two-way + lighting cycle)" % _cli_eval_target_miles)
		elif arg.begins_with("--dest="):
			var poi_id: String = arg.split("=")[1]
			if expert != null and world_ref != null and world_ref.get("graph") != null:
				var g: ManhattanGraph = world_ref.get("graph")
				var poi: Dictionary = g.get_poi_by_id(poi_id)
				if not poi.is_empty():
					expert.set_destination_node(int(poi["node_id"]), str(poi["name"]))
					print("[FSD-EVAL] Destination set -> %s (turns=%d)" % [str(poi["name"]), expert.nav_turns.size()])
		elif arg.begins_with("--eval-expert="):
			_cli_eval_duration_s = float(arg.split("=")[1])
			if _cli_eval_duration_s > 0.0:
				_cli_eval_is_expert = true
				_cli_eval_prev_pos = global_position
				expert_enabled = true
				autopilot_status = "EXPERT TEACHER EVAL"
				print("[EXPERT-EVAL] Starting Expert Teacher verification for %.1fs" % _cli_eval_duration_s)
		elif arg.begins_with("--record-demo-dir="):
			_cli_demo_dir = arg.split("=")[1]
			if not _cli_demo_dir.is_empty():
				DirAccess.make_dir_recursive_absolute(_cli_demo_dir)
				print("[FSD-DEMO] Capturing viewport frames -> %s" % _cli_demo_dir)
		elif arg.begins_with("--model="):
			_cli_requested_model = arg.split("=")[1]
		elif arg == "--force-http":
			_force_http_backend = true


func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_RIGHT or mb.button_index == MOUSE_BUTTON_LEFT:
			_dragging_orbit = mb.pressed
	elif event is InputEventMouseMotion and _dragging_orbit and view_mode <= 1:
		var mm: InputEventMouseMotion = event
		_orbit_yaw -= mm.relative.x * 0.005
		_orbit_pitch = clampf(_orbit_pitch - mm.relative.y * 0.004, -0.35, 0.55)
	elif event is InputEventKey and event.pressed and not event.echo:
		var k: InputEventKey = event
		if k.keycode == KEY_C:
			view_mode = (view_mode + 1) % VIEW_MODES.size()
			_orbit_yaw = 0.0
			_orbit_pitch = 0.0
		elif k.keycode == KEY_R:
			reset_vehicle()
		elif k.keycode == KEY_F:
			flip_upright_in_place()
		elif k.keycode == KEY_P:
			toggle_autopilot()
		elif k.keycode == KEY_E:
			toggle_expert()
		elif k.keycode == KEY_1:
			if expert != null:
				expert.forced_nav_cmd = -1
				expert.next_nav_cmd = -1
				expert._rebuild_route_from_current_segment()
		elif k.keycode == KEY_2:
			if expert != null:
				expert.forced_nav_cmd = 0
				expert.next_nav_cmd = 0
				expert._rebuild_route_from_current_segment()
		elif k.keycode == KEY_3:
			if expert != null:
				expert.forced_nav_cmd = 1
				expert.next_nav_cmd = 1
				expert._rebuild_route_from_current_segment()
		elif k.keycode == KEY_0:
			if expert != null:
				expert.forced_nav_cmd = 99
		elif k.keycode == KEY_K:
			toggle_recording()
		elif k.keycode == KEY_B:
			report_fsd_issue("")
		elif k.keycode == KEY_G:
			toggle_live_feedback_loop()
		elif k.keycode == KEY_T:
			launch_one_click_retrain()
		elif k.keycode == KEY_BRACKETLEFT:
			turn_signal_manual = 0 if turn_signal_manual == -1 else -1
		elif k.keycode == KEY_BRACKETRIGHT:
			turn_signal_manual = 0 if turn_signal_manual == 1 else 1
		elif k.keycode == KEY_V:
			live_cameras_enabled = not live_cameras_enabled
		elif k.keycode == KEY_N:
			neural_world_expanded = not neural_world_expanded


func reset_vehicle() -> void:
	_pending_reset_spawn = true
	sleeping = false
	steering = 0.0
	engine_force = 0.0
	brake = 0.0
	peak_g_total = 0.0
	g_history.clear()
	_imu_ready = false
	_orbit_yaw = 0.0
	_orbit_pitch = 0.0


func flip_upright_in_place() -> void:
	_pending_upright_inplace = true
	sleeping = false
	steering = 0.0
	engine_force = 0.0
	brake = 0.0
	_imu_ready = false


func teleport_to_graph_node(node_id: int) -> void:
	## Relocate the Tesla cleanly onto a legal outgoing Manhattan street at `node_id` (Shift+Click on Map)!
	if world_ref == null or world_ref.get("graph") == null:
		return
	var g: ManhattanGraph = world_ref.get("graph")
	if not g.loaded or node_id < 0 or node_id >= g.nodes.size():
		return
	var chosen_edge_idx: int = -1
	var chosen_to: int = -1
	for nb in g.adj[node_id]:
		if bool(nb["legal"]):
			chosen_edge_idx = int(nb["edge_idx"])
			chosen_to = int(nb["to"])
			break
	if chosen_edge_idx < 0 and not g.adj[node_id].is_empty():
		chosen_edge_idx = int(g.adj[node_id][0]["edge_idx"])
		chosen_to = int(g.adj[node_id][0]["to"])
	if chosen_edge_idx < 0:
		return
	var ed: Dictionary = g.edges[chosen_edge_idx]
	var p0: Vector3 = g.nodes[node_id]["pos"]
	var p1: Vector3 = g.nodes[chosen_to]["pos"]
	var d: Vector3 = p1 - p0
	d.y = 0.0
	var seg_l: float = maxf(d.length(), 1.0)
	d = d / seg_l
	var r := Vector3(-d.z, 0.0, d.x)
	var off: float = g._lane_offset_for_edge(ed, 0)
	var spawn_pos: Vector3 = p0 + d * minf(14.0, seg_l * 0.35) + r * off
	spawn_pos.y = 0.48
	_pending_teleport_xform = Transform3D(Basis(Vector3.UP, atan2(d.x, d.z)), spawn_pos)
	_pending_custom_teleport = true
	_ap_reset_hidden = true
	sleeping = false
	steering = 0.0
	engine_force = 0.0
	brake = 0.0
	_imu_ready = false


func _integrate_forces(state: PhysicsDirectBodyState3D) -> void:
	if _pending_reset_spawn:
		_pending_reset_spawn = false
		state.transform = spawn_transform
		state.linear_velocity = Vector3.ZERO
		state.angular_velocity = Vector3.ZERO
		return
	if _pending_upright_inplace:
		_pending_upright_inplace = false
		var cur_pos: Vector3 = state.transform.origin
		var fwd: Vector3 = state.transform.basis.z
		fwd.y = 0.0
		var yaw: float = atan2(fwd.x, fwd.z) if fwd.length() > 0.05 else 0.0
		state.transform = Transform3D(Basis(Vector3.UP, yaw), Vector3(cur_pos.x, maxf(cur_pos.y, 0.0) + 0.65, cur_pos.z))
		state.linear_velocity = Vector3.ZERO
		state.angular_velocity = Vector3.ZERO
		return
	if _pending_custom_teleport:
		_pending_custom_teleport = false
		state.transform = _pending_teleport_xform
		state.linear_velocity = Vector3.ZERO
		state.angular_velocity = Vector3.ZERO
		_need_expert_resync = true
		return

	var up_vec: Vector3 = state.transform.basis.y
	if up_vec.y < 0.92:
		var corr_axis: Vector3 = up_vec.cross(Vector3.UP)
		state.apply_torque(corr_axis * mass * 22.0)


func toggle_autopilot() -> void:
	autopilot_enabled = not autopilot_enabled
	if autopilot_enabled:
		expert_enabled = false
		_ap_reset_hidden = true
		if expert != null:
			expert.sync_from_car()
		var is_v4_e2e: bool = (_rust_fsd != null and _rust_fsd.has_method("is_v4_model") and bool(_rust_fsd.call("is_v4_model")))
		var is_v3_e2e: bool = (_rust_fsd != null and _rust_fsd.has_method("is_v3_model") and bool(_rust_fsd.call("is_v3_model")))
		autopilot_status = "FSD v4.0 NEURAL WORLD" if is_v4_e2e else ("FSD v3.0 E2E ENGAGED" if is_v3_e2e else "FSD v2 ENGAGED")
		sleeping = false
		_ap_timer = 0.20
	else:
		autopilot_status = "MANUAL"
		_ap_steer_cmd = 0.0
		_ap_throttle_cmd = 0.0
		_ap_brake_cmd = 0.0
		_ap_predicted_wps.clear()


func toggle_expert() -> void:
	expert_enabled = not expert_enabled
	if expert_enabled:
		autopilot_enabled = false
		sleeping = false
		if expert != null:
			expert.sync_from_car()
		autopilot_status = "EXPERT AUTOPILOT"
	else:
		autopilot_status = "MANUAL"


func toggle_recording() -> void:
	recording_enabled = not recording_enabled
	if recording_enabled:
		DirAccess.make_dir_recursive_absolute(_rec_dir.path_join("frames/train"))


func get_view_mode_name() -> String:
	return VIEW_MODES[view_mode]


func get_camera_texture(cam_name: String) -> Texture2D:
	if cam_viewports.has(cam_name):
		return cam_viewports[cam_name].get_texture()
	return null


func get_imu_dict() -> Dictionary:
	return {
		"speed_kmh": snappedf(speed_kmh, 0.1),
		"g_long": snappedf(g_long, 0.001),
		"g_lat": snappedf(g_lat, 0.001),
		"g_vert": snappedf(g_vert, 0.001),
		"g_total": snappedf(g_total, 0.001),
		"jerk_long_mps3": snappedf(jerk_long, 0.01),
		"jerk_lat_mps3": snappedf(jerk_lat, 0.01),
		"jerk_total_mps3": snappedf(jerk_total, 0.01),
		"lateral_momentum_kgms": snappedf(lateral_momentum, 1.0),
		"forward_momentum_kgms": snappedf(forward_momentum, 1.0),
		"yaw_rate_dps": snappedf(yaw_rate_deg, 0.1),
		"slip_angle_deg": snappedf(slip_angle_deg, 0.1),
		"body_roll_deg": snappedf(body_roll_deg, 0.1),
		"body_pitch_deg": snappedf(body_pitch_deg, 0.1),
		"brake_pressure_pct": snappedf(brake_pressure_pct, 0.1),
		"regen_kw": snappedf(regen_power_kw, 0.1),
		"decel_mps2": snappedf(decel_mps2, 0.01),
		"est_stop_dist_m": snappedf(est_stop_dist_m, 0.1),
		"abs_active": abs_active,
	}


func _physics_process(delta: float) -> void:
	var local_vel: Vector3 = global_transform.basis.inverse() * linear_velocity
	forward_speed_mps = local_vel.z
	lateral_speed_mps = local_vel.x
	speed_kmh = absf(forward_speed_mps) * 3.6

	var manual_accel: float = 1.0 if (Input.is_key_pressed(KEY_W) or Input.is_key_pressed(KEY_UP)) else 0.0
	var manual_rev: float = 1.0 if (Input.is_key_pressed(KEY_S) or Input.is_key_pressed(KEY_DOWN)) else 0.0
	var manual_left: float = 1.0 if (Input.is_key_pressed(KEY_A) or Input.is_key_pressed(KEY_LEFT)) else 0.0
	var manual_right: float = 1.0 if (Input.is_key_pressed(KEY_D) or Input.is_key_pressed(KEY_RIGHT)) else 0.0
	var manual_brake: float = 1.0 if Input.is_key_pressed(KEY_SPACE) else 0.0

	if (autopilot_enabled or expert_enabled) and (manual_accel > 0.0 or manual_rev > 0.0 or manual_left > 0.0 or manual_right > 0.0 or manual_brake > 0.0):
		autopilot_enabled = false
		expert_enabled = false
		auto_reverse_active = false
		_auto_rev_phase = 0
		if auto_teacher_rescue_active:
			_finish_auto_teacher_rescue("Manual override")
		autopilot_status = "MANUAL (OVERRIDE)"

	var target_steer_godot: float = 0.0
	var throttle_val: float = 0.0
	var brake_val: float = 0.0
	var reverse_val: float = 0.0

	if expert != null:
		if _need_expert_resync:
			_need_expert_resync = false
			if _pending_dest_node >= 0:
				expert.set_destination_node(_pending_dest_node, _pending_dest_name)
				_pending_dest_node = -1
				_pending_dest_name = ""
			else:
				expert.sync_from_car()
		_last_expert_info = expert.step_expert(delta, expert_enabled and _cli_collect_target > 0)
		if expert_enabled and _cli_collect_target > 0 and expert.needs_unstuck_teleport:
			expert.needs_unstuck_teleport = false
			_pending_teleport_xform = expert.compute_fresh_spawn_transform()
			_pending_custom_teleport = true
			sleeping = false
			steering = 0.0
			engine_force = 0.0
			brake = 0.0
			_imu_ready = false
			_cli_collect_seq_id += 1
			_consecutive_stopped_recorded = 0
			_skipped_stationary_gap = false
			_post_teleport_skip = 3
			print("[FSD-COLLECT] Unstuck watchdog triggered -> fresh Manhattan block (seq=%d)" % _cli_collect_seq_id)
		elif _cli_dagger_r2 and _cli_collect_target > 0:
			var r2_err: float = float(_last_expert_info.get("lane_error_m", 0.0))
			var r2_red: bool = bool(_last_expert_info.get("red_light", false))
			if (speed_kmh < 1.2 and not r2_red) or r2_err > (4.5 if _cli_dagger_v3 else 7.5):
				_cli_r2_stuck_t += delta
			else:
				_cli_r2_stuck_t = maxf(0.0, _cli_r2_stuck_t - delta * 2.0)
			if _cli_r2_stuck_t > 2.0 or r2_err > (5.2 if _cli_dagger_v3 else 10.0):
				_cli_r2_stuck_t = 0.0
				if _cli_dagger_v3 and world_ref != null and world_ref.get("graph") != null:
					var g_dr: ManhattanGraph = world_ref.get("graph")
					var dr_pairs: Array = [
						["bryant_park", "grand_central"], ["grand_central", "rockefeller"],
						["empire_state", "herald_sq"], ["rockefeller", "times_square"],
						["herald_sq", "chrysler"], ["times_square", "moma"],
						["central_park_s", "columbus_circle"], ["moma", "bryant_park"],
						["columbus_circle", "central_park_s"], ["chrysler", "empire_state"],
						["grand_central", "bryant_park"], ["bryant_park", "moma"],
					]
					_cli_twoway_idx = (_cli_twoway_idx + 1) % dr_pairs.size()
					var pr: Array = dr_pairs[_cli_twoway_idx]
					var sp_dr: Dictionary = g_dr.get_spawn_transform_for_route(str(pr[0]), str(pr[1]))
					_pending_teleport_xform = sp_dr.get("transform", expert.compute_fresh_spawn_transform())
					if sp_dr.has("dst_node_id"):
						_pending_dest_node = int(sp_dr["dst_node_id"])
						_pending_dest_name = str(sp_dr["dst_name"])
				else:
					_pending_teleport_xform = expert.compute_fresh_spawn_transform()
				_pending_custom_teleport = true
				_ap_reset_hidden = true
				sleeping = false
				steering = 0.0
				engine_force = 0.0
				brake = 0.0
				_imu_ready = false
				_cli_collect_seq_id += 1
				_consecutive_stopped_recorded = 0
				_skipped_stationary_gap = false
				_post_teleport_skip = 6
				print("[FSD-DAGGER] Resetting student to aligned Midtown route (seq=%d, err=%.1fm)" % [_cli_collect_seq_id, r2_err])

	if autopilot_enabled and _cli_collect_target <= 0 and (_cli_eval_duration_s <= 0.0 or _cli_eval_target_miles > 0.0) and not _last_expert_info.is_empty():
		_step_auto_rescue_watchdog(delta)
		_step_mistake_scorer(delta)
	elif not autopilot_enabled and auto_teacher_rescue_active:
		_finish_auto_teacher_rescue("FSD disengaged")

	# Rule-based autonomous reverse is ONLY for Expert Teacher / Safety-Driver Rescue — NEVER overrides pure neural FSD!
	if (expert_enabled or auto_teacher_rescue_active) and _cli_collect_target <= 0 and not _last_expert_info.is_empty():
		_step_autonomous_reverse(delta)
	elif auto_reverse_active:
		auto_reverse_active = false
		_auto_rev_phase = 0

	_step_odometer(delta)

	if auto_reverse_active:
		target_steer_godot = clampf(-_auto_rev_steer, -1.0, 1.0) * max_steer_rad
		if _auto_rev_phase == 1:
			throttle_val = 0.0
			brake_val = 0.0
			reverse_val = 0.68 if speed_kmh < 9.5 else 0.0
		else:
			throttle_val = 0.0
			reverse_val = 0.0
			brake_val = 0.85
	elif (expert_enabled or auto_teacher_rescue_active) and not _last_expert_info.is_empty():
		var st_key: String = "clean_steer" if auto_teacher_rescue_active else "act_steer"
		var th_key: String = "clean_throttle" if auto_teacher_rescue_active else "act_throttle"
		var br_key: String = "clean_brake" if auto_teacher_rescue_active else "act_brake"
		target_steer_godot = clampf(-float(_last_expert_info[st_key]), -1.0, 1.0) * max_steer_rad
		throttle_val = clampf(float(_last_expert_info[th_key]), 0.0, 1.0)
		brake_val = clampf(float(_last_expert_info[br_key]), 0.0, 1.0)
	elif autopilot_enabled:
		target_steer_godot = clampf(-_ap_steer_cmd, -1.0, 1.0) * max_steer_rad
		throttle_val = clampf(_ap_throttle_cmd, 0.0, 1.0)
		brake_val = clampf(_ap_brake_cmd, 0.0, 1.0)
	else:
		var steer_axis: float = manual_left - manual_right
		var speed_factor: float = clampf(1.0 - (speed_kmh / 115.0), 0.22, 1.0)
		target_steer_godot = steer_axis * max_steer_rad * speed_factor
		throttle_val = manual_accel
		if manual_brake > 0.0:
			brake_val = 1.0
		elif manual_rev > 0.0:
			if forward_speed_mps > 1.2:
				brake_val = 0.85
			else:
				reverse_val = 1.0

	# Smooth Chill-Mode EV throttle & gentle braking — but INSTANT Tesla AEB bypass on emergency stops!
	var thr_rate: float = 1.9 if (autopilot_enabled or expert_enabled) else 3.8
	var is_emergency_brake: bool = brake_val >= 0.40 or _ap_hazard_prob >= 0.68
	var brk_rate: float = 18.0 if is_emergency_brake else (3.2 if (autopilot_enabled or expert_enabled) else 5.5)
	var str_rate: float = 2.1 if (autopilot_enabled or expert_enabled) else 2.5
	steering = move_toward(steering, target_steer_godot, delta * str_rate)
	current_steer_norm = clampf(-steering / max_steer_rad, -1.0, 1.0)
	current_throttle = move_toward(current_throttle, throttle_val, delta * thr_rate)
	current_brake = move_toward(current_brake, brake_val, delta * brk_rate)

	# Show [R] in cluster whenever reversing manually or autonomously!
	if auto_reverse_active or reverse_val > 0.05 or forward_speed_mps < -0.25:
		gear_str = "R"
	elif speed_kmh < 0.3 and current_throttle < 0.02 and not autopilot_enabled and not expert_enabled:
		gear_str = "P"
	else:
		gear_str = "D"

	# Read 4-wheel grip for real ABS modulation & HUD wheel traction readout
	var min_grip: float = 1.0
	for i in range(mini(_wheels.size(), 4)):
		var w: VehicleWheel3D = _wheels[i]
		var g: float = w.get_skidinfo() if w.is_in_contact() else 0.0
		wheel_grip[i] = g
		min_grip = minf(min_grip, g)

	abs_active = (current_brake > 0.45 and speed_kmh > 12.0 and min_grip < 0.45)
	var abs_mod: float = (0.55 + 0.45 * sin(Time.get_ticks_msec() * 0.09)) if abs_active else 1.0

	# Dual-motor EV drive + smooth progressive regenerative braking
	regen_power_kw = 0.0
	drive_power_kw = 0.0
	if current_brake > 0.04 and current_brake >= current_throttle:
		engine_force = 0.0
		brake = move_toward(brake, current_brake * max_brake_force * abs_mod, delta * 900.0)
		regen_power_kw = clampf(current_brake * absf(forward_speed_mps) * 2.8, 0.0, 75.0)
	elif reverse_val > 0.01:
		sleeping = false
		brake = 0.0
		engine_force = -reverse_val * max_reverse_force if speed_kmh < 32.0 else 0.0
		drive_power_kw = clampf(absf(engine_force * forward_speed_mps) / 1000.0, 0.0, 80.0)
	elif current_throttle > 0.005:
		sleeping = false
		brake = 0.0
		if speed_kmh < max_speed_kmh:
			var torque_curve: float = clampf(1.12 - (speed_kmh / (max_speed_kmh * 1.1)), 0.35, 1.12)
			engine_force = current_throttle * max_engine_force * torque_curve
		else:
			engine_force = 0.0
		drive_power_kw = clampf(absf(engine_force * maxf(absf(forward_speed_mps), 2.0)) / 1000.0, 0.0, 340.0)
	else:
		engine_force = 0.0
		if speed_kmh > 1.5:
			# Gentle coast-regen (never slams brakes when cruise eases off throttle!)
			var coast_regen: float = regen_brake_force * (0.28 if (autopilot_enabled or expert_enabled) else 0.85)
			brake = move_toward(brake, coast_regen, delta * 45.0)
			regen_power_kw = clampf(absf(forward_speed_mps) * 1.2, 0.0, 45.0)
		else:
			brake = 18.0

	brake_pressure_pct = clampf((brake / max_brake_force) * 100.0, 0.0, 100.0)

	if absf(forward_speed_mps) < 0.25 and throttle_val < 0.01 and reverse_val < 0.01:
		gear_str = "P"
	elif forward_speed_mps < -0.25 or reverse_val > 0.01:
		gear_str = "R"
	else:
		gear_str = "D"

	# --- Real 6-DOF IMU / G-Force / Jerk / Momentum Computation ---
	_update_imu_physics(delta, local_vel)


func _update_imu_physics(delta: float, local_vel: Vector3) -> void:
	if not _imu_ready:
		_prev_world_vel = linear_velocity
		_prev_accel_long = 0.0
		_prev_accel_lat = 0.0
		_imu_ready = true
		return

	var inv_dt: float = 1.0 / maxf(delta, 0.001)
	var world_accel: Vector3 = (linear_velocity - _prev_world_vel) * inv_dt
	_prev_world_vel = linear_velocity

	# Stationary lock: eliminate Godot VehicleBody3D parked suspension micro-vibration & flicker!
	var is_parked: bool = (
		speed_kmh < 0.45
		and linear_velocity.length() < 0.14
		and angular_velocity.length() < 0.025
		and current_throttle < 0.01
		and not auto_reverse_active
	)
	if is_parked:
		var zero_t: float = 1.0 - exp(-14.0 * delta)
		accel_long_mps2 = lerpf(accel_long_mps2, 0.0, zero_t)
		accel_lat_mps2 = lerpf(accel_lat_mps2, 0.0, zero_t)
		if absf(accel_long_mps2) < 0.02: accel_long_mps2 = 0.0
		if absf(accel_lat_mps2) < 0.02: accel_lat_mps2 = 0.0
		_prev_accel_long = accel_long_mps2
		_prev_accel_lat = accel_lat_mps2
		g_long = 0.0
		g_lat = 0.0
		g_vert = 1.0
		g_total = 0.0
		jerk_long = 0.0
		jerk_lat = 0.0
		jerk_total = 0.0
		forward_momentum = 0.0
		lateral_momentum = 0.0
		yaw_rate_deg = 0.0
		slip_angle_deg = 0.0
		body_pitch_deg = 0.0
		body_roll_deg = 0.0
		decel_mps2 = 0.0
		est_stop_dist_m = 0.0
		if Engine.get_physics_frames() % 4 == 0:
			g_history.append(Vector2.ZERO)
			if g_history.size() > 36:
				g_history.pop_front()
		return

	# Project world acceleration (includes both linear + centripetal cornering accel!) into vehicle body frame
	var local_accel: Vector3 = global_transform.basis.inverse() * world_accel
	# Smooth automotive MEMS IMU low-pass filter (~4.5 Hz) removes physics solver spikes while keeping real G-loads crisp
	var alpha: float = 1.0 - exp(-4.8 * delta)
	accel_long_mps2 = lerpf(accel_long_mps2, clampf(local_accel.z, -18.0, 18.0), alpha)
	# Positive g_lat = rightward load during a left turn (SAE convention)
	accel_lat_mps2 = lerpf(accel_lat_mps2, clampf(-local_accel.x, -18.0, 18.0), alpha)
	var vert_a: float = clampf(local_accel.y, -18.0, 18.0)

	g_long = accel_long_mps2 / GRAVITY
	g_lat = accel_lat_mps2 / GRAVITY
	if absf(g_long) < 0.006: g_long = 0.0
	if absf(g_lat) < 0.006: g_lat = 0.0
	g_vert = lerpf(g_vert, 1.0 + vert_a / GRAVITY, alpha)
	g_total = sqrt(g_long * g_long + g_lat * g_lat)
	if g_total > peak_g_total and g_total < 2.2:
		peak_g_total = g_total

	# Smooth Jerk (derivative of filtered acceleration, m/s^3)
	var raw_j_long: float = (accel_long_mps2 - _prev_accel_long) * inv_dt
	var raw_j_lat: float = (accel_lat_mps2 - _prev_accel_lat) * inv_dt
	_prev_accel_long = accel_long_mps2
	_prev_accel_lat = accel_lat_mps2

	var j_alpha: float = 1.0 - exp(-3.2 * delta)
	jerk_long = lerpf(jerk_long, clampf(raw_j_long, -20.0, 20.0), j_alpha)
	jerk_lat = lerpf(jerk_lat, clampf(raw_j_lat, -20.0, 20.0), j_alpha)
	if absf(jerk_long) < 0.05: jerk_long = 0.0
	if absf(jerk_lat) < 0.05: jerk_lat = 0.0
	jerk_total = sqrt(jerk_long * jerk_long + jerk_lat * jerk_lat)

	# Momentum, yaw, slip angle, body roll/pitch, braking deceleration & stopping distance
	var mom_a: float = 1.0 - exp(-8.0 * delta)
	forward_momentum = lerpf(forward_momentum, mass * local_vel.z, mom_a)
	lateral_momentum = lerpf(lateral_momentum, mass * local_vel.x, mom_a)
	yaw_rate_deg = lerpf(yaw_rate_deg, rad_to_deg(angular_velocity.y), mom_a)
	slip_angle_deg = rad_to_deg(atan2(local_vel.x, maxf(absf(local_vel.z), 1.0))) if speed_kmh > 4.0 else 0.0

	var local_fwd: Vector3 = global_transform.basis.z
	var local_right: Vector3 = global_transform.basis.x
	body_pitch_deg = lerpf(body_pitch_deg, rad_to_deg(asin(clampf(local_fwd.y, -1.0, 1.0))), mom_a)
	body_roll_deg = lerpf(body_roll_deg, rad_to_deg(asin(clampf(local_right.y, -1.0, 1.0))), mom_a)

	decel_mps2 = maxf(0.0, -accel_long_mps2)
	var v_abs: float = absf(forward_speed_mps)
	var ref_decel: float = maxf(decel_mps2, 6.8) # actual braking decel or 0.7G emergency reference
	est_stop_dist_m = (v_abs * v_abs) / (2.0 * ref_decel) if v_abs > 0.25 else 0.0

	# Keep GG-diagram trail (~35 points, sampled every 2 physics ticks)
	if Engine.get_physics_frames() % 2 == 0:
		g_history.append(Vector2(g_lat, g_long))
		if g_history.size() > 36:
			g_history.pop_front()


func _process(delta: float) -> void:
	# 1. Sync-update ALL 4 FSD cameras on the EXACT SAME FRAME when FSD/Expert/Recorder is active!
	#    (Eliminates 150 ms cross-camera motion desync; non-FSD HUD cameras stay staggered.)
	var interp_xf: Transform3D = get_global_transform_interpolated()
	if autopilot_enabled or expert_enabled or recording_enabled or _bug_post_remaining > 0:
		for cname in FSD_CAMERAS:
			var mount: Marker3D = cam_mounts[cname]
			var cam: Camera3D = cam_cameras[cname]
			var vp: SubViewport = cam_viewports[cname]
			cam.global_transform = interp_xf * mount.transform
			vp.render_target_update_mode = SubViewport.UPDATE_ONCE
		if live_cameras_enabled and _cli_collect_target <= 0:
			_cam_frame_counter += 1
			if _cam_frame_counter % 4 == 0:
				cam_cameras["cabin"].global_transform = interp_xf * cam_mounts["cabin"].transform
				cam_viewports["cabin"].render_target_update_mode = SubViewport.UPDATE_ONCE
	elif live_cameras_enabled:
		_cam_frame_counter += 1
		if _cam_frame_counter % 6 == 0:
			var cam_idx: int = (_cam_frame_counter / 6) % CAMERA_NAMES.size()
			var cname: String = CAMERA_NAMES[cam_idx]
			cam_cameras[cname].global_transform = interp_xf * cam_mounts[cname].transform
			cam_viewports[cname].render_target_update_mode = SubViewport.UPDATE_ONCE

	# 2. Update viewer camera, exterior turn signals, & glowing 3D FSD trajectory ribbon
	_update_viewer_camera(delta)
	_update_turn_signals(delta)
	if auto_teacher_rescue_active and expert != null:
		_update_fsd_path_ribbon(expert.last_waypoints_ego, 0.0)
	elif autopilot_enabled and not _ap_predicted_wps.is_empty():
		_update_fsd_path_ribbon(_ap_predicted_wps, _ap_hazard_prob)
	elif expert_enabled and expert != null:
		_update_fsd_path_ribbon(expert.last_waypoints_ego, 1.0 if expert.last_hazard else 0.0)
	else:
		_update_fsd_path_ribbon([], 0.0)

	# 2b. Rolling 5 Hz pre-trigger buffer, Teacher-rescue clip writer, & continuous live feedback loop!
	_step_bug_report_buffer(delta)
	_step_live_feedback_collector(delta)

	# 3. Run Autopilot FSD v2 (Native Zero-Copy Rust GDExtension @ 20 Hz, or HTTP bridge fallback @ 15 Hz)
	if autopilot_enabled:
		if use_rust_native_fsd and _rust_fsd != null:
			_ap_timer += delta
			if _ap_timer >= 0.050:
				_ap_timer = 0.0
				_step_rust_native_fsd()
		elif not _ap_busy:
			_ap_timer += delta
			if _ap_timer >= 0.065:
				_ap_timer = 0.0
				_send_autopilot_request()

	# 4. Record synchronized frames (5 Hz manual, or ~8 Hz during automated DAgger collection!)
	if recording_enabled:
		var rec_interval: float = 0.125 if _cli_collect_target > 0 else 0.20
		_rec_timer += delta
		if _rec_timer >= rec_interval:
			_rec_timer = 0.0
			if _cli_collect_target > 0:
				_record_fsd_v2_snapshot()
			else:
				_record_snapshot()

	# 5. Automated closed-loop FSD evaluation tracker (--eval-fsd=SEC) & demo viewport capture
	if _cli_eval_duration_s > 0.0:
		_step_closed_loop_eval(delta)
	if not _cli_demo_dir.is_empty() and Engine.get_process_frames() >= 8:
		_cli_demo_timer += delta
		if _cli_demo_timer >= 0.10:
			_cli_demo_timer = 0.0
			var vimg: Image = get_viewport().get_texture().get_image()
			if vimg != null and not vimg.is_empty():
				_cli_demo_idx += 1
				vimg.save_jpg(_cli_demo_dir.path_join("frame_%04d.jpg" % _cli_demo_idx), 0.92)


func _update_viewer_camera(delta: float) -> void:
	if view_cam == null:
		return
	# Use physics-interpolated transform so chase camera NEVER jerks or stutters!
	var interp_xf: Transform3D = get_global_transform_interpolated()
	var car_pos: Vector3 = interp_xf.origin
	var fwd: Vector3 = interp_xf.basis.z
	fwd.y = 0.0
	fwd = fwd.normalized() if fwd.length() > 0.05 else Vector3(0.0, 0.0, 1.0)
	var up: Vector3 = Vector3.UP

	# Frame-rate-independent exponential smoothing (1 - exp(-k * dt))
	var pos_t: float = 1.0 - exp(-12.0 * delta)
	var look_t: float = 1.0 - exp(-16.0 * delta)

	if view_mode == 0 or view_mode == 1:
		var dist: float = 7.4 if view_mode == 0 else 5.0
		var height: float = 2.75 if view_mode == 0 else 1.95
		var base_offset: Vector3 = (-fwd * dist + up * height)
		if absf(_orbit_yaw) > 0.001 or absf(_orbit_pitch) > 0.001:
			base_offset = base_offset.rotated(up, _orbit_yaw)
			var right_axis: Vector3 = base_offset.cross(up).normalized()
			if right_axis.length() > 0.1:
				base_offset = base_offset.rotated(right_axis, _orbit_pitch)
		var desired_pos: Vector3 = car_pos + base_offset
		var desired_look: Vector3 = car_pos + fwd * 4.5 + up * 1.15
		_smooth_cam_pos = _smooth_cam_pos.lerp(desired_pos, pos_t)
		_smooth_cam_look = _smooth_cam_look.lerp(desired_look, look_t)
		view_cam.global_position = _smooth_cam_pos
		view_cam.look_at(_smooth_cam_look, up)
	elif view_mode == 2:
		view_cam.global_transform = interp_xf * cam_mounts["front_main"].transform
	elif view_mode == 3:
		view_cam.global_position = interp_xf * Vector3(0.38, 1.24, 0.05)
		view_cam.look_at(interp_xf * Vector3(0.38, 1.12, 18.0), up)
	else:
		var top_pos: Vector3 = car_pos - fwd * 10.0 + up * 34.0
		_smooth_cam_pos = _smooth_cam_pos.lerp(top_pos, 1.0 - exp(-9.0 * delta))
		view_cam.global_position = _smooth_cam_pos
		view_cam.look_at(car_pos + fwd * 12.0, up)


func _capture_cameras_b64() -> Dictionary:
	# Send crisp 224x168 synced FSD cameras + aliases for backward compatibility with 4-cam/8-cam models
	var mapping := {
		"front_wide": "front_wide",
		"front_main": "front_main",
		"left_pillar": "left_pillar",
		"right_pillar": "right_pillar",
		"front_center": "front_wide",
		"front_left": "left_pillar",
		"front_right": "right_pillar",
		"side_left": "left_pillar",
		"side_right": "right_pillar",
		"rear_left": "left_repeater",
		"rear_right": "right_repeater",
		"rear_center": "rear",
		"front": "front_wide",
		"rear": "rear",
	}
	var out: Dictionary = {}
	var cache: Dictionary = {}
	for key in mapping.keys():
		var src_name: String = mapping[key]
		if not cache.has(src_name):
			var vp: SubViewport = cam_viewports[src_name]
			var img: Image = vp.get_texture().get_image()
			if img == null or img.is_empty():
				return {}
			cache[src_name] = Marshalls.raw_to_base64(img.save_jpg_to_buffer(0.84))
		out[key] = cache[src_name]
	return out


func _step_rust_native_fsd() -> void:
	## Zero-copy in-process Rust ONNX Runtime + Pure Pursuit FSD step (no HTTP, JPEG, Base64, or Python!)
	if Engine.get_process_frames() < 5 or _rust_fsd == null:
		return
	if _ap_reset_hidden:
		_rust_fsd.call("reset_hidden")
		_ap_reset_hidden = false

	var n_cams: int = int(_rust_fsd.call("get_num_cameras")) if _rust_fsd.has_method("get_num_cameras") else 4
	var active_cams: Array[String] = FSD_CAMERAS
	if n_cams != 8:
		active_cams = ["front_wide", "front_main", "left_pillar", "right_pillar"]
	var bufs: Array[PackedByteArray] = []
	var img_w: int = FSD_CAPTURE_SIZE.x
	var img_h: int = FSD_CAPTURE_SIZE.y
	var channels: int = 3
	for cname in active_cams:
		var vp: SubViewport = cam_viewports[cname]
		var img: Image = vp.get_texture().get_image()
		if img == null or img.is_empty():
			return
		var fmt: Image.Format = img.get_format()
		if fmt == Image.FORMAT_RGBA8:
			channels = 4
		elif fmt == Image.FORMAT_RGB8:
			channels = 3
		else:
			img.convert(Image.FORMAT_RGB8)
			channels = 3
		img_w = img.get_width()
		img_h = img.get_height()
		bufs.append(img.get_data())

	var nav_cmd: int = expert.next_nav_cmd if expert != null else 0
	var is_v3: bool = _rust_fsd.has_method("is_v3_model") and bool(_rust_fsd.call("is_v3_model"))
	var res: Variant
	if is_v3 and _rust_fsd.has_method("step_v3_end_to_end"):
		# 100% Pure End-to-End Neural FSD v3.0: ONLY 8 raw cameras + 14-dim Tesla-style map/IMU vector.
		# ZERO simulator red_light, pedestrian, or obstacle oracle flags!
		var d_turn_norm: float = clampf((expert.next_turn_dist_m if expert != null else 60.0) / 60.0, 0.0, 1.0)
		var lc_dir: int = expert.active_lane_change_dir if expert != null else 0
		var is_tw_f: float = 1.0 if (expert != null and expert.is_current_road_twoway) else 0.0
		var gps10: Array = _last_expert_info.get("gps_10m", [0.0, 10.0])
		var gps25: Array = _last_expert_info.get("gps_25m", [0.0, 25.0])
		var ego_v3 := PackedFloat32Array([
			clampf(speed_kmh / 60.0, -0.5, 1.5),
			clampf(current_steer_norm, -1.0, 1.0),
			clampf(yaw_rate_deg / 45.0, -2.0, 2.0),
			1.0 if nav_cmd < 0 else 0.0,
			1.0 if nav_cmd == 0 else 0.0,
			1.0 if nav_cmd > 0 else 0.0,
			d_turn_norm,
			1.0 if lc_dir < 0 else 0.0,
			1.0 if lc_dir > 0 else 0.0,
			is_tw_f,
			clampf(float(gps10[0]) / 10.0, -2.0, 2.0),
			clampf(float(gps10[1]) / 15.0, -0.5, 2.0),
			clampf(float(gps25[0]) / 20.0, -2.0, 2.0),
			clampf(float(gps25[1]) / 30.0, -0.5, 2.0),
		])
		res = _rust_fsd.call("step_v3_end_to_end", bufs, img_w, img_h, channels, ego_v3)
	elif _rust_fsd.has_method("step_from_raw_rgb_multi"):
		var red_light: bool = expert.last_red_light if expert != null else false
		res = _rust_fsd.call(
			"step_from_raw_rgb_multi",
			bufs,
			img_w, img_h, channels,
			speed_kmh, nav_cmd, current_steer_norm, yaw_rate_deg, red_light
		)
	else:
		var red_light_4: bool = expert.last_red_light if expert != null else false
		res = _rust_fsd.call(
			"step_from_raw_rgb",
			bufs[0], bufs[1], bufs[2], bufs[3],
			img_w, img_h, channels,
			speed_kmh, nav_cmd, current_steer_norm, yaw_rate_deg, red_light_4
		)
	if typeof(res) != TYPE_DICTIONARY or not bool(res.get("ok", false)):
		autopilot_status = "RUST FSD ERR"
		return

	var st: float = float(res.get("steer", 0.0))
	var th: float = float(res.get("throttle", 0.0))
	var br: float = float(res.get("brake", 0.0))
	var haz: float = float(res.get("hazard_prob", 0.0))
	var tgt_kmh: float = float(res.get("target_speed_kmh", 0.0))
	var lat_ms: float = float(res.get("latency_ms", 0.0))
	var mname: String = str(res.get("model", "tesla_fsd_v3_8cam_fp16.onnx"))

	_ap_steer_cmd = st
	_ap_throttle_cmd = th
	_ap_brake_cmd = br
	_ap_hazard_prob = haz
	last_latency_ms = lat_ms
	if _cli_eval_duration_s > 0.0 and lat_ms > 0.0:
		_cli_eval_latencies.append(lat_ms)
	var is_v5_res: bool = bool(res.get("is_v5_motion", false))
	var is_v4_res: bool = bool(res.get("is_v4_bev", false))
	autopilot_status = ("FSD v5.0 WORLD+MOT (%s)" if is_v5_res else ("FSD v4.0 WORLD (%s)" if is_v4_res else ("FSD v3.0 E2E (%s)" if bool(res.get("is_v3_e2e", false)) else "FSD-RUST (%s)"))) % mname

	if (is_v4_res or is_v5_res) and res.has("bev_occ"):
		var bo: Variant = res.get("bev_occ")
		if bo is PackedByteArray:
			last_bev_occ = bo
			last_bev_size = int(res.get("bev_size", 48 if is_v5_res else 32))
			last_bev_channels = int(res.get("bev_channels", 12 if is_v5_res else 6))
	if res.has("tl_u") and res.has("tl_v"):
		last_tl_uv = Vector2(float(res.get("tl_u", 0.5)), float(res.get("tl_v", 0.25)))
		last_tl_vis_prob = float(res.get("tl_vis_prob", 0.0))

	_ap_predicted_wps.clear()
	var wps_raw: Variant = res.get("waypoints", [])
	if typeof(wps_raw) == TYPE_ARRAY:
		for pt in wps_raw:
			if pt is Vector2:
				_ap_predicted_wps.append(pt)

	last_decision = {
		"model": mname,
		"is_v3_e2e": bool(res.get("is_v3_e2e", false)),
		"is_v4_bev": is_v4_res,
		"is_v5_motion": is_v5_res,
		"backend": str(res.get("backend", "rust-ort-cpu")),
		"latency_ms": snappedf(lat_ms, 0.01),
		"target_speed_kmh": tgt_kmh,
		"controls": {"steer": st, "throttle": th, "brake": br},
		"answers": {
			"steering": {"choice": _discretize_steering(st)},
			"pedal": {"choice": _discretize_pedal(th, br)},
			"hazard": {"noul": haz},
		},
	}
	if res.has("tl_class"):
		last_tl_class = int(res.get("tl_class", 0))
		last_tl_probs = [
			float(res.get("tl_green_prob", 1.0)),
			float(res.get("tl_yellow_prob", 0.0)),
			float(res.get("tl_red_prob", 0.0)),
		]
		last_decision["tl_class"] = last_tl_class
		last_decision["tl_green_prob"] = last_tl_probs[0]
		last_decision["tl_yellow_prob"] = last_tl_probs[1]
		last_decision["tl_red_prob"] = last_tl_probs[2]


func _send_autopilot_request() -> void:
	var cams: Dictionary = _capture_cameras_b64()
	if cams.size() < 4:
		return
	var nav_cmd: int = expert.next_nav_cmd if expert != null else 0
	var red_light: bool = expert.last_red_light if expert != null else false
	var payload := {
		"speed_kmh": snappedf(speed_kmh, 0.1),
		"nav_cmd": nav_cmd,
		"red_light": red_light,
		"prev_steer": snappedf(current_steer_norm, 0.001),
		"yaw_rate_dps": snappedf(yaw_rate_deg, 0.1),
		"reset_hidden": _ap_reset_hidden,
		"imu": get_imu_dict(),
		"cameras_b64": cams,
	}
	_ap_reset_hidden = false
	var body_str: String = JSON.stringify(payload)
	var headers := PackedStringArray(["Content-Type: application/json"])
	var err := _ap_http.request(autopilot_url, headers, HTTPClient.METHOD_POST, body_str)
	if err == OK:
		_ap_busy = true
	else:
		autopilot_status = "BRIDGE ERR"


func _on_autopilot_response(
	result: int,
	response_code: int,
	_headers: PackedStringArray,
	body: PackedByteArray,
) -> void:
	_ap_busy = false
	if not autopilot_enabled:
		return
	if result != HTTPRequest.RESULT_SUCCESS or response_code != 200:
		autopilot_status = "SERVER OFFLINE"
		_ap_throttle_cmd = 0.0
		_ap_brake_cmd = 0.35
		return

	var parsed: Variant = JSON.parse_string(body.get_string_from_utf8())
	if typeof(parsed) != TYPE_DICTIONARY:
		return
	last_decision = parsed
	last_latency_ms = float(parsed.get("latency_ms", 0.0))
	if _cli_eval_duration_s > 0.0 and last_latency_ms > 0.0:
		_cli_eval_latencies.append(last_latency_ms)
	autopilot_status = "FSD (%s)" % str(parsed.get("model", "student"))

	var ctrl: Dictionary = parsed.get("controls", {})
	_ap_steer_cmd = float(ctrl.get("steer", 0.0))
	_ap_throttle_cmd = float(ctrl.get("throttle", 0.0))
	_ap_brake_cmd = float(ctrl.get("brake", 0.0))

	var ans: Dictionary = parsed.get("answers", {})
	_ap_hazard_prob = float(ans.get("hazard", {}).get("noul", 0.0))

	_ap_predicted_wps.clear()
	var wps_raw: Variant = parsed.get("waypoints", [])
	if typeof(wps_raw) == TYPE_ARRAY:
		for pt in wps_raw:
			if typeof(pt) == TYPE_ARRAY and pt.size() >= 2:
				_ap_predicted_wps.append(Vector2(float(pt[0]), float(pt[1])))


func _discretize_steering(s: float) -> String:
	if s <= -0.18:
		return "hard_left"
	if s <= -0.04:
		return "slight_left"
	if s < 0.04:
		return "straight"
	if s < 0.18:
		return "slight_right"
	return "hard_right"


func _discretize_pedal(thr: float, brk: float) -> String:
	if brk >= 0.1:
		return "brake"
	if thr >= 0.2:
		return "accelerate"
	return "coast"


func _record_snapshot() -> void:
	recorded_frames += 1
	var fid: String = "%s_f%05d" % [_rec_run_id, recorded_frames]
	var cam_rel_paths: Dictionary = {}

	for cname in CAMERA_NAMES:
		var vp: SubViewport = cam_viewports[cname]
		var img: Image = vp.get_texture().get_image()
		if img == null or img.is_empty():
			return
		var abs_path: String = _rec_dir.path_join("frames/train/%s_%s.jpg" % [fid, cname])
		img.save_jpg(abs_path, 0.86)
		cam_rel_paths[cname] = "data/godot_sim/frames/train/%s_%s.jpg" % [fid, cname]

	# Also include 4-camera aliases so existing src/autopilot scripts train directly!
	cam_rel_paths["front"] = cam_rel_paths["front_main"]
	cam_rel_paths["front_left"] = cam_rel_paths["left_pillar"]
	cam_rel_paths["front_right"] = cam_rel_paths["right_pillar"]

	var nearby := 0
	if world_ref != null and world_ref.has_method("get_nearby_vehicle_count"):
		nearby = world_ref.get_nearby_vehicle_count(global_position, 50.0)

	var rec := {
		"id": fid,
		"split": "train",
		"run_id": _rec_run_id,
		"frame": recorded_frames,
		"cameras": cam_rel_paths,
		"speed_kmh": snappedf(speed_kmh, 0.1),
		"imu": get_imu_dict(),
		"gt_steer": snappedf(current_steer_norm, 0.0001),
		"gt_throttle": snappedf(current_throttle, 0.001),
		"gt_brake": snappedf(current_brake, 0.001),
		"gt_steering": _discretize_steering(current_steer_norm),
		"gt_pedal": _discretize_pedal(current_throttle, current_brake),
		"nearby_vehicles_50m": nearby,
		"map_name": "NYC_Manhattan",
		"weather_precipitation": 0.0,
	}
	var manifest_path: String = _rec_dir.path_join("manifest.jsonl")
	var f := FileAccess.open(manifest_path, FileAccess.READ_WRITE)
	if f == null:
		f = FileAccess.open(manifest_path, FileAccess.WRITE)
	if f != null:
		f.seek_end()
		f.store_line(JSON.stringify(rec))
		f.close()


func _collect_ego_bev_actors() -> Dictionary:
	## Export ego pose + nearby dynamic actors (with real velocities!) + exact 3D projected traffic-light UV
	## ONLY used during offline dataset collection to build ground-truth BEV, motion & TL-localization labels!
	## NEVER passed to the neural network at inference time!
	var fwd: Vector3 = global_transform.basis.z
	fwd.y = 0.0
	if fwd.length() > 0.001:
		fwd = fwd.normalized()
	else:
		fwd = Vector3(0.0, 0.0, 1.0)
	var right_v := Vector3(-fwd.z, 0.0, fwd.x)
	var ego_yaw: float = atan2(fwd.x, fwd.z)
	var ego_p: Vector3 = global_position
	var vehicles: Array = []
	var peds: Array = []
	var animals: Array = []

	if world_ref != null:
		if world_ref.has_method("get_traffic_cars"):
			for tc in world_ref.get_traffic_cars():
				if tc == null or not is_instance_valid(tc):
					continue
				var dp: Vector3 = tc.global_position - ego_p
				dp.y = 0.0
				if dp.length_squared() > 38.0 * 38.0:
					continue
				var dx_r: float = dp.dot(right_v)
				var dz_f: float = dp.dot(fwd)
				if dx_r < -22.0 or dx_r > 22.0 or dz_f < -10.0 or dz_f > 34.0:
					continue
				var cf: Vector3 = tc.global_transform.basis.z
				cf.y = 0.0
				if cf.length() > 0.01:
					cf = cf.normalized()
				var yaw_rel: float = atan2(cf.dot(right_v), cf.dot(fwd))
				var c_spd: float = float(tc.get("current_speed")) if tc.get("current_speed") != null else 0.0
				var c_vel: Vector3 = cf * c_spd
				var hw: float = (float(tc.get("vehicle_width")) * 0.5) if tc.get("vehicle_width") != null else 1.0
				var hl: float = (float(tc.get("vehicle_length")) * 0.5) if tc.get("vehicle_length") != null else 2.4
				vehicles.append([
					snappedf(dx_r, 0.05),
					snappedf(dz_f, 0.05),
					snappedf(yaw_rel, 0.02),
					snappedf(hw, 0.05),
					snappedf(hl, 0.05),
					snappedf(c_vel.dot(right_v), 0.05),
					snappedf(c_vel.dot(fwd), 0.05),
				])
		if world_ref.has_method("get_pedestrians"):
			for w in world_ref.get_pedestrians():
				if w == null or not is_instance_valid(w):
					continue
				var dp_p: Vector3 = w.global_position - ego_p
				dp_p.y = 0.0
				if dp_p.length_squared() > 36.0 * 36.0:
					continue
				var px_r: float = dp_p.dot(right_v)
				var pz_f: float = dp_p.dot(fwd)
				if px_r < -21.0 or px_r > 21.0 or pz_f < -9.0 or pz_f > 33.0:
					continue
				var wvel: Vector3 = w.get("current_velocity") if w.get("current_velocity") != null else Vector3.ZERO
				var entry := [
					snappedf(px_r, 0.05),
					snappedf(pz_f, 0.05),
					snappedf(wvel.dot(right_v), 0.05),
					snappedf(wvel.dot(fwd), 0.05),
				]
				if bool(w.get("is_animal")):
					animals.append(entry)
				else:
					peds.append(entry)

	# Exact 3D projection of OUR facing traffic signal(s) AND the 3 distractor poles into BOTH front_main & front_wide!
	var tl_loc := {"visible": false, "u": 0.5, "v": 0.25, "dx": 0.0, "dz": 0.0, "state": 0}
	var tl_loc_wide := {"visible": false, "u": 0.5, "v": 0.25, "dx": 0.0, "dz": 0.0, "state": 0}
	var tl_dist_main: Array = []
	var tl_dist_wide: Array = []
	if world_ref != null and world_ref.has_method("get_intersection_signals_for_training") and cam_cameras.has("front_main") and cam_cameras.has("front_wide"):
		var sig_all: Dictionary = world_ref.call("get_intersection_signals_for_training", ego_p, fwd)
		var own_heads: Array = sig_all.get("own_heads", [])
		var dist_heads: Array = sig_all.get("distractor_heads", [])
		var sig_st: int = int(sig_all.get("state", 0))
		var fm_cam: Camera3D = cam_cameras["front_main"]
		var fw_cam: Camera3D = cam_cameras["front_wide"]

		# Pick highest-priority OUR facing head that lands cleanly inside front_main (overhead first, pole-side when close!)
		for swp in own_heads:
			if not fm_cam.is_position_behind(swp):
				var uv_px: Vector2 = fm_cam.unproject_position(swp)
				var u_n: float = uv_px.x / float(FSD_CAPTURE_SIZE.x)
				var v_n: float = uv_px.y / float(FSD_CAPTURE_SIZE.y)
				if u_n >= 0.02 and u_n <= 0.98 and v_n >= 0.02 and v_n <= 0.62:
					var dp_s: Vector3 = swp - ego_p
					tl_loc = {
						"visible": true,
						"u": snappedf(u_n, 0.002),
						"v": snappedf(v_n, 0.002),
						"dx": snappedf(dp_s.dot(right_v), 0.1),
						"dz": snappedf(dp_s.dot(fwd), 0.1),
						"state": sig_st,
					}
					break

		# Also project OUR facing head into front_wide (catches close stop-line signals at 4..14m when above front_main!)
		for swp in own_heads:
			if not fw_cam.is_position_behind(swp):
				var uv_w: Vector2 = fw_cam.unproject_position(swp)
				var uw_n: float = uv_w.x / float(FSD_CAPTURE_SIZE.x)
				var vw_n: float = uv_w.y / float(FSD_CAPTURE_SIZE.y)
				if uw_n >= 0.02 and uw_n <= 0.98 and vw_n >= 0.01 and vw_n <= 0.56:
					var dp_w: Vector3 = swp - ego_p
					tl_loc_wide = {
						"visible": true,
						"u": snappedf(uw_n, 0.002),
						"v": snappedf(vw_n, 0.002),
						"dx": snappedf(dp_w.dot(right_v), 0.1),
						"dz": snappedf(dp_w.dot(fwd), 0.1),
						"state": sig_st,
					}
					break

		# Project all 3 OTHER intersection poles (cross-street + opposite) as explicit hard-negative distractors!
		for dwp in dist_heads:
			if not fm_cam.is_position_behind(dwp):
				var uv_dm: Vector2 = fm_cam.unproject_position(dwp)
				var udm: float = uv_dm.x / float(FSD_CAPTURE_SIZE.x)
				var vdm: float = uv_dm.y / float(FSD_CAPTURE_SIZE.y)
				if udm >= 0.01 and udm <= 0.99 and vdm >= 0.01 and vdm <= 0.62:
					tl_dist_main.append([snappedf(udm, 0.003), snappedf(vdm, 0.003)])
			if not fw_cam.is_position_behind(dwp):
				var uv_dw: Vector2 = fw_cam.unproject_position(dwp)
				var udw: float = uv_dw.x / float(FSD_CAPTURE_SIZE.x)
				var vdw: float = uv_dw.y / float(FSD_CAPTURE_SIZE.y)
				if udw >= 0.01 and udw <= 0.99 and vdw >= 0.01 and vdw <= 0.56:
					tl_dist_wide.append([snappedf(udw, 0.003), snappedf(vdw, 0.003)])

	return {
		"ego_pos": [snappedf(ego_p.x, 0.02), snappedf(ego_p.z, 0.02)],
		"ego_yaw": snappedf(ego_yaw, 0.001),
		"nearby_vehicles": vehicles,
		"nearby_peds": peds,
		"nearby_animals": animals,
		"tl_loc": tl_loc,
		"tl_loc_wide": tl_loc_wide,
		"tl_distractors_main": tl_dist_main,
		"tl_distractors_wide": tl_dist_wide,
	}


func _record_fsd_v2_snapshot() -> void:
	## Save synchronized 8-camera crisp 224x168 frames + exact 8-waypoint recovery trajectory + BEV actor GT!
	if _last_expert_info.is_empty() or Engine.get_process_frames() < 5:
		return
	if _pending_custom_teleport or _need_expert_resync:
		return
	if _post_teleport_skip > 0:
		_post_teleport_skip -= 1
		return

	# Strict data hygiene gate:
	# - Expert base collection: <= 1.25m lane error (smooth centered driving)
	# - Student DAgger (--dagger-v3/--dagger-v4): allow up to 3.8m lane error so neural network learns exact curb/lane recovery!
	var max_rec_err: float = 3.8 if _cli_dagger_v3 else 1.25
	var cur_lane_err: float = absf(float(_last_expert_info.get("lane_error_m", 0.0)))
	var cur_pert: bool = bool(_last_expert_info.get("is_perturbing", false))
	var wps_check: Array[Vector2] = _last_expert_info["waypoints_ego"]
	var bad_wp: bool = (wps_check.size() < 8) or (absf(wps_check[0].x) > 4.2 and wps_check[0].y < 1.0)
	if cur_pert or cur_lane_err > max_rec_err or bad_wp:
		_skipped_stationary_gap = true
		return

	# Red->Green continuity for FSD v4.0:
	# Allow up to 24 stopped frames at red lights AND never break seq_id when a red light turns green,
	# so the 384-d GRU trains on unbroken Red(stopped) -> Green(launch 0..35 km/h) transitions!
	var is_red_stop: bool = bool(_last_expert_info.get("red_light", false))
	var stop_cap: int = (24 if is_red_stop else 12) if (_cli_collect_v4 or _cli_dagger_v4) else 10
	if (_cli_collect_v4 or _cli_dagger_v4) and not is_red_stop and _consecutive_stopped_recorded > 12:
		# Light just flipped green while still accelerating from 0 -> 1.5 km/h: reset cap so launch is NEVER cut!
		_consecutive_stopped_recorded = 0
	if speed_kmh < 1.5:
		_consecutive_stopped_recorded += 1
		if _consecutive_stopped_recorded > stop_cap:
			# In v4 red-light waits, do NOT break seq_id so the upcoming green launch stays linked to the red stop!
			if not ((_cli_collect_v4 or _cli_dagger_v4) and is_red_stop):
				_skipped_stationary_gap = true
			return
	else:
		if _skipped_stationary_gap:
			_cli_collect_seq_id += 1
			_skipped_stationary_gap = false
		_consecutive_stopped_recorded = 0

	# Cycle lighting presets & Midtown routes so vision masters ALL two-way, one-way, 90-deg turns, signals & Grab3D!
	var light_every: int = 160 if _cli_collect_tl_focus else (250 if _cli_collect_v3 else (200 if (_cli_dagger_r2 or _cli_collect_twoway) else 400))
	if world_ref != null and recorded_frames > 0 and (recorded_frames % light_every) == 0 and recorded_frames != _cli_last_rotate_frame:
		_cli_last_rotate_frame = recorded_frames
		var next_l: int = (int(world_ref.get("lighting_preset_index")) + 1) % 3
		world_ref.call("apply_lighting_preset", next_l)
		if _cli_collect_tl_focus:
			# Diversify signal phase on each route rotation so Green, Yellow, Red, and Red->Green stops are richly balanced!
			world_ref.set("signal_timer", fmod(float(_cli_collect_seq_id) * 6.5 + 10.0, 28.0))
		_cli_collect_seq_id += 1
		if (_cli_collect_twoway or _cli_collect_v3 or _cli_dagger_v3) and world_ref.get("graph") != null:
			var g_tw: ManhattanGraph = world_ref.get("graph")
			# 12-route Midtown rotation: 58% two-way double-yellow corridors + 42% one-way avenues & 90-deg turns!
			var tw_pairs: Array = [
				["bryant_park", "grand_central"],      # W/E 42nd St (two-way double-yellow)
				["grand_central", "rockefeller"],      # Park/Lex/5th Ave + 90-deg turns (one-way)
				["empire_state", "herald_sq"],         # W 34th St (two-way double-yellow)
				["rockefeller", "times_square"],       # 6th/7th Ave + cross-streets (one-way + peds)
				["herald_sq", "chrysler"],             # E 34th St + Park Ave (two-way)
				["times_square", "moma"],              # 7th/5th Ave -> legal MoMA 90-deg turns
				["central_park_s", "columbus_circle"], # Central Park South & 57th St (two-way)
				["chrysler", "herald_sq"],             # E/W 34th St westbound (two-way double-yellow)
				["columbus_circle", "central_park_s"], # 57th/59th St eastbound (two-way)
				["moma", "bryant_park"],               # 5th/6th Ave Midtown rush + turns (one-way)
				["grand_central", "bryant_park"],      # E/W 42nd St westbound (two-way)
				["bryant_park", "moma"],               # 6th Ave northbound + cross-street turns (one-way)
			]
			_cli_twoway_idx = (_cli_twoway_idx + 1) % tw_pairs.size()
			var pair: Array = tw_pairs[_cli_twoway_idx]
			var sp_n: Dictionary = g_tw.get_spawn_transform_for_route(str(pair[0]), str(pair[1]))
			if sp_n.has("transform"):
				_pending_teleport_xform = sp_n["transform"]
				_pending_custom_teleport = true
				_post_teleport_skip = 6
			if sp_n.has("dst_node_id"):
				_pending_dest_node = int(sp_n["dst_node_id"])
				_pending_dest_name = str(sp_n["dst_name"])
			return

	recorded_frames += 1
	var fid: String = "%s_s%02d_f%05d" % [_rec_run_id, _cli_collect_seq_id, recorded_frames]
	var cam_rel_paths: Dictionary = {}
	var rel_root: String = "data/godot_fsd_v5_nav_rel" if _cli_collect_nav_rel else ("data/godot_fsd_v5_dagger_r2" if _cli_dagger_v5_2 else ("data/godot_fsd_v5_tl_focus" if _cli_collect_tl_focus else ("data/godot_fsd_v5_dagger" if _cli_dagger_v5 else ("data/godot_fsd_v5_midtown" if _cli_collect_v5 else ("data/godot_fsd_v4_dagger" if _cli_dagger_v4 else ("data/godot_fsd_v4_midtown" if _cli_collect_v4 else ("data/godot_fsd_v3_dagger" if _cli_dagger_v3 else ("data/godot_fsd_v3_midtown" if _cli_collect_v3 else ("data/godot_fsd_v2_3_twoway" if _cli_collect_twoway else ("data/godot_fsd_v2_3_r2" if _cli_dagger_r2 else "data/godot_fsd_v2_3_midtown"))))))))))
	# Guard: never record backwards-facing GPS frames during collection/DAgger!
	var rec_g10: Array = _last_expert_info.get("gps_10m", [0.0, 10.0])
	if float(rec_g10[1]) <= 1.2:
		return

	for cname in FSD_CAMERAS:
		var vp: SubViewport = cam_viewports[cname]
		var img: Image = vp.get_texture().get_image()
		if img == null or img.is_empty():
			return
		var abs_path: String = _fsd_v2_dir.path_join("frames/%s_%s.jpg" % [fid, cname])
		img.save_jpg(abs_path, 0.85)
		cam_rel_paths[cname] = "%s/frames/%s_%s.jpg" % [rel_root, fid, cname]

	var wps_arr: Array = []
	var wps_raw: Array[Vector2] = _last_expert_info["waypoints_ego"]
	for wp in wps_raw:
		wps_arr.append([snappedf(wp.x, 0.001), snappedf(wp.y, 0.001)])

	var bev_gt: Dictionary = _collect_ego_bev_actors()
	var rec := {
		"id": fid,
		"seq_id": _cli_collect_seq_id,
		"frame": recorded_frames,
		"cameras": cam_rel_paths,
		"speed_kmh": snappedf(speed_kmh, 0.1),
		"prev_steer": snappedf(current_steer_norm, 0.001),
		"yaw_rate_dps": snappedf(yaw_rate_deg, 0.1),
		"nav_cmd": int(_last_expert_info["nav_cmd"]),
		"dist_to_turn_m": float(_last_expert_info.get("dist_to_turn_m", 60.0)),
		"lane_change_dir": int(_last_expert_info.get("lane_change_dir", 0)),
		"is_two_way": bool(_last_expert_info.get("is_two_way", false)),
		"gps_10m": _last_expert_info.get("gps_10m", [0.0, 10.0]),
		"gps_25m": _last_expert_info.get("gps_25m", [0.0, 25.0]),
		"ego_pos": bev_gt["ego_pos"],
		"ego_yaw": bev_gt["ego_yaw"],
		"nearby_vehicles": bev_gt["nearby_vehicles"],
		"nearby_peds": bev_gt["nearby_peds"],
		"nearby_animals": bev_gt["nearby_animals"],
		"tl_loc": bev_gt["tl_loc"],
		"tl_loc_wide": bev_gt["tl_loc_wide"],
		"tl_distractors_main": bev_gt["tl_distractors_main"],
		"tl_distractors_wide": bev_gt["tl_distractors_wide"],
		"waypoints": wps_arr,
		"target_speed_mps": snappedf(float(_last_expert_info["target_speed_mps"]), 0.01),
		"hazard": bool(_last_expert_info["hazard"]),
		"red_light": bool(_last_expert_info["red_light"]),
		"traffic_light_state": int(_last_expert_info.get("traffic_light_state", 0)),
		"pedestrian_ahead": bool(_last_expert_info.get("pedestrian_ahead", false)),
		"pedestrian_dist_m": snappedf(float(_last_expert_info.get("pedestrian_dist_m", 99.0)), 0.1),
		"obstacle_type": str(_last_expert_info.get("obstacle_type", "none")),
		"lane_idx": int(_last_expert_info.get("lane_idx", 0)),
		"clean_steer": snappedf(float(_last_expert_info["clean_steer"]), 0.001),
		"clean_throttle": snappedf(float(_last_expert_info["clean_throttle"]), 0.001),
		"clean_brake": snappedf(float(_last_expert_info["clean_brake"]), 0.001),
		"lane_error_m": snappedf(float(_last_expert_info["lane_error_m"]), 0.01),
		"is_perturbing": bool(_last_expert_info["is_perturbing"]),
		"lighting": str(world_ref.call("get_lighting_name")) if world_ref != null else "day",
	}

	var manifest_path: String = _fsd_v2_dir.path_join("manifest.jsonl")
	var f := FileAccess.open(manifest_path, FileAccess.READ_WRITE)
	if f == null:
		f = FileAccess.open(manifest_path, FileAccess.WRITE)
	if f != null:
		f.seek_end()
		f.store_line(JSON.stringify(rec))
		f.close()

	if recorded_frames % 100 == 0:
		print("[FSD-COLLECT] %d / %d frames | speed=%.1f km/h | lane_err=%.2fm | light=%s" % [
			recorded_frames, _cli_collect_target, speed_kmh, float(_last_expert_info["lane_error_m"]), rec["lighting"]
		])

	if recorded_frames >= _cli_collect_target:
		print("[FSD-COLLECT] Completed %d frames! Exiting cleanly." % recorded_frames)
		get_tree().quit(0)


func _step_closed_loop_eval(delta: float) -> void:
	_cli_eval_elapsed_s += delta
	if _cli_eval_col_cd > 0.0:
		_cli_eval_col_cd -= delta
	if _cli_eval_ped_cd > 0.0:
		_cli_eval_ped_cd -= delta

	var step_d: float = global_position.distance_to(_cli_eval_prev_pos)
	if step_d < 5.0:
		_cli_eval_dist_m += step_d
		if auto_teacher_rescue_active:
			_cli_eval_rescue_dist_m += step_d
		else:
			_cli_eval_fsd_dist_m += step_d
	_cli_eval_prev_pos = global_position

	if auto_reverse_active and not _cli_eval_was_rev:
		_cli_eval_rev_triggers += 1
	_cli_eval_was_rev = auto_reverse_active
	if auto_teacher_rescue_active and not _cli_eval_was_rescue:
		_cli_eval_rescue_triggers += 1
	_cli_eval_was_rescue = auto_teacher_rescue_active

	var cur_miles: float = _cli_eval_dist_m / 1609.34
	if _cli_eval_target_miles > 0.0 and cur_miles >= _cli_eval_next_light_mi and world_ref != null:
		_cli_eval_next_light_mi += 0.70
		var nl: int = (int(world_ref.get("lighting_preset_index")) + 1) % 3
		world_ref.call("apply_lighting_preset", nl)
		print("[FSD-EVAL] Lighting switched -> %s at %.2f mi" % [str(world_ref.call("get_lighting_name")), cur_miles])

	if expert != null:
		var lane_err: float = expert.compute_lane_error_m()
		if not auto_teacher_rescue_active:
			_cli_eval_lane_err_sum += lane_err
			_cli_eval_samples += 1
			if lane_err > 0.95:
				_cli_eval_lane_dep_samples += 1
			if expert.is_going_wrong_way():
				_cli_eval_ww_samples += 1
			# Classify current road segment as one-way vs two-way double-yellow!
			var cur_tw: bool = false
			if world_ref != null and world_ref.get("graph") != null and not expert.nav_edge_ids.is_empty():
				var g_c: ManhattanGraph = world_ref.get("graph")
				var best_ed_d: float = 1e9
				for eid in expert.nav_edge_ids:
					var ed_c: Dictionary = g_c.edges[int(eid)]
					var pts_c: Array[Vector3] = ed_c["pts"]
					var mid_c: Vector3 = pts_c[pts_c.size() / 2]
					var dc: float = global_position.distance_squared_to(mid_c)
					if dc < best_ed_d:
						best_ed_d = dc
						cur_tw = (int(ed_c["oneway"]) == 0)
			if cur_tw:
				_cli_eval_tw_samples += 1
				_cli_eval_tw_err_sum += lane_err
				if lane_err > 0.95:
					_cli_eval_tw_dep += 1
			else:
				_cli_eval_ow_samples += 1
				_cli_eval_ow_err_sum += lane_err
				if lane_err > 0.95:
					_cli_eval_ow_dep += 1
		_cli_eval_min_obs_m = minf(_cli_eval_min_obs_m, expert.last_obstacle_dist_m)
		_cli_eval_min_ped_m = minf(_cli_eval_min_ped_m, expert.last_pedestrian_dist_m)
		if expert.last_pedestrian_ahead and speed_kmh < 8.0 and _cli_eval_ped_cd <= 0.0:
			_cli_eval_ped_yields += 1
			_cli_eval_ped_cd = 3.0
		if expert.last_pedestrian_dist_m < 0.75 and speed_kmh > 4.5 and _cli_eval_col_cd <= 0.0:
			_cli_eval_ped_collisions += 1
			_cli_eval_collisions += 1
			_cli_eval_col_cd = 3.0
		elif expert.last_obstacle_dist_m < 0.85 and speed_kmh > 4.0 and _cli_eval_col_cd <= 0.0:
			_cli_eval_collisions += 1
			_cli_eval_col_cd = 2.0
		if _cli_eval_samples > 0 and _cli_eval_samples % 300 == 1:
			print("[FSD-EVAL %.2fmi t=%.0fs] spd=%.1f err=%.2fm haz=%.0f%% rescues=%d rev=%d score=%d | %s" % [
				cur_miles, _cli_eval_elapsed_s, speed_kmh, lane_err, _ap_hazard_prob * 100.0,
				_cli_eval_rescue_triggers, _cli_eval_rev_triggers, fsd_score, expert.next_turn_text
			])

	var done_by_miles: bool = _cli_eval_target_miles > 0.0 and cur_miles >= _cli_eval_target_miles
	var done_by_time: bool = _cli_eval_elapsed_s >= _cli_eval_duration_s
	if done_by_miles or done_by_time:
		var mean_lane_err: float = _cli_eval_lane_err_sum / maxf(1.0, float(_cli_eval_samples))
		var lane_dep_pct: float = 100.0 * float(_cli_eval_lane_dep_samples) / maxf(1.0, float(_cli_eval_samples))
		var ow_err: float = _cli_eval_ow_err_sum / maxf(1.0, float(_cli_eval_ow_samples))
		var ow_dep_pct: float = 100.0 * float(_cli_eval_ow_dep) / maxf(1.0, float(_cli_eval_ow_samples))
		var tw_err: float = _cli_eval_tw_err_sum / maxf(1.0, float(_cli_eval_tw_samples))
		var tw_dep_pct: float = 100.0 * float(_cli_eval_tw_dep) / maxf(1.0, float(_cli_eval_tw_samples))
		var mean_lat_ms: float = 0.0
		for lv in _cli_eval_latencies:
			mean_lat_ms += lv
		if _cli_eval_latencies.size() > 0:
			mean_lat_ms /= float(_cli_eval_latencies.size())

		var report := {
			"duration_s": snappedf(_cli_eval_elapsed_s, 0.1),
			"distance_driven_m": snappedf(_cli_eval_dist_m, 0.1),
			"distance_driven_miles": snappedf(cur_miles, 0.02),
			"fsd_autonomous_miles": snappedf(_cli_eval_fsd_dist_m / 1609.34, 0.02),
			"teacher_rescue_miles": snappedf(_cli_eval_rescue_dist_m / 1609.34, 0.02),
			"fsd_autonomy_pct": snappedf(100.0 * _cli_eval_fsd_dist_m / maxf(1.0, _cli_eval_dist_m), 0.1),
			"avg_speed_kmh": snappedf((_cli_eval_dist_m / maxf(_cli_eval_elapsed_s, 0.1)) * 3.6, 0.1),
			"mean_lane_error_m": snappedf(mean_lane_err, 0.01),
			"lane_departure_pct": snappedf(lane_dep_pct, 0.1),
			"oneway_samples": _cli_eval_ow_samples,
			"oneway_mean_lane_error_m": snappedf(ow_err, 0.01),
			"oneway_departure_pct": snappedf(ow_dep_pct, 0.1),
			"twoway_samples": _cli_eval_tw_samples,
			"twoway_mean_lane_error_m": snappedf(tw_err, 0.01),
			"twoway_departure_pct": snappedf(tw_dep_pct, 0.1),
			"wrong_way_samples": _cli_eval_ww_samples,
			"wrong_way_pct": snappedf(100.0 * float(_cli_eval_ww_samples) / maxf(1.0, float(_cli_eval_samples)), 0.1),
			"min_obstacle_clearance_m": snappedf(_cli_eval_min_obs_m, 0.01),
			"min_pedestrian_clearance_m": snappedf(_cli_eval_min_ped_m, 0.01),
			"pedestrian_yield_events": _cli_eval_ped_yields,
			"pedestrian_collisions": _cli_eval_ped_collisions,
			"collisions": _cli_eval_collisions,
			"auto_teacher_rescues": _cli_eval_rescue_triggers,
			"auto_reverse_triggers": _cli_eval_rev_triggers,
			"destinations_arrived": expert.arrived_count if expert != null else 0,
			"fsd_score": fsd_score,
			"improvement_score": fsd_improvement_score,
			"penalty_score": fsd_penalty_score,
			"mistakes": mistake_counts.duplicate(),
			"improved": improved_counts.duplicate(),
			"mean_bridge_latency_ms": snappedf(mean_lat_ms, 0.01),
			"inference_calls": _cli_eval_latencies.size(),
			"runtime": "expert-teacher" if _cli_eval_is_expert else ("rust-gdextension" if use_rust_native_fsd else "python-http"),
			"model": "expert_teacher_v2" if _cli_eval_is_expert else str(last_decision.get("model", "unknown")),
		}
		var proj_dir: String = ProjectSettings.globalize_path("res://")
		var is_v5_rep: bool = bool(last_decision.get("is_v5_motion", false))
		var is_v4_rep: bool = bool(last_decision.get("is_v4_bev", false))
		var is_v3_rep: bool = bool(last_decision.get("is_v3_e2e", false))
		var out_dir: String = proj_dir.path_join("../../artifacts/fsd_v5" if is_v5_rep else ("../../artifacts/fsd_v4" if is_v4_rep else ("../../artifacts/fsd_v3" if is_v3_rep else "../../artifacts/fsd_v2"))).simplify_path()
		DirAccess.make_dir_recursive_absolute(out_dir)
		var fname: String = "eval_2mile_report.json" if _cli_eval_target_miles > 0.0 else ("expert_teacher_eval.json" if _cli_eval_is_expert else "closed_loop_eval.json")
		var out_path: String = out_dir.path_join(fname)
		var f := FileAccess.open(out_path, FileAccess.WRITE)
		if f != null:
			f.store_string(JSON.stringify(report, "  ") + "\n")
			f.close()
		print("[FSD-EVAL] DONE: %s" % JSON.stringify(report))
		get_tree().quit(0)


func _capture_bug_frame_sample() -> Dictionary:
	if _last_expert_info.is_empty():
		return {}
	# NEVER record reverse-gear frames (inverted steering sign!) or far off-route frames
	# where the old A* polyline points through buildings with full-lock ±1.0 steering.
	if gear_str == "R" or auto_reverse_active or speed_kmh < -0.3 or bool(_last_expert_info.get("is_reversing", false)):
		return {}
	var lane_err_cur: float = absf(float(_last_expert_info.get("lane_error_m", 0.0)))
	if lane_err_cur > 2.2:
		return {}
	var bug_g10: Array = _last_expert_info.get("gps_10m", [0.0, 10.0])
	if float(bug_g10[1]) <= 1.2:
		return {}
	var wps_arr: Array = []
	var wps_src: Variant = _last_expert_info.get("waypoints_ego", _last_expert_info.get("waypoints", []))
	for wp in wps_src:
		wps_arr.append([snappedf(wp.x, 0.01), snappedf(wp.y, 0.01)])
	if wps_arr.size() != 8:
		return {}

	var cam_imgs: Dictionary = {}
	for cname in FSD_CAMERAS:
		var vp: SubViewport = cam_viewports[cname]
		var img: Image = vp.get_texture().get_image()
		if img == null or img.is_empty():
			return {}
		cam_imgs[cname] = img.duplicate()

	var bev_gt_s: Dictionary = _collect_ego_bev_actors()
	return {
		"cam_imgs": cam_imgs,
		"speed_kmh": snappedf(speed_kmh, 0.1),
		"prev_steer": snappedf(current_steer_norm, 0.001),
		"yaw_rate_dps": snappedf(yaw_rate_deg, 0.1),
		"nav_cmd": int(_last_expert_info.get("nav_cmd", 0)),
		"dist_to_turn_m": float(_last_expert_info.get("dist_to_turn_m", 60.0)),
		"lane_change_dir": int(_last_expert_info.get("lane_change_dir", 0)),
		"is_two_way": bool(_last_expert_info.get("is_two_way", false)),
		"gps_10m": _last_expert_info.get("gps_10m", [0.0, 10.0]),
		"gps_25m": _last_expert_info.get("gps_25m", [0.0, 25.0]),
		"ego_pos": bev_gt_s["ego_pos"],
		"ego_yaw": bev_gt_s["ego_yaw"],
		"nearby_vehicles": bev_gt_s["nearby_vehicles"],
		"nearby_peds": bev_gt_s["nearby_peds"],
		"waypoints": wps_arr,
		"target_speed_mps": snappedf(float(_last_expert_info.get("target_speed_mps", 0.0)), 0.01),
		"hazard": bool(_last_expert_info.get("hazard", false)),
		"red_light": bool(_last_expert_info.get("red_light", false)),
		"traffic_light_state": int(_last_expert_info.get("traffic_light_state", 0)),
		"pedestrian_ahead": bool(_last_expert_info.get("pedestrian_ahead", false)),
		"pedestrian_dist_m": snappedf(float(_last_expert_info.get("pedestrian_dist_m", 99.0)), 0.1),
		"obstacle_type": str(_last_expert_info.get("obstacle_type", "none")),
		"lane_idx": int(_last_expert_info.get("lane_idx", 0)),
		"clean_steer": snappedf(float(_last_expert_info.get("clean_steer", 0.0)), 0.001),
		"clean_throttle": snappedf(float(_last_expert_info.get("clean_throttle", 0.0)), 0.001),
		"clean_brake": snappedf(float(_last_expert_info.get("clean_brake", 0.0)), 0.001),
		"lane_error_m": snappedf(float(_last_expert_info.get("lane_error_m", 0.0)), 0.01),
		"is_perturbing": false,
		"lighting": str(world_ref.call("get_lighting_name")) if world_ref != null else "day",
		"fsd_pred": {
			"active": autopilot_enabled,
			"model": str(last_decision.get("model", "none")),
			"steer": snappedf(_ap_steer_cmd, 0.001),
			"throttle": snappedf(_ap_throttle_cmd, 0.001),
			"brake": snappedf(_ap_brake_cmd, 0.001),
			"hazard_prob": snappedf(_ap_hazard_prob, 0.001),
			"target_speed_kmh": snappedf(float(last_decision.get("target_speed_kmh", 0.0)), 0.1),
		},
	}


func _write_bug_frame_to_disk(sample: Dictionary, report_id: String, reason: String, seq_id: int, frame_idx: int) -> void:
	var fid: String = "%s_f%02d" % [report_id, frame_idx]
	var cam_rel_paths: Dictionary = {}
	var cam_imgs: Dictionary = sample["cam_imgs"]
	for cname in FSD_CAMERAS:
		var img: Image = cam_imgs[cname]
		var abs_path: String = _bug_dir.path_join("frames/%s_%s.jpg" % [fid, cname])
		img.save_jpg(abs_path, 0.90)
		cam_rel_paths[cname] = "data/fsd_bug_reports/frames/%s_%s.jpg" % [fid, cname]

	var rec := {
		"id": fid,
		"report_id": report_id,
		"bug_reason": reason,
		"mistake_type": reason,
		"penalty_weight": snappedf(_bug_active_penalty_w, 0.1),
		"is_bug_report": true,
		"seq_id": seq_id,
		"frame": frame_idx,
		"cameras": cam_rel_paths,
		"speed_kmh": sample["speed_kmh"],
		"prev_steer": sample["prev_steer"],
		"yaw_rate_dps": sample["yaw_rate_dps"],
		"nav_cmd": sample["nav_cmd"],
		"dist_to_turn_m": sample.get("dist_to_turn_m", 60.0),
		"lane_change_dir": sample.get("lane_change_dir", 0),
		"is_two_way": sample.get("is_two_way", false),
		"gps_10m": sample.get("gps_10m", [0.0, 10.0]),
		"gps_25m": sample.get("gps_25m", [0.0, 25.0]),
		"ego_pos": sample.get("ego_pos", [0.0, 0.0]),
		"ego_yaw": sample.get("ego_yaw", 0.0),
		"nearby_vehicles": sample.get("nearby_vehicles", []),
		"nearby_peds": sample.get("nearby_peds", []),
		"waypoints": sample["waypoints"],
		"target_speed_mps": sample["target_speed_mps"],
		"hazard": sample["hazard"],
		"red_light": sample["red_light"],
		"traffic_light_state": sample.get("traffic_light_state", 0),
		"pedestrian_ahead": sample["pedestrian_ahead"],
		"pedestrian_dist_m": sample["pedestrian_dist_m"],
		"obstacle_type": sample["obstacle_type"],
		"lane_idx": sample["lane_idx"],
		"clean_steer": sample["clean_steer"],
		"clean_throttle": sample["clean_throttle"],
		"clean_brake": sample["clean_brake"],
		"lane_error_m": sample["lane_error_m"],
		"is_perturbing": false,
		"lighting": sample["lighting"],
		"fsd_pred": sample["fsd_pred"],
	}
	var manifest_path: String = _bug_dir.path_join("manifest.jsonl")
	var f := FileAccess.open(manifest_path, FileAccess.READ_WRITE)
	if f == null:
		f = FileAccess.open(manifest_path, FileAccess.WRITE)
	if f != null:
		f.seek_end()
		f.store_line(JSON.stringify(rec))
		f.close()


func _step_bug_report_buffer(delta: float) -> void:
	if bug_report_toast_timer > 0.0:
		bug_report_toast_timer = maxf(0.0, bug_report_toast_timer - delta)
	# Skip ring buffer overhead during headless/automated bulk dataset collection
	if _cli_collect_target > 0 or _cli_eval_duration_s > 0.0:
		return
	if Engine.get_process_frames() < 10:
		return
	_bug_buf_timer += delta
	if _bug_buf_timer < 0.20:
		return
	_bug_buf_timer = 0.0

	# Capture synced 8-cam frames continuously during Auto-Teacher Rescue OR post-report window
	if _bug_recording_rescue and auto_teacher_rescue_active:
		var rescue_sample: Dictionary = _capture_bug_frame_sample()
		if not rescue_sample.is_empty():
			_bug_active_frame_idx += 1
			_write_bug_frame_to_disk(rescue_sample, _bug_active_report_id, _bug_active_reason, _bug_active_seq_id, _bug_active_frame_idx)
	elif _bug_post_remaining > 0:
		var post_sample: Dictionary = _capture_bug_frame_sample()
		if not post_sample.is_empty():
			_bug_active_frame_idx += 1
			_write_bug_frame_to_disk(post_sample, _bug_active_report_id, _bug_active_reason, _bug_active_seq_id, _bug_active_frame_idx)
			_bug_post_remaining -= 1
			if _bug_post_remaining == 0:
				bug_report_toast_text = "✓ FSD Report #%d saved (%s • %d frames -> data/fsd_bug_reports/)" % [
					bug_report_count, _bug_active_reason, _bug_active_frame_idx
				]
				bug_report_toast_timer = 4.5
				print("[FSD-REPORT] Completed %d-frame training clip for %s (%s)" % [
					_bug_active_frame_idx, _bug_active_report_id, _bug_active_reason
				])
	elif autopilot_enabled or expert_enabled:
		var sample: Dictionary = _capture_bug_frame_sample()
		if not sample.is_empty():
			_bug_ring_buf.append(sample)
			while _bug_ring_buf.size() > BUG_RING_MAX_FRAMES:
				_bug_ring_buf.pop_front()


func _penalty_weight_for_reason(reason: String) -> float:
	match reason:
		"pedestrian_hit":
			return 6.0
		"vehicle_collision":
			return 5.0
		"red_light_run":
			return 4.0
		"curb_mount":
			return 3.8
		"auto_off_route_recovery", "missed_turn":
			return 3.4
		"auto_stuck_phantom_brake", "phantom_brake_stuck", "auto_stuck_deadlock":
			return 3.2
		_:
			return 2.8


func report_fsd_issue(custom_tag: String = "", is_auto_rescue: bool = false, penalty_w: float = -1.0) -> void:
	## One-key / one-click (or Automatic Stuck Watchdog) Tesla FSD Issue Snapshot Reporter.
	## Saves full HUD screenshot + rolling 12 pre-frames + post/Teacher-rescue recovery frames
	## labeled with Expert Teacher ground truth directly into data/fsd_bug_reports/manifest.jsonl!
	DirAccess.make_dir_recursive_absolute(_bug_dir.path_join("frames"))
	DirAccess.make_dir_recursive_absolute(_bug_dir.path_join("screenshots"))

	bug_report_count += 1
	var ts: int = int(Time.get_unix_time_from_system())
	var report_id: String = ("auto_%03d_%d" if is_auto_rescue else "bug_%03d_%d") % [bug_report_count, ts]
	var reason: String = custom_tag.strip_edges()
	if reason.is_empty():
		var lane_err: float = float(_last_expert_info.get("lane_error_m", 0.0))
		var red_l: bool = bool(_last_expert_info.get("red_light", false))
		var ped_a: bool = bool(_last_expert_info.get("pedestrian_ahead", false))
		var ped_d: float = float(_last_expert_info.get("pedestrian_dist_m", 99.0))
		var nav_c: int = int(_last_expert_info.get("nav_cmd", 0))
		if speed_kmh < 3.5 and not red_l and not ped_a and _ap_hazard_prob >= 0.55:
			reason = "phantom_brake_stuck"
		elif nav_c != 0 and lane_err > 3.2:
			reason = "missed_turn"
		elif ped_a and ped_d < 4.5 and _ap_brake_cmd < 0.20:
			reason = "pedestrian_near_miss"
		elif lane_err > 1.35:
			reason = "lane_drift"
		else:
			reason = "fsd_issue_flagged"

	# 1. Save full viewport HUD screenshot for visual inspection
	var shot_rel: String = "data/fsd_bug_reports/screenshots/%s_hud.jpg" % report_id
	var vimg: Image = get_viewport().get_texture().get_image()
	if vimg != null and not vimg.is_empty():
		vimg.save_jpg(_bug_dir.path_join("screenshots/%s_hud.jpg" % report_id), 0.90)

	# 2. Flush rolling pre-trigger 8-camera sequence (plus current instant)
	_bug_active_penalty_w = penalty_w if penalty_w > 0.0 else _penalty_weight_for_reason(reason)
	var seq_id: int = 10000 + bug_report_count
	var f_idx: int = 0
	for s in _bug_ring_buf:
		f_idx += 1
		_write_bug_frame_to_disk(s, report_id, reason, seq_id, f_idx)
	var now_sample: Dictionary = _capture_bug_frame_sample()
	if not now_sample.is_empty():
		f_idx += 1
		_write_bug_frame_to_disk(now_sample, report_id, reason, seq_id, f_idx)

	# 3. Log compact human-readable incident summary
	var street: String = str(world_ref.get("current_street_name")) if world_ref != null else "Unknown"
	var summary := {
		"report_id": report_id,
		"report_num": bug_report_count,
		"auto_triggered": is_auto_rescue,
		"unix_time": ts,
		"reason": reason,
		"street": street,
		"pos": [snappedf(global_position.x, 0.1), snappedf(global_position.z, 0.1)],
		"speed_kmh": snappedf(speed_kmh, 0.1),
		"nav_cmd": int(_last_expert_info.get("nav_cmd", 0)),
		"expert_hazard": bool(_last_expert_info.get("hazard", false)),
		"expert_red_light": bool(_last_expert_info.get("red_light", false)),
		"expert_ped_ahead": bool(_last_expert_info.get("pedestrian_ahead", false)),
		"expert_target_kmh": snappedf(float(_last_expert_info.get("target_speed_mps", 0.0)) * 3.6, 0.1),
		"expert_steer": snappedf(float(_last_expert_info.get("clean_steer", 0.0)), 0.001),
		"fsd_model": str(last_decision.get("model", "none")),
		"fsd_hazard_prob": snappedf(_ap_hazard_prob, 0.001),
		"fsd_steer": snappedf(_ap_steer_cmd, 0.001),
		"fsd_brake": snappedf(_ap_brake_cmd, 0.001),
		"fsd_target_kmh": snappedf(float(last_decision.get("target_speed_kmh", 0.0)), 0.1),
		"screenshot": shot_rel,
		"pre_frames": f_idx,
		"post_frames_planned": -1 if is_auto_rescue else BUG_POST_FRAMES,
	}
	var idx_path: String = _bug_dir.path_join("reports_index.jsonl")
	var f := FileAccess.open(idx_path, FileAccess.READ_WRITE)
	if f == null:
		f = FileAccess.open(idx_path, FileAccess.WRITE)
	if f != null:
		f.seek_end()
		f.store_line(JSON.stringify(summary))
		f.close()

	# 4. Stream either full Teacher-rescue frames OR 8 post-trigger frames
	_bug_active_report_id = report_id
	_bug_active_reason = reason
	_bug_active_seq_id = seq_id
	_bug_active_frame_idx = f_idx
	_bug_recording_rescue = is_auto_rescue
	_bug_post_remaining = 0 if is_auto_rescue else BUG_POST_FRAMES
	_bug_ring_buf.clear()

	if is_auto_rescue:
		bug_report_toast_text = "⚡ Auto-Report #%d (%s) — Teacher taking over to rescue & learn!" % [bug_report_count, reason]
		bug_report_toast_timer = 8.0
	else:
		bug_report_toast_text = "⚑ Recording FSD Report #%d (%s @ %s)..." % [bug_report_count, reason, street]
		bug_report_toast_timer = 5.0
	print("[FSD-REPORT] Triggered %s (auto=%s) | reason=%s | street=%s | pre_frames=%d | fsd_haz=%.0f%% vs expert_haz=%s" % [
		report_id, str(is_auto_rescue), reason, street, f_idx, _ap_hazard_prob * 100.0, str(summary["expert_hazard"])
	])


func _step_auto_rescue_watchdog(delta: float) -> void:
	## Self-healing closed-loop monitor: if FSD gets stuck (phantom brake on green, deadlock, or
	## severe off-route), automatically reports the incident, lets the Expert Teacher drive through
	## the tricky maneuver while recording every frame, then hands control smoothly back to FSD!
	if not auto_rescue_enabled:
		return
	if _rescue_cooldown_t > 0.0:
		_rescue_cooldown_t = maxf(0.0, _rescue_cooldown_t - delta)

	var lane_err: float = float(_last_expert_info.get("lane_error_m", 0.0))
	var red_l: bool = bool(_last_expert_info.get("red_light", false))
	var ped_a: bool = bool(_last_expert_info.get("pedestrian_ahead", false))
	var obs_d: float = expert.last_obstacle_dist_m if expert != null else 99.0
	var obs_t: String = str(_last_expert_info.get("obstacle_type", "none"))
	var nav_c: int = int(_last_expert_info.get("nav_cmd", 0))

	if not auto_teacher_rescue_active:
		if _rescue_cooldown_t > 0.0:
			return
		var waiting_for_car: bool = (obs_t == "vehicle" and obs_d < 12.0)
		# 1. Clear-road phantom brake (NEVER fire when legitimately stopped behind a car, pedestrian, or red light!)
		if speed_kmh < 2.2 and not red_l and not ped_a and not waiting_for_car and obs_d > 9.0:
			_stuck_clear_t += delta
		else:
			_stuck_clear_t = maxf(0.0, _stuck_clear_t - delta * 2.0)

		# 2. General non-red-light deadlock (e.g. wedged near curb/corner; give traffic cars 18s to clear!)
		if speed_kmh < 1.2 and not red_l and not ped_a and (not waiting_for_car or _stuck_any_t > 12.0):
			_stuck_any_t += delta
		else:
			_stuck_any_t = maxf(0.0, _stuck_any_t - delta * 2.0)

		# 3. Severe off-route / missed turn drift
		if lane_err > 7.0:
			_off_route_t += delta
		else:
			_off_route_t = maxf(0.0, _off_route_t - delta * 2.0)

		# 4. Sustained wrong-way / double-yellow oncoming intrusion
		var is_ww: bool = expert != null and expert.is_going_wrong_way() and speed_kmh > 4.0
		if is_ww:
			_wrong_way_t += delta
		else:
			_wrong_way_t = maxf(0.0, _wrong_way_t - delta * 2.0)

		var trigger_reason: String = ""
		if _stuck_clear_t >= 3.2:
			trigger_reason = "auto_stuck_phantom_brake"
		elif _stuck_any_t >= 5.0:
			trigger_reason = "auto_stuck_deadlock"
		elif _wrong_way_t >= 1.8:
			trigger_reason = "auto_wrong_way_recovery"
		elif _off_route_t >= 2.2:
			trigger_reason = "auto_off_route_recovery"

		if not trigger_reason.is_empty():
			_stuck_clear_t = 0.0
			_stuck_any_t = 0.0
			_off_route_t = 0.0
			_wrong_way_t = 0.0
			_rescue_elapsed_t = 0.0
			_rescue_wedged_t = 0.0
			auto_teacher_rescue_active = true
			auto_rescue_count += 1
			auto_rescue_reason = trigger_reason
			if trigger_reason == "auto_wrong_way_recovery":
				_record_mistake_penalty("wrong_way", 50, 4.5, "WRONG-WAY / DOUBLE-YELLOW INTRUSION!", false)
			elif trigger_reason == "auto_off_route_recovery":
				_record_mistake_penalty("off_route", 30, 3.4, "OFF-ROUTE / MISSED TURN", false)
			else:
				_record_mistake_penalty("stuck", 25, 3.2, "STUCK / PHANTOM BRAKE", false)
			report_fsd_issue(trigger_reason, true)
			print("[FSD-AUTO-RESCUE] #%d Engaged Expert Teacher takeover (%s)" % [auto_rescue_count, trigger_reason])
	else:
		_rescue_elapsed_t += delta
		# Safety escape if car was physically wedged against a building/curb before Teacher took over
		if speed_kmh < 0.8 and not red_l and not ped_a:
			_rescue_wedged_t += delta
			if _rescue_wedged_t >= 2.8 and expert != null and expert.nav_route_pts.size() >= 2:
				_rescue_wedged_t = 0.0
				var ri: int = clampi(expert._route_i, 0, expert.nav_route_pts.size() - 2)
				var p0: Vector3 = expert.nav_route_pts[ri]
				var p1: Vector3 = expert.nav_route_pts[ri + 1]
				var dir_v: Vector3 = p1 - p0
				dir_v.y = 0.0
				if dir_v.length() > 0.1:
					dir_v = dir_v.normalized()
					var safe_pos := Vector3(p0.x, 0.50, p0.z)
					_pending_teleport_xform = Transform3D(Basis(Vector3.UP, atan2(dir_v.x, dir_v.z)), safe_pos)
					_pending_custom_teleport = true
					sleeping = false
					print("[FSD-AUTO-RESCUE] Car physically wedged -> snapped cleanly back onto route centerline")
		else:
			_rescue_wedged_t = 0.0

		# Hand control smoothly back to Neural FSD once cleanly moving & aligned on the lane (or max 9.5s)
		var recovered_cleanly: bool = (_rescue_elapsed_t >= 3.5 and speed_kmh >= 11.0 and lane_err <= 1.35 and nav_c == 0)
		var rescue_timed_out: bool = (_rescue_elapsed_t >= 9.5)
		if recovered_cleanly or rescue_timed_out:
			_finish_auto_teacher_rescue("Recovered cleanly" if recovered_cleanly else "Max rescue window")


func _finish_auto_teacher_rescue(note: String) -> void:
	if not auto_teacher_rescue_active:
		return
	auto_teacher_rescue_active = false
	_bug_recording_rescue = false
	_rescue_cooldown_t = 4.0
	_ap_reset_hidden = true # Flush stale phantom-brake GRU hidden state on handback!
	var frames_saved: int = _bug_active_frame_idx
	bug_report_toast_text = "✓ Teacher Rescue #%d done (+%d frames saved) -> Resumed FSD v5.0" % [auto_rescue_count, frames_saved]
	bug_report_toast_timer = 4.5
	print("[FSD-AUTO-RESCUE] #%d Complete (%s) | saved %d frames -> Resumed FSD v5.0" % [auto_rescue_count, note, frames_saved])


func toggle_live_feedback_loop() -> void:
	live_feedback_enabled = not live_feedback_enabled
	_live_fb_gap = true
	bug_report_toast_text = "⟳ Live Feedback Loop: %s (%d frames collected)" % [
		"ON (auto-collecting + Teacher rescue)" if live_feedback_enabled else "PAUSED",
		live_feedback_frames
	]
	bug_report_toast_timer = 3.5
	print("[FSD-LOOP] Live feedback loop toggled -> %s" % str(live_feedback_enabled))


func _write_live_feedback_frame(sample: Dictionary, tag: String) -> void:
	DirAccess.make_dir_recursive_absolute(_live_fb_dir.path_join("frames"))
	live_feedback_frames += 1
	_live_fb_frame_idx += 1
	var fid: String = "fb_%06d" % live_feedback_frames
	var cam_rel_paths: Dictionary = {}
	var cam_imgs: Dictionary = sample["cam_imgs"]
	for cname in FSD_CAMERAS:
		var img: Image = cam_imgs[cname]
		var abs_path: String = _live_fb_dir.path_join("frames/%s_%s.jpg" % [fid, cname])
		img.save_jpg(abs_path, 0.88)
		cam_rel_paths[cname] = "data/fsd_live_feedback/frames/%s_%s.jpg" % [fid, cname]

	var rec := {
		"id": fid,
		"is_live_feedback": true,
		"feedback_tag": tag,
		"seq_id": _live_fb_seq_id,
		"frame": _live_fb_frame_idx,
		"cameras": cam_rel_paths,
		"speed_kmh": sample["speed_kmh"],
		"prev_steer": sample["prev_steer"],
		"yaw_rate_dps": sample["yaw_rate_dps"],
		"nav_cmd": sample["nav_cmd"],
		"dist_to_turn_m": sample.get("dist_to_turn_m", 60.0),
		"lane_change_dir": sample.get("lane_change_dir", 0),
		"is_two_way": sample.get("is_two_way", false),
		"gps_10m": sample.get("gps_10m", [0.0, 10.0]),
		"gps_25m": sample.get("gps_25m", [0.0, 25.0]),
		"ego_pos": sample.get("ego_pos", [0.0, 0.0]),
		"ego_yaw": sample.get("ego_yaw", 0.0),
		"nearby_vehicles": sample.get("nearby_vehicles", []),
		"nearby_peds": sample.get("nearby_peds", []),
		"waypoints": sample["waypoints"],
		"target_speed_mps": sample["target_speed_mps"],
		"hazard": sample["hazard"],
		"red_light": sample["red_light"],
		"traffic_light_state": sample.get("traffic_light_state", 0),
		"pedestrian_ahead": sample["pedestrian_ahead"],
		"pedestrian_dist_m": sample["pedestrian_dist_m"],
		"obstacle_type": sample["obstacle_type"],
		"lane_idx": sample["lane_idx"],
		"clean_steer": sample["clean_steer"],
		"clean_throttle": sample["clean_throttle"],
		"clean_brake": sample["clean_brake"],
		"lane_error_m": sample["lane_error_m"],
		"is_perturbing": false,
		"lighting": sample["lighting"],
		"fsd_pred": sample["fsd_pred"],
	}
	var manifest_path: String = _live_fb_dir.path_join("manifest.jsonl")
	var f := FileAccess.open(manifest_path, FileAccess.READ_WRITE)
	if f == null:
		f = FileAccess.open(manifest_path, FileAccess.WRITE)
	if f != null:
		f.seek_end()
		f.store_line(JSON.stringify(rec))
		f.close()


func _step_live_feedback_collector(delta: float) -> void:
	## Continuous online shadow/DAgger collector while testing FSD interactively:
	## logs high-signal turns, pedestrian encounters, Student-vs-Teacher disagreements,
	## and periodic balanced cruise bursts directly to data/fsd_live_feedback/manifest.jsonl!
	if not live_feedback_enabled or _cli_collect_target > 0 or _cli_eval_duration_s > 0.0:
		return
	if not autopilot_enabled or auto_teacher_rescue_active:
		_live_fb_gap = true
		return
	if Engine.get_process_frames() < 15 or _last_expert_info.is_empty():
		return

	_live_fb_cruise_t += delta
	_live_fb_timer += delta
	if _live_fb_timer < 0.20:
		return
	_live_fb_timer = 0.0

	# Avoid bloating disk with dozens of identical red-light stopped frames
	var red_l: bool = bool(_last_expert_info.get("red_light", false))
	if speed_kmh < 0.8 and red_l:
		_live_fb_stopped_cnt += 1
		if _live_fb_stopped_cnt > 2:
			_live_fb_gap = true
			return
	else:
		_live_fb_stopped_cnt = 0

	var nav_c: int = int(_last_expert_info.get("nav_cmd", 0))
	var ped_a: bool = bool(_last_expert_info.get("pedestrian_ahead", false))
	var ped_d: float = float(_last_expert_info.get("pedestrian_dist_m", 99.0))
	var lane_err: float = float(_last_expert_info.get("lane_error_m", 0.0))
	var exp_st: float = float(_last_expert_info.get("clean_steer", 0.0))
	var exp_haz: float = 1.0 if bool(_last_expert_info.get("hazard", false)) else 0.0

	# Skip off-route (>2.2m) or reversing frames so live feedback never poisons forward lane-keeping
	if absf(lane_err) > 2.2 or gear_str == "R" or auto_reverse_active or speed_kmh < -0.3 or bool(_last_expert_info.get("is_reversing", false)):
		_live_fb_gap = true
		return

	var tag: String = ""
	if nav_c != 0:
		tag = "turn"
	elif ped_a or ped_d < 16.0:
		tag = "pedestrian"
	elif absf(_ap_steer_cmd - exp_st) >= 0.10:
		tag = "steer_disagree"
	elif absf(_ap_hazard_prob - exp_haz) >= 0.30:
		tag = "hazard_disagree"
	elif lane_err >= 0.55:
		tag = "lane_recovery"
	elif _live_fb_burst_rem > 0:
		tag = "cruise_balance"
		_live_fb_burst_rem -= 1
	elif _live_fb_cruise_t >= 5.0 and speed_kmh > 8.0:
		_live_fb_cruise_t = 0.0
		_live_fb_burst_rem = 5
		tag = "cruise_balance"

	if tag.is_empty():
		_live_fb_gap = true
		return

	if _live_fb_gap:
		_live_fb_seq_id += 1
		_live_fb_frame_idx = 0
		_live_fb_gap = false

	var sample: Dictionary = _capture_bug_frame_sample()
	if not sample.is_empty():
		_write_live_feedback_frame(sample, tag)


func _log_score_event(kind: String, category: String, delta_pts: int, label: String) -> void:
	DirAccess.make_dir_recursive_absolute(_bug_dir)
	var street: String = str(world_ref.get("current_street_name")) if world_ref != null else "Unknown"
	var ev := {
		"unix_time": int(Time.get_unix_time_from_system()),
		"kind": kind,
		"category": category,
		"delta_pts": delta_pts,
		"label": label,
		"street": street,
		"fsd_score": fsd_score,
		"improvement_score": fsd_improvement_score,
		"penalty_score": fsd_penalty_score,
		"mistakes": mistake_counts.duplicate(),
		"improved": improved_counts.duplicate(),
	}
	var p: String = _bug_dir.path_join("score_history.jsonl")
	var f := FileAccess.open(p, FileAccess.READ_WRITE)
	if f == null:
		f = FileAccess.open(p, FileAccess.WRITE)
	if f != null:
		f.seek_end()
		f.store_line(JSON.stringify(ev))
		f.close()


func _record_mistake_penalty(cat: String, pen_pts: int, pen_weight: float, label: String, auto_report: bool = true, report_tag: String = "") -> void:
	fsd_score -= pen_pts
	fsd_penalty_score += pen_pts
	mistake_counts[cat] = int(mistake_counts.get(cat, 0)) + 1
	_rew_turn_had_mistake = true
	_rew_clean_dist_m = 0.0
	score_event_text = "PENALTY -%d  •  %s (Loss Weight %.1fx)" % [pen_pts, label, pen_weight]
	score_event_color = Color(1.0, 0.30, 0.26)
	score_event_timer = 4.2
	_log_score_event("penalty", cat, -pen_pts, label)
	print("[FSD-PENALTY] -%d (%s) | total_score=%d | mistakes=%s" % [pen_pts, label, fsd_score, JSON.stringify(mistake_counts)])
	if auto_report and not report_tag.is_empty():
		report_fsd_issue(report_tag, false, pen_weight)


func _record_improvement_reward(cat: String, base_pts: int, label: String, prior_mistake_cats: Array[String]) -> void:
	var had_prior: bool = false
	for mc in prior_mistake_cats:
		if int(mistake_counts.get(mc, 0)) > 0:
			had_prior = true
			break
	var bonus: int = 15 if had_prior else 0
	var total_pts: int = base_pts + bonus
	fsd_score += total_pts
	fsd_improvement_score += total_pts
	improved_counts[cat] = int(improved_counts.get(cat, 0)) + 1
	score_event_text = ("+%d IMPROVED!  •  %s" if had_prior else "+%d  •  %s") % [total_pts, label]
	score_event_color = Color(0.22, 0.96, 0.56)
	score_event_timer = 3.5
	_log_score_event("improvement", cat, total_pts, label)
	print("[FSD-IMPROVED] +%d (%s) | total_score=%d | imp_score=%d" % [total_pts, label, fsd_score, fsd_improvement_score])


func _step_mistake_scorer(delta: float) -> void:
	## Continuously scores Neural FSD driving: penalizes pedestrian hits, vehicle collisions,
	## curb/sidewalk mounts, and red-light runs (automatically logging penalized training clips!),
	## and awards Improvement Points when FSD cleanly handles yields, 90° turns, stops, and lanes.
	if score_event_timer > 0.0:
		score_event_timer = maxf(0.0, score_event_timer - delta)
	if _pen_ped_cd > 0.0: _pen_ped_cd = maxf(0.0, _pen_ped_cd - delta)
	if _pen_car_cd > 0.0: _pen_car_cd = maxf(0.0, _pen_car_cd - delta)
	if _pen_curb_cd > 0.0: _pen_curb_cd = maxf(0.0, _pen_curb_cd - delta)
	if _pen_red_cd > 0.0: _pen_red_cd = maxf(0.0, _pen_red_cd - delta)
	if _pen_ww_cd > 0.0: _pen_ww_cd = maxf(0.0, _pen_ww_cd - delta)
	if _rew_ped_cd > 0.0: _rew_ped_cd = maxf(0.0, _rew_ped_cd - delta)
	if _rew_red_cd > 0.0: _rew_red_cd = maxf(0.0, _rew_red_cd - delta)

	if auto_teacher_rescue_active or expert == null:
		_rew_prev_pos = global_position
		return

	var ped_a: bool = bool(_last_expert_info.get("pedestrian_ahead", false))
	var ped_d: float = float(_last_expert_info.get("pedestrian_dist_m", 99.0))
	var obs_d: float = expert.last_obstacle_dist_m if expert != null else 99.0
	var obs_type: String = str(_last_expert_info.get("obstacle_type", "none"))
	var red_l: bool = bool(_last_expert_info.get("red_light", false))
	var lane_err: float = float(_last_expert_info.get("lane_error_m", 0.0))
	var nav_c: int = int(_last_expert_info.get("nav_cmd", 0))

	# --- 1. MISTAKE PENALTIES (auto-logged to data/fsd_bug_reports/ with high penalty_weight!) ---
	# A. Pedestrian Hit (-100 pts, 6.0x training penalty) — require real moving contact (>4.5 km/h), not stationary crosswalk creep!
	if ped_d < 0.75 and speed_kmh > 4.5 and _pen_ped_cd <= 0.0:
		_pen_ped_cd = 8.0
		_record_mistake_penalty("pedestrian", 100, 6.0, "PEDESTRIAN HIT!", true, "pedestrian_hit")

	# B. Vehicle Collision (-75 pts, 5.0x training penalty)
	if obs_type == "vehicle" and ((obs_d < 1.05 and speed_kmh > 3.5) or (obs_d < 2.2 and g_total > 1.65)) and _pen_car_cd <= 0.0:
		_pen_car_cd = 4.0
		_record_mistake_penalty("vehicle", 75, 5.0, "VEHICLE COLLISION!", true, "vehicle_collision")

	# C. Curb / Sidewalk Mount (-35 pts, 3.8x training penalty) using exact GIS Manhattan roadway geometry!
	var on_road: bool = true
	if world_ref != null and world_ref.get("graph") != null:
		var g: ManhattanGraph = world_ref.get("graph")
		if g != null and g.loaded:
			on_road = g.is_point_on_roadway(global_position, -0.45)
	if not on_road and speed_kmh > 2.0:
		_curb_off_t += delta
		if _curb_off_t >= 0.30 and _pen_curb_cd <= 0.0:
			_pen_curb_cd = 4.5
			_curb_off_t = 0.0
			_record_mistake_penalty("curb", 35, 3.8, "CURB / SIDEWALK MOUNT!", true, "curb_mount")
	else:
		_curb_off_t = 0.0

	# D. True Red-Light Violation (-40 pts, 4.0x training penalty) — ONLY when crossing stop line on SOLID RED!
	var running_red: bool = false
	if world_ref != null and world_ref.has_method("is_running_red_light"):
		var fwd_r: Vector3 = global_transform.basis.z
		fwd_r.y = 0.0
		if fwd_r.length() > 0.1:
			running_red = world_ref.is_running_red_light(global_position, fwd_r.normalized())
	if running_red and speed_kmh > 12.0 and _pen_red_cd <= 0.0:
		_pen_red_cd = 6.0
		_record_mistake_penalty("red_light", 40, 4.0, "RED LIGHT VIOLATION!", true, "red_light_run")

	# --- 2. IMPROVEMENT REWARDS (+pts for clean mastery, +15 bonus if improving a prior mistake!) ---
	# A. Clean Pedestrian Yield (+25 / +40)
	if ped_a and ped_d >= 2.0 and ped_d < 14.0 and speed_kmh < 5.5 and _rew_ped_cd <= 0.0:
		_rew_ped_cd = 7.0
		_record_improvement_reward("pedestrian", 25, "CLEAN PEDESTRIAN YIELD", ["pedestrian"])

	# B. Clean Red-Light Stop (+15 / +30)
	if red_l and speed_kmh < 2.0 and _rew_red_cd <= 0.0:
		_rew_red_cd = 10.0
		_record_improvement_reward("red_light", 15, "CLEAN RED-LIGHT STOP", ["red_light"])

	# C. Clean 90° Turn Completion without Curb/Collision (+20 / +35)
	if nav_c != 0:
		if not _rew_in_turn:
			_rew_in_turn = true
			_rew_turn_had_mistake = false
	elif _rew_in_turn:
		_rew_in_turn = false
		if not _rew_turn_had_mistake and on_road and lane_err <= 2.4 and speed_kmh > 6.0:
			_record_improvement_reward("turn", 20, "CLEAN 90° TURN", ["curb", "off_route", "stuck"])

	# D. Clean 100m Lane-Locked Cruise (+10)
	if _rew_prev_pos != Vector3.ZERO:
		var sd: float = global_position.distance_to(_rew_prev_pos)
		if sd < 4.0:
			if on_road and lane_err <= 0.80 and speed_kmh > 8.0:
				_rew_clean_dist_m += sd
				if _rew_clean_dist_m >= 100.0:
					_rew_clean_dist_m = 0.0
					_record_improvement_reward("lane", 10, "100m CLEAN LANE LOCK", ["curb", "off_route"])
			elif not on_road or lane_err > 1.8:
				_rew_clean_dist_m = 0.0
	_rew_prev_pos = global_position


func _step_autonomous_reverse(delta: float) -> void:
	## Authentic Tesla Autonomous Reverse / 3-Point Unstuck Maneuver:
	## When nose-blocked against a curb, building corner, or blocking car (not red light / pedestrian)
	## and rear sensors confirm clear space behind the bumper, shifts into [R], turns on white backup
	## lights, backs up ~4m with counter-steering toward the open lane, stops, and resumes [D]!
	if _auto_rev_cd > 0.0:
		_auto_rev_cd = maxf(0.0, _auto_rev_cd - delta)
	if expert == null:
		return

	var red_l: bool = bool(_last_expert_info.get("red_light", false))
	var ped_a: bool = bool(_last_expert_info.get("pedestrian_ahead", false))
	var on_road: bool = true
	if world_ref != null and world_ref.get("graph") != null:
		var g: ManhattanGraph = world_ref.get("graph")
		if g != null and g.loaded:
			on_road = g.is_point_on_roadway(global_position, -0.35)

	if not auto_reverse_active:
		if _auto_rev_cd > 0.0 or red_l or ped_a:
			_auto_rev_block_t = 0.0
			return
		var trying_to_move: bool = (current_throttle > 0.14) or (_ap_throttle_cmd > 0.14) or auto_teacher_rescue_active or expert_enabled
		var nose_stuck: bool = speed_kmh < 1.3 and (expert.front_close_blocked or (not on_road and trying_to_move) or (trying_to_move and current_brake < 0.25))
		if nose_stuck:
			_auto_rev_block_t += delta
		else:
			_auto_rev_block_t = maxf(0.0, _auto_rev_block_t - delta * 2.5)

		if _auto_rev_block_t >= 1.55:
			var rear_clear: float = expert.get_rear_clearance_m()
			if rear_clear >= 2.8:
				_auto_rev_block_t = 0.0
				auto_reverse_active = true
				_auto_rev_phase = 1
				_auto_rev_elapsed = 0.0
				_auto_rev_dist_m = 0.0
				_auto_rev_start_pos = global_position
				# 3-point turn counter-steer: turn wheels OPPOSITE the desired forward route side while backing up
				# so the nose swings directly toward the open lane!
				var desired_side: float = 0.0
				if expert.last_waypoints_ego.size() >= 3:
					desired_side = expert.last_waypoints_ego[2].x
				if absf(desired_side) < 0.25:
					desired_side = float(expert.next_nav_cmd)
				if absf(desired_side) < 0.1:
					desired_side = -1.0 # Default swing nose left back into lane away from right curb
				_auto_rev_steer = clampf((-1.0 if desired_side > 0.0 else 1.0) * 0.72, -0.80, 0.80)
				bug_report_toast_text = "⟲ Autonomous Reverse [R]: clearing frontal blockage (rear clear %.1fm)..." % rear_clear
				bug_report_toast_timer = 4.0
				print("[FSD-REVERSE] Engaged [R] backup maneuver (rear_clear=%.1fm, counter_steer=%+.2f)" % [rear_clear, _auto_rev_steer])
	else:
		_auto_rev_elapsed += delta
		_auto_rev_dist_m = global_position.distance_to(_auto_rev_start_pos)
		var rear_clear: float = expert.get_rear_clearance_m()
		if _auto_rev_phase == 1:
			# Back up ~4.2m (or up to 2.6s), immediately stopping if rear clearance shrinks < 2.1m!
			if _auto_rev_dist_m >= 4.2 or _auto_rev_elapsed >= 2.6 or rear_clear < 2.1:
				_auto_rev_phase = 2
				_auto_rev_elapsed = 0.0
		else:
			# Smooth brake to full stop before shifting cleanly back to [D]
			if speed_kmh < 0.8 or _auto_rev_elapsed >= 0.8:
				auto_reverse_active = false
				_auto_rev_phase = 0
				_auto_rev_cd = 5.5
				_ap_reset_hidden = true
				bug_report_toast_text = "✓ Autonomous Reverse done (backed up %.1fm) -> Resumed [D]" % _auto_rev_dist_m
				bug_report_toast_timer = 3.8
				print("[FSD-REVERSE] Completed backup (%.1fm) -> Resumed [D]" % _auto_rev_dist_m)


func _load_odometer() -> void:
	if _odo_path.is_empty() or not FileAccess.file_exists(_odo_path):
		return
	var f := FileAccess.open(_odo_path, FileAccess.READ)
	if f == null:
		return
	var txt: String = f.get_as_text()
	f.close()
	var parsed: Variant = JSON.parse_string(txt)
	if typeof(parsed) == TYPE_DICTIONARY:
		odo_training_miles = float(parsed.get("training_miles_sim_total", 0.0))
		odo_pending_feedback_miles = float(parsed.get("pending_feedback_miles", 0.0))
		odo_testing_fsd_miles = float(parsed.get("testing_miles_fsd", 0.0))
		odo_testing_expert_miles = float(parsed.get("testing_miles_expert", 0.0))
		odo_manual_miles = float(parsed.get("manual_miles", 0.0))
		odo_training_rounds = int(parsed.get("training_rounds_completed", 0))
		odo_last_trained_reports = int(parsed.get("last_trained_bug_reports", 0))
		odo_last_trained_fb_frames = int(parsed.get("last_trained_feedback_frames", 0))


func _save_odometer() -> void:
	if _odo_path.is_empty():
		return
	var data := {
		"training_miles_sim_total": snappedf(odo_training_miles, 0.0001),
		"pending_feedback_miles": snappedf(odo_pending_feedback_miles, 0.0001),
		"testing_miles_fsd": snappedf(odo_testing_fsd_miles, 0.0001),
		"testing_miles_expert": snappedf(odo_testing_expert_miles, 0.0001),
		"manual_miles": snappedf(odo_manual_miles, 0.0001),
		"training_rounds_completed": odo_training_rounds,
		"last_trained_bug_reports": odo_last_trained_reports,
		"last_trained_feedback_frames": odo_last_trained_fb_frames,
	}
	var f := FileAccess.open(_odo_path, FileAccess.WRITE)
	if f != null:
		f.store_string(JSON.stringify(data, "  ") + "\n")
		f.close()


func _step_odometer(delta: float) -> void:
	if _odo_prev_pos == Vector3.ZERO:
		_odo_prev_pos = global_position
		return
	var step_m: float = global_position.distance_to(_odo_prev_pos)
	_odo_prev_pos = global_position
	# Ignore teleport jumps (> 3.5m in one physics tick)
	if step_m > 0.001 and step_m < 3.5:
		var d_mi: float = step_m / METERS_PER_MILE
		odo_trip_miles += d_mi
		if _cli_collect_target > 0:
			odo_training_miles += d_mi
		elif auto_teacher_rescue_active:
			odo_testing_expert_miles += d_mi
			odo_pending_feedback_miles += d_mi
		elif autopilot_enabled:
			odo_testing_fsd_miles += d_mi
			if live_feedback_enabled and _cli_eval_duration_s <= 0.0:
				odo_pending_feedback_miles += d_mi
		elif expert_enabled:
			odo_testing_expert_miles += d_mi
			if recording_enabled:
				odo_pending_feedback_miles += d_mi
		else:
			odo_manual_miles += d_mi

	_odo_save_timer += delta
	if _odo_save_timer >= 5.0:
		_odo_save_timer = 0.0
		_save_odometer()


func _exit_tree() -> void:
	_save_odometer()


func launch_one_click_retrain() -> void:
	## One-Click Self-Contained Retrain & Auto-Relaunch Simulator ([T] key or HUD button):
	## Saves odometer, launches scripts/train_and_relaunch_sim.sh in a live macOS Terminal window,
	## and closes Godot so MPS gets full GPU/RAM—then Terminal automatically reopens the simulator
	## with the newly trained ONNX weights & verified Mistake Improvement Score!
	if _retrain_launching:
		return
	_retrain_launching = true
	_save_odometer()
	var proj_dir: String = ProjectSettings.globalize_path("res://")
	var script_path: String = proj_dir.path_join("../../scripts/train_and_relaunch_sim.sh").simplify_path()
	if not FileAccess.file_exists(script_path):
		_retrain_launching = false
		bug_report_toast_text = "Retrain script missing: %s" % script_path
		bug_report_toast_timer = 4.0
		return
	bug_report_toast_text = "⚡ Starting FSD Retrain in Terminal... Sim will auto-reopen when trained!"
	bug_report_toast_timer = 5.0
	print("[FSD-RETRAIN] Launching %s and closing sim to free Apple MPS GPU..." % script_path)
	var pid: int = OS.create_process("/usr/bin/open", PackedStringArray(["-a", "Terminal", script_path]))
	if pid < 0:
		_retrain_launching = false
		bug_report_toast_text = "Failed to open Terminal for retrain!"
		bug_report_toast_timer = 4.0
		return
	get_tree().create_timer(0.65).timeout.connect(func(): get_tree().quit(0))
