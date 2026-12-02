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
var _rust_fsd: Variant = null
var use_rust_native_fsd: bool = false
var _force_http_backend: bool = false

# --- Expert Manhattan Driver & DAgger / Eval Modes ---
var expert: ExpertDriver = null
var _last_expert_info: Dictionary = {}
var _fsd_ribbon_mesh: ImmediateMesh = null
var _fsd_ribbon_mat: StandardMaterial3D = null
var _fsd_ribbon_inst: MeshInstance3D = null

var _cli_collect_target: int = 0
var _cli_collect_seq_id: int = 0
var _cli_dagger_r2: bool = false
var _cli_r2_stuck_t: float = 0.0
var _cli_eval_duration_s: float = 0.0
var _cli_eval_elapsed_s: float = 0.0
var _cli_eval_dist_m: float = 0.0
var _cli_eval_prev_pos: Vector3 = Vector3.ZERO
var _cli_eval_lane_err_sum: float = 0.0
var _cli_eval_samples: int = 0
var _cli_eval_latencies: Array[float] = []
var _cli_eval_collisions: int = 0
var _cli_eval_col_cd: float = 0.0
var _cli_eval_min_obs_m: float = 99.0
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
var _need_expert_resync: bool = false
var _consecutive_stopped_recorded: int = 0
var _skipped_stationary_gap: bool = false
var _post_teleport_skip: int = 0

var _headlights: Array[SpotLight3D] = []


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
	for sx in [-0.66, 0.66]:
		var spot := SpotLight3D.new()
		spot.position = Vector3(sx, 0.68, 2.42)
		spot.rotation_degrees = Vector3(-5.0, 180.0, 0.0)
		spot.light_color = Color(0.95, 0.98, 1.0)
		spot.light_energy = 8.0
		spot.spot_range = 62.0
		spot.spot_angle = 36.0
		spot.shadow_enabled = false
		add_child(spot)
		_headlights.append(spot)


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
	_fsd_v2_dir = repo_dir.path_join("data/godot_fsd_8cam")
	_rec_run_id = "nyc_%d" % int(Time.get_unix_time_from_system())


func _setup_expert_driver() -> void:
	expert = ExpertDriverScript.new()
	expert.name = "ExpertDriver"
	add_child(expert)
	expert.setup(self, world_ref)


func _setup_rust_fsd_engine() -> void:
	## Load the zero-copy native Rust GDExtension (`RustFsdEngine`) if compiled & present!
	if _force_http_backend:
		return
	if not ClassDB.class_exists(&"RustFsdEngine"):
		return
	var engine: Variant = ClassDB.instantiate(&"RustFsdEngine")
	if engine == null:
		return
	var proj_dir: String = ProjectSettings.globalize_path("res://")
	var model_path: String = proj_dir.path_join("../../artifacts/fsd_v2/tesla_fsd_v2_2_8cam_fp16.onnx").simplify_path()
	if not FileAccess.file_exists(model_path):
		model_path = proj_dir.path_join("../../artifacts/fsd_v2/tesla_fsd_v2_1_cotrain_fp16.onnx").simplify_path()
	if not FileAccess.file_exists(model_path):
		model_path = proj_dir.path_join("../../artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx").simplify_path()
	if not FileAccess.file_exists(model_path):
		return
	var ok: bool = bool(engine.call("load_model", model_path, 0, "cpu"))
	if ok:
		_rust_fsd = engine
		use_rust_native_fsd = true
		var n_cams: int = int(engine.call("get_num_cameras")) if engine.has_method("get_num_cameras") else 4
		print("[TeslaModelY] Native Rust FSD GDExtension active (%s, %d-cam) — zero HTTP/JPEG/Python!" % [str(engine.call("get_provider_name")), n_cams])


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

	if hazard_prob >= 0.55:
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
				_fsd_v2_dir = proj_d.path_join("../../data/godot_fsd_v2_r2").simplify_path()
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
		elif arg.begins_with("--record-demo-dir="):
			_cli_demo_dir = arg.split("=")[1]
			if not _cli_demo_dir.is_empty():
				DirAccess.make_dir_recursive_absolute(_cli_demo_dir)
				print("[FSD-DEMO] Capturing viewport frames -> %s" % _cli_demo_dir)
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
		elif k.keycode == KEY_V:
			live_cameras_enabled = not live_cameras_enabled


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
		autopilot_status = "FSD v2 ENGAGED"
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
		autopilot_status = "MANUAL (OVERRIDE)"

	var target_steer_godot: float = 0.0
	var throttle_val: float = 0.0
	var brake_val: float = 0.0
	var reverse_val: float = 0.0

	if expert != null:
		if _need_expert_resync:
			_need_expert_resync = false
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
			if (speed_kmh < 1.2 and not r2_red) or r2_err > 7.5:
				_cli_r2_stuck_t += delta
			else:
				_cli_r2_stuck_t = maxf(0.0, _cli_r2_stuck_t - delta * 2.0)
			if _cli_r2_stuck_t > 2.2 or r2_err > 10.0:
				_cli_r2_stuck_t = 0.0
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
				_post_teleport_skip = 3
				print("[FSD-DAGGER-R2] Resetting student to fresh Manhattan block (seq=%d, err=%.1fm)" % [_cli_collect_seq_id, r2_err])

	if expert_enabled and not _last_expert_info.is_empty():
		target_steer_godot = clampf(-float(_last_expert_info["act_steer"]), -1.0, 1.0) * max_steer_rad
		throttle_val = clampf(float(_last_expert_info["act_throttle"]), 0.0, 1.0)
		brake_val = clampf(float(_last_expert_info["act_brake"]), 0.0, 1.0)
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

	# Smooth progressive EV throttle, brake, and steering actuators (eliminates jerky binary keyboard jolts!)
	steering = move_toward(steering, target_steer_godot, delta * 2.4)
	current_steer_norm = clampf(-steering / max_steer_rad, -1.0, 1.0)
	current_throttle = move_toward(current_throttle, throttle_val, delta * 4.2)
	current_brake = move_toward(current_brake, brake_val, delta * 6.0)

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
	if current_brake > 0.06 and current_brake >= current_throttle:
		engine_force = 0.0
		brake = current_brake * max_brake_force * abs_mod
		regen_power_kw = clampf(current_brake * absf(forward_speed_mps) * 2.8, 0.0, 75.0)
	elif reverse_val > 0.01:
		sleeping = false
		brake = 0.0
		engine_force = -reverse_val * max_reverse_force if speed_kmh < 32.0 else 0.0
		drive_power_kw = clampf(absf(engine_force * forward_speed_mps) / 1000.0, 0.0, 80.0)
	elif current_throttle > 0.02:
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
			brake = move_toward(brake, regen_brake_force, delta * 90.0)
			regen_power_kw = clampf(absf(forward_speed_mps) * 2.4, 0.0, 65.0)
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

	# Project world acceleration (includes both linear + centripetal cornering accel!) into vehicle body frame
	var local_accel: Vector3 = global_transform.basis.inverse() * world_accel
	# Low-pass filter (10 Hz) like a real automotive MEMS IMU
	var alpha: float = clampf(delta * 10.0, 0.0, 1.0)
	accel_long_mps2 = lerpf(accel_long_mps2, clampf(local_accel.z, -24.0, 24.0), alpha)
	# Positive g_lat = rightward load during a left turn (SAE convention)
	accel_lat_mps2 = lerpf(accel_lat_mps2, clampf(-local_accel.x, -24.0, 24.0), alpha)
	var vert_a: float = clampf(local_accel.y, -24.0, 24.0)

	g_long = accel_long_mps2 / GRAVITY
	g_lat = accel_lat_mps2 / GRAVITY
	g_vert = lerpf(g_vert, 1.0 + vert_a / GRAVITY, alpha)
	g_total = sqrt(g_long * g_long + g_lat * g_lat)
	if g_total > peak_g_total and g_total < 2.5:
		peak_g_total = g_total

	# Real Jerk (derivative of acceleration, m/s^3) — key FSD ride-comfort metric
	var raw_j_long: float = (accel_long_mps2 - _prev_accel_long) * inv_dt
	var raw_j_lat: float = (accel_lat_mps2 - _prev_accel_lat) * inv_dt
	_prev_accel_long = accel_long_mps2
	_prev_accel_lat = accel_lat_mps2

	var j_alpha: float = clampf(delta * 6.0, 0.0, 1.0)
	jerk_long = lerpf(jerk_long, clampf(raw_j_long, -30.0, 30.0), j_alpha)
	jerk_lat = lerpf(jerk_lat, clampf(raw_j_lat, -30.0, 30.0), j_alpha)
	jerk_total = sqrt(jerk_long * jerk_long + jerk_lat * jerk_lat)

	# Momentum, yaw, slip angle, body roll/pitch, braking deceleration & stopping distance
	forward_momentum = mass * local_vel.z
	lateral_momentum = mass * local_vel.x
	yaw_rate_deg = rad_to_deg(angular_velocity.y)
	slip_angle_deg = rad_to_deg(atan2(local_vel.x, maxf(absf(local_vel.z), 1.0))) if speed_kmh > 4.0 else 0.0

	var local_up: Vector3 = global_transform.basis.y
	var local_fwd: Vector3 = global_transform.basis.z
	var local_right: Vector3 = global_transform.basis.x
	body_pitch_deg = rad_to_deg(asin(clampf(local_fwd.y, -1.0, 1.0)))
	body_roll_deg = rad_to_deg(asin(clampf(local_right.y, -1.0, 1.0)))

	decel_mps2 = maxf(0.0, -accel_long_mps2)
	var v_abs: float = absf(forward_speed_mps)
	var ref_decel: float = maxf(decel_mps2, 6.8) # actual braking decel or 0.7G emergency reference
	est_stop_dist_m = (v_abs * v_abs) / (2.0 * ref_decel)

	# Keep GG-diagram trail (~35 points, sampled every 2 physics ticks)
	if Engine.get_physics_frames() % 2 == 0:
		g_history.append(Vector2(g_lat, g_long))
		if g_history.size() > 36:
			g_history.pop_front()


func _process(delta: float) -> void:
	# 1. Sync-update ALL 4 FSD cameras on the EXACT SAME FRAME when FSD/Expert/Recorder is active!
	#    (Eliminates 150 ms cross-camera motion desync; non-FSD HUD cameras stay staggered.)
	var interp_xf: Transform3D = get_global_transform_interpolated()
	if autopilot_enabled or expert_enabled or recording_enabled:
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

	# 2. Update viewer camera & glowing 3D FSD trajectory ribbon
	_update_viewer_camera(delta)
	if autopilot_enabled and not _ap_predicted_wps.is_empty():
		_update_fsd_path_ribbon(_ap_predicted_wps, _ap_hazard_prob)
	elif expert_enabled and expert != null:
		_update_fsd_path_ribbon(expert.last_waypoints_ego, 1.0 if expert.last_hazard else 0.0)
	else:
		_update_fsd_path_ribbon([], 0.0)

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
	var active_cams: Array[String] = FSD_CAMERAS if n_cams == 8 else ["front_wide", "front_main", "left_pillar", "right_pillar"]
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
	var red_light: bool = expert.last_red_light if expert != null else false
	var res: Variant
	if _rust_fsd.has_method("step_from_raw_rgb_multi"):
		res = _rust_fsd.call(
			"step_from_raw_rgb_multi",
			bufs,
			img_w, img_h, channels,
			speed_kmh, nav_cmd, current_steer_norm, yaw_rate_deg, red_light
		)
	else:
		res = _rust_fsd.call(
			"step_from_raw_rgb",
			bufs[0], bufs[1], bufs[2], bufs[3],
			img_w, img_h, channels,
			speed_kmh, nav_cmd, current_steer_norm, yaw_rate_deg, red_light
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
	var mname: String = str(res.get("model", "tesla_fsd_v2_fp16.onnx"))

	_ap_steer_cmd = st
	_ap_throttle_cmd = th
	_ap_brake_cmd = br
	_ap_hazard_prob = haz
	last_latency_ms = lat_ms
	if _cli_eval_duration_s > 0.0 and lat_ms > 0.0:
		_cli_eval_latencies.append(lat_ms)
	autopilot_status = "FSD-RUST (%s)" % mname

	_ap_predicted_wps.clear()
	var wps_raw: Variant = res.get("waypoints", [])
	if typeof(wps_raw) == TYPE_ARRAY:
		for pt in wps_raw:
			if pt is Vector2:
				_ap_predicted_wps.append(pt)

	last_decision = {
		"model": mname,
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


func _record_fsd_v2_snapshot() -> void:
	## Save synchronized 4-camera crisp 224x168 frames + exact 8-waypoint recovery trajectory!
	if _last_expert_info.is_empty() or Engine.get_process_frames() < 5:
		return
	if _pending_custom_teleport or _need_expert_resync:
		return
	if _post_teleport_skip > 0:
		_post_teleport_skip -= 1
		return

	# Cap consecutive stationary frames at 10 (1.25s) so red-light / obstacle stops are learned
	# cleanly without flooding the dataset with static frames, keeping GRU sequences contiguous!
	if speed_kmh < 1.5:
		_consecutive_stopped_recorded += 1
		if _consecutive_stopped_recorded > 10:
			_skipped_stationary_gap = true
			return
	else:
		if _skipped_stationary_gap:
			_cli_collect_seq_id += 1
			_skipped_stationary_gap = false
		_consecutive_stopped_recorded = 0

	# Cycle lighting presets across Golden Hour / Noon / Night so vision generalizes across all 3!
	var light_every: int = 200 if _cli_dagger_r2 else 400
	if world_ref != null and recorded_frames > 0 and (recorded_frames % light_every) == 0:
		var next_l: int = (int(world_ref.get("lighting_preset_index")) + 1) % 3
		world_ref.call("apply_lighting_preset", next_l)
		_cli_collect_seq_id += 1

	recorded_frames += 1
	var fid: String = "%s_s%02d_f%05d" % [_rec_run_id, _cli_collect_seq_id, recorded_frames]
	var cam_rel_paths: Dictionary = {}
	var rel_root: String = "data/godot_fsd_v2_r2" if _cli_dagger_r2 else "data/godot_fsd_8cam"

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

	var rec := {
		"id": fid,
		"seq_id": _cli_collect_seq_id,
		"frame": recorded_frames,
		"cameras": cam_rel_paths,
		"speed_kmh": snappedf(speed_kmh, 0.1),
		"prev_steer": snappedf(current_steer_norm, 0.001),
		"yaw_rate_dps": snappedf(yaw_rate_deg, 0.1),
		"nav_cmd": int(_last_expert_info["nav_cmd"]),
		"waypoints": wps_arr,
		"target_speed_mps": snappedf(float(_last_expert_info["target_speed_mps"]), 0.01),
		"hazard": bool(_last_expert_info["hazard"]),
		"red_light": bool(_last_expert_info["red_light"]),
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

	var step_d: float = global_position.distance_to(_cli_eval_prev_pos)
	if step_d < 5.0:
		_cli_eval_dist_m += step_d
	_cli_eval_prev_pos = global_position

	if expert != null:
		var lane_err: float = expert.compute_lane_error_m()
		_cli_eval_lane_err_sum += lane_err
		_cli_eval_samples += 1
		_cli_eval_min_obs_m = minf(_cli_eval_min_obs_m, expert.last_obstacle_dist_m)
		if expert.last_obstacle_dist_m < 0.85 and speed_kmh > 4.0 and _cli_eval_col_cd <= 0.0:
			_cli_eval_collisions += 1
			_cli_eval_col_cd = 2.0
		if _cli_eval_samples % 300 == 1:
			print("[FSD-EVAL t=%.1fs] pos=(%.1f,%.1f) spd=%.1fkm/h err=%.2fm obs=%.1fm red=%s nav=%d" % [
				_cli_eval_elapsed_s, global_position.x, global_position.z, speed_kmh,
				lane_err, expert.last_obstacle_dist_m, str(expert.last_red_light), expert.next_nav_cmd
			])

	if _cli_eval_elapsed_s >= _cli_eval_duration_s:
		var mean_lane_err: float = _cli_eval_lane_err_sum / maxf(1.0, float(_cli_eval_samples))
		var mean_lat_ms: float = 0.0
		for lv in _cli_eval_latencies:
			mean_lat_ms += lv
		if _cli_eval_latencies.size() > 0:
			mean_lat_ms /= float(_cli_eval_latencies.size())

		var report := {
			"duration_s": snappedf(_cli_eval_elapsed_s, 0.1),
			"distance_driven_m": snappedf(_cli_eval_dist_m, 0.1),
			"avg_speed_kmh": snappedf((_cli_eval_dist_m / maxf(_cli_eval_elapsed_s, 0.1)) * 3.6, 0.1),
			"mean_lane_error_m": snappedf(mean_lane_err, 0.01),
			"min_obstacle_clearance_m": snappedf(_cli_eval_min_obs_m, 0.01),
			"collisions": _cli_eval_collisions,
			"mean_bridge_latency_ms": snappedf(mean_lat_ms, 0.01),
			"inference_calls": _cli_eval_latencies.size(),
			"runtime": "rust-gdextension" if use_rust_native_fsd else "python-http",
			"model": str(last_decision.get("model", "unknown")),
		}
		var proj_dir: String = ProjectSettings.globalize_path("res://")
		var out_dir: String = proj_dir.path_join("../../artifacts/fsd_v2").simplify_path()
		DirAccess.make_dir_recursive_absolute(out_dir)
		var out_path: String = out_dir.path_join("closed_loop_eval.json")
		var f := FileAccess.open(out_path, FileAccess.WRITE)
		if f != null:
			f.store_string(JSON.stringify(report, "  ") + "\n")
			f.close()
		print("[FSD-EVAL] DONE: %s" % JSON.stringify(report))
		get_tree().quit(0)
