extends RefCounted
class_name ManhattanGraph

## Official NYC Open Data Midtown Manhattan Road Graph & A* Navigation Engine:
##  - 321 real Midtown intersections, 530 CSCL street segments, 2,832 DoITT buildings, 12 parks, 10 POIs
##  - Directed A* routing obeying real NYC one-way avenues/streets (with graceful boundary fallback)
##  - Lane-centered polyline generation with smooth Bezier intersection corner fillets
##  - Turn-by-turn maneuver extraction (-1=Left, 0=Straight, +1=Right) for Expert & Neural FSD Autopilot!

const GIS_PATH: String = "res://assets/gis/manhattan_midtown.json"

var loaded: bool = false
var meta: Dictionary = {}
var bounds: Rect2 = Rect2(-600.0, -1150.0, 1700.0, 2500.0)

var nodes: Array[Dictionary] = []
var edges: Array[Dictionary] = []
var buildings: Array = []
var parks: Array = []
var pois: Array[Dictionary] = []

# Adjacency list: adj[u] = Array[Dictionary {to, edge_idx, dir_sign, legal, cost}]
var adj: Array = []
var legal_scc: Dictionary = {}
var signal_node_ids: Array[int] = []
var node_pad_radius: Array[float] = []

# Fast spatial hash (50m grid) of road edge indices for O(1) roadway & nearest-edge queries
const CELL_M: float = 50.0
var _edge_grid: Dictionary = {}  # Vector2i -> Array[int]
var _node_grid: Dictionary = {}  # Vector2i -> Array[int]


func load_gis(path: String = GIS_PATH) -> bool:
	var f := FileAccess.open(path, FileAccess.READ)
	if f == null:
		push_error("[ManhattanGraph] Failed to open GIS file: %s" % path)
		return false
	var parsed: Variant = JSON.parse_string(f.get_as_text())
	f.close()
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("[ManhattanGraph] Invalid JSON in %s" % path)
		return false

	var data: Dictionary = parsed
	meta = data.get("meta", {})
	var b: Dictionary = meta.get("bounds", {})
	var min_x: float = float(b.get("min_x", -560.0))
	var max_x: float = float(b.get("max_x", 1050.0))
	var min_z: float = float(b.get("min_z", -1100.0))
	var max_z: float = float(b.get("max_z", 1310.0))
	bounds = Rect2(min_x, min_z, max_x - min_x, max_z - min_z)

	nodes.clear()
	signal_node_ids.clear()
	for rn in data.get("nodes", []):
		var x: float = float(rn["x"])
		var z: float = float(rn["z"])
		var is_sig: bool = bool(rn.get("signal", false))
		var nid: int = int(rn["id"])
		var streets_raw: Array = rn.get("streets", [])
		var streets: Array[String] = []
		for s in streets_raw:
			streets.append(str(s))
		nodes.append({
			"id": nid,
			"x": x,
			"z": z,
			"pos": Vector3(x, 0.0, z),
			"deg": int(rn.get("deg", 2)),
			"signal": is_sig,
			"streets": streets,
		})
		if is_sig:
			signal_node_ids.append(nid)

	adj.clear()
	node_pad_radius.clear()
	_node_grid.clear()
	for i in range(nodes.size()):
		adj.append([])
		node_pad_radius.append(6.5)
		var npos: Vector3 = nodes[i]["pos"]
		var nk := Vector2i(int(floor(npos.x / CELL_M)), int(floor(npos.z / CELL_M)))
		if not _node_grid.has(nk):
			_node_grid[nk] = []
		_node_grid[nk].append(i)

	edges.clear()
	_edge_grid.clear()
	var e_idx: int = 0
	for re in data.get("edges", []):
		var u: int = int(re["u"])
		var v: int = int(re["v"])
		var w_m: float = float(re.get("width_m", 12.0))
		var lanes: int = int(re.get("lanes", 2))
		var oneway: int = int(re.get("oneway", 0))
		var len_m: float = float(re.get("length_m", 60.0))
		var ename: String = str(re.get("name", "Manhattan St"))
		var spd_mph: int = int(re.get("speed_mph", 25))

		var pts: Array[Vector3] = []
		for rp in re.get("pts", []):
			pts.append(Vector3(float(rp[0]), 0.0, float(rp[1])))
		if pts.size() < 2:
			pts = [nodes[u]["pos"], nodes[v]["pos"]]

		var d_vec: Vector3 = pts[-1] - pts[0]
		d_vec.y = 0.0
		var dir_uv: Vector3 = d_vec.normalized() if d_vec.length() > 0.05 else Vector3(0.0, 0.0, 1.0)
		# Determine Manhattan avenue (roughly N/S, ~29° rotated) vs crosstown street (roughly E/W)
		# Manhattan avenues run along ~(sin(-29°), cos(-29°)) = (-0.48, 0.88) in our (-X=East, +Z=North) frame
		var ave_axis := Vector2(-0.483, 0.876)
		var is_avenue: bool = absf(Vector2(dir_uv.x, dir_uv.z).dot(ave_axis)) > 0.65

		var ed := {
			"id": e_idx,
			"u": u,
			"v": v,
			"name": ename,
			"width_m": w_m,
			"lanes": lanes,
			"oneway": oneway,
			"speed_mph": spd_mph,
			"length_m": len_m,
			"pts": pts,
			"dir": dir_uv,
			"is_avenue": is_avenue,
		}
		edges.append(ed)

		# Track exact intersection pad radius (shared with world_builder, traffic cars & crosswalk curbs!)
		var hw_pad: float = w_m * 0.5 + 1.4
		node_pad_radius[u] = maxf(node_pad_radius[u], hw_pad)
		node_pad_radius[v] = maxf(node_pad_radius[v], hw_pad)

		# Register directed adjacency respecting real NYC one-ways (legal=true normal cost; wrong-way=12x fallback only!)
		var fwd_legal: bool = (oneway == 0 or oneway == 1)
		var rev_legal: bool = (oneway == 0 or oneway == -1)
		adj[u].append({"to": v, "edge_idx": e_idx, "dir_sign": 1, "legal": fwd_legal, "cost": len_m if fwd_legal else len_m * 14.0})
		adj[v].append({"to": u, "edge_idx": e_idx, "dir_sign": -1, "legal": rev_legal, "cost": len_m if rev_legal else len_m * 14.0})

		# Index into spatial hash cells
		var min_cx: int = int(floor(minf(pts[0].x, pts[-1].x) / CELL_M)) - 1
		var max_cx: int = int(floor(maxf(pts[0].x, pts[-1].x) / CELL_M)) + 1
		var min_cz: int = int(floor(minf(pts[0].z, pts[-1].z) / CELL_M)) - 1
		var max_cz: int = int(floor(maxf(pts[0].z, pts[-1].z) / CELL_M)) + 1
		for cx in range(min_cx, max_cx + 1):
			for cz in range(min_cz, max_cz + 1):
				var key := Vector2i(cx, cz)
				if not _edge_grid.has(key):
					_edge_grid[key] = []
				_edge_grid[key].append(e_idx)
		e_idx += 1

	buildings = data.get("buildings", [])
	parks = data.get("parks", [])

	pois.clear()
	for rp in data.get("pois", []):
		pois.append({
			"id": str(rp["id"]),
			"name": str(rp["name"]),
			"subtitle": str(rp.get("subtitle", "")),
			"x": float(rp["x"]),
			"z": float(rp["z"]),
			"pos": Vector3(float(rp["x"]), 0.0, float(rp["z"])),
			"node_id": int(rp["node_id"]),
		})

	loaded = nodes.size() > 0 and edges.size() > 0
	if loaded:
		_compute_legal_scc()
	print("[ManhattanGraph] Loaded Midtown GIS: %d nodes (%d legal SCC), %d edges, %d buildings, %d parks, %d POIs" % [
		nodes.size(), legal_scc.size(), edges.size(), buildings.size(), parks.size(), pois.size()
	])
	return loaded


func _compute_legal_scc() -> void:
	## Identify the main strongly-connected legal road component so routes & map clicks NEVER
	## land on 1-way dead-end stubs that would force wrong-way driving!
	legal_scc.clear()
	if nodes.is_empty():
		return
	var rev_adj: Array = []
	rev_adj.resize(nodes.size())
	for i in range(nodes.size()):
		rev_adj[i] = []
	for u in range(nodes.size()):
		for nb in adj[u]:
			if bool(nb["legal"]):
				rev_adj[int(nb["to"])].append(u)
	var seed_id: int = int(pois[0]["node_id"]) if not pois.is_empty() else 0
	var vis_f: Dictionary = {seed_id: true}
	var q: Array[int] = [seed_id]
	while not q.is_empty():
		var c: int = q.pop_back()
		for nb in adj[c]:
			if not bool(nb["legal"]):
				continue
			var nxt: int = int(nb["to"])
			if not vis_f.has(nxt):
				vis_f[nxt] = true
				q.append(nxt)
	var vis_r: Dictionary = {seed_id: true}
	q = [seed_id]
	while not q.is_empty():
		var c: int = q.pop_back()
		for prev_u in rev_adj[c]:
			var pu: int = int(prev_u)
			if not vis_r.has(pu):
				vis_r[pu] = true
				q.append(pu)
	for nid in vis_f.keys():
		if vis_r.has(nid):
			legal_scc[nid] = true


func find_nearest_node(pos: Vector3, require_scc: bool = true) -> int:
	var best_id: int = 0
	var best_d2: float = 1e18
	var use_scc: bool = require_scc and not legal_scc.is_empty()
	for n in nodes:
		var nid: int = int(n["id"])
		if use_scc and not legal_scc.has(nid):
			continue
		var dx: float = float(n["x"]) - pos.x
		var dz: float = float(n["z"]) - pos.z
		var d2: float = dx * dx + dz * dz
		if d2 < best_d2:
			best_d2 = d2
			best_id = nid
	return best_id


func find_nearest_node_for_heading(pos: Vector3, fwd: Vector3) -> int:
	## Pick the closest nearby legal SCC intersection node slightly ahead of the car for clean route start!
	var best_id: int = find_nearest_node(pos, true)
	var best_score: float = 1e18
	var f2 := Vector2(fwd.x, fwd.z)
	if f2.length() > 0.1:
		f2 = f2.normalized()
	var use_scc: bool = not legal_scc.is_empty()
	for n in nodes:
		var nid: int = int(n["id"])
		if use_scc and not legal_scc.has(nid):
			continue
		var rel := Vector2(float(n["x"]) - pos.x, float(n["z"]) - pos.z)
		var d: float = rel.length()
		if d > 150.0:
			continue
		var align: float = rel.normalized().dot(f2) if d > 2.0 else 1.0
		var score: float = d - (18.0 * align)
		if score < best_score:
			best_score = score
			best_id = nid
	return best_id


func is_point_on_roadway(pos: Vector3, margin_m: float = 0.25) -> bool:
	var cell := Vector2i(int(floor(pos.x / CELL_M)), int(floor(pos.z / CELL_M)))
	var p2 := Vector2(pos.x, pos.z)
	# 1. Check street ribbons
	if _edge_grid.has(cell):
		for e_idx in _edge_grid[cell]:
			var ed: Dictionary = edges[e_idx]
			var half_w: float = float(ed["width_m"]) * 0.5 + margin_m
			var pts: Array[Vector3] = ed["pts"]
			for i in range(pts.size() - 1):
				var a := Vector2(pts[i].x, pts[i].z)
				var b := Vector2(pts[i + 1].x, pts[i + 1].z)
				var ab: Vector2 = b - a
				var len2: float = ab.length_squared()
				var proj: Vector2 = a
				if len2 > 1e-4:
					proj = a + ab * clampf((p2 - a).dot(ab) / len2, 0.0, 1.0)
				if p2.distance_to(proj) <= half_w:
					return true
	# 2. Check intersection asphalt octagons
	for dx in [-1, 0, 1]:
		for dz in [-1, 0, 1]:
			var nk := Vector2i(cell.x + dx, cell.y + dz)
			if not _node_grid.has(nk):
				continue
			for nid in _node_grid[nk]:
				var npos: Vector3 = nodes[nid]["pos"]
				var pr: float = node_pad_radius[nid] + margin_m
				if p2.distance_squared_to(Vector2(npos.x, npos.z)) <= pr * pr:
					return true
	return false


func get_edge_crosswalk_curbs(edge_idx: int, at_node_id: int) -> Dictionary:
	## Exact sidewalk curb endpoints of the painted zebra crosswalk on `edge_idx` leaving `at_node_id`!
	if edge_idx < 0 or edge_idx >= edges.size():
		return {}
	var ed: Dictionary = edges[edge_idx]
	var u: int = int(ed["u"])
	var v: int = int(ed["v"])
	var other_id: int = v if at_node_id == u else u
	var npos: Vector3 = nodes[at_node_id]["pos"]
	var opos: Vector3 = nodes[other_id]["pos"]
	var out_d: Vector3 = opos - npos
	out_d.y = 0.0
	var seg_l: float = out_d.length()
	if seg_l < 18.0:
		return {}
	out_d = out_d / seg_l
	var r_vec := Vector3(-out_d.z, 0.0, out_d.x)
	var half_w: float = float(ed["width_m"]) * 0.5
	var pad_r: float = node_pad_radius[at_node_id]
	var cw_dist: float = minf(pad_r + 1.5, seg_l * 0.35)
	var curb_off: float = half_w + 1.85  # Strictly 1.85m up on the sidewalk, NEVER in traffic!
	var cw_center: Vector3 = npos + out_d * cw_dist
	var left_curb: Vector3 = cw_center - r_vec * curb_off
	var right_curb: Vector3 = cw_center + r_vec * curb_off
	left_curb.y = 0.03
	right_curb.y = 0.03
	return {
		"edge_idx": edge_idx,
		"node_id": at_node_id,
		"other_node_id": other_id,
		"cw_center": cw_center,
		"left_curb": left_curb,
		"right_curb": right_curb,
		"out_dir": out_d,
		"right_vec": r_vec,
		"half_w": half_w,
		"curb_off": curb_off,
		"is_avenue": bool(ed["is_avenue"]),
	}


func get_sidewalk_segment(edge_idx: int, from_node_id: int, side_sign: float) -> Dictionary:
	## Clean sidewalk corridor along `edge_idx` from `from_node_id` to `other_node_id` on side `side_sign` (-1 or +1)!
	var ed: Dictionary = edges[edge_idx]
	var u: int = int(ed["u"])
	var v: int = int(ed["v"])
	var to_id: int = v if from_node_id == u else u
	var p0: Vector3 = nodes[from_node_id]["pos"]
	var p1: Vector3 = nodes[to_id]["pos"]
	var d: Vector3 = p1 - p0
	d.y = 0.0
	var seg_l: float = d.length()
	if seg_l < 24.0:
		return {}
	d = d / seg_l
	var r := Vector3(-d.z, 0.0, d.x)
	var off: float = (float(ed["width_m"]) * 0.5 + 1.85) * side_sign
	var s_start: float = node_pad_radius[from_node_id] + 1.5
	var s_end: float = maxf(s_start + 2.0, seg_l - node_pad_radius[to_id] - 1.5)
	var start_pt: Vector3 = p0 + d * s_start + r * off
	var end_pt: Vector3 = p0 + d * s_end + r * off
	start_pt.y = 0.03
	end_pt.y = 0.03
	return {
		"start": start_pt,
		"end": end_pt,
		"to_node_id": to_id,
		"edge_idx": edge_idx,
		"side_sign": side_sign,
	}


func get_poi_by_id(poi_id: String) -> Dictionary:
	for p in pois:
		if p["id"] == poi_id:
			return p
	return pois[0] if not pois.is_empty() else {}


func get_spawn_transform_near_poi(poi_id: String = "rockefeller") -> Dictionary:
	## Pick a clean, right-hand lane spawn transform on a legal outgoing Manhattan street near a landmark!
	var poi: Dictionary = get_poi_by_id(poi_id)
	var nid: int = int(poi.get("node_id", 0))
	var chosen_edge_idx: int = -1
	var chosen_to: int = -1
	var chosen_sign: int = 1
	for nb in adj[nid]:
		if nb["legal"]:
			chosen_edge_idx = int(nb["edge_idx"])
			chosen_to = int(nb["to"])
			chosen_sign = int(nb["dir_sign"])
			break
	if chosen_edge_idx < 0 and not adj[nid].is_empty():
		var nb0: Dictionary = adj[nid][0]
		chosen_edge_idx = int(nb0["edge_idx"])
		chosen_to = int(nb0["to"])
		chosen_sign = int(nb0["dir_sign"])

	var ed: Dictionary = edges[chosen_edge_idx]
	var p0: Vector3 = nodes[nid]["pos"]
	var p1: Vector3 = nodes[chosen_to]["pos"]
	var d: Vector3 = (p1 - p0)
	d.y = 0.0
	var seg_len: float = maxf(d.length(), 1.0)
	d = d / seg_len
	var r := Vector3(-d.z, 0.0, d.x)
	var lat_off: float = _lane_offset_for_edge(ed, 0)
	var start_s: float = minf(18.0, seg_len * 0.35)
	var spawn_pos: Vector3 = p0 + d * start_s + r * lat_off
	spawn_pos.y = 0.48
	var yaw: float = atan2(d.x, d.z)
	return {
		"transform": Transform3D(Basis(Vector3.UP, yaw), spawn_pos),
		"node_id": nid,
		"next_node_id": chosen_to,
		"edge_idx": chosen_edge_idx,
		"dir_sign": chosen_sign,
	}


func get_spawn_transform_for_route(start_poi_id: String, dst_poi_id: String, lane_idx: int = 0) -> Dictionary:
	## Spawn the Tesla facing EXACTLY along the first legal A* edge from start_poi -> dst_poi (ZERO 180-deg U-turns!)
	var spoi: Dictionary = get_poi_by_id(start_poi_id)
	var dpoi: Dictionary = get_poi_by_id(dst_poi_id)
	var s_nid: int = int(spoi.get("node_id", 0))
	var d_nid: int = int(dpoi.get("node_id", 0))
	if s_nid == d_nid:
		return get_spawn_transform_near_poi(start_poi_id)
	var route: Dictionary = compute_route(s_nid, d_nid, lane_idx)
	if route.is_empty() or route.get("segments", []).is_empty():
		return get_spawn_transform_near_poi(start_poi_id)
	var seg0: Dictionary = route["segments"][0]
	var p_u: Vector3 = seg0["p_u"]
	var d: Vector3 = seg0["dir"]
	var r: Vector3 = seg0["right"]
	var seg_len: float = float(seg0["len"])
	var off_s: float = float(seg0["off_start"])
	var start_s: float = minf(14.0, seg_len * 0.25)
	var spawn_pos: Vector3 = p_u + d * start_s + r * off_s
	spawn_pos.y = 0.48
	var yaw: float = atan2(d.x, d.z)
	return {
		"transform": Transform3D(Basis(Vector3.UP, yaw), spawn_pos),
		"node_id": int(seg0["u"]),
		"next_node_id": int(seg0["v"]),
		"edge_idx": int(seg0["edge_idx"]),
		"dst_node_id": d_nid,
		"dst_name": str(dpoi.get("name", dst_poi_id)),
	}


func _lane_offset_for_edge(ed: Dictionary, lane_idx: int = 0) -> float:
	## Exact painted-lane centers matching road_4lane_albedo.png (two-way) and road_oneway_albedo.png (one-way)!
	var w: float = float(ed["width_m"])
	var half_w: float = w * 0.5
	var oneway: int = int(ed["oneway"])
	if oneway == 0:
		# Two-way: double yellow @ 0.0, dashed white @ ±0.25*w, edge @ ±0.48*w
		if w < 11.5:
			return clampf(w * 0.24, 1.5, half_w - 1.35)
		var off: float = (w * 0.13) if (lane_idx % 2 == 0) else (w * 0.365)
		return clampf(off, 1.45, maxf(1.5, half_w - 1.40))
	else:
		# One-way: dashed white dividers @ ±w/6 -> 3 clean lanes at 0.0, +w/3, -w/3!
		if w < 11.2:
			return 0.0
		var m: int = posmod(lane_idx, 3)
		if m == 0:
			return 0.0
		elif m == 1:
			return clampf(w * 0.31, 1.6, half_w - 1.45)
		else:
			return -clampf(w * 0.31, 1.6, half_w - 1.45) if w >= 12.8 else 0.0


func compute_route(start_node: int, goal_node: int, lane_idx: int = 0, init_heading: Vector3 = Vector3.ZERO) -> Dictionary:
	## Directed A* shortest-path search over real Midtown Manhattan street network!
	## When `init_heading` is non-zero, heavily penalizes 180-deg backwards U-turns on the first edge.
	if not loaded or start_node < 0 or start_node >= nodes.size() or goal_node < 0 or goal_node >= nodes.size():
		return {}
	if start_node == goal_node:
		return {"node_ids": [start_node], "edge_ids": [], "polyline": [nodes[start_node]["pos"]], "turns": [], "total_dist_m": 0.0}

	var init_h := Vector3(init_heading.x, 0.0, init_heading.z)
	var has_init_h: bool = init_h.length_squared() > 0.01
	if has_init_h:
		init_h = init_h.normalized()

	var goal_pos: Vector3 = nodes[goal_node]["pos"]
	var open_set: Array[int] = [start_node]
	var in_open: Dictionary = {start_node: true}
	var came_from: Dictionary = {}
	var came_edge: Dictionary = {}
	var g_score: Dictionary = {start_node: 0.0}
	var f_score: Dictionary = {start_node: nodes[start_node]["pos"].distance_to(goal_pos)}

	while not open_set.is_empty():
		var best_idx: int = 0
		var best_f: float = float(f_score.get(open_set[0], 1e18))
		for i in range(1, open_set.size()):
			var fv: float = float(f_score.get(open_set[i], 1e18))
			if fv < best_f:
				best_f = fv
				best_idx = i
		var cur: int = open_set[best_idx]
		open_set.remove_at(best_idx)
		in_open.erase(cur)

		if cur == goal_node:
			break

		var cur_g: float = float(g_score.get(cur, 1e18))
		for nb in adj[cur]:
			# STRICT NYC ONE-WAY ENFORCEMENT: NEVER route the wrong way down a one-way street!
			if not bool(nb["legal"]):
				continue
			var nxt: int = int(nb["to"])
			var step_cost: float = float(nb["cost"])
			# Prevent impossible 180-deg backwards first edges when starting/rerouting mid-drive!
			if has_init_h and cur == start_node:
				var e_dir: Vector3 = nodes[nxt]["pos"] - nodes[cur]["pos"]
				e_dir.y = 0.0
				if e_dir.length_squared() > 0.01:
					var h_dot: float = e_dir.normalized().dot(init_h)
					if h_dot < -0.30:
						step_cost += 600.0
			# Small turn smoothness preference when continuing straight along the same street
			if came_edge.has(cur):
				var prev_e: Dictionary = edges[int(came_edge[cur])]
				var next_e: Dictionary = edges[int(nb["edge_idx"])]
				if prev_e["name"] != next_e["name"]:
					step_cost += 6.0
			var tent_g: float = cur_g + step_cost
			if tent_g < float(g_score.get(nxt, 1e18)):
				came_from[nxt] = cur
				came_edge[nxt] = int(nb["edge_idx"])
				g_score[nxt] = tent_g
				f_score[nxt] = tent_g + nodes[nxt]["pos"].distance_to(goal_pos)
				if not in_open.has(nxt):
					open_set.append(nxt)
					in_open[nxt] = true

	if not came_from.has(goal_node):
		return {}

	var node_ids: Array[int] = []
	var edge_ids: Array[int] = []
	var c: int = goal_node
	while c != start_node:
		node_ids.append(c)
		edge_ids.append(int(came_edge[c]))
		c = int(came_from[c])
	node_ids.append(start_node)
	node_ids.reverse()
	edge_ids.reverse()

	return _build_route_geometry(node_ids, edge_ids, lane_idx)


func _lane_offset_for_turn_side(ed: Dictionary, turn_side: int) -> float:
	## Closest legal lane offset for making/receiving a Left (-1) or Right (+1) turn so we never
	## swing across or block adjacent lanes!
	var w: float = float(ed["width_m"])
	var half_w: float = w * 0.5
	var oneway: int = int(ed["oneway"])
	if oneway == 0:
		# Two-way street: Right turn -> outer curb lane (+0.365*w); Left turn -> inner lane beside double-yellow (+0.13*w)
		if w < 11.5:
			return clampf(w * 0.24, 1.5, half_w - 1.35)
		if turn_side > 0:
			return clampf(w * 0.365, 1.55, maxf(1.6, half_w - 1.40))
		else:
			return clampf(w * 0.13, 1.45, maxf(1.5, half_w - 1.40))
	else:
		# One-way street: Right turn -> rightmost lane (+0.31*w); Left turn -> leftmost lane (-0.31*w)
		if w < 11.2:
			return 0.0
		var side_off: float = clampf(w * 0.31, 1.6, maxf(1.65, half_w - 1.45))
		return side_off if turn_side > 0 else -side_off


func _build_route_geometry(node_ids: Array[int], edge_ids: Array[int], lane_idx: int = 0) -> Dictionary:
	## Convert node/edge sequence into a dense, nearest-lane turn-positioned, Bezier-filleted polyline
	## with explicit mid-block lane-change S-curves (so blinkers fire cleanly before every lane switch!).
	var n_seg: int = edge_ids.size()
	var seg_entries: Array[Dictionary] = []
	for i in range(n_seg):
		var u: int = node_ids[i]
		var v: int = node_ids[i + 1]
		var ed: Dictionary = edges[edge_ids[i]]
		var p_u: Vector3 = nodes[u]["pos"]
		var p_v: Vector3 = nodes[v]["pos"]
		var d: Vector3 = p_v - p_u
		d.y = 0.0
		var seg_len: float = maxf(d.length(), 1.0)
		d = d / seg_len
		var r := Vector3(-d.z, 0.0, d.x)
		var base_off: float = _lane_offset_for_edge(ed, lane_idx)
		seg_entries.append({
			"u": u,
			"v": v,
			"edge_idx": edge_ids[i],
			"edge": ed,
			"name": ed["name"],
			"p_u": p_u,
			"p_v": p_v,
			"dir": d,
			"right": r,
			"offset": base_off,
			"off_start": base_off,
			"off_end": base_off,
			"p_start": p_u + r * base_off,
			"p_end": p_v + r * base_off,
			"len": seg_len,
			"width_m": float(ed["width_m"]),
			"is_avenue": bool(ed["is_avenue"]),
		})

	# Pre-classify every intersection turn so each block prepares into the CLOSEST legal turn lane
	# and receives every turn in the CLOSEST legal lane without blocking neighboring lanes!
	var turn_cmds: Array[int] = []
	for i in range(n_seg - 1):
		var r_in: Vector3 = seg_entries[i]["right"]
		var d_out: Vector3 = seg_entries[i + 1]["dir"]
		var tdot: float = r_in.dot(d_out)
		var c: int = 0
		if tdot > 0.36:
			c = 1
		elif tdot < -0.36:
			c = -1
		turn_cmds.append(c)

	for i in range(n_seg):
		var ed: Dictionary = seg_entries[i]["edge"]
		var prev_c: int = turn_cmds[i - 1] if i > 0 else 0
		var next_c: int = turn_cmds[i] if i < n_seg - 1 else 0
		var off_s: float = float(seg_entries[i]["offset"])
		if prev_c != 0:
			off_s = _lane_offset_for_turn_side(ed, prev_c)
		elif i > 0:
			# Keep continuity with previous straight block's exit lane when same road width/type
			var prev_off: float = float(seg_entries[i - 1]["off_end"])
			var hw: float = float(ed["width_m"]) * 0.5
			if int(ed["oneway"]) != 0 and absf(prev_off) <= hw - 1.35:
				off_s = prev_off
			elif int(ed["oneway"]) == 0 and prev_off > 1.2 and prev_off <= hw - 1.35:
				off_s = prev_off

		var off_e: float = off_s
		if next_c != 0:
			off_e = _lane_offset_for_turn_side(ed, next_c)

		var p_u: Vector3 = seg_entries[i]["p_u"]
		var p_v: Vector3 = seg_entries[i]["p_v"]
		var r: Vector3 = seg_entries[i]["right"]
		seg_entries[i]["off_start"] = off_s
		seg_entries[i]["off_end"] = off_e
		seg_entries[i]["offset"] = off_e
		seg_entries[i]["p_start"] = p_u + r * off_s
		seg_entries[i]["p_end"] = p_v + r * off_e

	var polyline: Array[Vector3] = []
	var turns: Array[Dictionary] = []
	var lane_changes: Array[Dictionary] = []
	var total_dist: float = 0.0

	for i in range(n_seg):
		var seg: Dictionary = seg_entries[i]
		var trim_start: float = 0.0 if i == 0 else minf(10.5, float(seg["len"]) * 0.28)
		var trim_end: float = 0.0 if i == n_seg - 1 else minf(10.5, float(seg["len"]) * 0.28)
		var d: Vector3 = seg["dir"]
		var r: Vector3 = seg["right"]
		var p_u: Vector3 = seg["p_u"]
		var p_v: Vector3 = seg["p_v"]
		var off_s: float = float(seg["off_start"])
		var off_e: float = float(seg["off_end"])
		var has_lc: bool = absf(off_e - off_s) >= 0.85

		var center_a: Vector3 = p_u + d * trim_start
		var center_b: Vector3 = p_v - d * trim_end
		var sub_len: float = center_a.distance_to(center_b)
		var steps: int = maxi(4, int(ceil(sub_len / 4.0)))
		var lc_poly_start: int = -1
		var lc_poly_end: int = -1

		for s in range(0, steps + 1):
			if i > 0 and s == 0:
				continue
			var frac: float = float(s) / float(steps)
			var cur_off: float = off_s
			if has_lc:
				# Smooth mid-block S-curve lane change (between 22% and 78% of block length)
				var u_lc: float = clampf((frac - 0.22) / 0.56, 0.0, 1.0)
				var smooth_u: float = u_lc * u_lc * (3.0 - 2.0 * u_lc)
				cur_off = lerpf(off_s, off_e, smooth_u)
				if frac >= 0.16 and lc_poly_start < 0:
					lc_poly_start = polyline.size()
				if frac <= 0.82:
					lc_poly_end = polyline.size()
			var pt: Vector3 = center_a.lerp(center_b, frac) + r * cur_off
			if not polyline.is_empty():
				total_dist += polyline[-1].distance_to(pt)
			polyline.append(pt)

		if has_lc and lc_poly_start >= 0:
			lane_changes.append({
				"poly_start": lc_poly_start,
				"poly_end": maxi(lc_poly_start + 1, lc_poly_end),
				"dir": 1 if (off_e > off_s) else -1,
				"street_name": str(seg["name"]),
			})

		# Smooth Bezier corner fillet hugging the CLOSEST turn lane into the closest receiving lane!
		if i < n_seg - 1:
			var nxt: Dictionary = seg_entries[i + 1]
			var d_in: Vector3 = seg["dir"]
			var r_in: Vector3 = seg["right"]
			var d_out: Vector3 = nxt["dir"]
			var r_out: Vector3 = nxt["right"]
			var cmd: int = turn_cmds[i]

			var inter_node_id: int = int(seg["v"])
			var inter_pos: Vector3 = nodes[inter_node_id]["pos"]
			turns.append({
				"node_id": inter_node_id,
				"pos": inter_pos,
				"cmd": cmd,
				"street_name": str(nxt["name"]),
				"dist_along_m": total_dist,
				"poly_idx": maxi(0, polyline.size() - 1),
				"in_dir": d_in,
				"out_dir": d_out,
				"is_avenue": bool(seg["is_avenue"]),
			})

			var b: Vector3 = center_b + r_in * off_e
			var next_trim: float = minf(10.5, float(nxt["len"]) * 0.28)
			var next_off_s: float = float(nxt["off_start"])
			var p_exit: Vector3 = nxt["p_u"] + d_out * next_trim + r_out * next_off_s

			# Exact nearest-lane corner apex (clamped safely inside intersection asphalt pad)
			var ctrl_vec: Vector3 = r_in * off_e + r_out * next_off_s
			var max_pad: float = maxf(2.5, node_pad_radius[inter_node_id] - 1.2)
			if ctrl_vec.length() > max_pad:
				ctrl_vec = ctrl_vec.normalized() * max_pad
			var p_ctrl: Vector3 = inter_pos + ctrl_vec

			var c_steps: int = 8 if cmd != 0 else 4
			for s in range(1, c_steps + 1):
				var t: float = float(s) / float(c_steps)
				var omt: float = 1.0 - t
				var pt: Vector3 = (omt * omt) * b + (2.0 * omt * t) * p_ctrl + (t * t) * p_exit
				if not polyline.is_empty():
					total_dist += polyline[-1].distance_to(pt)
				polyline.append(pt)

	return {
		"node_ids": node_ids,
		"edge_ids": edge_ids,
		"segments": seg_entries,
		"polyline": polyline,
		"turns": turns,
		"lane_changes": lane_changes,
		"total_dist_m": total_dist,
	}
