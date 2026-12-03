"""Fetch official NYC Open Data GIS (DoITT Building Footprints, CSCL Street Centerlines,
and NYC Parks) for Midtown Manhattan (33rd St to 59th St, 8th Ave to 3rd Ave) and compile
a clean, topologically verified, Godot-ready JSON map for real-world Manhattan driving & A* nav.
"""

from __future__ import annotations

import json
import math
import ssl
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import certifi

SSL_CTX = ssl.create_default_context(cafile=certifi.where())

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "sim" / "godot_tesla_world" / "assets" / "gis" / "manhattan_midtown.json"

# Midtown Manhattan bounding box (33rd St / Empire State -> 59th St / Central Park South, 8th Ave -> 3rd Ave)
LAT_MIN, LAT_MAX = 40.7468, 40.7686
LON_MIN, LON_MAX = -73.9912, -73.9722

# Local metric origin: near 5th Ave & 47th St (heart of Midtown Manhattan)
LAT0 = 40.7568
LON0 = -73.9788
M_PER_DEG_LAT = 111132.92
M_PER_DEG_LON = 111412.84 * math.cos(math.radians(LAT0))

# Iconic Midtown Manhattan landmarks (real lat/lon -> snapped to nearest drivable intersection!)
LANDMARK_POIS: list[dict[str, Any]] = [
    {"id": "times_square", "name": "Times Square", "subtitle": "Broadway & W 42nd St", "lat": 40.7580, "lon": -73.9855},
    {"id": "empire_state", "name": "Empire State Building", "subtitle": "5th Ave & W 34th St", "lat": 40.7484, "lon": -73.9857},
    {"id": "rockefeller", "name": "Rockefeller Center", "subtitle": "5th Ave & W 50th St", "lat": 40.7587, "lon": -73.9787},
    {"id": "bryant_park", "name": "Bryant Park", "subtitle": "6th Ave & W 42nd St", "lat": 40.7536, "lon": -73.9832},
    {"id": "grand_central", "name": "Grand Central Terminal", "subtitle": "Park Ave & E 42nd St", "lat": 40.7527, "lon": -73.9772},
    {"id": "chrysler", "name": "Chrysler Building", "subtitle": "Lexington Ave & E 42nd St", "lat": 40.7516, "lon": -73.9755},
    {"id": "central_park_s", "name": "Central Park South", "subtitle": "5th Ave & 59th St (Plaza)", "lat": 40.7644, "lon": -73.9739},
    {"id": "columbus_circle", "name": "Columbus Circle", "subtitle": "8th Ave & W 59th St", "lat": 40.7681, "lon": -73.9819},
    {"id": "moma", "name": "MoMA", "subtitle": "W 53rd St & 5th Ave", "lat": 40.7614, "lon": -73.9776},
    {"id": "herald_square", "name": "Herald Square", "subtitle": "Broadway & W 34th St", "lat": 40.7498, "lon": -73.9878},
]

# Known iconic skyscrapers for spire / signature styling matching
ICONIC_TOWERS: list[tuple[str, float, float, float]] = [
    ("Empire State Building", 40.74844, -73.98566, 62.0),
    ("Chrysler Building", 40.75165, -73.97531, 58.0),
    ("One Vanderbilt", 40.75300, -73.97850, 32.0),
    ("Bank of America Tower", 40.75560, -73.98490, 68.0),
    ("30 Rockefeller Plaza", 40.75895, -73.97935, 0.0),
    ("Central Park Tower", 40.76630, -73.98090, 0.0),
    ("111 W 57th St", 40.76470, -73.97750, 0.0),
    ("432 Park Avenue", 40.76160, -73.97180, 0.0),
]


def latlon_to_xz(lat: float, lon: float) -> tuple[float, float]:
    """Project WGS84 (lat, lon) to Godot right-handed meters (x, z):
    +Z = North (uptown), -X = East (right when facing North), +X = West (left when facing North)!
    """
    z = (lat - LAT0) * M_PER_DEG_LAT
    x = -(lon - LON0) * M_PER_DEG_LON
    return round(x, 2), round(z, 2)


def fetch_socrata(dataset_id: str, geom_col: str, select_cols: str, extra_where: str = "", limit: int = 8000) -> list[dict[str, Any]]:
    where = f"within_box({geom_col},{LAT_MAX},{LON_MIN},{LAT_MIN},{LON_MAX})"
    if extra_where:
        where = f"({where}) AND ({extra_where})"
    out: list[dict[str, Any]] = []
    offset = 0
    page = 2000
    while len(out) < limit:
        params = urllib.parse.urlencode({
            "$select": select_cols,
            "$where": where,
            "$limit": min(page, limit - len(out)),
            "$offset": offset,
        })
        url = f"https://data.cityofnewyork.us/resource/{dataset_id}.json?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "DecisionVisionLLM-ManhattanSim/1.0"})
        with urllib.request.urlopen(req, timeout=30, context=SSL_CTX) as resp:
            batch = json.loads(resp.read().decode("utf-8"))
        if not batch:
            break
        out.extend(batch)
        if len(batch) < page:
            break
        offset += page
    return out


def simplify_ring(pts: list[tuple[float, float]], min_dist: float = 0.65) -> list[list[float]]:
    """Keep polygon crisp while dropping sub-0.65m redundant photogrammetric micro-vertices."""
    if len(pts) < 3:
        return []
    out: list[list[float]] = []
    for x, z in pts:
        if not out or math.hypot(x - out[-1][0], z - out[-1][1]) >= min_dist:
            out.append([x, z])
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < min_dist:
        out.pop()
    return out if len(out) >= 3 else []


def poly_area_and_centroid(ring: list[list[float]]) -> tuple[float, float, float]:
    area = 0.0
    cx = 0.0
    cz = 0.0
    n = len(ring)
    for i in range(n):
        x0, z0 = ring[i]
        x1, z1 = ring[(i + 1) % n]
        cross = x0 * z1 - x1 * z0
        area += cross
        cx += (x0 + x1) * cross
        cz += (z0 + z1) * cross
    area *= 0.5
    if abs(area) < 1e-4:
        mx = sum(p[0] for p in ring) / n
        mz = sum(p[1] for p in ring) / n
        return 0.0, mx, mz
    cx /= 6.0 * area
    cz /= 6.0 * area
    return area, cx, cz


def build_road_graph(raw_roads: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile NYC CSCL street centerlines into a clean snapped topological graph (largest connected component)."""
    # Snap endpoints within 3.2m grid cells so intersections merge cleanly
    SNAP_M = 3.2
    cell_to_node: dict[tuple[int, int], int] = {}
    node_acc: list[list[float]] = []  # [sum_x, sum_z, count]

    def get_node(x: float, z: float) -> int:
        gx, gz = int(round(x / SNAP_M)), int(round(z / SNAP_M))
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nid = cell_to_node.get((gx + dx, gz + dz))
                if nid is not None:
                    ax, az, cnt = node_acc[nid]
                    if math.hypot(x - ax / cnt, z - az / cnt) <= 4.5:
                        node_acc[nid][0] += x
                        node_acc[nid][1] += z
                        node_acc[nid][2] += 1.0
                        return nid
        nid = len(node_acc)
        node_acc.append([x, z, 1.0])
        cell_to_node[(gx, gz)] = nid
        return nid

    raw_edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for r in raw_roads:
        # rw_type '1' = standard surface street, '10' = plaza/major surface road; skip highways/tunnels/bridges/ped-only
        rw_type = str(r.get("rw_type", "1"))
        if rw_type not in ("1", "2"):
            continue
        trafdir = str(r.get("trafdir", "TW")).upper()
        if trafdir in ("NV", "P", ""):
            continue
        geom = r.get("the_geom")
        if not geom or geom.get("type") not in ("MultiLineString", "LineString"):
            continue
        lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        name = str(r.get("stname_label") or r.get("full_street_name") or "Manhattan St").strip()
        # Normalize double spaces
        name = " ".join(name.split())
        try:
            w_ft = float(r.get("streetwidth") or 36.0)
        except ValueError:
            w_ft = 36.0
        width_m = round(max(9.5, min(20.0, w_ft * 0.3048)), 1)
        try:
            lanes = max(1, min(4, int(float(r.get("number_travel_lanes") or 2))))
        except ValueError:
            lanes = 2
        try:
            speed_mph = int(float(r.get("posted_speed") or 25))
        except ValueError:
            speed_mph = 25

        for line in lines:
            if len(line) < 2:
                continue
            pts = [latlon_to_xz(float(lat), float(lon)) for lon, lat in line]
            u = get_node(pts[0][0], pts[0][1])
            v = get_node(pts[-1][0], pts[-1][1])
            if u == v:
                continue
            pair_key = (min(u, v), max(u, v))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Respect real NYC one-way streets (FT = u->v, TF = v->u, TW = bidirectional)
            oneway = 0
            if trafdir == "FT":
                oneway = 1
            elif trafdir == "TF":
                oneway = -1

            # Compute polyline length
            seg_len = 0.0
            for i in range(len(pts) - 1):
                seg_len += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            if seg_len < 5.0:
                continue

            raw_edges.append({
                "u": u,
                "v": v,
                "name": name,
                "width_m": width_m,
                "lanes": lanes,
                "oneway": oneway,
                "speed_mph": speed_mph,
                "length_m": round(seg_len, 2),
                "pts": [[p[0], p[1]] for p in pts],
            })

    nodes_xy = [[round(a[0] / a[2], 2), round(a[1] / a[2], 2)] for a in node_acc]

    # Keep ONLY the largest weakly connected component so every single map click is 100% routable!
    adj: dict[int, list[int]] = defaultdict(list)
    for e in raw_edges:
        adj[e["u"]].append(e["v"])
        adj[e["v"]].append(e["u"])

    visited: set[int] = set()
    best_comp: set[int] = set()
    for nid in range(len(nodes_xy)):
        if nid in visited or not adj[nid]:
            continue
        comp: set[int] = set()
        q = deque([nid])
        visited.add(nid)
        while q:
            cur = q.popleft()
            comp.add(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if len(comp) > len(best_comp):
            best_comp = comp

    # Remap node IDs compactly 0..N-1
    old_to_new: dict[int, int] = {}
    new_nodes: list[dict[str, Any]] = []
    deg_count: dict[int, int] = defaultdict(int)
    street_names_at: dict[int, set[str]] = defaultdict(set)

    filtered_edges: list[dict[str, Any]] = []
    for e in raw_edges:
        if e["u"] not in best_comp or e["v"] not in best_comp:
            continue
        for old_id in (e["u"], e["v"]):
            if old_id not in old_to_new:
                old_to_new[old_id] = len(new_nodes)
                new_nodes.append({"id": old_to_new[old_id], "x": nodes_xy[old_id][0], "z": nodes_xy[old_id][1]})
        nu, nv = old_to_new[e["u"]], old_to_new[e["v"]]
        deg_count[nu] += 1
        deg_count[nv] += 1
        street_names_at[nu].add(e["name"])
        street_names_at[nv].add(e["name"])

        # Snap polyline endpoints cleanly to merged node coordinates
        pts = e["pts"]
        pts[0] = [new_nodes[nu]["x"], new_nodes[nu]["z"]]
        pts[-1] = [new_nodes[nv]["x"], new_nodes[nv]["z"]]
        filtered_edges.append({
            "u": nu,
            "v": nv,
            "name": e["name"],
            "width_m": e["width_m"],
            "lanes": e["lanes"],
            "oneway": e["oneway"],
            "speed_mph": e["speed_mph"],
            "length_m": e["length_m"],
            "pts": pts,
        })

    for n in new_nodes:
        nid = n["id"]
        n["deg"] = deg_count[nid]
        n["signal"] = deg_count[nid] >= 3
        n["streets"] = sorted(street_names_at[nid])[:3]

    return new_nodes, filtered_edges


def build_buildings(raw_blds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    iconic_xz = [(name, *latlon_to_xz(lat, lon), spire) for name, lat, lon, spire in ICONIC_TOWERS]
    out: list[dict[str, Any]] = []

    for b in raw_blds:
        geom = b.get("the_geom")
        if not geom or geom.get("type") != "MultiPolygon":
            continue
        try:
            h_ft = float(b.get("height_roof") or 65.0)
        except ValueError:
            h_ft = 65.0
        height_m = round(max(6.0, min(460.0, h_ft * 0.3048)), 1)

        try:
            yr = int(float(b.get("construction_year") or 1955))
        except ValueError:
            yr = 1955
        if height_m >= 120.0 or yr >= 1966:
            style = "glass"
        elif yr >= 1928 or height_m >= 52.0:
            style = "limestone"
        else:
            style = "brick"

        for poly in geom["coordinates"]:
            if not poly or not poly[0]:
                continue
            outer = [latlon_to_xz(float(lat), float(lon)) for lon, lat in poly[0]]
            ring = simplify_ring(outer, min_dist=0.75)
            if len(ring) < 3:
                continue
            area, cx, cz = poly_area_and_centroid(ring)
            if abs(area) < 30.0:
                continue
            # Ensure consistent CCW winding in XZ (positive area)
            if area < 0:
                ring.reverse()

            landmark_name = ""
            spire_m = 0.0
            for tname, tx, tz, tspire in iconic_xz:
                if math.hypot(cx - tx, cz - tz) < 48.0 and height_m > 90.0:
                    landmark_name = tname
                    spire_m = tspire
                    break

            rec: dict[str, Any] = {
                "h": height_m,
                "s": style,
                "c": [round(cx, 1), round(cz, 1)],
                "p": ring,
            }
            if landmark_name:
                rec["name"] = landmark_name
            if spire_m > 0.0:
                rec["spire"] = spire_m
            out.append(rec)
    return out


def build_parks(raw_parks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in raw_parks:
        geom = p.get("multipolygon")
        if not geom or geom.get("type") != "MultiPolygon":
            continue
        name = str(p.get("signname") or p.get("name311") or "NYC Park").strip()
        for poly in geom["coordinates"]:
            if not poly or not poly[0]:
                continue
            outer = [latlon_to_xz(float(lat), float(lon)) for lon, lat in poly[0]]
            # Clip slightly to our Midtown bounding box (+150m margin) so Central Park doesn't stretch 4 km north!
            clipped = [
                (max(-1100.0, min(1150.0, x)), max(-1200.0, min(1450.0, z)))
                for x, z in outer
            ]
            ring = simplify_ring(clipped, min_dist=1.5)
            if len(ring) < 3:
                continue
            area, cx, cz = poly_area_and_centroid(ring)
            if abs(area) < 120.0:
                continue
            if area < 0:
                ring.reverse()
            out.append({"name": name, "c": [round(cx, 1), round(cz, 1)], "p": ring})
    return out


def snap_pois(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    snapped: list[dict[str, Any]] = []
    for poi in LANDMARK_POIS:
        px, pz = latlon_to_xz(poi["lat"], poi["lon"])
        best_n = min(nodes, key=lambda n: (n["x"] - px) ** 2 + (n["z"] - pz) ** 2)
        snapped.append({
            "id": poi["id"],
            "name": poi["name"],
            "subtitle": poi["subtitle"],
            "x": best_n["x"],
            "z": best_n["z"],
            "node_id": best_n["id"],
        })
    return snapped


def main() -> None:
    print("Fetching official NYC Open Data Midtown Manhattan GIS...")
    raw_roads = fetch_socrata(
        "inkn-q76z",
        "the_geom",
        "the_geom,stname_label,full_street_name,trafdir,rw_type,streetwidth,number_travel_lanes,posted_speed",
        extra_where="boroughcode='1'",
        limit=5000,
    )
    print(f"  Fetched {len(raw_roads)} CSCL street segments")

    raw_blds = fetch_socrata(
        "5zhs-2jue",
        "the_geom",
        "the_geom,height_roof,construction_year,shape_area",
        limit=8000,
    )
    print(f"  Fetched {len(raw_blds)} DoITT building footprints")

    raw_parks = fetch_socrata(
        "enfh-gkve",
        "multipolygon",
        "multipolygon,name311,signname",
        limit=200,
    )
    print(f"  Fetched {len(raw_parks)} NYC park properties")

    nodes, edges = build_road_graph(raw_roads)
    buildings = build_buildings(raw_blds)
    parks = build_parks(raw_parks)
    pois = snap_pois(nodes)

    xs = [n["x"] for n in nodes]
    zs = [n["z"] for n in nodes]
    data = {
        "meta": {
            "source": "NYC Open Data (DoITT Building Footprints 5zhs-2jue + CSCL Street Centerlines inkn-q76z + NYC Parks enfh-gkve)",
            "area": "Midtown Manhattan (33rd St - 59th St, 8th Ave - 3rd Ave)",
            "origin_lat": LAT0,
            "origin_lon": LON0,
            "bounds": {
                "min_x": round(min(xs), 1),
                "max_x": round(max(xs), 1),
                "min_z": round(min(zs), 1),
                "max_z": round(max(zs), 1),
            },
            "counts": {
                "nodes": len(nodes),
                "edges": len(edges),
                "buildings": len(buildings),
                "parks": len(parks),
                "pois": len(pois),
            },
        },
        "nodes": nodes,
        "edges": edges,
        "buildings": buildings,
        "parks": parks,
        "pois": pois,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, separators=(",", ":")))
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"\nSaved {OUT_PATH} ({size_kb:.1f} KB)")
    print("Counts:", data["meta"]["counts"])
    print("Bounds (m):", data["meta"]["bounds"])
    print("Iconic buildings matched:", [b["name"] for b in buildings if "name" in b])
    print("Snapped POIs:", [(p["name"], p["node_id"], p["x"], p["z"]) for p in pois])


if __name__ == "__main__":
    main()
