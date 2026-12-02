extends Control
class_name GForceMeter

## Live 2D automotive G-Force Friction Circle (GG-Diagram) widget.
## Plots lateral G (X: left/right cornering) vs longitudinal G (Y: accel up / brake down)
## with a fading history trail and concentric 0.5G / 1.0G reference rings.

var g_lat: float = 0.0
var g_long: float = 0.0
var g_total: float = 0.0
var history: Array[Vector2] = []
var max_g_scale: float = 1.2


func _ready() -> void:
	custom_minimum_size = Vector2(156, 156)
	mouse_filter = Control.MOUSE_FILTER_IGNORE


func update_g(lat: float, lon: float, tot: float, hist: Array[Vector2]) -> void:
	g_lat = lat
	g_long = lon
	g_total = tot
	history = hist
	queue_redraw()


func _draw() -> void:
	var c: Vector2 = size * 0.5
	var r: float = minf(size.x, size.y) * 0.45

	# Dark circular telemetry background
	draw_circle(c, r, Color(0.06, 0.08, 0.13, 0.95))
	draw_arc(c, r, 0.0, TAU, 48, Color(0.26, 0.36, 0.52, 0.8), 1.5, true)
	# 0.5G & 1.0G inner reference rings
	draw_arc(c, r * (0.5 / max_g_scale), 0.0, TAU, 36, Color(0.22, 0.30, 0.42, 0.55), 1.0, true)
	draw_arc(c, r * (1.0 / max_g_scale), 0.0, TAU, 40, Color(0.32, 0.42, 0.56, 0.65), 1.0, true)

	# Crosshairs
	draw_line(c + Vector2(-r, 0), c + Vector2(r, 0), Color(0.25, 0.33, 0.45, 0.5), 1.0)
	draw_line(c + Vector2(0, -r), c + Vector2(0, r), Color(0.25, 0.33, 0.45, 0.5), 1.0)

	# Fading G-force history trail
	var n: int = history.size()
	for i in range(1, n):
		var p0: Vector2 = _g_to_px(history[i - 1], c, r)
		var p1: Vector2 = _g_to_px(history[i], c, r)
		var alpha: float = float(i) / float(max(1, n)) * 0.65
		draw_line(p0, p1, Color(0.25, 0.72, 1.0, alpha), 1.6, true)

	# Live G vector line & glowing dot
	var pt: Vector2 = _g_to_px(Vector2(g_lat, g_long), c, r)
	var dot_col: Color = Color(0.22, 0.90, 0.54)
	if g_total >= 0.75:
		dot_col = Color(1.0, 0.28, 0.25)
	elif g_total >= 0.40:
		dot_col = Color(1.0, 0.74, 0.18)

	draw_line(c, pt, Color(dot_col.r, dot_col.g, dot_col.b, 0.55), 2.0, true)
	draw_circle(pt, 6.2, Color(dot_col.r, dot_col.g, dot_col.b, 0.30))
	draw_circle(pt, 3.8, dot_col)


func _g_to_px(gv: Vector2, center: Vector2, radius: float) -> Vector2:
	var nx: float = clampf(gv.x / max_g_scale, -1.0, 1.0)
	var ny: float = clampf(-gv.y / max_g_scale, -1.0, 1.0) # +G accel up, -G braking down!
	var v := Vector2(nx, ny)
	if v.length() > 1.0:
		v = v.normalized()
	return center + v * radius
