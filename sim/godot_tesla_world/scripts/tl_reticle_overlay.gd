extends Control
class_name TLReticleOverlay

## Draws the live FSD v5.0 Neural Traffic-Light Localization targeting reticle directly
## on top of the FRONT MAIN camera tile, showing the exact (u, v) image coordinates
## the neural network is attending to in order to classify GREEN / YELLOW / RED!

var car: TeslaModelY = null
var _pulse_t: float = 0.0
var _font: Font = null


func setup(tesla_car: TeslaModelY) -> void:
	car = tesla_car
	_font = ThemeDB.fallback_font
	mouse_filter = Control.MOUSE_FILTER_IGNORE


func _process(delta: float) -> void:
	_pulse_t += delta
	queue_redraw()


func _draw() -> void:
	if car == null or not car.autopilot_enabled:
		return
	var vis_p: float = car.last_tl_vis_prob
	if vis_p < 0.42:
		return

	var uv: Vector2 = car.last_tl_uv
	var cx: float = clampf(uv.x, 0.04, 0.96) * size.x
	var cy: float = clampf(uv.y, 0.04, 0.94) * size.y
	var pt := Vector2(cx, cy)

	var tlc: int = car.last_tl_class
	var col := Color(0.18, 0.96, 0.54, 0.96)
	var tag := "GRN"
	if tlc == 2:
		col = Color(1.0, 0.26, 0.22, 0.98)
		tag = "RED"
	elif tlc == 1:
		col = Color(1.0, 0.82, 0.16, 0.98)
		tag = "YEL"

	var pulse: float = 0.5 + 0.5 * sin(_pulse_t * 8.0)
	var box_r: float = 11.0 + pulse * 2.0
	var tick: float = 4.5

	# Soft translucent targeting halo
	draw_arc(pt, box_r + 2.5, 0.0, TAU, 20, Color(col.r, col.g, col.b, 0.32), 1.4)

	# 4 crisp Tesla-style corner brackets around predicted signal (u, v)
	var x0: float = cx - box_r
	var x1: float = cx + box_r
	var y0: float = cy - box_r
	var y1: float = cy + box_r
	# Top-left
	draw_line(Vector2(x0, y0), Vector2(x0 + tick, y0), col, 1.8, true)
	draw_line(Vector2(x0, y0), Vector2(x0, y0 + tick), col, 1.8, true)
	# Top-right
	draw_line(Vector2(x1, y0), Vector2(x1 - tick, y0), col, 1.8, true)
	draw_line(Vector2(x1, y0), Vector2(x1, y0 + tick), col, 1.8, true)
	# Bottom-left
	draw_line(Vector2(x0, y1), Vector2(x0 + tick, y1), col, 1.8, true)
	draw_line(Vector2(x0, y1), Vector2(x0, y1 - tick), col, 1.8, true)
	# Bottom-right
	draw_line(Vector2(x1, y1), Vector2(x1 - tick, y1), col, 1.8, true)
	draw_line(Vector2(x1, y1), Vector2(x1, y1 - tick), col, 1.8, true)

	# Center dot
	draw_circle(pt, 2.0, col)

	# Compact lock-on pill tag below/above reticle
	var font: Font = _font if _font != null else ThemeDB.fallback_font
	var lbl: String = "TL %s %.0f%%" % [tag, vis_p * 100.0]
	var lx: float = clampf(cx - 28.0, 2.0, maxf(2.0, size.x - 62.0))
	var ly: float = (y1 + 11.0) if (y1 + 14.0 < size.y) else maxf(10.0, y0 - 3.0)
	draw_rect(Rect2(lx - 2.0, ly - 9.0, 60.0, 11.0), Color(0.02, 0.04, 0.08, 0.80), true)
	draw_string(font, Vector2(lx, ly), lbl, HORIZONTAL_ALIGNMENT_LEFT, 58.0, 9, col)
