extends Node
## Renders requested canvas_item shaders to PNG files, one JSON request per line over TCP.

var _server := TCPServer.new()
var _peer: StreamPeerTCP
var _buffer := ""
var _busy := false

# Without V-Sync (Xvfb has none) the idle main loop would redraw the empty window as fast as llvmpipe allows.
# Low-processor mode redraws only on change and sleeps this long per loop pass, which is also the pickup latency.
const IDLE_SLEEP_USEC := 16000

@onready var _viewport: SubViewport = $Viewport
@onready var _rect: ColorRect = $Viewport/Rect


func _ready() -> void:
	var err := _server.listen(0, "127.0.0.1")
	if err != OK:
		push_error("PL listen failed: %d" % err)
		get_tree().quit(1)
		return
	OS.low_processor_usage_mode_sleep_usec = IDLE_SLEEP_USEC
	OS.low_processor_usage_mode = true
	print("PL_RENDERER %s" % RenderingServer.get_video_adapter_name())
	print("PL_READY %d" % _server.get_local_port())


func _process(_delta: float) -> void:
	if _busy:
		return
	if _peer == null:
		if _server.is_connection_available():
			_peer = _server.take_connection()
		else:
			OS.delay_msec(1)
		return
	_peer.poll()
	if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		get_tree().quit()
		return
	var available := _peer.get_available_bytes()
	if available > 0:
		_buffer += _peer.get_utf8_string(available)
	var newline := _buffer.find("\n")
	if newline < 0:
		OS.delay_msec(1)
		return
	var line := _buffer.substr(0, newline)
	_buffer = _buffer.substr(newline + 1)
	_busy = true
	_handle(JSON.parse_string(line))


func _handle(request: Dictionary) -> void:
	var shader := Shader.new()
	shader.code = request["code"]
	var material := ShaderMaterial.new()
	material.shader = shader
	# A shader that failed to compile exposes no uniforms, and the harness always declares postluminal_time.
	var compiled := false
	for uniform in shader.get_shader_uniform_list():
		compiled = compiled or uniform["name"] == "postluminal_time"
	if compiled:
		await _render_frames(request, material)
	# Shader errors reach the client on stderr; this marks where the ones for this request end.
	printerr("PL_DONE %d" % request["id"])
	var reply := JSON.stringify({"id": request["id"], "ok": compiled}) + "\n"
	_peer.put_data(reply.to_utf8_buffer())
	_busy = false


func _render_frames(request: Dictionary, material: ShaderMaterial) -> void:
	_rect.material = material
	_viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	OS.low_processor_usage_mode = false
	for frame in request["frames"]:
		var size := Vector2i(int(frame["w"]), int(frame["h"]))
		_viewport.size = size
		_rect.position = Vector2.ZERO
		_rect.size = Vector2(size)
		material.set_shader_parameter("postluminal_time", float(frame["t"]))
		var mouse: Array = frame["mouse"]
		material.set_shader_parameter("iMouse", Vector4(mouse[0], mouse[1], mouse[2], mouse[3]))
		# Two drawn frames: the first can still show the previous size or parameters.
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		var image := _viewport.get_texture().get_image()
		image.convert(Image.FORMAT_RGB8)
		image.save_png(frame["path"])
	_viewport.render_target_update_mode = SubViewport.UPDATE_DISABLED
	OS.low_processor_usage_mode = true
