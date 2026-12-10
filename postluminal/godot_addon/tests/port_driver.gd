extends SceneTree
## Runs the Postluminal addon outside the editor, for tests/test_editor_addon.py and ship.py's addon stage:
##   godot [--headless] --path <copy of godot_addon> -s res://tests/port_driver.gd -- <mode> [--name value]... --out F
## port: --base-url, --model, --source (a file). dock: --base-url, --source, --save. functions: --cases, a JSON object
## of lists keyed extract_port, harness_code and check_port. Writes one JSON object to --out and quits.

const PortLoop := preload("res://addons/postluminal/port_loop.gd")
const Dock := preload("res://addons/postluminal/dock.gd")


func _initialize() -> void:
	# Nodes added in _initialize join the tree only on the first frame, and HTTPRequest refuses to send from outside it.
	await process_frame
	var options := _options(OS.get_cmdline_user_args())
	var result := {}
	match options["mode"]:
		"port":
			result = await _port(options)
		"dock":
			result = await _dock(options)
		"functions":
			result = _functions(options)
		_:
			push_error("unknown mode '%s'; expected port, dock or functions" % options["mode"])
			quit(1)
			return
	result["renderer"] = {
		"driver": RenderingServer.get_current_rendering_driver_name(),
		"adapter": RenderingServer.get_video_adapter_name(),
	}
	var out := FileAccess.open(options["out"], FileAccess.WRITE)
	out.store_string(JSON.stringify(result))
	out.close()
	quit()


func _options(argv: PackedStringArray) -> Dictionary:
	var options := {"mode": argv[0] if not argv.is_empty() else ""}
	for index in range(1, argv.size() - 1, 2):
		options[argv[index].trim_prefix("--")] = argv[index + 1]
	return options


func _port(options: Dictionary) -> Dictionary:
	var loop := PortLoop.new()
	loop.base_url = options["base-url"]
	loop.model = options.get("model", PortLoop.DEFAULT_MODEL)
	root.add_child(loop)
	return await loop.port(FileAccess.get_file_as_string(options["source"]))


func _dock(options: Dictionary) -> Dictionary:
	var dock := Dock.new()
	root.add_child(dock)
	dock.source_box.text = FileAccess.get_file_as_string(options["source"])
	dock.base_url_field.text = options["base-url"]
	dock.save_path_field.text = options["save"]
	dock.port_button.pressed.emit()
	var ported: Dictionary = await dock.port_finished
	dock.save_button.pressed.emit()
	return {"result": ported, "log": dock.log_box.text, "apply_enabled": not dock.apply_button.disabled}


func _functions(options: Dictionary) -> Dictionary:
	var cases: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(options["cases"]))
	var replies: Array = cases.get("extract_port", [])
	var ports: Array = cases.get("harness_code", [])
	var checked: Array = cases.get("check_port", [])
	return {
		"extract_port": replies.map(func(reply: String) -> String: return PortLoop.extract_port(reply)),
		"harness_code": ports.map(func(port_text: String) -> Dictionary: return PortLoop.harness_code(port_text)),
		"check_port": checked.map(func(port_text: String) -> Dictionary: return PortLoop.check_port(port_text)),
	}
