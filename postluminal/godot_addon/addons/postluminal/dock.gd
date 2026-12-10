@tool
extends VBoxContainer
## The Postluminal dock: paste a Shadertoy shader, port it with a model in a local Ollama, save the port, and ask for
## it to be applied. Editor calls live in plugin.gd, so the dock also runs outside the editor, as tests drive it.

signal port_finished(result: Dictionary)
signal saved(path: String)
signal apply_requested(path: String)

const PortLoop := preload("port_loop.gd")
const PromptText := preload("prompt_text.gd")
const DEFAULT_SAVE_PATH := "res://postluminal_port.gdshader"

var source_box := TextEdit.new()
var base_url_field := LineEdit.new()
var model_field := LineEdit.new()
var port_button := Button.new()
var log_box := TextEdit.new()
var save_path_field := LineEdit.new()
var save_button := Button.new()
var apply_button := Button.new()

var _loop := PortLoop.new()
var _result := {}


func _init() -> void:
	name = "Postluminal"
	source_box.placeholder_text = "Paste a Shadertoy shader: mainImage and everything it uses."
	source_box.custom_minimum_size = Vector2(0, 220)
	source_box.size_flags_vertical = Control.SIZE_EXPAND_FILL
	base_url_field.text = PortLoop.DEFAULT_BASE_URL
	model_field.text = PortLoop.DEFAULT_MODEL
	port_button.text = "Port"
	log_box.editable = false
	log_box.custom_minimum_size = Vector2(0, 160)
	save_path_field.text = DEFAULT_SAVE_PATH
	save_button.text = "Save"
	save_button.disabled = true
	apply_button.text = "Apply to selection"
	apply_button.disabled = true
	var actions := HBoxContainer.new()
	actions.add_child(save_button)
	actions.add_child(apply_button)
	add_child(source_box)
	add_child(_row("Ollama", base_url_field))
	add_child(_row("Model", model_field))
	add_child(port_button)
	add_child(log_box)
	add_child(_row("Save as", save_path_field))
	add_child(actions)
	add_child(_loop)
	port_button.pressed.connect(_on_port_pressed)
	save_button.pressed.connect(save)
	apply_button.pressed.connect(_on_apply_pressed)
	_loop.attempt_finished.connect(_on_attempt_finished)


## Adds a line to the dock's log.
func note(text: String) -> void:
	log_box.text += text + "\n"
	log_box.scroll_vertical = log_box.get_line_count()


## Writes the last port to the Save path, or beside it as <name>.failed.gdshader when no attempt compiled. Returns the
## path written, or "" after noting why nothing was.
func save() -> String:
	var path := save_path_field.text.strip_edges()
	if path.get_extension() != "gdshader":
		path += ".gdshader"
	if not _result.get("compiled", false):
		path = path.get_basename() + ".failed.gdshader"
	DirAccess.make_dir_recursive_absolute(path.get_base_dir())
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		note("Could not write %s: %s." % [path, error_string(FileAccess.get_open_error())])
		return ""
	file.store_string(_result.get("port", ""))
	file.close()
	note("Saved %s." % path)
	saved.emit(path)
	return path


func _row(label_text: String, field: LineEdit) -> HBoxContainer:
	var row := HBoxContainer.new()
	var label := Label.new()
	label.text = label_text
	field.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(label)
	row.add_child(field)
	return row


func _on_port_pressed() -> void:
	if source_box.text.strip_edges().is_empty():
		note("Paste a Shadertoy shader first.")
		return
	port_button.disabled = true
	save_button.disabled = true
	apply_button.disabled = true
	_loop.base_url = base_url_field.text.strip_edges()
	_loop.model = model_field.text.strip_edges()
	log_box.text = ""
	note("Asking %s at %s." % [_loop.model, _loop.base_url])
	_result = await _loop.port(source_box.text)
	port_button.disabled = false
	save_button.disabled = _result["port"].is_empty()
	apply_button.disabled = not _result["compiled"]
	if _result.has("error"):
		note("Stopped: %s" % _result["error"])
		note("Ollama must be running, with the model created from the Postluminal GGUF repo's Modelfile.")
	elif _result["compiled"]:
		note("Godot compiles this port. Its pixels were not compared with the original's.")
	else:
		note("No attempt compiled. Save keeps the last port as .failed.gdshader.")
	port_finished.emit(_result)


func _on_attempt_finished(record: Dictionary) -> void:
	if record["compiled"]:
		note("Attempt %d: Godot compiled the port." % record["attempt"])
		return
	var cut := (" The reply stopped at the %d-token limit." % PromptText.MAX_TOKENS) if record["cut_short"] else ""
	note("Attempt %d did not compile.%s\n%s" % [record["attempt"], cut, record["feedback"]])


func _on_apply_pressed() -> void:
	var path := save()
	if not path.is_empty():
		apply_requested.emit(path)
