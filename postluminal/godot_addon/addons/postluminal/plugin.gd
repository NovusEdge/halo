@tool
extends EditorPlugin
## Adds the Postluminal dock. Saved ports show up in the FileSystem dock, and Apply sets a saved port as a
## ShaderMaterial on the selected CanvasItem nodes in one undoable action.

const Dock := preload("dock.gd")

var _dock: Dock


func _enter_tree() -> void:
	_dock = Dock.new()
	_dock.saved.connect(_on_saved)
	_dock.apply_requested.connect(_on_apply_requested)
	add_control_to_dock(DOCK_SLOT_RIGHT_UL, _dock)


func _exit_tree() -> void:
	remove_control_from_docks(_dock)
	_dock.free()


func _is_canvas_item(node: Node) -> bool:
	return node is CanvasItem


func _on_saved(path: String) -> void:
	if path.begins_with("res://"):
		EditorInterface.get_resource_filesystem().update_file(path)


func _on_apply_requested(path: String) -> void:
	if not path.begins_with("res://"):
		_dock.note("Apply needs a Save path inside the project (res://), so the material can refer to the file.")
		return
	var targets := EditorInterface.get_selection().get_selected_nodes().filter(_is_canvas_item)
	if targets.is_empty():
		_dock.note("Select a CanvasItem, such as a ColorRect, to apply the port to.")
		return
	var material := ShaderMaterial.new()
	material.shader = ResourceLoader.load(path, "Shader", ResourceLoader.CACHE_MODE_REPLACE)
	var undo_redo := get_undo_redo()
	undo_redo.create_action("Apply Postluminal port")
	for node in targets:
		undo_redo.add_do_property(node, "material", material)
		undo_redo.add_undo_property(node, "material", node.material)
	undo_redo.commit_action()
	_dock.note("Applied %s to %d node(s)." % [path, targets.size()])
