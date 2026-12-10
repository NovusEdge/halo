@tool
extends Node
## Ports one Shadertoy shader with a model in Ollama as the Postluminal harness's loop does: the harness's first
## question, then retries that carry Godot's compile errors back in the harness's words: up to two, and more, to ten,
## while nothing has compiled. The harness also compares the port's pixels with the original's; this loop stops at the
## first port Godot compiles.

signal attempt_finished(record: Dictionary)

const PromptText := preload("prompt_text.gd")
const DEFAULT_BASE_URL := "http://127.0.0.1:11434"
const DEFAULT_MODEL := "postluminal"
# HTTPRequest never times out by default, and a CPU-only Ollama can take minutes to write PromptText.MAX_TOKENS tokens.
const REQUEST_TIMEOUT_S := 900.0
# The harness declares this uniform on the port's shader_type line and reads TIME from it. A shader that failed to
# compile lists no uniforms, so finding this one is the compile verdict, as in the harness's render_server.gd.
const TIME_UNIFORM := "postluminal_time"
const REQUIRED_SHADER_TYPE := "canvas_item"
# prompts.py's and glsl_text.py's patterns; tests/test_editor_addon.py compares this file's results with theirs.
const THINK := "(?s)<think>.*?</think>|\\A\\s*<think>.*\\z"
const FENCE := "(?ms)^ {0,3}```[^\\n`]*\\n(.*?)```"
const OPEN_FENCE := "(?ms)^ {0,3}```[^\\n`]*\\n(.*)"
const COMMENT := "//[^\\r\\n]*|/\\*.*?\\*/"
const NUMBER := "0[xX][0-9a-fA-F]+[uU]?|(?:\\d+\\.\\d*|\\.\\d+|\\d+)(?:[eE][+-]?\\d+)?[fFuU]?"

var base_url := DEFAULT_BASE_URL
var model := DEFAULT_MODEL

var _http := HTTPRequest.new()


func _init() -> void:
	_http.timeout = REQUEST_TIMEOUT_S
	add_child(_http)


## Asks, checks each reply's port, and asks again after a failed compile, at most PromptText.COMPILE_ATTEMPTS times.
## Attempts after PromptText.ATTEMPTS sample at PromptText.EXPLORE_TEMPERATURE. Returns {"compiled", "port",
## "attempts"}, plus "error" when Ollama gave no usable answer: as in the harness, a failed request ends the loop
## without a retry. "compiled" is true only when the last attempt's port compiled.
func port(source: String) -> Dictionary:
	var attempts: Array[Dictionary] = []
	var messages := first_messages(source)
	for attempt in range(1, PromptText.COMPILE_ATTEMPTS + 1):
		var answer: Dictionary = await ask(messages, attempt)
		if answer.has("error"):
			var last_port: String = attempts[-1]["port"] if not attempts.is_empty() else ""
			return {"compiled": false, "port": last_port, "attempts": attempts, "error": answer["error"]}
		var reply: String = answer["reply"]
		var port_text := extract_port(reply)
		var check := check_port(port_text)
		var record := {
			"attempt": attempt,
			"reply": reply,
			"port": port_text,
			"compiled": check["compiled"],
			"feedback": check["feedback"],
			"prompt_tokens": answer["prompt_tokens"],
			"cut_short": answer["cut_short"],
		}
		attempts.append(record)
		attempt_finished.emit(record)
		if check["compiled"]:
			break
		# An empty reply leaves nothing to correct, so the harness asks its first question again.
		messages = retry_messages(source, reply, check["feedback"]) if not reply.is_empty() else first_messages(source)
	var last: Dictionary = attempts[-1]
	return {"compiled": last["compiled"], "port": last["port"], "attempts": attempts}


## One /api/chat request, decoded as the eval command decodes attempt `attempt`: temperature 0 and no seed through
## PromptText.ATTEMPTS, then PromptText.EXPLORE_TEMPERATURE and the attempt number as the seed (the harness's item seed
## 0 plus the attempt). Returns {"reply", "prompt_tokens", "cut_short"}, or {"error"} saying what went wrong.
func ask(messages: Array, attempt: int = 1) -> Dictionary:
	var url := base_url.strip_edges().trim_suffix("/") + "/api/chat"
	var options := {
		"temperature": 0.0,
		"num_predict": PromptText.MAX_TOKENS,
		"num_ctx": PromptText.CONTEXT_TOKENS,
	}
	if attempt > PromptText.ATTEMPTS:
		options["temperature"] = PromptText.EXPLORE_TEMPERATURE
		options["seed"] = attempt
	var body := JSON.stringify({"model": model, "messages": messages, "stream": false, "options": options})
	var started := _http.request(url, ["Content-Type: application/json"], HTTPClient.METHOD_POST, body)
	if started != OK:
		return {"error": "could not send a request to %s (%s)" % [url, error_string(started)]}
	var response: Array = await _http.request_completed
	if response[0] != HTTPRequest.RESULT_SUCCESS:
		return {"error": "no answer from %s (HTTPRequest result %d); is `ollama serve` running?" % [url, response[0]]}
	var text := (response[3] as PackedByteArray).get_string_from_utf8()
	var parsed = JSON.parse_string(text)
	if response[1] != 200:
		var detail := str(parsed["error"]) if parsed is Dictionary and parsed.has("error") else text.left(300)
		return {"error": "%s answered HTTP %d: %s" % [url, response[1], detail]}
	if not (parsed is Dictionary and parsed.get("message") is Dictionary):
		return {"error": "%s answered without a message: %s" % [url, text.left(300)]}
	var content = parsed["message"].get("content")
	return {
		"reply": content if content is String else "",
		"prompt_tokens": int(parsed.get("prompt_eval_count", 0)),
		"cut_short": parsed.get("done_reason", "") == "length",
	}


## prompts.first_messages with the rulebook for Godot's measured origin.
static func first_messages(source: String) -> Array:
	var asked := PromptText.FIRST_USER_TEMPLATE.replace(PromptText.SOURCE_SLOT, source.strip_edges())
	return [{"role": "system", "content": PromptText.SYSTEM_PROMPT}, {"role": "user", "content": asked}]


## prompts.retry_messages: the first question, the model's last reply and the feedback on its port.
static func retry_messages(source: String, last_reply: String, feedback: String) -> Array:
	var messages := first_messages(source)
	messages.append({"role": "assistant", "content": last_reply})
	var retry := PromptText.RETRY_USER_TEMPLATE.replace(PromptText.FEEDBACK_SLOT, feedback)
	messages.append({"role": "user", "content": retry})
	return messages


## prompts.extract_port: the first fenced block after any <think> block, the rest of a reply cut off inside a block,
## or the whole reply when it has no fence.
static func extract_port(reply: String) -> String:
	var text := RegEx.create_from_string(THINK).sub(reply, "", true)
	var found := RegEx.create_from_string(FENCE).search(text)
	if found == null:
		found = RegEx.create_from_string(OPEN_FENCE).search(text)
	var port_text := found.get_string(1) if found != null else text
	return port_text.strip_edges() + "\n"


## Whether Godot compiles the port as the harness compiles it, and the harness's feedback when it does not.
static func check_port(port_text: String) -> Dictionary:
	var harness := harness_code(port_text)
	if harness.has("message"):
		return {"compiled": false, "feedback": compile_feedback(port_text, [harness])}
	var verdict := compile_check(harness["code"])
	if verdict["compiled"]:
		return {"compiled": true, "feedback": ""}
	return {"compiled": false, "feedback": compile_feedback(port_text, verdict["errors"])}


## contract.rewrite_time: the text the harness compiles, with TIME read from TIME_UNIFORM, declared on the
## shader_type line so Godot's line numbers stay the model's. Returns {"code"}, or {"line", "message"} for a port that
## breaks the port contract; a malformed shader_type statement goes to Godot unchanged, since its error is clearer.
static func harness_code(port_text: String) -> Dictionary:
	var code := strip_comments(port_text)
	var reserved := RegEx.create_from_string("\\b%s\\b" % TIME_UNIFORM).search(code)
	if reserved != null:
		return {"line": _line_of(code, reserved.get_start()), "message": "'%s' is a reserved name" % TIME_UNIFORM}
	var head := RegEx.create_from_string("shader_type\\s+([A-Za-z_]+)\\s*;").search(code)
	if head == null:
		if RegEx.create_from_string("\\bshader_type\\b").search(code) != null:
			return {"code": port_text}
		var missing := "the port has no shader_type statement; start with 'shader_type %s;'" % REQUIRED_SHADER_TYPE
		return {"line": 1, "message": missing}
	if head.get_string(1) != REQUIRED_SHADER_TYPE:
		return {"line": _line_of(code, head.get_start()), "message": "shader_type must be %s" % REQUIRED_SHADER_TYPE}
	var declaration := " uniform float %s;" % TIME_UNIFORM
	var declared := port_text.substr(0, head.get_end()) + declaration + port_text.substr(head.get_end())
	return {"code": _replace_time(declared)}


## Godot's verdict on code from harness_code: compiled when the shader lists TIME_UNIFORM and logged no shader error,
## and each logged error's line and message. Scripts see shader errors only through a Logger; the harness reads the
## same errors from Godot's output.
static func compile_check(code: String) -> Dictionary:
	var shader_errors := ShaderErrors.new(TIME_UNIFORM)
	OS.add_logger(shader_errors)
	var shader := Shader.new()
	shader.code = code
	var uniforms := shader.get_shader_uniform_list()
	OS.remove_logger(shader_errors)
	var listed := uniforms.any(func(uniform: Dictionary) -> bool: return uniform["name"] == TIME_UNIFORM)
	return {"compiled": listed and shader_errors.found.is_empty(), "errors": shader_errors.found}


## feedback.format_feedback for a port that did not compile: each error's line and message, then the model's own
## line, or "compile: the port did not compile" when Godot gave no error.
static func compile_feedback(port_text: String, errors: Array) -> String:
	var lines := port_text.split("\n")
	var out := PackedStringArray()
	for error in errors:
		var line := int(error["line"])
		var where := ("line %d" % line) if line > 0 else "unknown line"
		out.append("compile: error at %s: %s" % [where, error["message"]])
		if line > 0 and line <= lines.size():
			var source_line := lines[line - 1].strip_edges()
			if not source_line.is_empty():
				out.append("  > " + source_line)
	return "\n".join(out) if not out.is_empty() else "compile: the port did not compile"


## glsl_text.strip_comments: every comment character but line breaks becomes a space, so offsets and lines hold.
static func strip_comments(src: String) -> String:
	var stripped := src
	for found in RegEx.create_from_string("(?s)" + COMMENT).search_all(src):
		var blank := ""
		for character in found.get_string():
			blank += character if (character == "\n" or character == "\r") else " "
		stripped = stripped.substr(0, found.get_start()) + blank + stripped.substr(found.get_end())
	return stripped


# glsl_text.replace_identifiers for TIME: comments and numbers match first, so TIME in a comment and the e5 of 1e5
# are never taken for identifiers.
static func _replace_time(code: String) -> String:
	var tokens := RegEx.create_from_string("(?s)%s|%s|[A-Za-z_]\\w*" % [COMMENT, NUMBER])
	var replaced := ""
	var copied_to := 0
	for found in tokens.search_all(code):
		if found.get_string() == "TIME":
			replaced += code.substr(copied_to, found.get_start() - copied_to) + TIME_UNIFORM
			copied_to = found.get_end()
	return replaced + code.substr(copied_to)


static func _line_of(text: String, offset: int) -> int:
	return text.substr(0, offset).count("\n") + 1


class ShaderErrors extends Logger:
	var found: Array[Dictionary] = []
	var _lock := Mutex.new()
	var _harness_uniform: RegEx

	func _init(harness_uniform: String) -> void:
		_harness_uniform = RegEx.create_from_string("\\b%s\\b" % harness_uniform)

	# Godot can log from its render thread, so appends take the lock. The model wrote TIME, so the harness
	# uniform's name never reaches the feedback.
	func _log_error(_function: String, _file: String, line: int, code: String, _rationale: String, _editor_notify: bool, error_type: int, _script_backtraces: Array[ScriptBacktrace]) -> void:
		if error_type != ERROR_TYPE_SHADER:
			return
		_lock.lock()
		found.append({"line": maxi(line, 0), "message": _harness_uniform.sub(code.strip_edges(), "TIME", true)})
		_lock.unlock()
