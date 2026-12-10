"""Render-and-compare harness for porting Shadertoy GLSL to Godot 4 canvas_item shaders."""

from pathlib import Path

PROJECT_DIR = Path(__file__).parents[2]

# Part of every reference-frame cache key, with the Mesa build; bump it when the reference renderer or the render spec
# changes. The pass rule never touches cached frames, so a threshold change needs no bump.
HARNESS_VERSION = "1"
