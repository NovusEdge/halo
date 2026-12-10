"""Run in the Halo image: tokenize every SFT row as Halo's SFT script does and check what trains. The model, marker,
max_length, fields and tokenizer overrides (eos_token, pad_token, chat_template) come from the run's SFT YAML.

Prints one JSON object: token lengths, the ids over max_length, the ids the chat template refused, the ids whose last
trained span is not the row's last assistant turn, and the ids whose served prompt is not a prefix of the training
render (a train and serve mismatch).
"""

import argparse
import json
import random

import yaml
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer

from halo.data.completion_spans import PADDED_SPAN_POLICY, resolve_completion_spans, resolve_span_bounds
from halo.data.conversation import resolve_json_value
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_setup import load_chat_template, record_special_token_id


def expected_text(message: dict) -> str:
    """Text the last trained span must hold: the reply's start, or the first call's function name."""
    if message.get("tool_calls"):
        return message["tool_calls"][0]["function"]["name"]
    return message["content"].strip()[:120]


def apply_tokenizer_overrides(tokenizer, settings: dict) -> None:
    """The YAML's eos_token, pad_token and chat_template as Halo's run setup applies them: the template only where it
    is forced or the checkpoint ships none."""
    if settings.get("eos_token") is not None:
        tokenizer.eos_token = settings["eos_token"]
    if settings.get("pad_token") is not None:
        tokenizer.pad_token = settings["pad_token"]
    template = load_chat_template(settings.get("chat_template"))
    if template is not None and (settings.get("force_chat_template") or tokenizer.chat_template is None):
        tokenizer.chat_template = template


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="the run's SFT YAML")
    parser.add_argument("--rows", required=True)
    parser.add_argument("--serve-kwargs", default="{}", help="chat-template kwargs the server renders prompts with")
    parser.add_argument("--sample", type=int, default=300)
    args = parser.parse_args()
    with open(args.config) as handle:
        settings = yaml.safe_load(handle)
    model, template = settings["model_name_or_path"], settings["assistant_message_template"]
    max_length = settings["max_length"]
    conversation_field, tools_field = settings["conversation_field"], settings["tools_field"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    apply_tokenizer_overrides(tokenizer, settings)
    config = AutoConfig.from_pretrained(model)
    if settings.get("eos_token") is not None:
        # Halo writes the override's id onto the model config before it resolves the terminators.
        record_special_token_id(config, "eos_token_id", tokenizer.eos_token_id)
    eos = resolve_eos_token_ids(tokenizer, config, find_generation_config(model))
    marker = tokenize_response_template(template, tokenizer)
    bounds = resolve_span_bounds(tokenizer, template, eos)
    serve_kwargs = json.loads(args.serve_kwargs)
    rows = load_dataset("json", data_files=args.rows, split="train")
    sampled = set(random.Random(0).sample(range(len(rows)), min(args.sample, len(rows))))
    lengths, over, refused, span_mismatches, serve_mismatches = [], [], {}, [], []
    for index, row in enumerate(rows):
        try:
            ids = tokenize_training_row(
                row, tokenizer, eos, conversation_field=conversation_field, tools_field=tools_field
            )["input_ids"]
        except Exception as error:  # every refusal is reported by row id, so one bad row never hides the rest
            refused[row["id"]] = f"{type(error).__name__}: {error}"[:300]
            continue
        lengths.append(len(ids))
        if len(ids) > max_length:
            over.append(row["id"])
            continue
        if index not in sampled:
            continue
        messages = resolve_json_value(row[conversation_field])
        tools = resolve_json_value(row[tools_field]) if row[tools_field] is not None else None
        starts, ends = resolve_completion_spans(
            ids, marker, eos, train_on_last_assistant_only=True, span_bounds=bounds, **PADDED_SPAN_POLICY
        )
        span = tokenizer.decode(ids[starts[-1] : ends[-1] + 1]) if starts and ends[-1] >= 0 else ""
        if expected_text(messages[-1]) not in span:
            span_mismatches.append(row["id"])
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tools=tools, add_generation_prompt=True, tokenize=False, **serve_kwargs
        )
        if not tokenizer.apply_chat_template(messages, tools=tools, tokenize=False).startswith(prompt):
            serve_mismatches.append(row["id"])
    lengths.sort()
    print(
        json.dumps(
            {
                "rows": len(rows),
                "max_tokens": lengths[-1] if lengths else 0,
                "p99_tokens": lengths[int(0.99 * (len(lengths) - 1))] if lengths else 0,
                "over_max_length": over,
                "render_errors": refused,
                "span_checked": len(sampled),
                "span_mismatches": span_mismatches,
                "serve_prefix_mismatches": serve_mismatches,
            }
        )
    )


if __name__ == "__main__":
    main()
