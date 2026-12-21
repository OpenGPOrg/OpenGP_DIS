"""Format-agnostic prompt dataset loader for unbiased LLM benchmarking.

Supports ShareGPT JSON, OpenAI/HF messages JSON/JSONL, Alpaca/instruction
JSON/JSONL, and plain-text line-delimited files. Deterministically samples
and length-filters prompts once per benchmark run so every backend receives
the exact same prompt sequence in the exact same order.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def _extract_prompt_from_record(rec: Any, fmt: str) -> tuple[str | None, str]:
    """Extract a single user prompt string from a parsed JSON record."""
    if isinstance(rec, str):
        return rec, "txt"
    if not isinstance(rec, dict):
        return None, "unknown"

    # 1. ShareGPT format: {"conversations": [{"from": "human", "value": "..."}, ...]}
    if fmt in ("auto", "sharegpt") and isinstance(rec.get("conversations"), list):
        for turn in rec["conversations"]:
            if not isinstance(turn, dict):
                continue
            sender = str(turn.get("from", turn.get("role", ""))).strip().lower()
            if sender in ("human", "user"):
                val = turn.get("value", turn.get("content"))
                if isinstance(val, str) and val.strip():
                    return val, "sharegpt"
        return None, "sharegpt"

    # 2. OpenAI / HuggingFace chat messages: {"messages": [{"role": "user", "content": "..."}]}
    if fmt in ("auto", "messages") and isinstance(rec.get("messages"), list):
        for msg in rec["messages"]:
            if not isinstance(msg, dict):
                continue
            if str(msg.get("role", "")).strip().lower() == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content, "messages"
        return None, "messages"

    # 3. Alpaca / generic instruction / prompt records
    if fmt in ("auto", "alpaca"):
        if isinstance(rec.get("instruction"), str) and rec["instruction"].strip():
            inst = rec["instruction"].strip()
            inp = rec.get("input")
            if isinstance(inp, str) and inp.strip():
                return f"{inst}\n\n{inp.strip()}", "alpaca"
            return inst, "alpaca"
        for key in ("prompt", "question", "query", "input", "text"):
            val = rec.get(key)
            if isinstance(val, str) and val.strip():
                return val, "alpaca"

    return None, "unknown"


def _sanitize_prompt(text: str) -> str:
    # Remove NUL bytes and strip surrounding whitespace so CLI argv never breaks
    return text.replace("\x00", "").strip()


def load_dataset_prompts(
    dataset_path: Path,
    count: int,
    *,
    seed: int = 42,
    min_chars: int = 64,
    max_chars: int = 2400,
    fmt: str = "auto",
) -> tuple[list[str], dict[str, Any]]:
    """Load, filter, and deterministically sample `count` prompts from a dataset file."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    if count <= 0:
        raise ValueError("count must be >= 1")

    suffix = dataset_path.suffix.lower()
    raw_records: list[Any] = []
    detected_fmt = fmt

    if fmt == "txt" or suffix == ".txt":
        with dataset_path.open("r", encoding="utf-8", errors="replace") as fh:
            raw_records = [line.strip() for line in fh if line.strip()]
        detected_fmt = "txt"
    elif suffix == ".jsonl":
        with dataset_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw_records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    else:
        with dataset_path.open("r", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            raw_records = data
        elif isinstance(data, dict):
            # Support wrapper dicts like {"data": [...]} or {"rows": [...]}
            for key in ("data", "rows", "items", "examples", "conversations"):
                if isinstance(data.get(key), list):
                    raw_records = data[key]
                    break

    filtered: list[str] = []
    seen_formats: dict[str, int] = {}
    for rec in raw_records:
        text, rec_fmt = _extract_prompt_from_record(rec, fmt)
        if text is None:
            continue
        cleaned = _sanitize_prompt(text)
        n_chars = len(cleaned)
        if n_chars < min_chars:
            continue
        if max_chars > 0 and n_chars > max_chars:
            continue
        filtered.append(cleaned)
        seen_formats[rec_fmt] = seen_formats.get(rec_fmt, 0) + 1

    if not filtered:
        raise ValueError(
            f"No usable prompts found in {dataset_path} "
            f"(raw_records={len(raw_records)}, format={fmt}, min_chars={min_chars}, max_chars={max_chars})"
        )

    if detected_fmt == "auto" and seen_formats:
        detected_fmt = max(seen_formats.items(), key=lambda kv: kv[1])[0]

    rng = random.Random(seed)
    rng.shuffle(filtered)

    if len(filtered) >= count:
        selected = filtered[:count]
    else:
        selected = [filtered[i % len(filtered)] for i in range(count)]

    lengths = [len(p) for p in selected]
    stats: dict[str, Any] = {
        "path": str(dataset_path),
        "format": detected_fmt,
        "seed": seed,
        "raw_records": len(raw_records),
        "filtered_pool": len(filtered),
        "selected": len(selected),
        "min_chars_filter": min_chars,
        "max_chars_filter": max_chars,
        "avg_prompt_chars": round(sum(lengths) / len(lengths), 1),
        "min_prompt_chars": min(lengths),
        "max_prompt_chars": max(lengths),
    }
    return selected, stats
