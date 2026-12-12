#!/usr/bin/env python3
"""
Reusable multi-backend LLM inference benchmark entrypoint for OpenGP.

Delegates to the modular `bench` package in `scripts/bench/` supporting:
  - opengp        (Inference-System/build/opengp_infer)
  - llama_cpp     (others/llama_cpp/build/bin/llama-completion)
  - ik_llama_cpp  (others/ik_llama_cpp/build/bin/llama-cli)
  - mesh_llm      (others/mesh-llm/target/release/mesh-llm)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure `scripts/` is on sys.path regardless of invocation working directory
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from bench.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
