#!/usr/bin/env python3
"""
Reusable multi-backend LLM inference benchmark entrypoint for OpenGP.

The default HTTP measurement compares single-request latency across local
OpenGP, llama.cpp, ik_llama.cpp and mesh-llm servers. Use --measurement native
for diagnostic engine counters from the CLI and mesh server adapters.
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
