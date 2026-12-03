"""Shared locations for tests that moved under the vLLM tools tree.

Tests previously counted parent directories from the standalone demo
repository. Keep that arithmetic in one place so a later move does not change
every test again.
"""

from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parents[1]
VLLM_ROOT = TOOL_ROOT.parents[1]
WORKSPACE = VLLM_ROOT.parents[1]
