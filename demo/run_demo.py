"""Run the end-to-end demo: `uv run python demo/run_demo.py` (same as `uv run agentops-toolkit demo`)."""

import sys

from agentops_toolkit.cli import main

if __name__ == "__main__":
    sys.exit(main(["demo", *sys.argv[1:]]))
