"""AgentOps Toolkit: test, observe and improve AI agents before they fail in production."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("agentops-toolkit")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0+local"
