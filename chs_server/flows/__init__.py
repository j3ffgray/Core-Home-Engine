"""Flows: mini-apps that orchestrate CORE's services through their public REST/WebSocket APIs.

See ``base.py`` for what a flow is, ``manager.py`` for switches and runs, ``client.py`` for how flows reach
services, and ``api.py`` for the routes. Each flow is a package here (``animate_character/``).
"""

from .base import Flow, FlowRun, PlanError, RunContext, Step
from .client import CoreClient, CoreError, JobFailed
from .manager import FlowManager

__all__ = ["CoreClient", "CoreError", "Flow", "FlowManager", "FlowRun", "JobFailed", "PlanError", "RunContext", "Step"]
