from __future__ import annotations
from typing import Any, Dict, List, Callable
from functools import lru_cache
import os
import yaml
import dotenv
import time, uuid

from strands import Agent, tool
from strands.models import BedrockModel
from strands.models.anthropic import AnthropicModel
from strands.models.openai import OpenAIModel

from strands_tools import retrieve, http_request

from observers import make_agent_callback, make_orchestrator_callback
from tracing import log_event, new_trace_id, get_trace_id


# ---- Built-in helper tools available to sub-agents
# These should be callables the agent can invoke as tools.
from strands_tools import retrieve, http_request

BUILTIN_TOOL_REGISTRY: Dict[str, Callable] = {
    "retrieve": retrieve,
    "http_request": http_request,
}


def build_model(cfg: Dict[str, Any]):
    provider = (cfg.get("provider") or "openai").lower()
    params = {
        "temperature": cfg.get("temperature", 0.2),
        "max_tokens": cfg.get("max_tokens", 1000),
    }

    dotenv.load_dotenv()

    if provider == "openai":
        return OpenAIModel(
            client_args={
                "api_key": os.getenv("OPENAI_API_KEY"),
            },
            model_id=cfg["model_id"],
            params=params,
        )
    if provider == "anthropic":
        return AnthropicModel(
            client_args={
                "api_key": os.getenv("ANTHROPIC_API_KEY"),
            },
            model=cfg["model_id"],
            params=params,
        )
    if provider == "bedrock":
        return BedrockModel(
            client_args={
                "api_key": os.getenv("AWS_BEDROCK_API_KEY"),
            },
            model_id=cfg["model_id"],
            params=params,
        )
    raise ValueError(f"Unknown provider: {provider}")


def make_agent_tool(agent: Agent, tool_name: str, description: str | None = None):
    @lru_cache(maxsize=128)
    def _cached_call(query: str) -> str:
        return str(agent(query))

    def _call(query: str) -> str:
        # Log at tool boundary for extra visibility (optional; not a callback)
        log_event("tool.exec.start", tool=tool_name, sub_agent=agent.name, input_preview=query[:300])
        t0 = time.perf_counter()
        try:
            return _cached_call(query)
        finally:
            log_event("tool.exec.end", tool=tool_name, sub_agent=agent.name,
                      duration_ms=(time.perf_counter() - t0) * 1000)

    _call.__name__ = tool_name
    if description:
        _call.__doc__ = description
    return tool(_call)


def build_team_from_yaml(path: str):
    import yaml, time, uuid
    from observers import make_agent_callback, make_orchestrator_callback
    from tracing import log_event, new_trace_id

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    team = cfg["team"]
    default_model_cfg = team.get("default_model")
    if not default_model_cfg:
        raise ValueError("team.default_model is required or set per agent/orchestrator")

    default_model = build_model(default_model_cfg)

    agents: Dict[str, Agent] = {}
    dynamic_tools: Dict[str, Callable] = {}
    tool_to_agent: Dict[str, str] = {}

    # ---- Build sub-agents
    for agent_cfg in team.get("agents", []):
        a_id = agent_cfg["id"]
        a_model = build_model(agent_cfg["model"]) if agent_cfg.get("model") else default_model

        # Resolve builtin helper tools
        tool_names = agent_cfg.get("builtin_tools", [])
        tools = [BUILTIN_TOOL_REGISTRY[name] for name in tool_names]

        # Per-agent callback
        sub_handler = make_agent_callback(a_id, verbose_stream=False)

        agent = Agent(
            name=a_id,
            model=a_model,
            system_prompt=agent_cfg.get("system_prompt", ""),
            tools=tools,
            callback_handler=sub_handler,
        )
        agents[a_id] = agent

        # Optionally expose sub-agent as callable tool
        expose = agent_cfg.get("expose_as_tool")
        if expose:
            tname = expose.get("name", f"call_{a_id}")
            tdesc = expose.get("description")
            dynamic_tools[tname] = make_agent_tool(agent, tool_name=tname, description=tdesc)
            tool_to_agent[tname] = a_id

    # ---- Build orchestrator
    orch_cfg = team.get("orchestrator") or {}
    orch_model = build_model(orch_cfg["model"]) if orch_cfg.get("model") else default_model

    orch_tool_names = orch_cfg.get("tools", [])
    missing = [n for n in orch_tool_names if n not in dynamic_tools]
    if missing:
        raise ValueError(f"Orchestrator references unknown tools: {missing}. Did you set expose_as_tool?")

    orch_tools = [dynamic_tools[name] for name in orch_tool_names]
    orch_name = orch_cfg.get("id", "router")

    orch_handler = make_orchestrator_callback(orch_name, tool_to_agent)

    orchestrator = Agent(
        name=orch_name,
        model=orch_model,
        system_prompt=orch_cfg.get("system_prompt", ""),
        tools=orch_tools,
        callback_handler=orch_handler,
    )

    # ---- Wrap orchestrator to create a new trace per user turn
    def traced_orchestrator(user_input: str):
        new_trace_id()  # start a fresh trace for this top-level call
        log_event("orchestrator.start", agent=orch_name, input_preview=user_input[:300])
        t0 = time.perf_counter()
        try:
            out = orchestrator(user_input)
            return out
        finally:
            log_event("orchestrator.end", agent=orch_name,
                      duration_ms=(time.perf_counter() - t0) * 1000)

    return traced_orchestrator, agents, dynamic_tools
