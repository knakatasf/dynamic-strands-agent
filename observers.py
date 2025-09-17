# observers.py
from __future__ import annotations
from typing import Callable, Dict, Any, Optional, Set
import json
from tracing import log_event

def make_agent_callback(agent_name: str, *, verbose_stream: bool = False) -> Callable[..., None]:
    """
    Per-agent callback. If verbose_stream=False, we suppress per-token model.data
    (keeps logs small) and only log the final result.
    """
    # optional tiny buffer if you want a single preview even when verbose
    preview_buf: list[str] = []
    max_preview = 400

    def handler(**kwargs):
        if "data" in kwargs:
            if not verbose_stream:
                # Collect but don't spam logs
                if len("".join(preview_buf)) < max_preview:
                    preview_buf.append(str(kwargs["data"]))
            else:
                log_event("model.data", agent=agent_name, chunk=str(kwargs["data"]))
            return

        if "current_tool_use" in kwargs:
            # Sub-agents rarely select other tools, but handle just in case
            info: Dict[str, Any] = kwargs["current_tool_use"] or {}
            name = info.get("name")
            if name:
                log_event("tool.use", agent=agent_name, tool=name, toolUseId=info.get("toolUseId"))
            return

        if kwargs.get("start"):
            log_event("cycle.start", agent=agent_name)
            return
        if kwargs.get("force_stop"):
            log_event("cycle.force_stop", agent=agent_name, reason=kwargs.get("force_stop_reason"))
            return

        if "result" in kwargs:
            # Emit one compact result line with a preview
            preview = "".join(preview_buf)[:max_preview] if preview_buf else str(kwargs["result"])[:max_preview]
            log_event("agent.result", agent=agent_name, summary=preview)
            return

        if kwargs.get("reasoning"):
            text = str(kwargs.get("reasoningText", ""))[:max_preview]
            log_event("model.reasoning", agent=agent_name, text=text)
    return handler


def make_orchestrator_callback(
    router_name: str,
    tool_to_agent: Dict[str, str],
) -> Callable[..., None]:
    """
    Coalesces tool selection + input streaming:
      - logs router.tool_selected once per toolUseId
      - buffers incremental JSON 'input' and logs router.tool_input.final once parseable
    """
    seen_selected: Set[str] = set()
    input_buffers: Dict[str, str] = {}
    input_logged: Set[str] = set()

    def handler(**kwargs):
        if "current_tool_use" in kwargs:
            info: Dict[str, Any] = kwargs["current_tool_use"] or {}
            tool_name: Optional[str] = info.get("name")
            tuid: Optional[str] = info.get("toolUseId")

            # 1) Log selection exactly once
            if tool_name and tuid and tuid not in seen_selected:
                routed_to = tool_to_agent.get(tool_name, "<unknown>")
                log_event("router.tool_selected",
                          agent=router_name, tool=tool_name, routed_to=routed_to, toolUseId=tuid)
                seen_selected.add(tuid)

            # 2) Coalesce input deltas; only log once we can parse JSON
            if tuid is not None and "input" in info and tuid not in input_logged:
                incoming = info["input"]
                if isinstance(incoming, dict):
                    # Already structured -> log once and mark done
                    log_event("router.tool_input.final",
                              agent=router_name, tool=tool_name, toolUseId=tuid, input=incoming)
                    input_logged.add(tuid)
                elif isinstance(incoming, str):
                    # Append and try to parse
                    buf = input_buffers.get(tuid, "") + incoming
                    input_buffers[tuid] = buf
                    try:
                        parsed = json.loads(buf)
                        log_event("router.tool_input.final",
                                  agent=router_name, tool=tool_name, toolUseId=tuid, input=parsed)
                        input_logged.add(tuid)
                        # free buffer
                        input_buffers.pop(tuid, None)
                    except Exception:
                        # not valid JSON yet → keep buffering, no log
                        pass
            return

        # Reuse generic agent logging for other events (sparse)
        return make_agent_callback(router_name, verbose_stream=False)(**kwargs)
    return handler
