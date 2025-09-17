# tracing.py
from __future__ import annotations
import json, time, uuid
from contextvars import ContextVar
from typing import Any, Optional

TRACE_ID: ContextVar[Optional[str]] = ContextVar("TRACE_ID", default=None)

def new_trace_id() -> str:
    tid = str(uuid.uuid4())
    TRACE_ID.set(tid)
    return tid

def get_trace_id() -> str:
    tid = TRACE_ID.get()
    return tid or new_trace_id()

def log_event(event: str, **fields: Any) -> None:
    rec = {"event": event, "ts": time.time(), "trace_id": get_trace_id(), **fields}
    print(json.dumps(rec, ensure_ascii=False))
