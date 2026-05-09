"""State and context schema for the agent graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, List, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class Context(TypedDict):
    """Runtime context injected per request."""

    system_prompt: str
    user_id: str  # namespace key for the cross-thread store


@dataclass
class State:
    """Conversation state.

    messages uses the add_messages reducer: returned messages are APPENDED,
    not replaced. This is the standard LangGraph pattern for chat history.

    intent is a routing signal written by detect_intent, read by route_by_intent.
    """

    messages: Annotated[List[BaseMessage], add_messages] = field(default_factory=list)
    intent: Literal["chat", "empty", "quit"] = "chat"
