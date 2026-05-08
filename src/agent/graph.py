"""LangGraph multi-node graph with conditional routing and Doubao (ARK) model.

Learning goal: Conditional edges — how nodes communicate routing decisions via state,
and how add_conditional_edges wires a routing function to multiple possible next nodes.

Graph shape:
    __start__
        └─► detect_intent
                ├─(chat)──────► call_model ──► __end__
                ├─(empty)────► handle_empty ──► __end__
                └─(quit)─► end_conversation ──► __end__
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal

from dotenv import load_dotenv
from openai import AsyncOpenAI
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

load_dotenv()

_client = AsyncOpenAI(
    api_key=os.environ["ARK_API_KEY"],
    base_url=os.environ["ARK_BASE_URL"],
)
_model = os.environ["ARK_MODEL"]


class Context(TypedDict):
    """Context parameters for the agent."""

    system_prompt: str


@dataclass
class State:
    """Conversation state.

    intent acts as a routing signal: detect_intent writes it,
    route_by_intent reads it to decide the next node.
    """

    messages: List[Dict[str, str]] = field(default_factory=list)
    intent: Literal["chat", "empty", "quit"] = "chat"


_ROLE_MAP = {"human": "user", "ai": "assistant"}

_QUIT_PHRASES = {"/quit", "/exit", "/bye", "quit", "exit", "拜拜", "再见", "退出"}


def _normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [
        {**msg, "role": _ROLE_MAP.get(msg["role"], msg["role"])}
        for msg in messages
    ]


# ── Node 1: detect_intent ──────────────────────────────────────────────────
# Rule-based classification — no LLM call, just inspects state and returns
# a partial state update. LangGraph merges the returned dict into State.

def detect_intent(state: State) -> Dict[str, Any]:
    """Classify the latest user message and write routing signal to state."""
    if not state.messages:
        return {"intent": "empty"}

    content = state.messages[-1].get("content", "").strip()

    if not content:
        return {"intent": "empty"}

    if content.lower() in _QUIT_PHRASES:
        return {"intent": "quit"}

    return {"intent": "chat"}


# ── Routing function (NOT a node) ──────────────────────────────────────────
# add_conditional_edges calls this after detect_intent completes.
# It reads state and returns the name of the next node to execute.

def route_by_intent(
    state: State,
) -> Literal["call_model", "handle_empty", "end_conversation"]:
    """Map intent → next node name."""
    routes = {
        "chat": "call_model",
        "empty": "handle_empty",
        "quit": "end_conversation",
    }
    return routes[state.intent]


# ── Node 2: call_model ─────────────────────────────────────────────────────

async def call_model(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Call Doubao model and append assistant reply to messages."""
    system_prompt = (runtime.context or {}).get(
        "system_prompt", "You are a helpful assistant."
    )
    normalized = _normalize_messages(state.messages)
    response = await _client.chat.completions.create(
        model=_model,
        messages=[{"role": "system", "content": system_prompt}, *normalized],
    )
    reply = response.choices[0].message.content
    return {"messages": [*state.messages, {"role": "assistant", "content": reply}]}


# ── Node 3: handle_empty ──────────────────────────────────────────────────

def handle_empty(state: State) -> Dict[str, Any]:
    """Respond when user sends an empty message."""
    return {
        "messages": [
            *state.messages,
            {"role": "assistant", "content": "请输入您的问题或消息。"},
        ]
    }


# ── Node 4: end_conversation ──────────────────────────────────────────────

def end_conversation(state: State) -> Dict[str, Any]:
    """Respond with a farewell when user wants to quit."""
    return {
        "messages": [
            *state.messages,
            {"role": "assistant", "content": "再见！有需要随时来找我。"},
        ]
    }


# ── Graph assembly ────────────────────────────────────────────────────────
#
# Key API:
#   add_conditional_edges(source, routing_fn)
#     - After `source` node completes, calls routing_fn(state)
#     - Routes to whichever node name the function returns
#     - Possible targets are inferred from the Literal return type

graph = (
    StateGraph(State, context_schema=Context)
    .add_node(detect_intent)
    .add_node(call_model)
    .add_node(handle_empty)
    .add_node(end_conversation)
    .add_edge("__start__", "detect_intent")
    .add_conditional_edges("detect_intent", route_by_intent)
    .add_edge("call_model", "__end__")
    .add_edge("handle_empty", "__end__")
    .add_edge("end_conversation", "__end__")
    .compile(name="Doubao Agent — Conditional Routing")
)
