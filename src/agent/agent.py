"""Graph construction for the Doubao ReAct agent.

Stage 2 — Tool Calling: the model can now invoke tools. After call_model,
tools_condition checks whether the response contains tool_calls. If yes,
tool_node executes them and loops back to call_model. If no, the graph ends.

Graph shape:
    __start__
        └─► detect_intent
                ├─(chat)────► call_model ──┬─(has tool_calls)─► tools ─┐
                │                          └─(done)──────────► __end__  │
                │                                   ◄────────────────────┘
                ├─(empty)──► handle_empty ──► __end__
                └─(quit)──► end_conversation ──► __end__
"""

from __future__ import annotations

from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition

from agent.utils.nodes import (
    call_model,
    detect_intent,
    end_conversation,
    handle_empty,
    route_by_intent,
    tool_node,
)
from agent.utils.state import Context, State

graph = (
    StateGraph(State, context_schema=Context)
    .add_node("detect_intent", detect_intent)
    .add_node("call_model", call_model)
    .add_node("handle_empty", handle_empty)
    .add_node("end_conversation", end_conversation)
    .add_node("tools", tool_node)
    .add_edge("__start__", "detect_intent")
    .add_conditional_edges("detect_intent", route_by_intent)
    # tools_condition: returns "tools" if last message has tool_calls, else "__end__"
    .add_conditional_edges("call_model", tools_condition)
    .add_edge("tools", "call_model")
    .add_edge("handle_empty", "__end__")
    .add_edge("end_conversation", "__end__")
    .compile(name="Doubao Agent — Tool Calling")
)
