"""Graph construction for the Doubao ReAct agent.

Stage 4 — Human-in-the-Loop:
  Before executing any tool, human_approval node calls interrupt() to pause
  the graph and surface the pending tool calls to the caller. Execution resumes
  only after the caller responds via Command(resume=...).

  "approve"      → tools execute normally
  anything else  → tool calls are cancelled, graph ends gracefully

Graph shape:
    __start__
        └─► detect_intent
                ├─(chat)────► call_model ──┬─(has tool_calls)─► human_approval
                │                          │                       ├─(approve)──► tools ──┐
                │                          │                       └─(reject)──► update_memory
                │                          └─(done)──► update_memory ──► __end__
                │                                   ◄─────────────────────────────────────┘
                ├─(empty)──► handle_empty ──► __end__
                └─(quit)──► end_conversation ──► __end__
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from agent.utils.nodes import (
    call_model,
    detect_intent,
    end_conversation,
    handle_empty,
    human_approval,
    route_by_intent,
    tool_node,
    update_memory,
)
from agent.utils.state import Context, State

graph = (
    StateGraph(State, context_schema=Context)
    .add_node("detect_intent", detect_intent)
    .add_node("call_model", call_model)
    .add_node("handle_empty", handle_empty)
    .add_node("end_conversation", end_conversation)
    .add_node("tools", tool_node)
    .add_node("human_approval", human_approval)
    .add_node("update_memory", update_memory)
    .add_edge(START, "detect_intent")
    .add_conditional_edges("detect_intent", route_by_intent)
    # Intercept before tools: route to human_approval for approval first
    .add_conditional_edges(
        "call_model",
        tools_condition,
        {"tools": "human_approval", END: "update_memory"},
    )
    # human_approval uses Command(goto=...) for dynamic routing — no static edge needed
    .add_edge("tools", "call_model")
    .add_edge("update_memory", END)
    .add_edge("handle_empty", END)
    .add_edge("end_conversation", END)
    .compile(name="Doubao Agent — Human-in-the-Loop")
)
