"""Graph construction for the Doubao ReAct agent.

Stage 5 — Multi-Agent Collaboration:
  After detect_intent routes a "chat" message, a supervisor node inspects
  the content and dispatches to a specialised subgraph or falls back to the
  general call_model node.

  math_agent     — handles arithmetic via the `calculate` tool
  research_agent — handles weather / time queries
  call_model     — handles everything else (general chat)

Graph shape:
    __start__
        └─► detect_intent
                ├─(chat)────► supervisor
                │                 ├─(math)──────► math_agent ──► update_memory
                │                 ├─(research)──► research_agent ──► update_memory
                │                 └─(general)──► call_model ──┬─(has tool_calls)─► human_approval
                │                                             │                       ├─(approve)──► tools ──┐
                │                                             │                       └─(reject)──► update_memory
                │                                             └─(done)──► update_memory ──► __end__
                │                                                       ◄─────────────────────────────────────┘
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
    supervisor,
    tool_node,
    update_memory,
)
from agent.utils.state import Context, State
from agent.utils.subgraphs import math_agent, research_agent

graph = (
    StateGraph(State, context_schema=Context)
    .add_node("detect_intent", detect_intent)
    .add_node("supervisor", supervisor)
    .add_node("math_agent", math_agent)
    .add_node("research_agent", research_agent)
    .add_node("call_model", call_model)
    .add_node("handle_empty", handle_empty)
    .add_node("end_conversation", end_conversation)
    .add_node("tools", tool_node)
    .add_node("human_approval", human_approval)
    .add_node("update_memory", update_memory)
    .add_edge(START, "detect_intent")
    .add_conditional_edges("detect_intent", route_by_intent)
    # supervisor uses Command(goto=...) — no static edges needed from it
    .add_conditional_edges(
        "call_model",
        tools_condition,
        {"tools": "human_approval", END: "update_memory"},
    )
    # human_approval uses Command(goto=...) for dynamic routing
    .add_edge("tools", "call_model")
    .add_edge("math_agent", "update_memory")
    .add_edge("research_agent", "update_memory")
    .add_edge("update_memory", END)
    .add_edge("handle_empty", END)
    .add_edge("end_conversation", END)
    .compile(name="Doubao Agent — Multi-Agent")
)
