"""Graph construction for the Doubao ReAct agent.

Stage 3 — Memory & Persistence:
  - MemorySaver (checkpointer): thread-level persistence. Same thread_id
    resumes the conversation with full message history restored from checkpoint.
  - InMemoryStore: cross-thread storage. Facts saved under a user_id namespace
    are available in any thread for that user.
  - update_memory node: runs after every final call_model to persist key facts.

Graph shape:
    __start__
        └─► detect_intent
                ├─(chat)────► call_model ──┬─(has tool_calls)─► tools ──┐
                │                          └─(done)──► update_memory ──► __end__
                │                                   ◄──────────────────────┘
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
    update_memory,
)
from agent.utils.state import Context, State

# NOTE: checkpointer and store are intentionally NOT passed to compile().
# When running via `langgraph dev` or LangGraph Cloud, the platform injects
# its own checkpointer (Postgres) and store automatically. Nodes that declare
# `store: BaseStore` in their signature still receive the platform store.
# For local unit testing, pass a MemorySaver/InMemoryStore via the test config.

graph = (
    StateGraph(State, context_schema=Context)
    .add_node("detect_intent", detect_intent)
    .add_node("call_model", call_model)
    .add_node("handle_empty", handle_empty)
    .add_node("end_conversation", end_conversation)
    .add_node("tools", tool_node)
    .add_node("update_memory", update_memory)
    .add_edge("__start__", "detect_intent")
    .add_conditional_edges("detect_intent", route_by_intent)
    .add_conditional_edges(
        "call_model",
        tools_condition,
        {"tools": "tools", "__end__": "update_memory"},
    )
    .add_edge("tools", "call_model")
    .add_edge("update_memory", "__end__")
    .add_edge("handle_empty", "__end__")
    .add_edge("end_conversation", "__end__")
    .compile(name="Doubao Agent — Memory & Persistence")
)
