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

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.store.memory import InMemoryStore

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

# Thread-level persistence: every node output is checkpointed.
# Pass {"configurable": {"thread_id": "<id>"}} to resume a conversation.
_checkpointer = MemorySaver()

# Cross-thread storage: survives across different thread_ids for the same user.
# Namespaced by user_id so each user's memories are isolated.
_store = InMemoryStore()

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
    # Remap tools_condition: "__end__" → "update_memory" so facts are saved
    # before the graph terminates.
    .add_conditional_edges(
        "call_model",
        tools_condition,
        {"tools": "tools", "__end__": "update_memory"},
    )
    .add_edge("tools", "call_model")
    .add_edge("update_memory", "__end__")
    .add_edge("handle_empty", "__end__")
    .add_edge("end_conversation", "__end__")
    .compile(
        name="Doubao Agent — Memory & Persistence",
        checkpointer=_checkpointer,
        store=_store,
    )
)
