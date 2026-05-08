"""Node functions and routing functions for the agent graph."""

from __future__ import annotations

import os
from typing import Any, Dict, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from agent.utils.state import Context, State
from agent.utils.tools import tools

load_dotenv()

# ── LLM client ────────────────────────────────────────────────────────────
# bind_tools attaches the tool schemas to every request so the model can
# decide to call them. The actual execution happens in tool_node.

_llm = ChatOpenAI(
    api_key=os.environ["ARK_API_KEY"],
    base_url=os.environ["ARK_BASE_URL"],
    model=os.environ["ARK_MODEL"],
).bind_tools(tools)

# ── Prebuilt tool executor ─────────────────────────────────────────────────
# ToolNode reads AIMessage.tool_calls from state, executes each tool,
# and appends ToolMessage results back to state.messages.

tool_node = ToolNode(tools)

_QUIT_PHRASES = {"/quit", "/exit", "/bye", "quit", "exit", "拜拜", "再见", "退出"}


# ── Nodes ─────────────────────────────────────────────────────────────────

def detect_intent(state: State) -> Dict[str, Any]:
    """Classify the latest user message and write routing signal to state."""
    if not state.messages:
        return {"intent": "empty"}

    last = state.messages[-1]
    if not isinstance(last, HumanMessage):
        return {"intent": "chat"}

    content = last.content.strip() if isinstance(last.content, str) else ""

    if not content:
        return {"intent": "empty"}

    if content.lower() in _QUIT_PHRASES:
        return {"intent": "quit"}

    return {"intent": "chat"}


async def call_model(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Call the LLM and append its reply (including any tool calls) to messages.

    With add_messages reducer, returning {"messages": [response]} APPENDS
    the new message rather than replacing the list.
    """
    system_prompt = (runtime.context or {}).get(
        "system_prompt", "You are a helpful assistant."
    )
    messages = [SystemMessage(content=system_prompt), *state.messages]
    response = await _llm.ainvoke(messages)
    return {"messages": [response]}


def handle_empty(state: State) -> Dict[str, Any]:
    """Respond when user sends an empty message."""
    return {"messages": [AIMessage(content="请输入您的问题或消息。")]}


def end_conversation(state: State) -> Dict[str, Any]:
    """Respond with a farewell when user wants to quit."""
    return {"messages": [AIMessage(content="再见！有需要随时来找我。")]}


# ── Routing functions (not nodes) ─────────────────────────────────────────

def route_by_intent(
    state: State,
) -> Literal["call_model", "handle_empty", "end_conversation"]:
    """Map intent → next node name."""
    return {"chat": "call_model", "empty": "handle_empty", "quit": "end_conversation"}[
        state.intent
    ]
