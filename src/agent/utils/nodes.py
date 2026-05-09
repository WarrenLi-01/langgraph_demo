"""Node functions and routing functions for the agent graph."""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Command, interrupt

from agent.utils.state import Context, State
from agent.utils.tools import tools

load_dotenv()

# ── LLM + tool executor ───────────────────────────────────────────────────

_llm = ChatOpenAI(
    api_key=os.environ["ARK_API_KEY"],
    base_url=os.environ["ARK_BASE_URL"],
    model=os.environ["ARK_MODEL"],
).bind_tools(tools)

tool_node = ToolNode(tools)

_QUIT_PHRASES = {"/quit", "/exit", "/bye", "quit", "exit", "拜拜", "再见", "退出"}

# Store namespace prefix — items are stored under ("memories", user_id)
# Each item value shape: {"text": str}
_NS = "memories"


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


async def call_model(
    state: State, runtime: Runtime[Context], store: BaseStore
) -> Dict[str, Any]:
    """Call the LLM, injecting long-term memories from the store into the system prompt.

    Stage 3 — Reading from store:
      store.search(namespace) returns all items saved under that namespace.
      Items are keyed by user_id so memories are isolated per user but shared
      across all thread_ids belonging to that user.
    """
    context = runtime.context or {}
    system_prompt = context.get("system_prompt", "You are a helpful assistant.")
    user_id = context.get("user_id", "default")

    # Load cross-thread memories and prepend to system prompt
    memories = await store.asearch((_NS, user_id))
    if memories:
        facts = "\n".join(f"- {item.value['text']}" for item in memories)
        system_prompt = f"{system_prompt}\n\n关于用户的已知信息:\n{facts}"

    messages = [SystemMessage(content=system_prompt), *state.messages]
    response = await _llm.ainvoke(messages)
    return {"messages": [response]}


def human_approval(state: State) -> Command:
    """Pause execution and ask a human to approve or reject pending tool calls.

    Stage 4 — Human-in-the-Loop:
      interrupt(value) suspends the graph and surfaces `value` to the caller.
      The graph stays paused (checkpoint saved) until the caller resumes it
      via Command(resume=...) — either through the REST API or graph.ainvoke().

      Caller sends "approve" → execution continues to tools.
      Anything else        → tool calls are cancelled, graph ends gracefully.
    """
    last = state.messages[-1]
    tool_calls_info = [
        {"name": tc["name"], "args": tc["args"]} for tc in last.tool_calls
    ]

    # Pause here — caller receives this dict and decides what to do
    decision = interrupt({
        "message": "模型想要调用以下工具，是否允许？",
        "tool_calls": tool_calls_info,
    })

    if decision == "approve":
        return Command(goto="tools")

    # Rejected: add cancellation message and skip tool execution
    reason = decision if isinstance(decision, str) and decision != "reject" else ""
    cancel_msg = f"好的，已取消工具调用。{reason}".strip()
    return Command(
        goto="update_memory",
        update={"messages": [AIMessage(content=cancel_msg)]},
    )


async def update_memory(
    state: State, runtime: Runtime[Context], store: BaseStore
) -> Dict[str, Any]:
    """Persist key facts from the latest exchange to the cross-thread store.

    Stage 3 — Writing to store:
      store.put(namespace, key, value) saves one item.
      namespace = (_NS, user_id) isolates data per user across all threads.
      key must be unique; we use a short UUID so memories accumulate.

    Simple heuristic: save the message if it contains a self-introduction
    keyword. In production this would use an LLM to extract structured facts.
    """
    context = runtime.context or {}
    user_id = context.get("user_id", "default")

    last_human = next(
        (m for m in reversed(state.messages) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {}

    content = last_human.content if isinstance(last_human.content, str) else ""
    triggers = ["我叫", "我是", "我喜欢", "我住在", "我的名字", "我来自"]

    if any(kw in content for kw in triggers):
        await store.aput(
            (_NS, user_id),
            key=uuid.uuid4().hex[:8],
            value={"text": content},
        )

    return {}


def handle_empty(state: State) -> Dict[str, Any]:
    """Respond when user sends an empty message."""
    return {"messages": [AIMessage(content="请输入您的问题或消息。")]}


def end_conversation(state: State) -> Dict[str, Any]:
    """Respond with a farewell when user wants to quit."""
    return {"messages": [AIMessage(content="再见！有需要随时来找我。")]}


# ── Supervisor ────────────────────────────────────────────────────────────

_MATH_KEYWORDS = {"计算", "算一下", "等于", "乘", "除", "加", "减", "平方", "+", "-", "*", "/"}
_RESEARCH_KEYWORDS = {"天气", "气温", "时间", "几点", "日期", "今天", "现在", "查询"}


def supervisor(state: State) -> Command:
    """Route to a specialised subgraph or fall back to the general LLM."""
    last = state.messages[-1]
    content = last.content if isinstance(last.content, str) else ""

    if any(kw in content for kw in _MATH_KEYWORDS):
        return Command(goto="math_agent")
    if any(kw in content for kw in _RESEARCH_KEYWORDS):
        return Command(goto="research_agent")
    return Command(goto="call_model")


# ── Routing functions ─────────────────────────────────────────────────────

def route_by_intent(
    state: State,
) -> Literal["supervisor", "handle_empty", "end_conversation"]:
    """Map intent → next node name."""
    return {"chat": "supervisor", "empty": "handle_empty", "quit": "end_conversation"}[
        state.intent
    ]
