"""Specialized agent subgraphs for the multi-agent system.

Stage 5 — Each subgraph is a fully independent compiled StateGraph.
When added as a node in the parent graph, LangGraph maps the shared
`messages` field between parent State and subgraph MessagesState automatically.

math_agent:     handles calculations via the `calculate` tool
research_agent: handles weather and time queries
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.utils.tools import calculate, get_current_time, get_weather

load_dotenv()


def _make_llm(tools: list) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=os.environ["ARK_API_KEY"],
        base_url=os.environ["ARK_BASE_URL"],
        model=os.environ["ARK_MODEL"],
    ).bind_tools(tools)


# ── Math Agent ────────────────────────────────────────────────────────────

_math_tools = [calculate]
_math_llm = _make_llm(_math_tools)


async def _math_call_model(state: MessagesState) -> dict:
    """Call LLM with only the calculate tool available."""
    messages = [
        SystemMessage(content="你是一个数学计算助手，擅长精确计算。请使用 calculate 工具完成计算任务。"),
        *state["messages"],
    ]
    response = await _math_llm.ainvoke(messages)
    return {"messages": [response]}


math_agent = (
    StateGraph(MessagesState)
    .add_node("call_model", _math_call_model)
    .add_node("tools", ToolNode(_math_tools))
    .add_edge(START, "call_model")
    .add_conditional_edges("call_model", tools_condition)
    .add_edge("tools", "call_model")
    .compile(name="Math Agent")
)


# ── Research Agent ────────────────────────────────────────────────────────

_research_tools = [get_weather, get_current_time]
_research_llm = _make_llm(_research_tools)


async def _research_call_model(state: MessagesState) -> dict:
    """Call LLM with weather and time tools available."""
    messages = [
        SystemMessage(content="你是一个信息查询助手，可以查询天气和时间信息。"),
        *state["messages"],
    ]
    response = await _research_llm.ainvoke(messages)
    return {"messages": [response]}


research_agent = (
    StateGraph(MessagesState)
    .add_node("call_model", _research_call_model)
    .add_node("tools", ToolNode(_research_tools))
    .add_edge(START, "call_model")
    .add_conditional_edges("call_model", tools_condition)
    .add_edge("tools", "call_model")
    .compile(name="Research Agent")
)
