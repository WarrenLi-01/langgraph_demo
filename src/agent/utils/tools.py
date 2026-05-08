"""Tool definitions for the agent.

Each tool is a plain Python function decorated with @tool.
The decorator extracts the name, description, and JSON schema from the
function signature and docstring — no manual schema writing needed.
"""

from __future__ import annotations

import ast
import operator
from datetime import datetime

from langchain_core.tools import tool

# ── Safe math evaluator ───────────────────────────────────────────────────
# Uses AST parsing instead of eval() to prevent arbitrary code execution.

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.BinOp):
        op = _OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    raise ValueError(f"Unsupported expression type: {type(node).__name__}")


# ── Tools ─────────────────────────────────────────────────────────────────

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression.

    Supports +, -, *, /, ** operators and parentheses.
    Example: "2 + 3 * (4 - 1)"

    Args:
        expression: A mathematical expression string.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree.body)
        return str(int(result) if result == int(result) else result)
    except Exception as e:
        return f"计算错误: {e}"


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: The name of the city in Chinese or English.
    """
    mock: dict[str, str] = {
        "北京": "晴天，气温 28°C，湿度 45%，东南风 3 级",
        "上海": "多云，气温 24°C，湿度 70%，东风 2 级",
        "深圳": "小雨，气温 26°C，湿度 85%，南风 4 级",
        "广州": "阵雨，气温 27°C，湿度 80%，西南风 3 级",
    }
    return mock.get(city, f"{city}：晴天，气温 22°C，湿度 60%（模拟数据）")


tools = [calculate, get_current_time, get_weather]
