"""Thin framework integrations (Layer 2C): MCP, LangGraph, OpenAI Agents SDK."""

from spancall.integrations.langgraph import SpanCallChatModel, make_prefetch_node
from spancall.integrations.mcp import MCPToolAdapter, SpanCallMCPProxy
from spancall.integrations.openai_agents import create_spancall_openai_client

__all__ = [
    "MCPToolAdapter",
    "SpanCallMCPProxy",
    "make_prefetch_node",
    "SpanCallChatModel",
    "create_spancall_openai_client",
]
