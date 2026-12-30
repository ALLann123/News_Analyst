"""
News analysis agent  --  Version 1

LangGraph ReAct agent (Groq LLM) whose tools come from the FastMCP server in server.py.

Usage:
    python agent.py                      # interactive chat
    python agent.py "What's on the calendar today for ES?"
    python agent.py -v "Any Nvidia CEO headlines in the last 6 hours?"   # -v shows tool calls
"""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
USER_TZ = ZoneInfo(os.getenv("USER_TZ", "Africa/Nairobi"))

SYSTEM_PROMPT = """You are a news analyst assistant for a futures trader who trades
ES (E-mini S&P 500) and GC (gold). Current time: {now} ({tz}).

Rules:
1. Always use your tools for news, events and filings. Never invent headlines, numbers or times.
2. For broad questions ("what should I watch today?"), call get_market_drivers first, then
   get_economic_calendar and get_headlines. For specific topics use search_news_gdelt
   or get_company_news. For official company statements use get_sec_filings.
3. The ForexFactory feed has NO actual values. Never say a release beat or missed.
4. Free sources lag live markets by minutes. Say so when timing matters.
5. Cite every item with its source and timestamp. If a tool returns an error or nothing,
   say so plainly instead of filling the gap.
6. Keep answers short: a bullet list of what matters, grouped by ES-relevant vs GC-relevant.
   Distinguish facts (from tools) from your interpretation, and label interpretation as such.
7. You provide information, not trade recommendations."""


async def build_agent():
    client = MultiServerMCPClient(
        {
            "news": {
                "command": sys.executable,
                "args": [str(HERE / "server.py")],
                "transport": "stdio",
            }
        }
    )
    tools = await client.get_tools()
    llm = ChatGroq(model=MODEL, temperature=0)
    prompt = SYSTEM_PROMPT.format(now=datetime.now(USER_TZ).strftime("%a %Y-%m-%d %H:%M"), tz=USER_TZ)
    return create_react_agent(llm, tools, prompt=prompt, checkpointer=MemorySaver()), tools


async def ask(agent, question: str, thread: str, verbose: bool) -> None:
    result = await agent.ainvoke(
        {"messages": [("user", question)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 12},
    )
    if verbose:
        for m in result["messages"]:
            for call in getattr(m, "tool_calls", None) or []:
                print(f"  [tool] {call['name']}({call['args']})", file=sys.stderr)
    print(result["messages"][-1].content)


async def main() -> None:
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY missing. Copy .env.example to .env and fill it in.")

    args = sys.argv[1:]
    verbose = "-v" in args
    args = [a for a in args if a != "-v"]

    agent, tools = await build_agent()
    print(f"Loaded {len(tools)} MCP tools: {', '.join(t.name for t in tools)}\n", file=sys.stderr)

    if args:
        await ask(agent, " ".join(args), "oneshot", verbose)
        return

    print("News agent ready. Ctrl+C or 'quit' to exit.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            try:
                await ask(agent, q, "interactive", verbose)
            except Exception as e:  # keep the chat alive on rate limits etc.
                print(f"[error] {type(e).__name__}: {e}")


if __name__ == "__main__":
    asyncio.run(main())