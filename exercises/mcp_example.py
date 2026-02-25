# mcp_langchain_server.py
import os
from mcp.server.fastmcp import FastMCP

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

mcp = FastMCP("langchain-tools")

# Build a simple LangChain runnable
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise assistant."),
    ("user", "Summarize this in 5 bullets:\n\n{text}")
])
chain = prompt | llm | StrOutputParser()

@mcp.tool()
async def summarize(text: str) -> str:
    """Summarize input text in 5 bullet points."""
    return await chain.ainvoke({"text": text})

if __name__ == "__main__":
    # Default transport is stdio (good for Claude Desktop-style launching)
    mcp.run()