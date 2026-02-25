import re
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

# from utils.tools import search

load_dotenv(override=True)


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def last_ai_text(state) -> str:
    # Walk backwards and return the last AI message that has real text after stripping
    for m in reversed(state["messages"]):
        content = getattr(m, "content", "")
        if isinstance(content, str):
            cleaned = strip_think(content)
            if cleaned:
                return cleaned
    return ""


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the Source")


class AgentResponse(BaseModel):
    """Schema for agent response"""

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="The list of sources used in answer"
    )


llm = ChatOllama(temperature=0, model="qwen3:0.6b")

tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    result = agent.invoke({"messages": [HumanMessage(content="What is the average yearly salary of an LLM Engineer in the US?")]}, config={"recursion_limit": 4})

    structured = result.get("structured_response")

    if structured:
        print(structured.model_dump_json(indent=2))
    else:
        # fallback: print text-only
        print(last_ai_text(result))


if __name__ == "__main__":
    main()
