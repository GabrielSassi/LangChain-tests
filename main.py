import re
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
#from utils.tools import search

load_dotenv(override=True)

llm = ChatOllama(
    temperature=0,
    model='qwen3:0.6b'
)

tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)

def main():
    result = agent.invoke({"messages": HumanMessage(content="What is climate now in São Paulo? Celsius")})
    content = result["messages"][-1].content
    clean = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    print(clean)

if __name__ == "__main__":
    main()
