# qwen3:1.7b

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# Tools
@tool
def get_product_price(product: str) -> float:
    """Look up for the price of a product in catalog"""
    print(f"  >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@tool
def apply_discont(price: float, tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Tiers: bronze, silver, gold.
    """
    print(f"  >> Executing apply_discont(price='{price}', tier='{tier}')")
    discount_percentages = {"bronze": 5, "silver": 10, "gold": 15}
    discount = discount_percentages.get(tier, 0)
    return round(price * (1 - discount / 100), 2)


# Agent Loop


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    pass


if __name__ == "__main__":
    print("Agent Hello World (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying gold discount?")
