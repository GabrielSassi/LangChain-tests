from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv(override=True)


llm = ChatOpenAI(
    model="gpt-5-nano",
    temperature=0
)

response = llm.invoke("say something random")
print(response.content)