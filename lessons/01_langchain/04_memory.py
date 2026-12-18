
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")

agent = create_agent(model=model,tools=[])

messages = [HumanMessage(content="我叫小明，今年25岁")]

result = agent.invoke({"messages": messages})

messages = result["messages"].copy()
messages.append(
    HumanMessage(content="	我是一名Python后端工程师")
)

result2 = agent.invoke({"messages": messages})

messages = result2["messages"].copy()

messages.append(
    HumanMessage(content="	请介绍一下我的基本情况")
)
result3 = agent.invoke({"messages": messages})

result3["messages"][-1].pretty_print()