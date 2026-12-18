from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
load_dotenv()



model = ChatOpenAI(
    model="gpt-6-luna",
    reasoning_effort="none"
)

memory = InMemorySaver()
summary = SummarizationMiddleware(
    model=model,
    trigger=("messages", 5),
    keep=("messages", 2)
)

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=memory,
    middleware=[summary]
)

config = {
    "configurable": {
        "thread_id": "001"
    }
}

# config2 = {
#     "configurable": {
#         "thread_id": "002"
#     }
# }

result1 = agent.invoke(
    {
        "messages": [
            HumanMessage(content="我叫小明，今年25岁")
        ]
    },
    config=config
)

result2 = agent.invoke(
    {
        "messages": [
            HumanMessage(content="	我是一名Python后端工程师")
        ]
    },
    config=config
)

# result3 = agent.invoke(
#     {
#         "messages": [
#             HumanMessage(content="我叫什么名字？")
#         ]
#     },
#     config=config2
# )

result4 = agent.invoke(
    {
        "messages": [
            HumanMessage(content="请介绍一下我的基本情况")
        ]
    },
    config=config
)


print(len(result1["messages"]))
# print(result1["messages"][-1].content)

print(len(result2["messages"]))
# print(result2["messages"][-1].content)

# print(len(result3["messages"]))
# print(result3["messages"][-1].content)

print(len(result4["messages"]))
# print(result4["messages"][-1].content)

for message in result4["messages"]:
    message.pretty_print()

# state = agent.get_state(config)

# print(type(state))
# print(state.values)
# print(state.next)
# print(state.config)