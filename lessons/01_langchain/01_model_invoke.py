import sys

from dotenv import load_dotenv

load_dotenv()

print(sys.executable)
print(sys.prefix != sys.base_prefix)
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

# 初始化模拟模型
model = FakeMessagesListChatModel(responses=[AIMessage(content="你好，小明！")])

# 构造用户消息
messages = [HumanMessage(content="你好")]

# 直接调用模型
a = model.invoke(messages)

# 创建Agent
agent = create_agent(model=model, tools=[])

# 调用Agent
b = agent.invoke({"messages": messages})

print(type(a))
print(a)
print(type(b))
print(b)
