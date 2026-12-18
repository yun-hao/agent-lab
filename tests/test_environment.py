"""离线检查模型适配器和 Agent 运行环境，无需真实 API Key。"""

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langsmith import tracing_context


@tool
def echo(text: str) -> str:
    """返回给定文本。"""
    return text


def test_openai_tool_binding():
    # 仅构造对象并绑定工具，不向模型发请求。
    model = ChatOpenAI(model="offline", api_key="unused", base_url="http://127.0.0.1:1/v1")
    bound = model.bind_tools([echo])
    assert bound.kwargs["tools"][0]["function"]["name"] == "echo"


def test_agent_with_local_model():
    model = FakeMessagesListChatModel(responses=[AIMessage(content="pong")])
    with tracing_context(enabled=False):
        agent = create_agent(model=model, tools=[])
        result = agent.invoke({"messages": [HumanMessage(content="ping")]})
    assert result["messages"][-1].content == "pong"
