from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.agents.middleware import (
    AgentState,
    before_model,
    after_model,
)
from langgraph.runtime import Runtime

load_dotenv()


@tool
def get_user_tasks(user_id: int) -> list[dict[str, int | str]]:
    """获取指定用户的所有待办事项"""
    if user_id == 7:
        return [
            {"task_id": 1, "title": "写周报", "status": "todo"},
            {"task_id": 2, "title": "学习LangChain", "status": "done"},
        ]
    return []


@tool
def update_task_status(task_id: int, status: Literal["todo", "done"]):
    """将指定任务id的状态更新为目标状态"""
    return {"ok": True, "task_id": task_id, "status": status}


@before_model
def log_before(state: AgentState, runtime: Runtime) -> None:
    print("即将调用模型")
    print("当前消息数量：", len(state["messages"]))

@after_model
def log_after(state: AgentState, runtime: Runtime):
    print("当前消息数量：", len(state["messages"]))
    print(type(state["messages"][-1]))

tools = [get_user_tasks, update_task_status]
model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")

agent = create_agent(model=model, tools=tools ,middleware=[log_before, log_after])

messages = [HumanMessage(content="先查询用户7的待办事项，再将写周报标记为已完成")]

result = agent.invoke(
    {"messages":messages}
    )

print(result)

for message in result["messages"] :
    message.pretty_print()

print(result["messages"][-1].content)


