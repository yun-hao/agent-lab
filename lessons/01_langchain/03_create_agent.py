from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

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


tools = [get_user_tasks, update_task_status]
model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")

agent = create_agent(model=model, tools=tools)

messages = [HumanMessage(content="先查询用户7的待办事项，再将写周报标记为已完成")]

result = agent.invoke(
    {"messages":messages}
    )

print(result)

for message in result["messages"] :
    message.pretty_print()

print(result["messages"][-1].content)


