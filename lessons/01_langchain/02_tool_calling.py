from typing import Literal

from dotenv import load_dotenv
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

tool_map = {tool.name: tool for tool in tools}
model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")

model_with_tools = model.bind_tools(tools)

messages = [HumanMessage(content="先查询用户7的待办事项，再将写周报标记为已完成")]

for _ in range(4):
    response = model_with_tools.invoke(messages)
    messages.append(response)
    if response.tool_calls:
        for call in response.tool_calls:
            tool_message = tool_map[call["name"]].invoke(call)

            messages.append(tool_message)
    else:
        print(response.content)
        break
else:
    print("模型调用超限")
