from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()

hitl = HumanInTheLoopMiddleware(
    interrupt_on={"update_task_status": {"allowed_decisions": ["approve", "reject"]}}
)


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
    print("更新工具真正执行了")
    return {"ok": True, "task_id": task_id, "status": status}


tools = [get_user_tasks, update_task_status]
model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")
memory = InMemorySaver()
config = {"configurable": {"thread_id": "001"}}

agent = create_agent(model=model, tools=tools, checkpointer=memory, middleware=[hitl])

messages = [HumanMessage(content="先查询用户7的待办事项，然后同时把写周报改为done，把学习LangChain改为todo")]

result = agent.invoke({"messages": messages}, config=config)

while result.get("__interrupt__"):
    action_requests = result["__interrupt__"][0].value["action_requests"]
    decisions = []
    for req in action_requests:
        print(req["name"], req["args"])
        decision = input("是否批准(y/n)：")
        if decision == "y":
            action = "approve"
        elif decision == "n":
            action = "reject"
        else:
            raise ValueError("无效的审批选项")
        decisions.append({"type": action})
    result = agent.invoke(Command(resume={"decisions": decisions}), config=config)

# 打印最终自然语言回复
print(result["messages"][-1].content)
