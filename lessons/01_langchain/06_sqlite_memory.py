from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")


with SqliteSaver.from_conn_string("memory.sqlite") as memory:
    agent = create_agent(model=model, tools=[], checkpointer=memory)

    # 后续操作在 with 内完成
    config = {"configurable": {"thread_id": "001"}}
    state= agent.get_state(config)
    print(state.values)
    messages = [HumanMessage(content="我叫什么名字，今年多大？")]
    result = agent.invoke({"messages": messages}, config=config)
    print(result["messages"][-1].content)
