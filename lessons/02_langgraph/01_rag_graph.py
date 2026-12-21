from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

KB_DOCS = [
    "年假规定：入职满 1 年享受 5 天年假，需提前 3 天在 OA 提交申请。",
    "报销制度：差旅住宿标准一线城市每天上限 500 元，需附增值税发票。",
]
load_dotenv()
model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")
rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是搜索词优化助手。把用户问题改写为适合检索公司制度的关键词，只输出改写结果。",
        ),
        ("human", "{query}"),
    ]
)

# 2. 给 generate 节点用：只负责基于文档生成回答
generate_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是知识库问答助手，请严格根据提供的参考资料回答用户问题，并在回答中说明依据。",
        ),
        ("human", "参考资料：\n{docs}\n\n用户问题：{question}"),
    ]
)


class RagState(TypedDict):
    question: str
    query: str
    docs: list[str]
    retry_count: int
    answer: str


# 查询节点
def retrieve(state: RagState) -> dict:
    print(f"[retrieve query={state['query']}] | retry_count= {state['retry_count']}")
    matched: list[str] = []
    if "年假" in state["query"]:
        matched.append(KB_DOCS[0])
    if "报销" in state["query"] or "住宿" in state["query"]:
        matched.append(KB_DOCS[1])
    return {"docs": matched}


# 重写查询词
def rewrite(state: RagState) -> dict:
    print(f"[rewrite] 原 query={state['query']} | retry_count={state['retry_count']}")

    prompt_values = rewrite_prompt.invoke({"query": state["query"]})
    res = model.invoke(prompt_values)
    new_query = res.content.strip()

    return {"query": new_query, "retry_count": state["retry_count"] + 1}


# 拿查询到的结果请求模型生成答案
def generate(state: RagState) -> dict:
    print(f"[generate] 命中 {len(state['docs'])} 条")
    prompt_values = generate_prompt.invoke(
        {"docs": "\n".join(state["docs"]), "question": state["question"]}
    )
    res = model.invoke(prompt_values)
    answer = res.content
    return {"answer": answer}


# 达到上限后的兜底返回
def fallback(state: RagState) -> dict:
    print("[fallback] 达到重试上限，走拒答兜底")
    answer = f"{state['question']},根据现有信息无法得出结论"
    return {"answer": answer}


def route_after_retrieve(
    state: RagState,
) -> Literal["generate", "rewrite", "fallback"]:
    # TODO:
    # - 查到了文档 -> "generate"
    # - 没查到且 retry_count < 2 -> "rewrite"
    # - 否则 -> "fallback"
    next_node = None
    if state["docs"]:
        next_node = "generate"
    elif state["retry_count"] < 2:
        next_node = "rewrite"
    else:
        next_node = "fallback"
    return next_node


builder = StateGraph(RagState)
# 增加节点
builder.add_node("retrieve", retrieve)
builder.add_node("rewrite", rewrite)
builder.add_node("generate", generate)
builder.add_node("fallback", fallback)

# 定义边
builder.add_edge(START, "retrieve")
builder.add_conditional_edges("retrieve", route_after_retrieve)
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", END)
builder.add_edge("fallback", END)

graph = builder.compile(checkpointer=InMemorySaver())

# 5. 启动图（传入初始 state 字典）
if __name__ == "__main__":
    for i, q in enumerate(
        [
            "入职一年有几天年假？",
            "出差住酒店怎么算钱？",
            "今天中午食堂吃什么？",
        ]
    ):
        print("\n" + "=" * 40)
        config = {"configurable": {"thread_id": f"rag-{i}"}}
        res = graph.invoke(
            {
                "question": q,
                "query": q,
                "docs": [],
                "retry_count": 0,
                "answer": "",
            },
            config=config,
        )
        print("最终回答:", res["answer"])
        snapshot = graph.get_state(config)
        print("next:", snapshot.next, "| 检查点数:", len(list(graph.get_state_history(config))))
