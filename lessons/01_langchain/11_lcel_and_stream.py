import asyncio

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()
model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")


prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "浓缩成10字符内的简短标题",
        ),
        ("human", "{user_input}"),
    ]
)
prompt_template2 = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "翻译简洁英文",
        ),
        ("human", "{user_input}"),
    ]
)

user_inputs = "明天下午三点前写完周报并提交给老板，优先级高"
system_input = ["浓缩成10字符内的简短标题", "翻译简洁英文"]

summary_chain = prompt_template | model | StrOutputParser()
english_chain = prompt_template2 | model | StrOutputParser()
payload = {"text": "明天下午三点前写完周报并提交给老板，优先级高"}
# a_start_time = time.perf_counter()
# result1 = summary_chain.invoke({"user_input": payload["text"]})
# result2 = english_chain.invoke({"user_input": payload["text"]})
# a_end_time = time.perf_counter()

# parallel_chain = RunnableParallel(summary=summary_chain, english=english_chain)
# b_start_time = time.perf_counter()
# out = parallel_chain.invoke({"user_input": payload["text"]})
# b_end_time = time.perf_counter()

# print(result1)
# print(type(result1))
# print(result2)
# print(type(result2))
# print(type(out))
# print(list(out.keys()))
# print(out["summary"])
# print(out["english"])
# print(a_end_time - a_start_time)
# print(b_end_time - b_start_time)

prompt_template3 = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "you are the super agent",
        ),
        ("human", "{user_input}"),
    ]
)

payload = {"user_input": "用 3 句话简洁解释什么是 RAG"}
rag_chain = prompt_template3 | model | StrOutputParser()


async def run_stream():
    first = True
    async for chunk in rag_chain.astream(payload):
        if first:
            print(type(chunk))
            first = False
        print(chunk, end="", flush=True)


if __name__ == "__main__":
    asyncio.run(run_stream())
