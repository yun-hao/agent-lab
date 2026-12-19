from datetime import datetime
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field


class ParsedTask(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    title: str = Field(..., min_length=1, description="待办标题")
    due_at: datetime | None = Field(
        default=None,
        description="任务截至时间,有传就用东八区,在格林威治时间+08:00,没传就配null禁止猜测",
    )
    priority: Literal["low", "medium", "high"] = Field(
        default="medium", description="任务优先级,默认配置中等"
    )

load_dotenv()
model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")


prompt_template = ChatPromptTemplate.from_messages(
    [("system", "你是待办解析助手。当前参考时间（东八区）是 {reference_time}。请从用户输入提取待办信息；若用户未明确提及截止时间，due_at 必须为 null，严禁猜测或编造。"), ("human", "{user_input}")]
)
structured_model = model.with_structured_output(ParsedTask, include_raw=True)

user_inputs = ["明天下午三点前写完周报,优先级高", "写周报"]
reference_time = "2026-12-19T10:00:00+08:00"
for text in user_inputs:
    prompt_values = prompt_template.invoke(
        {"reference_time": reference_time, "user_input": text}
    )

    result = structured_model.invoke(prompt_values)
    raw = result["raw"]
    parsed = result["parsed"]
    parsing_error = result["parsing_error"]

    print("result type:", type(result))
    print("raw type:", type(raw))
    print("parsed:", parsed)
    print("parsing_error:", parsing_error)

    if parsing_error is not None or parsed is None:
        print("解析失败，跳过字段读取")
    else:
        print("due_at type:", type(parsed.due_at), "value:", parsed.due_at)
