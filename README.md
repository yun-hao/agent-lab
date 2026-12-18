# Agent Lab

用 Python 3.12 练习 LangChain、LangGraph 和工具调用。课堂草稿继续留在原目录，当前项目单独管理代码和依赖。

## 开始练习

在 VS Code 中打开包含这份 README 的目录。项目使用 `.venv\Scripts\python.exe`。从项目根目录打开 PowerShell，可以直接运行以下命令，无需激活环境。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

测试使用本地模拟模型，无需 API Key。第一条练习是 `lessons/01_model_invoke.py`。保留自己的手写循环和框架实现，比较它们的消息顺序及工具执行次数。

| 路径 | 用途 |
| --- | --- |
| `lessons/01_langchain/` | 模型调用、工具分发、`create_agent` 练习 |
| `projects/` | 阶段性实战项目 |
| `config/settings.py` | 从项目根目录加载 `.env`，已有系统环境变量优先 |
| `tests/test_environment.py` | 验证工具绑定和本地 Agent 调用 |
| `requirements.txt` | 当前课程使用的固定版本，含间接依赖 |

在线练习时，在本地 `.env` 填写获授权的 `OPENAI_API_KEY`。使用兼容服务时，填写对应的 `OPENAI_BASE_URL`。代码可以从 `config.settings` 导入这两个值。脚本如果需要导入根目录下的 `config`，从项目根目录用 `python -m` 运行模块。仓库仅跟踪空白模板 `.env.example`。

## 用 LangSmith 看第一课的调用过程

`lessons/01_model_invoke.py` 运行时通过 `load_dotenv()` 加载配置。按 `.env.example` 在本地 `.env` 填写 LangSmith 的密钥、服务地址、Agent ID 和环境名，设置 `LANGSMITH_TRACING=true` 后重新运行脚本。使用 [Agent 地址](https://docs.langchain.com/langsmith/log-traces-to-agent) 时，避免同时设置 `LANGSMITH_PROJECT`、`LANGCHAIN_PROJECT` 或 `LANGCHAIN_SESSION`。

在 LangSmith 中选择对应 Agent 的 `local` 环境。一次练习会出现两条追踪记录。直接调用模型产生 `FakeMessagesListChatModel`，调用 Agent 产生 `LangGraph → model → FakeMessagesListChatModel`。当前 `tools=[]`，所以没有工具节点。

模拟模型不会请求在线大模型。启用追踪时，输入和输出仍会发送给 LangSmith。请使用虚构数据，切换到离线练习前将 `LANGSMITH_TRACING` 改为 `false`。

## 离线安装

本机 `.wheelhouse/` 为 Windows x64、CPython 3.12 准备，使用本机 uv 与 pip 缓存整理，已按各包的 RECORD 清单核对内容。VS Code 默认隐藏该目录，Git 忽略该目录和 `.venv/`。换机器时可以另行复制 `.wheelhouse/`，再用新建的虚拟环境安装。

在没有虚拟环境的新副本中运行以下命令。当前目录已经完成安装。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .wheelhouse -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## 后续课程的依赖选择

**2026-12-15 环境基线**　Python 3.12.8、LangChain 1.2.3、langchain-core 1.9.5、langchain-openai 1.1.7、LangGraph 1.0.5、LangSmith 0.16.12。当前的工具调用和 Agent 练习无需安装 Hugging Face 相关包。

### Hugging Face 版本兼容性

课堂环境 `LangChian` 中，`langchain-huggingface 1.2.0` 要求 Hub 低于 1.0，`transformers 5.27.1` 要求 Hub 至少为 2.4 且低于 3.0。两个范围没有交集。把该环境的 Hub 从 2.7.0 降到 0.36.0 会让 Transformers 依赖检查失败。不要直接照搬课堂环境的完整依赖清单。

选择适配器时，同时核对下表两列。点击版本号可以查看该版本的官方依赖声明。

| langchain-huggingface | huggingface-hub | langchain-core |
| --- | --- | --- |
| [1.2.0](https://github.com/langchain-ai/langchain/blob/langchain-huggingface%3D%3D1.2.0/libs/partners/huggingface/pyproject.toml) | `>=0.33.4,<1.0.0` | `>=1.2.0,<2.0.0` |
| [1.2.1](https://github.com/langchain-ai/langchain/blob/langchain-huggingface%3D%3D1.2.1/libs/partners/huggingface/pyproject.toml) | `>=0.33.4,<2.0.0` | `>=1.2.11,<2.0.0` |
| [1.3.0](https://github.com/langchain-ai/langchain/blob/langchain-huggingface%3D%3D1.3.0/libs/partners/huggingface/pyproject.toml) | `>=0.33.4` | `>=1.6.6,<2.0.0` |

- **保留当前版本练习**　本机 `.wheelhouse/` 已缓存适配器 1.2.0 和 Hub 0.36.0，匹配当前 Core 1.9.5。两者都尚未安装。更换适配器版本前，仍需检查整组依赖。
- **进入 RAG 阶段**　先选在线嵌入服务或本地模型。只有用到对应适配器时才安装它。当前离线包不含 `torch`、`transformers`、`sentence-transformers` 和模型权重。若选本地模型，先在独立环境中验证整组版本与硬件支持，再决定是否合入主环境。

### 安装前后怎么检查

在项目根目录运行以下命令。用 `--dry-run` 预览安装计划，`--no-index` 限制 pip 只查本地提供的包，`-c requirements.txt` 约束已固定的依赖版本。预览不会安装软件。

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip install --dry-run --no-index --find-links .wheelhouse -c requirements.txt langchain-huggingface==1.2.0
```

如果找不到匹配的发行包，先检查缓存中是否有对应版本及适合当前 Python 和系统的 wheel。若 pip 报版本冲突，查看它列出的各包约束，先找有交集的组合。不要用 `--no-deps` 跳过冲突。安装后重新执行文首的 `pip check` 和 `pytest`，再针对新功能跑一个最小示例，验证通过后更新依赖清单。

### 后续课程备用包

以下命令会实际安装软件。选用相应课程需要的一组即可，安装前可在 `install` 后加上 `--dry-run`。

```powershell
# DeepSeek 和 Gemini
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .wheelhouse -c requirements.txt langchain-deepseek langchain-google-genai

# MCP
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .wheelhouse -c requirements.txt langchain-mcp-adapters mcp

# 文档处理与检索
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .wheelhouse -c requirements.txt langchain-community langchain-text-splitters pymilvus python-docx pypdf

# 可选的 Hugging Face 适配器
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .wheelhouse -c requirements.txt langchain-huggingface==1.2.0

# 搜索工具
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .wheelhouse -c requirements.txt langchain-tavily
```

离线目录只含 Python 包。外部数据库服务和在线接口需要另外配置。
