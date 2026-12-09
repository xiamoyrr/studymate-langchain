# StudyMate · 基于 LangChain 的学习知识库助手

> 课程期末作业：一个可以真正跑起来的 LangChain 智能应用。

[![CI](https://github.com/xiamoyrr/studymate-langchain/actions/workflows/ci.yml/badge.svg)](https://github.com/xiamoyrr/studymate-langchain/actions/workflows/ci.yml)

StudyMate 是一个面向大学生的本地知识库学习助手。它把上传的课程资料切分、建立索引，回答问题并给出引用来源；还可以让模型生成结构化的逐日学习计划。模型层同时支持在线 OpenAI 兼容接口和本地 Ollama，没有网络时可以用演示模式检查界面与流程。

- 开源仓库：<https://github.com/xiamoyrr/studymate-langchain>
- 技术栈：Python · LangChain · Streamlit · TF-IDF · Pydantic
- 许可证：MIT

## 功能

- **知识库问答（RAG）**：上传 txt / md / pdf，自动切分并建立轻量索引；回答时检索最相关的片段。
- **引用溯源**：每条回答都可以展开查看引用片段和文件名，方便核对。
- **结构化学习计划**：输入主题、天数、每天可用时间，生成逐日计划（重点、任务、产出物），并可下载 JSON。
- **多模型支持**：OpenAI、DeepSeek、通义千问、SiliconFlow，以及本地 Ollama；也支持任意 OpenAI 兼容接口。
- **会话记忆**：最近几轮对话会作为 `MessagesPlaceholder` 传入模型。
- **离线检索**：TF-IDF 余弦相似度，不依赖向量数据库、Embedding API 或 GPU。
- **可测试**：核心链路与 UI 都有测试，不需要真实 API Key。

## 架构

```mermaid
flowchart TD
    A[上传 txt / md / pdf] --> B[RecursiveCharacterTextSplitter]
    B --> C[TF-IDF Retriever]
    Q[用户问题] --> C
    C --> D[Context + 最近对话]
    D --> E[ChatPromptTemplate]
    E --> F[ChatModel<br/>OpenAI / DeepSeek / Qwen / Ollama]
    F --> G[StrOutputParser]
    G --> H[回答 + 引用来源]

    Q --> I[学习计划 Prompt]
    I --> F
    F --> J[PydanticOutputParser]
    J --> K[结构化学习计划]

    S[Streamlit UI] --> Q
    H --> S
    K --> S
```

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/xiamoyrr/studymate-langchain.git
cd studymate-langchain
```

### 2. 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

> 需要 Python 3.10 或更高版本。本项目在 Python 3.14.5 下完成开发与测试。

### 3. 安装依赖

```bash
pip install -r requirements.txt

# 需要运行测试时
pip install -r requirements-dev.txt
```

### 4. 配置模型

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

然后编辑 `.env`。下面是几种常用配置。

**DeepSeek（在线，推荐）**

```dotenv
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-你的key
```

**OpenAI**

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-你的key
```

**通义千问（DashScope 兼容模式）**

```dotenv
LLM_PROVIDER=qwen
LLM_MODEL=qwen-plus
DASHSCOPE_API_KEY=sk-你的key
```

**本地 Ollama（离线）**

先安装并启动 Ollama，然后拉取一个模型：

```bash
ollama serve
ollama pull qwen2.5:7b
```

`.env` 配置：

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
LLM_BASE_URL=http://localhost:11434/v1
```

**无网络演示**

```dotenv
LLM_PROVIDER=mock
```

演示模式不会调用真实模型，只用于检查界面和流程。仓库中不包含任何 API Key，`.env` 已被 `.gitignore` 忽略。

如果希望启动时自动加载内置示例资料：

```bash
# macOS / Linux
STUDYMATE_AUTOLOAD_SAMPLES=1 LLM_PROVIDER=mock streamlit run app.py
```

```powershell
# Windows PowerShell
$env:STUDYMATE_AUTOLOAD_SAMPLES="1"; $env:LLM_PROVIDER="mock"; streamlit run app.py
```

### 5. 启动应用

```bash
streamlit run app.py
```

浏览器打开 <http://localhost:8501>。

## 使用说明

1. 在左侧选择模型提供方，填写 API Key / Base URL，点“测试连接”。
2. 点“加载示例”使用内置资料，或上传自己的 txt / md / pdf 后点“构建知识库”。
3. 在“知识库问答”中输入问题。回答下方可以展开“查看引用来源”。
4. 切换到“学习计划”，填写主题、天数、每天可用时间，生成计划并下载 JSON。

内置示例问题：

- 什么是 RAG？它的基本流程是什么？
- 如何用费曼技巧学习 LangChain？
- LCEL 和普通链有什么区别？
- 帮我制定一个 7 天复习计划。

## 模型配置表

| provider | 默认 Base URL | API Key 环境变量 | 默认模型 |
|---|---|---|---|
| `openai` | OpenAI 默认 | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `deepseek` | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| `qwen` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` | `qwen-plus` |
| `siliconflow` | `https://api.siliconflow.cn/v1` | `SILICONFLOW_API_KEY` | `Qwen/Qwen2.5-7B-Instruct` |
| `ollama` | `http://localhost:11434/v1` | 不需要 | `qwen2.5:7b` |
| `mock` | 无 | 不需要 | `demo` |

也可以通过 `LLM_API_KEY` 统一提供 Key；它优先于提供方专用变量。

## 项目结构

```text
studymate-langchain/
├── app.py                     # Streamlit 页面与交互
├── studymate/
│   ├── config.py              # 环境变量与提供方默认值
│   ├── documents.py           # 文档加载、PDF 解析、切分
│   ├── retriever.py           # 纯 Python TF-IDF Retriever
│   ├── llm.py                 # ChatModel 工厂与连接测试
│   ├── rag.py                 # RAG/对话链、历史消息、引用
│   └── chains.py              # 学习计划链与 Pydantic 模型
├── data/sample/               # 内置示例资料
├── tests/                     # pytest 单元测试
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── LICENSE
└── README.md
```

## 用到的 LangChain 能力

- `ChatPromptTemplate` 与 `MessagesPlaceholder`：组织系统提示、历史对话和用户问题。
- LCEL：`prompt | llm | StrOutputParser()` 组合出可测试的链。
- `BaseRetriever`：自定义 `TfidfRetriever`，与 LangChain 的检索接口保持一致。
- `PydanticOutputParser`：把模型输出解析成 `StudyPlan` 对象。
- `ChatOpenAI`：同一客户端接入在线 API 和本地 Ollama 的 OpenAI 兼容接口。
- `FakeListChatModel`：在单元测试和演示模式中替代真实模型，测试不依赖网络。

## 测试

```bash
pytest -q
```

当前测试覆盖：

- TF-IDF 检索能否找到 RAG / 费曼技巧相关内容；
- 空查询是否安全返回；
- RAG 链是否返回答案和引用来源；
- 无知识库时的普通对话链；
- 历史消息转换；
- 学习计划链与 Pydantic 解析；
- 演示计划的天数、产出物和 Markdown 渲染；
- 模型配置的默认值与显式覆盖。

开发环境结果：`12 passed`。

## 设计取舍

- **为什么用 TF-IDF 而不是向量数据库**：课程作业需要“能跑、能讲清楚、依赖少”。TF-IDF 不需要 Embedding API、GPU 或额外服务，适合小规模知识库；代价是同义词和深层语义匹配较弱。
- **为什么保留演示模式**：没有 API Key 时仍然可以检查界面和链路，方便评阅和课堂演示；演示模式的回答是固定文本，不代表真实模型能力。
- **为什么文档不落盘**：上传内容只保存在当前 Streamlit 会话中，刷新后清空，减少隐私和清理成本。
- **为什么用会话级记忆**：实现简单、可解释；没有做数据库持久化，适合单用户本地运行。

## 已知限制

- 扫描版 PDF 没有 OCR，提取不到文字。
- TF-IDF 对同义表达、跨段推理的召回有限。
- 演示模式不是真实大模型。
- 大文件会占用较多内存；当前没有分页或增量索引。
- 应用面向单用户本地运行，没有登录、权限和多租户隔离。

## 后续可以做什么

- 用 FAISS / Chroma + Embedding 替换 TF-IDF，提升语义召回。
- 增加流式输出、对话持久化和多知识库管理。
- 增加更多文件类型（docx、pptx）和 OCR。
- 增加 Docker 部署与 CI。
- 为学习计划增加导出 Markdown / ICS 日历。

## 许可证

本项目使用 [MIT License](LICENSE)。

## 说明

本项目为《开源软件构建技术》课程期末作业，仅用于学习与演示。模型生成的内容可能有误，请对关键结论自行核对。
