# LangChain 核心概念速览

LangChain 是一个用于构建大语言模型应用的开发框架。它把“模型调用”拆成可组合的组件，使开发者可以把提示词、模型、检索器、输出解析器和记忆等环节串成一条可测试的流水线。

## 1. 模型（Models）

LangChain 区分三类模型：聊天模型（ChatModel）、文本补全模型（LLM）和嵌入模型（Embeddings）。本应用使用 ChatModel，通过 OpenAI 兼容接口同时支持 OpenAI、DeepSeek、通义千问、SiliconFlow 和本地 Ollama。只要服务提供 `/v1/chat/completions` 接口，就可以用同一个 `ChatOpenAI` 客户端接入。

## 2. 提示词模板（Prompts）

`ChatPromptTemplate` 把系统提示、历史消息和用户问题组织成消息列表。`MessagesPlaceholder` 用于插入多轮对话历史，使模型能够参考上下文。提示词模板的好处是把“角色设定”和“变量”分开，便于复用和测试。

## 3. LCEL 与链（Chains）

LCEL（LangChain Expression Language）用管道符 `|` 组合组件，例如：

```python
chain = prompt | llm | StrOutputParser()
answer = chain.invoke({"question": "什么是 RAG？"})
```

这条链先渲染提示词，再调用模型，最后把模型输出转成字符串。LCEL 支持同步、异步和流式调用，也支持批量处理。

## 4. 检索增强生成（RAG）

RAG 是 Retrieval-Augmented Generation 的缩写，中文常译为“检索增强生成”。它的基本流程是：

1. 把文档切分成较小的片段（chunk）；
2. 为每个片段建立索引；
3. 根据用户问题检索最相关的片段；
4. 把检索到的片段放入提示词，让模型基于资料回答。

RAG 的优点是可以让模型回答私有知识库中的问题，减少幻觉，并给出可核查的来源。常见的向量数据库包括 FAISS、Chroma 和 Milvus；本项目为了降低依赖，使用 TF-IDF 余弦相似度做轻量检索，适合课程作业和小规模知识库。

## 5. 输出解析器（Output Parsers）

`PydanticOutputParser` 可以把模型输出解析成结构化对象。做法是先用 Pydantic 定义数据模型，再把 `parser.get_format_instructions()` 注入提示词，最后调用 `parser.parse(text)`。如果模型返回的不是合法 JSON，解析器会抛出异常，应用应给出友好提示。

## 6. 记忆（Memory）

多轮对话需要把历史消息传给模型。简单做法是把最近几轮 `HumanMessage` 和 `AIMessage` 放进 `MessagesPlaceholder`；更完整的做法是使用 `RunnableWithMessageHistory` 或数据库持久化。本项目采用会话级记忆，刷新页面后清空。

## 7. 学习 LangChain 的建议

- 先跑通一个最小示例：提示词 → 模型 → 字符串输出。
- 再理解 RAG 的四个步骤，并亲手替换检索器。
- 用费曼技巧向别人解释 LCEL 和 RAG，能讲清楚才算真正掌握。
- 每学一个组件，就写一个最小测试，避免只抄示例。
- 最后做一个小项目，把提示词、检索、解析和界面串起来。
