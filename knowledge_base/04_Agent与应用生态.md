# Agent与应用生态知识库

> 最后更新: 2026-05-28

## 一、Agent框架生态

### 主流框架对比
| 框架 | 语言 | 核心理念 | 优势 | 劣势 |
|------|------|----------|------|------|
| LangChain | Python/JS | 通用LLM应用开发链 | 生态最大,组件丰富 | 抽象层多,调试难 |
| LangGraph | Python | 有状态多Agent编排(图) | 复杂流程精确控制 | 学习曲线陡 |
| CrewAI | Python | 角色扮演多Agent协作 | 上手快,人设清晰 | 定制灵活性弱 |
| AutoGen | Python | 微软多Agent对话 | 学术+工程结合 | API不稳定 |
| Dify | Python(低代码) | 可视化AI应用平台 | 非技术人员友好 | 复杂场景受限 |
| Coze(扣子) | 低代码 | 字节跳动Agent平台 | 中文生态好,即开即用 | 依赖字节生态 |
| n8n | TypeScript | 工作流自动化+AI | 连接300+服务 | 非LLM原生 |

### Agent核心能力
1. **Function Calling**: 模型输出结构化工具调用(OpenAI格式标准)
2. **MCP(Model Context Protocol)**: Anthropic提出的统一工具协议
3. **ReAct模式**: Reasoning + Action交替,边思考边调用工具
4. **Planning**: 复杂任务分解为子任务序列
5. **Memory**: 短期(对话历史) + 长期(向量存储) + 工作记忆

### MCP协议要点
- 统一的Server/Client架构: 一个MCP Server暴露多个Tool
- 传输协议: stdio(本地) / SSE(远程)
- Tool定义: JSON Schema描述参数
- 优势: 解耦模型与工具,工具可复用跨模型

## 二、RAG(检索增强生成)

### 标准RAG流程
```
文档 → 切片(Chunking) → 向量化(Embedding) → 存入向量数据库
                                                        ↓
用户查询 → 向量化 → 相似度检索(Top-K) → 拼入Prompt → LLM生成回答
```

### 关键组件选型
| 组件 | 推荐方案 | 说明 |
|------|----------|------|
| Embedding模型 | text-embedding-v3(阿里), BGE-M3(开源) | 中文场景BGE-M3效果好 |
| 向量数据库 | Milvus, Qdrant, Weaviate, Chroma | Milvus生产级; Chroma轻量开发 |
| 切片策略 | 512-1024 Token/片, 重叠10-20% | 避免语义断裂 |
| Reranker | bge-reranker-v2-m3, Cohere Rerank | 精排显著提升精度 |

### 进阶RAG优化
1. **Hybrid Search**: 向量检索 + BM25关键词检索混合
2. **Multi-Query**: 将用户问题改写为多个查询分别检索
3. **Contextual Retrieval**: Anthropic方案,给每个chunk加上下文前缀
4. **Graph RAG**: 微软方案,构建知识图谱辅助推理
5. **Self-RAG**: 模型自主决定是否需要检索、检索结果是否有用
6. **Agentic RAG**: Agent自主迭代检索直到信息充分

## 三、多模态应用

### 视觉理解
- OCR + 文档解析: Qwen-VL, GPT-4V, Claude Vision
- 图表理解: 数据提取、图表问答
- 视频理解: 关键帧提取 + 多帧分析

### 视频生成
- Sora(OpenAI), Veo 2(Google), 可灵(快手), 即梦(字节)
- 万相(阿里): Wan2.6/2.7系列,支持I2V/T2V
- 关键指标: 时长、分辨率、一致性、物理合理性
- 成本: 通常按秒/分辨率计费,5s视频¥0.3-¥5不等

### 语音/音频
- TTS: Fish-Speech, ChatTTS, CosyVoice(阿里)
- ASR: Whisper, Paraformer(阿里), SenseVoice
- 语音对话: GPT-4o Realtime, Gemini Live

## 四、垂直领域应用

### 代码生成
| 方案 | 代表 | 特点 |
|------|------|------|
| 内联补全 | Cursor Tab, GitHub Copilot | 实时补全,低延迟 |
| 对话编程 | Cursor Composer, Windsurf | 多文件编辑,上下文感知 |
| 自主开发 | Devin, OpenHands, QoderWork | Agent式全流程开发 |
| 代码审查 | CodeRabbit, PR-Agent | PR自动review |

### 企业知识管理
- 私有部署需求: 数据安全 + 合规 + 定制
- 方案: 开源模型 + 私有RAG + 本地向量库
- 挑战: 文档格式多样、组织知识图谱构建、权限控制

## 五、评测与选型方法论

### 主流Benchmark
| 评测集 | 测试能力 | 说明 |
|--------|----------|------|
| MMLU/MMLU-Pro | 学科知识 | 57个学科选择题 |
| HumanEval/MBPP | 代码生成 | Python函数实现 |
| MATH/GSM8K | 数学推理 | 竞赛数学/小学数学 |
| MT-Bench | 多轮对话 | GPT-4作为judge |
| Arena ELO | 综合对话 | 人类盲测投票 |
| C-Eval/CMMLU | 中文知识 | 中文学科评测 |
| GPQA | 专家级推理 | PhD级别问题 |

### 实际选型维度
1. **任务匹配**: 代码?推理?创作?对话?不同模型各有所长
2. **成本预算**: Token单价 × 预估调用量
3. **延迟要求**: 首Token延迟(TTFT) + 生成速度(TPS)
4. **上下文需求**: 实际需要的有效上下文长度
5. **部署约束**: 能否调用外部API?是否需要私有部署?
6. **生态兼容**: 是否需要Function Calling?多模态?特定工具链?
