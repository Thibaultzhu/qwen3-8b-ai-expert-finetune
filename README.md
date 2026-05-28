# Qwen3-8B AI Expert Fine-Tuning

基于阿里云百炼平台，使用 20,181 条高质量 AI 领域问答数据对 Qwen3-8B 进行 LoRA 微调，打造 AI 大模型领域专家模型。

## 项目成果

| 指标 | 数值 |
|------|------|
| 基础模型 | Qwen3-8B |
| 训练方式 | LoRA (efficient_sft) |
| 训练数据量 | 20,181 条 |
| 总 Token 消耗 | 21,604,653 |
| 训练时长 | ~2.3 小时 |
| 部署模型名 | `qwen3-8b-933f6b25730a` |

## 目录结构

```
.
├── README.md                    # 本文件
├── docs/
│   ├── fine-tuning-guide.md     # 完整微调步骤指南
│   └── data-generation.md       # 数据生成方法论
├── training_data/
│   ├── sft_ai_expert_seed.jsonl # 10条种子数据(示例)
│   └── sample_bailian.jsonl     # 百炼格式样例(前100条)
├── scripts/
│   ├── generate_data.py         # 数据生成脚本(双区域并发)
│   ├── upload_and_train.py      # 一键上传+训练脚本
│   ├── deploy_model.py          # 模型部署脚本
│   └── check_status.py          # 状态查询脚本
├── knowledge_base/              # RAG知识库文件
│   ├── 01_市场格局.md
│   ├── 02_训练技术.md
│   ├── 03_推理部署与算力.md
│   └── 04_Agent与应用生态.md
└── system_prompt.md             # AI专家System Prompt
```

## 快速开始

### 前置条件

- Python 3.9+
- 阿里云百炼 API Key ([申请地址](https://bailian.console.aliyun.com/))
- `pip install dashscope openai`

### 一键微调

```bash
# 1. 生成训练数据 (需要百炼API Key)
export DASHSCOPE_API_KEY=your-key-here
python scripts/generate_data.py

# 2. 上传数据并启动训练
python scripts/upload_and_train.py

# 3. 查询训练状态
python scripts/check_status.py

# 4. 训练完成后部署
python scripts/deploy_model.py
```

### 调用微调模型

```python
from openai import OpenAI

client = OpenAI(
    api_key="your-dashscope-key",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

response = client.chat.completions.create(
    model="qwen3-8b-933f6b25730a",  # 替换为你的部署模型名
    messages=[
        {"role": "system", "content": "你是AI大模型领域专家"},
        {"role": "user", "content": "对比LoRA和全参微调的优劣"}
    ],
    extra_body={"enable_thinking": False}  # Qwen3必须关闭thinking模式
)
print(response.choices[0].message.content)
```

## 超参数配置

| 参数 | 值 | 说明 |
|------|------|------|
| n_epochs | 3 | 训练轮数 |
| learning_rate | 1e-4 | 学习率 |
| batch_size | 16 | 批大小 |
| lora_rank | 8 | LoRA秩 |
| lora_alpha | 32 | LoRA缩放因子 |
| training_type | efficient_sft | LoRA高效微调 |

## 数据覆盖领域

训练数据覆盖 AI 大模型的 8 大知识领域：

1. **模型评估与对比** — 架构、Benchmark、实测性能
2. **厂商生态** — OpenAI/Google/Meta/Anthropic/阿里云对比
3. **Qwen 专精** — 全系列模型族谱、定价、最佳实践
4. **训练技术** — 预训练/SFT/RLHF/LoRA/量化
5. **推理部署** — vLLM/TensorRT-LLM/优化技术
6. **算力成本** — GPU 选型、云服务定价、TCO 计算
7. **Agent 应用** — MCP/RAG/多Agent/工具调用
8. **行业趋势** — 2024-2026 市场变化与预测

## License

MIT
