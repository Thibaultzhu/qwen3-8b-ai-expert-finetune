# 百炼平台 Qwen3-8B 微调完整指南

## 概述

本文档详细记录了使用阿里云百炼（Model Studio）平台对 Qwen3-8B 进行 LoRA 微调的完整流程，包括数据准备、上传、训练、部署和调用。

## 环境准备

### 安装依赖

```bash
pip install dashscope openai requests
```

### 获取 API Key

1. 登录 [百炼控制台](https://bailian.console.aliyun.com/)
2. 进入「API Key 管理」
3. 创建 API Key（注意区分 CN 区和国际区）

| 区域 | Endpoint | 适用场景 |
|------|----------|---------|
| CN 区 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 微调训练、国内调用 |
| SG 区 | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | 海外低延迟调用 |

## 第一步：准备训练数据

### 数据格式要求

百炼**必须**使用 OpenAI `messages` 格式的 JSONL 文件。每行一条样本：

```json
{"messages": [{"role": "system", "content": "系统提示词"}, {"role": "user", "content": "用户问题"}, {"role": "assistant", "content": "模型回答"}]}
```

**重要提醒**：
- ❌ 不支持 ShareGPT 格式（`conversations`/`from`/`value`）— 会导致训练 ~15 分钟后报 "System exception" 失败
- ✅ 必须用 `messages`/`role`/`content` 格式
- 单条数据建议 200-1500 字回答
- 最低 50 条，推荐 200+ 条，本项目使用 20,181 条
- 文件大小上限 300MB

### 数据生成策略

本项目采用「种子扩增法」：先人工编写 10 条高质量种子数据，再用大模型批量生成变体。

```python
# 数据生成的核心思路
categories = [
    "模型评估与对比", "厂商生态对比", "Qwen系列深度",
    "训练技术", "推理部署", "算力成本", "Agent应用", "行业趋势"
]

question_types = [
    "原理解释", "对比分析", "方案设计", "数据引用", "代码实操"
]
```

### 双区域并发加速

数据生成使用 CN 和 SG 两个区域的 API 并发生成，吞吐量提升 5x：

```python
# CN区 + SG区 双线并发
endpoints = [
    {"url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "key": "cn-key"},
    {"url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "key": "sg-key"}
]
```

详见 `scripts/generate_data.py`。

## 第二步：上传训练数据

```python
import dashscope

dashscope.api_key = "your-cn-api-key"

result = dashscope.Files.upload(
    file_path="sft_ai_expert_20k_bailian.jsonl",
    purpose="fine_tune",                          # 注意是下划线
    description="AI大模型专家训练数据-20181条"      # 单数 description
)

file_id = result.output["uploaded_files"][0]["file_id"]
print(f"文件ID: {file_id}")
```

**注意事项**：
- `purpose` 必须是 `"fine_tune"`（下划线），不是 `"fine-tune"`
- 大文件（>20MB）使用 dashscope SDK 而非 curl/requests（后者会超时）
- `description` 是单数，不是 `descriptions`

## 第三步：创建微调训练任务

```python
from dashscope import FineTunes

result = FineTunes.call(
    model="qwen3-8b",                    # 基础模型
    training_file_ids=[file_id],         # 上传后获得的文件ID
    mode="efficient_sft",                # LoRA高效微调
    hyper_parameters={
        "n_epochs": 3,                   # 训练3轮
        "learning_rate": "1e-4",         # 学习率（字符串格式）
        "batch_size": 16,                # 批大小
        "lora_rank": 8,                  # LoRA秩
        "lora_alpha": 32,                # LoRA缩放因子 (通常 = 4 × rank)
    }
)

job_id = result.output["job_id"]         # 注意：output可能是dict或FineTuneOutput对象
print(f"任务ID: {job_id}")
```

### 训练模式说明

| mode | 说明 | 显存占用 | 效果 |
|------|------|---------|------|
| `efficient_sft` | LoRA微调 | 低(~16GB) | 适合领域适配 |
| `sft` | 全参数微调 | 极高(~80GB+) | 最强但贵 |

### 超参数建议

| 数据量 | n_epochs | learning_rate | batch_size |
|--------|----------|---------------|-----------|
| <500条 | 5-10 | 2e-4 | 4 |
| 500-5000条 | 3-5 | 1e-4 | 8 |
| 5000-20000条 | 2-3 | 1e-4 | 16 |
| >20000条 | 1-2 | 5e-5 | 32 |

## 第四步：监控训练进度

```python
from dashscope import FineTunes

result = FineTunes.get(job_id="ft-202605281932-f6e6")
output = result.output  # FineTuneOutput 对象，用 getattr 访问

print(f"状态: {output.status}")       # PENDING -> RUNNING -> SUCCEEDED/FAILED
print(f"预计完成: {output.end_time}")
print(f"Token用量: {output.usage}")
```

**状态流转**：`PENDING` → `RUNNING` → `SUCCEEDED` / `FAILED`

**常见失败原因**：
| 错误信息 | 原因 | 解决方案 |
|---------|------|---------|
| System exception | 数据格式错误 | 转换为 OpenAI messages 格式 |
| Token limit exceeded | 单条过长 | 截断超过 8192 tokens 的样本 |
| Insufficient quota | 余额不足 | 充值百炼账户 |

## 第五步：部署微调模型

训练完成后，模型不能直接调用，需要先部署：

```python
import requests

url = "https://dashscope.aliyuncs.com/api/v1/deployments"
headers = {
    "Authorization": "Bearer your-cn-api-key",
    "Content-Type": "application/json"
}

payload = {
    "model_name": "qwen3-8b-ft-202605281932-f6e6",  # 训练输出模型名
    "plan": "lora",        # 必须指定为 "lora"
    "capacity": 1,         # 实例数
    "name": "ai-expert"    # 自定义部署名
}

r = requests.post(url, headers=headers, json=payload)
deployed_model = r.json()["output"]["deployed_model"]
print(f"部署模型名: {deployed_model}")  # 这个才是实际调用时用的模型名
```

**关键细节**：
- `plan` 必须设为 `"lora"`，否则报 "plan is blank"
- 部署后的实际模型名（`deployed_model`）≠ 训练输出名（`finetuned_output`）
- 部署启动需要 3-5 分钟

### 查询部署状态

```python
r = requests.get(url, headers=headers)
deployments = r.json()["output"]["deployments"]
for dep in deployments:
    print(f"{dep['name']}: {dep['status']} -> {dep['deployed_model']}")
```

## 第六步：调用微调模型

```python
from openai import OpenAI

client = OpenAI(
    api_key="your-cn-api-key",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

response = client.chat.completions.create(
    model="qwen3-8b-933f6b25730a",  # 使用 deployed_model 名称
    messages=[
        {"role": "system", "content": "你是AI大模型领域专家"},
        {"role": "user", "content": "对比Qwen3-235B和Llama4-Maverick的推理能力"}
    ],
    max_tokens=1000,
    extra_body={"enable_thinking": False}  # Qwen3必须关闭thinking
)

print(response.choices[0].message.content)
```

**Qwen3 特殊要求**：
- 非流式调用必须设置 `enable_thinking: false`
- 通过 `extra_body` 参数传递（OpenAI SDK）
- 或直接在请求体顶层加 `"enable_thinking": false`（requests）

## 成本估算

| 阶段 | 计费方式 | 本项目实际花费 |
|------|---------|-------------|
| 数据生成 | qwen-plus API 调用 | ~¥50 (20k条 × ~500 tokens/条) |
| 训练 | 按 Token 计费 | ~¥65 (21.6M tokens × ¥3/M) |
| 部署 | 按调用量(后付费) | 按实际使用计 |
| **总计(一次性)** | | **~¥115** |

## 踩坑记录

### 1. JSONL 格式必须是 OpenAI messages

```json
// ❌ 错误 (ShareGPT格式 - 会导致训练失败)
{"conversations": [{"from": "system", "value": "..."}, {"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}

// ✅ 正确 (OpenAI messages格式)
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

### 2. dashscope SDK 的 Files.upload 参数

```python
# ❌ 错误
Files.upload(file_paths=["a.jsonl"], descriptions=["desc"])

# ✅ 正确
Files.upload(file_path="a.jsonl", purpose="fine_tune", description="desc")
```

### 3. FineTunes.get 返回的是对象不是 dict

```python
result = FineTunes.get(job_id="xxx")
# ❌ result.output.get("status")  → AttributeError
# ✅ result.output.status          → "RUNNING"
```

### 4. 部署 API 必须指定 plan="lora"

```python
# ❌ 报 "plan is blank"
{"model_name": "xxx", "capacity": 1}

# ✅ 正确
{"model_name": "xxx", "capacity": 1, "plan": "lora", "name": "my-model"}
```

### 5. Qwen3 非流式调用需关闭 thinking

```python
# ❌ 报 "enable_thinking must be set to false"
{"model": "qwen3-xxx", "messages": [...]}

# ✅ 正确
{"model": "qwen3-xxx", "messages": [...], "enable_thinking": false}
```

## 参考文档

- [百炼微调API指南](https://help.aliyun.com/zh/model-studio/fine-tuning-api-guide)
- [百炼模型部署API](https://help.aliyun.com/zh/model-studio/model-deployment-api)
- [百炼训练数据格式](https://help.aliyun.com/zh/model-studio/training-set-and-evaluation-set)
- [Qwen3模型列表](https://help.aliyun.com/zh/model-studio/text-generation)
