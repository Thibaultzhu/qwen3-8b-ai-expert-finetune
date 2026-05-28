"""
双区域并发生成 AI 专家 SFT 训练数据
用法: DASHSCOPE_CN_KEY=xxx DASHSCOPE_SG_KEY=xxx python generate_data.py

输出: training_data/sft_ai_expert_bailian.jsonl (OpenAI messages 格式)
"""
import os
import sys
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

# API 配置
CN_KEY = os.environ.get("DASHSCOPE_CN_KEY", "")
SG_KEY = os.environ.get("DASHSCOPE_SG_KEY", "")
CN_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
SG_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

TARGET_COUNT = 20000
OUTPUT_FILE = "training_data/sft_ai_expert_bailian.jsonl"
MODEL = "qwen-plus"

# 系统提示词（指导模型生成训练数据）
SYSTEM_PROMPT = """你是一位资深的AI大模型领域专家顾问,拥有深厚的技术功底和行业洞察力。
回答要数据驱动、引用具体数字,分层递进,实操导向。对不确定的信息明确标注,不编造数据。"""

# 8大类别的问题模板
CATEGORIES = {
    "模型评估与对比": [
        "{model}的核心架构特点和创新点是什么？",
        "对比{model_a}和{model_b}在{task}任务上的表现",
        "{model}在{benchmark}上的得分及其含义",
        "从实际应用角度评价{model}的优劣",
        "{model}适合哪些场景？有哪些已知局限？",
    ],
    "厂商生态": [
        "{company}的大模型产品线全景分析",
        "对比{company_a}和{company_b}的AI战略差异",
        "{company}在开源生态中的布局",
        "{company}的商业化路径和定价策略",
        "2024-2026年{company}的关键技术进展",
    ],
    "Qwen系列深度": [
        "Qwen3系列各规格模型(0.6B到235B)的定位和选型建议",
        "百炼平台{feature}功能的使用方法和最佳实践",
        "Qwen模型在{scenario}场景下的优化建议",
        "阿里云Qwen与{competitor}的对比分析",
        "Qwen模型的量化版本选择(AWQ/GPTQ/GGUF)",
    ],
    "训练技术": [
        "{technique}的核心原理和实现细节",
        "LoRA vs {method}：参数量、显存、效果的量化对比",
        "如何为{task}任务设计训练数据？",
        "{framework}框架做分布式训练的配置要点",
        "训练{size}参数模型需要的硬件和成本估算",
    ],
    "推理部署": [
        "使用{framework}部署{model}的完整流程",
        "对比{fw_a}和{fw_b}在推理吞吐和延迟上的表现",
        "{optimization}优化技术的原理和适用场景",
        "设计一个支持{qps} QPS的推理服务架构",
        "{model}的量化部署方案(INT4/INT8/FP8)",
    ],
    "算力成本": [
        "{gpu}的规格参数和适用场景",
        "对比{provider_a}和{provider_b}的GPU云服务性价比",
        "训练{model}需要多少算力？成本估算",
        "推理{model}的每千token成本分析",
        "自建GPU集群 vs 云服务的TCO对比",
    ],
    "Agent应用": [
        "基于{framework}构建{type} Agent的架构设计",
        "RAG系统中{component}的优化方法",
        "MCP协议在{scenario}中的应用",
        "多Agent协作的通信和任务分配策略",
        "Agent评测方法论和关键指标",
    ],
    "行业趋势": [
        "2026年{area}领域的关键趋势预测",
        "{event}对AI行业的影响分析",
        "开源 vs 闭源模型的竞争格局变化",
        "{country}的AI政策对行业的影响",
        "下一代模型架构的可能方向",
    ],
}

# 用于填充模板的实体
ENTITIES = {
    "model": ["Qwen3-235B", "GPT-4o", "Claude-4", "Llama-4-405B", "Gemini-2.5-Pro", "DeepSeek-V3"],
    "model_a": ["Qwen3-235B", "GPT-4o", "Claude-4"],
    "model_b": ["Llama-4-405B", "Gemini-2.5-Pro", "DeepSeek-V3"],
    "task": ["代码生成", "数学推理", "中文理解", "多模态", "长文本"],
    "benchmark": ["MMLU", "HumanEval", "MATH", "Arena ELO", "C-Eval"],
    "company": ["阿里云", "OpenAI", "Google", "Meta", "Anthropic"],
    "company_a": ["阿里云", "OpenAI"],
    "company_b": ["Google", "Meta"],
    "technique": ["LoRA", "QLoRA", "DPO", "RLHF", "Flash Attention"],
    "method": ["全参微调", "Adapter", "Prefix-Tuning", "DoRA"],
    "framework": ["vLLM", "TensorRT-LLM", "Ollama", "LMDeploy"],
    "fw_a": ["vLLM", "TensorRT-LLM"],
    "fw_b": ["LMDeploy", "Ollama"],
    "gpu": ["A100-80G", "H100", "L40S", "A10G", "RTX 4090"],
    "provider_a": ["阿里云", "AWS"],
    "provider_b": ["GCP", "Azure"],
    "optimization": ["Speculative Decoding", "PagedAttention", "KV Cache量化"],
    "size": ["7B", "14B", "70B", "235B"],
    "qps": ["100", "500", "1000"],
    "feature": ["模型调优", "知识库", "应用中心"],
    "scenario": ["客服对话", "代码辅助", "文档摘要"],
    "competitor": ["GPT-4o", "Claude-4", "Gemini-2.5"],
    "type": ["ReAct", "Plan-and-Execute", "多模态"],
    "component": ["向量检索", "重排序", "分块策略"],
    "area": ["多模态", "推理能力", "Agent", "端侧部署"],
    "event": ["开源模型性能追平闭源", "推理成本下降90%"],
    "country": ["中国", "美国", "欧盟"],
}

count = 0
lock = threading.Lock()

def generate_one(client, question):
    """调用API生成一条训练数据"""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}
            ],
            max_tokens=1500,
            temperature=0.8
        )
        answer = resp.choices[0].message.content
        if len(answer) < 100:
            return None
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer}
            ]
        }
    except Exception:
        return None

def fill_template(template, entities):
    """用随机实体填充模板"""
    import random
    result = template
    for key, values in entities.items():
        placeholder = "{" + key + "}"
        if placeholder in result:
            result = result.replace(placeholder, random.choice(values), 1)
    return result

def main():
    global count
    import random

    if not CN_KEY and not SG_KEY:
        print("请设置 DASHSCOPE_CN_KEY 和/或 DASHSCOPE_SG_KEY")
        sys.exit(1)

    clients = []
    if CN_KEY:
        clients.append(OpenAI(api_key=CN_KEY, base_url=CN_URL))
    if SG_KEY:
        clients.append(OpenAI(api_key=SG_KEY, base_url=SG_URL))

    os.makedirs("training_data", exist_ok=True)
    f = open(OUTPUT_FILE, "w")

    # 生成问题列表
    questions = []
    while len(questions) < TARGET_COUNT:
        for cat, templates in CATEGORIES.items():
            template = random.choice(templates)
            q = fill_template(template, ENTITIES)
            questions.append(q)

    questions = questions[:TARGET_COUNT]
    random.shuffle(questions)

    print(f"目标: {TARGET_COUNT} 条")
    print(f"客户端: {len(clients)} 个区域")
    print(f"开始生成...\n")

    start = time.time()

    with ThreadPoolExecutor(max_workers=len(clients) * 5) as pool:
        futures = []
        for i, q in enumerate(questions):
            client = clients[i % len(clients)]
            futures.append(pool.submit(generate_one, client, q))

        for future in as_completed(futures):
            result = future.result()
            if result:
                with lock:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    count += 1
                    if count % 100 == 0:
                        elapsed = time.time() - start
                        rate = count / elapsed * 60
                        print(f"  进度: {count}/{TARGET_COUNT} ({rate:.0f}条/分钟)")

    f.close()
    elapsed = (time.time() - start) / 60
    print(f"\n完成! {count} 条, 耗时 {elapsed:.1f} 分钟")
    print(f"输出: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
