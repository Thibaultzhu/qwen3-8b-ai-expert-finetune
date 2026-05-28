"""
一键上传训练数据并启动 Qwen3-8B LoRA 微调
用法: DASHSCOPE_API_KEY=xxx python upload_and_train.py <jsonl_path>
"""
import os
import sys
import dashscope
from dashscope import FineTunes

API_KEY = os.environ.get("DASHSCOPE_API_KEY")
if not API_KEY:
    print("请设置 DASHSCOPE_API_KEY 环境变量")
    sys.exit(1)

dashscope.api_key = API_KEY

# 训练文件路径
DATA_FILE = sys.argv[1] if len(sys.argv) > 1 else "training_data/sft_ai_expert_20k_bailian.jsonl"

# 超参数配置
HYPER_PARAMS = {
    "n_epochs": 3,
    "learning_rate": "1e-4",
    "batch_size": 16,
    "lora_rank": 8,
    "lora_alpha": 32,
}

def main():
    # 1. 上传文件
    print(f"[1/2] 上传训练数据: {DATA_FILE}")
    size_mb = os.path.getsize(DATA_FILE) / 1024 / 1024
    print(f"  文件大小: {size_mb:.1f} MB")

    upload = dashscope.Files.upload(
        file_path=DATA_FILE,
        purpose="fine_tune",
        description="AI大模型专家SFT训练数据"
    )

    if upload.status_code != 200:
        print(f"  上传失败: {upload}")
        sys.exit(1)

    file_id = upload.output["uploaded_files"][0]["file_id"]
    print(f"  文件ID: {file_id}")

    # 2. 创建微调任务
    print(f"\n[2/2] 创建 Qwen3-8B LoRA 微调任务...")
    print(f"  超参数: {HYPER_PARAMS}")

    result = FineTunes.call(
        model="qwen3-8b",
        training_file_ids=[file_id],
        mode="efficient_sft",
        hyper_parameters=HYPER_PARAMS
    )

    if result.status_code != 200:
        print(f"  创建失败: {result}")
        sys.exit(1)

    output = result.output
    job_id = output["job_id"] if isinstance(output, dict) else output.job_id
    finetuned = output["finetuned_output"] if isinstance(output, dict) else output.finetuned_output

    print(f"\n{'='*50}")
    print(f"  任务创建成功!")
    print(f"  Job ID:       {job_id}")
    print(f"  输出模型名:   {finetuned}")
    print(f"  训练类型:     LoRA (efficient_sft)")
    print(f"{'='*50}")
    print(f"\n查询状态: python check_status.py {job_id}")

if __name__ == "__main__":
    main()
