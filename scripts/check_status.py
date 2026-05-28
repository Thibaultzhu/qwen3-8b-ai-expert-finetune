"""
查询百炼微调任务状态
用法: DASHSCOPE_API_KEY=xxx python check_status.py [job_id]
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
JOB_ID = sys.argv[1] if len(sys.argv) > 1 else "ft-202605281932-f6e6"

def main():
    result = FineTunes.get(job_id=JOB_ID)
    if result.status_code != 200:
        print(f"查询失败: {result}")
        return

    o = result.output
    status = o.status
    print(f"{'='*50}")
    print(f"  Job ID:      {o.job_id}")
    print(f"  状态:        {status}")
    print(f"  基础模型:    {o.base_model}")
    print(f"  输出模型:    {o.finetuned_output}")
    print(f"  训练类型:    {o.training_type}")
    print(f"  创建时间:    {o.create_time}")
    print(f"  结束时间:    {o.end_time or '训练中...'}")
    print(f"  Token用量:   {o.usage or 'N/A'}")
    print(f"{'='*50}")

    if status == "SUCCEEDED":
        print(f"\n✅ 训练完成！")
        print(f"下一步: python deploy_model.py {o.finetuned_output}")
    elif status == "FAILED":
        msg = getattr(o, 'message', 'N/A')
        print(f"\n❌ 训练失败: {msg}")
    elif status == "RUNNING":
        print(f"\n🏃 训练进行中...")
    elif status == "PENDING":
        print(f"\n⏳ 排队等待资源...")

if __name__ == "__main__":
    main()
