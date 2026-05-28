"""
部署微调模型到百炼API服务
用法: DASHSCOPE_API_KEY=xxx python deploy_model.py [model_name]
"""
import os
import sys
import time
import json
import requests

API_KEY = os.environ.get("DASHSCOPE_API_KEY")
if not API_KEY:
    print("请设置 DASHSCOPE_API_KEY 环境变量")
    sys.exit(1)

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "qwen3-8b-ft-202605281932-f6e6"
DEPLOY_NAME = sys.argv[2] if len(sys.argv) > 2 else "ai-expert-qwen3-8b"

URL = "https://dashscope.aliyuncs.com/api/v1/deployments"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

def deploy():
    print(f"[1/2] 部署模型: {MODEL_NAME}")
    payload = {
        "model_name": MODEL_NAME,
        "plan": "lora",
        "capacity": 1,
        "name": DEPLOY_NAME
    }

    r = requests.post(URL, headers=HEADERS, json=payload, timeout=30)
    d = r.json()

    if "output" in d and "deployed_model" in d["output"]:
        deployed = d["output"]["deployed_model"]
        print(f"  部署已创建: {deployed}")
        print(f"  状态: {d['output']['status']}")
        return deployed
    else:
        print(f"  部署失败: {json.dumps(d, ensure_ascii=False)}")
        sys.exit(1)

def wait_ready(deployed_model):
    print(f"\n[2/2] 等待部署就绪...")
    for i in range(30):
        r = requests.get(URL, headers=HEADERS, timeout=30)
        deployments = r.json().get("output", {}).get("deployments", [])
        for dep in deployments:
            if dep.get("deployed_model") == deployed_model:
                status = dep.get("status")
                print(f"  [{i+1}] 状态: {status}")
                if status == "RUNNING":
                    print(f"\n{'='*50}")
                    print(f"  ✅ 部署完成!")
                    print(f"  调用模型名: {deployed_model}")
                    print(f"{'='*50}")
                    print(f"\n调用示例:")
                    print(f'  curl https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions \\')
                    print(f'    -H "Authorization: Bearer $DASHSCOPE_API_KEY" \\')
                    print(f'    -H "Content-Type: application/json" \\')
                    print(f'    -d \'{{"model":"{deployed_model}","messages":[{{"role":"user","content":"你好"}}],"enable_thinking":false}}\'')
                    return True
                elif status == "FAILED":
                    print(f"\n❌ 部署失败")
                    return False
        time.sleep(15)

    print("\n⏳ 部署时间较长,请稍后用以下命令查询:")
    print(f"  curl {URL} -H 'Authorization: Bearer $DASHSCOPE_API_KEY'")
    return False

def main():
    deployed_model = deploy()
    wait_ready(deployed_model)

if __name__ == "__main__":
    main()
