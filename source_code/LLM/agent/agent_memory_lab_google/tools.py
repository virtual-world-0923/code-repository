"""模拟运维工具集：提供工具声明（Schema）与执行接口"""
import json
from typing import Dict, Any, List


# 固定在提示词前缀里的工具清单，在多轮对话中通常每次请求都会一起发给 LLM
# 工具契约（Tool Schema），告诉模型有哪些外部能力可调用、叫什么名字、需要什么参数、各自干什么
# tools_schema 拼进 fixed_prefix 一起算哈希，是为了用纯文本模拟推理层的 Prefix Caching / KV Cache 机制
# 顶层 tools 加上 system 消息会组成请求最前面的固定 Token 块,只要这俩的顺序和内容不变，后面 messages 末尾只追加新消息，就能复用缓存；一旦改了 tools 的顺序或增删字段，缓存就会失效
tools_schema: List[Dict[str, Any]] = [
    {
        "name": "get_service_status",
        "params": ["service_name"],
        "description": "查询指定微服务的健康状态、实例数与近期错误率"
    },
    {
        "name": "read_logs",
        "params": ["service_name", "lines"],
        "description": "读取指定微服务的近期终端运行日志（可能非常长）"
    },
    {
        "name": "run_sql",
        "params": ["sql"],
        "description": "在只读从库执行 SQL 诊断查询（生产库严禁全表扫描或加锁）"
    }
]


class MockToolbox:
    def __init__(self, mock_data: dict):
        self.mock_data = mock_data

    def execute(self, tool_name: str, args: Dict[str, Any]) -> str:
        if tool_name == "run_sql":
            sql = args.get("sql", "").lower()
            if "created_at" in sql:
                return self.mock_data["sql_partitioned_ok"]
            return self.mock_data["sql_full_scan_timeout"]

        if tool_name == "read_logs":
            return self.mock_data["long_error_log"]

        if tool_name == "get_service_status":
            svc = args.get("service_name", "order-svc")
            return self.mock_data["service_status"].get(svc, f"服务 {svc} 状态正常")

        return f"未知工具: {tool_name}"
