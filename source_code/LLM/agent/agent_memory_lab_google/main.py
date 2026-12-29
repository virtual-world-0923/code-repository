"""主运行入口：演示 3 个连续会话，完整练习 Agent 短期记忆与长期记忆全部知识点"""
import os

import json5 as json

from LLM.agent.agent_memory_lab.agent_core import OpsAgent
from LLM.agent.agent_memory_lab.long_term_memory import LongTermMemory
from LLM.agent.agent_memory_lab.tools import MockToolbox


def print_banner(title: str):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # 长期记忆
    with open(os.path.join(base_dir, "data", "initial_long_term_mem.json5"), "r", encoding="utf-8") as f:
        initial_mem = json.load(f)
    # 模拟操作
    with open(os.path.join(base_dir, "data", "practice_scenarios.json5"), "r", encoding="utf-8") as f:
        scenarios = json.load(f)
    # 模拟查询结果
    with open(os.path.join(base_dir, "data", "mock_tool_outputs.json5"), "r", encoding="utf-8") as f:
        mock_tool = json.load(f)

    toolbox = MockToolbox(mock_tool) # 创建操作
    ltm = LongTermMemory(initial_items=initial_mem) # 创建长记忆
    agent = OpsAgent(ltm, toolbox, session_id="sess_init") # 创建agent操作

    print_banner("初始化长期记忆库")
    print(f"初始活跃记忆数: {sum(1 for m in ltm.items if m.status == 'active')}")
    for m in ltm.items:
        print(f"  - \\[{m.id}|{m.memory_type}|days={m.created_days_ago}|imp={m.importance}\\] {m.content}")

    for session in scenarios["sessions"]:
        sid = session["session_id"]
        agent.start_new_session(sid)
        print_banner(f"会话 {sid}: {session['title']}")

        for step in session["turns"]:
            res = agent.run_turn(step)
            st = res["context_stats"]
            print(f"\n--- Turn {res['turn']} | PrefixCacheHit={st['prefix_cache_hit']} "
                  f"| HitRate={st['cache_hit_rate_pct']}% | Tokens={st['total_tokens']} ---")
            print(f"  [用户] {step['user_input']}")

            print("  [多因子检索 Top 命中]")
            for rm in res["retrieved_memories"]:
                print(f"    * ({rm['score']}) [{rm['type']}] {rm['content']}...")

            for te in res["tool_events"]:
                status = "已首尾裁剪" if te["truncated"] else "完整保留"
                print(f"  [工具执行] {te['tool']} | 原始 {te['raw_chars']} 字符 -> 存储 {te['stored_chars']} 字符 ({status})")

            if res["consolidation_log"]:
                print(f"  [经验巩固] {res['consolidation_log']}")
            if res["conflict_log"]:
                print(f"  [冲突消解与版本更新] {res['conflict_log']}")
            if res["rolling_summary"]:
                print(f"  [增量滚动摘要] {res['rolling_summary']}")

            print(f"  [Agent 回复] {res['reply']}")

        # 会话末额外演示树状递归摘要
        if sid == "sess_101":
            print("\n  [附加演示: 树状递归摘要 (Tree Summarization)]")
            tree = agent.stm.tree_summarize([
                "用户请求排查订单表超时",
                "读取超长日志并裁剪掉冗余安装信息",
                "首次全表扫描 SQL 执行超时",
                "加上 created_at 分区过滤后查询成功"
            ])
            print(f"    根节点全局摘要: {tree['root']}")
            print(f"    层级数量: {len(tree['levels'])}")

    print_banner("全部会话结束后的长期记忆库状态（含 superseded / expired 追溯）")
    for m in ltm.items:
        print(f"  - [{m.id}|{m.memory_type}|v{m.version}|{m.status}|cnt={m.access_count}] {m.content}")


if __name__ == "__main__":
    main()
