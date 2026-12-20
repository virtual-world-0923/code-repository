"""Agent 核心闭环实现：Planning -> Memory -> Tool Use -> Execution -> Reflection/Consolidation"""
from typing import Dict, Any, List
from LLM.agent.agent_memory_lab.schemas import MemoryItem
from LLM.agent.agent_memory_lab.short_term_memory import ShortTermMemory
from LLM.agent.agent_memory_lab.long_term_memory import LongTermMemory
from LLM.agent.agent_memory_lab.tools import MockToolbox, tools_schema


class OpsAgent:
    def __init__(self, long_term_mem: LongTermMemory, toolbox: MockToolbox, session_id: str):
        self.system_prompt = (
            "你是企业级 DevOps 智能排障助理 OpsAgent。"
            "严格遵守安全规范：生产库禁止全表锁，排查超时问题优先检查分区过滤条件与日志尾部报错。"
        )
        self.ltm = long_term_mem
        self.toolbox = toolbox
        self.stm = ShortTermMemory(self.system_prompt, tools_schema, session_id=session_id)
        self.turn_counter = 0

    def start_new_session(self, session_id: str):
        """切换新会话：短期记忆重置，长期记忆持久化保留"""
        self.stm = ShortTermMemory(self.system_prompt, tools_schema, session_id=session_id)
        self.turn_counter = 0

    def run_turn(self, step_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行单轮完整 Agent 闭环"""
        self.turn_counter += 1
        user_msg = step_data["user_input"]

        # 1. 更新结构化工作状态 (WorkingState / Scratchpad)
        if "goal" in step_data:
            self.stm.working_state.current_goal = step_data["goal"]
        if "plan_steps" in step_data:
            self.stm.working_state.plan_steps = step_data["plan_steps"]
            self.stm.working_state.current_step_idx = 0
        if "add_constraint" in step_data:
            c = step_data["add_constraint"]
            if c not in self.stm.working_state.active_constraints:
                self.stm.working_state.active_constraints.append(c)

        # 2. 追加用户消息（保护 Append-Only 前缀缓存）
        self.stm.add_message("user", user_msg, self.turn_counter)

        # 3. 长期记忆：多因子混合检索
        retrieved:list[tuple[MemoryItem,dict[str,str]]] = self.ltm.hybrid_retrieve(user_msg)
        ltm_block:str = self.ltm.format_for_prompt(retrieved)
        """ ltm_block
        '- [SEMANTIC|v1|score=0.5651] 生产库严禁执行全表锁或无分区过滤的大表扫描
        - [PROCEDURAL|v1|score=0.2952] 排查 5xx 错误时先调用 get_service_status 再调用 read_logs
        - [SEMANTIC|v1|score=0.2712] order-svc 服务的负责团队为交易核心组，值班人 Alice
        - [SEMANTIC|v1|score=0.2704] 周报和故障复盘要求结论先行，控制字数在 300 字以内'
        """
        # 4. 规划阶段：组装上下文并观测 Prefix Cache 命中率
        ctx_info = self.stm.build_prompt_context(ltm_block)

        # 5. 工具使用与执行 (Tool Use & Execution)
        tool_events = []
        for tool_call in step_data.get("tool_calls", []):
            t_name = tool_call["name"]
            t_args = tool_call["args"]
            self.stm.add_message("assistant", f"调用工具 {t_name} 参数={t_args}", self.turn_counter)
            raw_output = self.toolbox.execute(t_name, t_args)
            trunc_info = self.stm.add_message("tool", raw_output, self.turn_counter, tool_name=t_name)
            tool_events.append({
                "tool": t_name,
                "raw_chars": len(raw_output),
                "stored_chars": trunc_info["stored_chars"],
                "truncated": trunc_info["truncated"],
            })
            if t_name == "run_sql" and "created_at" in str(t_args):
                self.stm.working_state.key_artifacts["last_valid_sql"] = t_args.get("sql")

        # 推进工作状态步骤
        if self.stm.working_state.plan_steps:
            self.stm.working_state.current_step_idx = min(
                len(self.stm.working_state.plan_steps) - 1,
                self.stm.working_state.current_step_idx + 1
            )

        # 6. 助手回复（追加到末尾）
        reply = step_data["expected_reply"]
        self.stm.add_message("assistant", reply, self.turn_counter)

        # 7. 反思与长期记忆巩固 / 冲突更新
        consolidation_log = None
        if "consolidate" in step_data:
            c_data = step_data["consolidate"]
            consolidation_log = self.ltm.consolidate_episode(
                session_id=self.stm.working_state.session_id,
                event_summary=c_data["episode"],
                extracted_rule=c_data.get("rule"),
                importance=c_data.get("importance", 0.8),
                tags=c_data.get("tags", []),
            )

        conflict_log = None
        if "semantic_update" in step_data:
            su = step_data["semantic_update"]
            conflict_log = self.ltm.upsert_semantic_with_conflict_resolution(
                content=su["content"],
                subject=su["subject"],
                predicate=su["predicate"],
                obj=su["obj"],
                importance=su.get("importance", 0.9),
                tags=su.get("tags", []),
                session_id=self.stm.working_state.session_id,
            )

        return {
            "turn": self.turn_counter,
            "context_stats": ctx_info["stats"],
            "retrieved_memories": [
                {"id": m.id, "type": m.memory_type, "score": s["final"], "content": m.content[:45]}
                for m, s in retrieved
            ],
            "tool_events": tool_events,
            "consolidation_log": consolidation_log,
            "conflict_log": conflict_log,
            "reply": reply,
            "working_state": self.stm.working_state.to_prompt_block(),
            "rolling_summary": self.stm.rolling_summary,
        }
