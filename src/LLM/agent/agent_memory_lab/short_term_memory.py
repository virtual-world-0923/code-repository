"""短期记忆模块：
1. 上下文拼接与前缀缓存 (KV Cache) 对齐
2. 滑窗控制与超长工具消息首尾裁剪
3. 增量滚动摘要与树状递归摘要
4. 结构化工作状态 (WorkingState / Scratchpad)
"""
import hashlib
from typing import Any, Dict, List, Tuple

from LLM.agent.agent_memory_lab import config
from LLM.agent.agent_memory_lab.schemas import Message, WorkingState


class ShortTermMemory:
    def __init__(self, system_prompt: str, tool_schemas: List[Dict[str, Any]], session_id: str):
        self.system_prompt = system_prompt.strip()
        # 关键点：对工具声明按 name 固定排序，确保每次请求的 Prefix 序列完全一致！
        self.tool_schemas = sorted(tool_schemas, key=lambda x: x["name"])
        self.fixed_prefix = self._build_fixed_prefix() # 创建固定 SYSTEM PROMPT、TOOLS 头
        self._last_prefix_hash = "" # 固定头的哈希值，用于比对固定头是否有变动
        self._last_prefix_tokens = 0 # 固定头的token数量

        self.working_state = WorkingState(session_id=session_id)
        self.rolling_summary: str = ""
        self.messages: List[Message] = []
        self.archived_messages: List[Message] = []

    def _build_fixed_prefix(self) -> str:
        tools_text = "\n".join(
            f"- {t['name']}({', '.join(t.get('params', []))}): {t['description']}"
            for t in self.tool_schemas
        )
        return f"=== SYSTEM PROMPT ===\n{self.system_prompt}\n\n=== TOOLS ===\n{tools_text}"

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 2 + 4) # 整除	返回商的向下取整结果。中文大概1.5个字1 个 Token，+4是模拟固定开销（比如消息包裹符、角色前缀、特殊控制位等余量）


    def truncate_tool_output(self, raw_output: str) -> Tuple[str, bool]:
        """消息裁剪：对超长工具输出采用【头部元信息 + 尾部报错断言】保留策略"""
        max_chars = config.TOOL_OUTPUT_MAX_CHARS
        if len(raw_output) <= max_chars:
            return raw_output, False

        head = raw_output[:config.TOOL_HEAD_CHARS]
        tail = raw_output[-config.TOOL_TAIL_CHARS:]
        removed_count = len(raw_output) - config.TOOL_HEAD_CHARS - config.TOOL_TAIL_CHARS
        truncated = (
            f"{head}\n"
            f"... [消息裁剪: 已省略中间 {removed_count} 字符的低价值冗余日志] ...\n"
            f"{tail}"
        )
        return truncated, True

    def add_message(self, role: str, content: str, turn_id: int,
                    tool_call_id: str = None, tool_name: str = None) -> Dict[str, Any]:
        """在末尾追加消息（Append-Only，保护前缀缓存），超长工具返回自动裁剪"""
        truncated_flag = False # 内容是否缩短
        if role == "tool":
            content, truncated_flag = self.truncate_tool_output(content)

        msg = Message(
            role=role,
            content=content,
            turn_id=turn_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name
        )
        self.messages.append(msg)
        return {"truncated": truncated_flag, "stored_chars": len(content)}

    def incremental_summarize(self, evicted_msgs: List[Message]) -> str:
        """增量滚动摘要：将上一轮已有摘要与新挤出的消息合并压缩"""
        if not evicted_msgs:
            return self.rolling_summary
        bullet_points = []
        for m in evicted_msgs:
            snippet = m.content.replace("\n", " ")[:60]
            bullet_points.append(f"[T{m.turn_id} {m.role}] {snippet}")
        new_chunk = " | ".join(bullet_points)
        if not self.rolling_summary:
            self.rolling_summary = f"早期对话摘要: {new_chunk}"
        else:
            # 模拟滚动合并并控制长度
            combined = f"{self.rolling_summary} -> {new_chunk}"
            if len(combined) > config.SUMMARY_BUDGET_TOKENS * 2:
                combined = "..." + combined[-(config.SUMMARY_BUDGET_TOKENS * 2 - 3):]
            self.rolling_summary = combined
        return self.rolling_summary

    def tree_summarize(self, texts: List[str], chunk_size: int = 2) -> Dict[str, Any]:
        """树状递归摘要（模拟 RAPTOR 多粒度压缩）：叶节点 -> 中间层 -> 根节点"""
        if not texts:
            return {"root": "", "levels": []}
        levels = [[t[:50] for t in texts]]
        current = levels[0]
        while len(current) > 1:
            next_level = []
            for i in range(0, len(current), chunk_size):
                group = current[i:i + chunk_size]
                merged = " + ".join(g[:30] for g in group)
                next_level.append(f"节点摘要({merged})")
            levels.append(next_level)
            current = next_level
        return {"root": current[0], "levels": levels}

    def apply_sliding_window(self, history_token_budget: int) -> List[Message]:
        """滑窗法：保留最近 N 轮/K Token 历史，避免工具调用配对断裂，被挤出的消息进入摘要"""
        kept: List[Message] = []
        evicted: List[Message] = []
        used_tokens = 0
        max_turns = config.SLIDING_WINDOW_MAX_TURNS

        latest_turn = max((m.turn_id for m in self.messages), default=0)
        min_turn_allowed = max(1, latest_turn - max_turns + 1)

        # 从后往前倒序选取
        for msg in reversed(self.messages):
            t_cost = msg.estimate_tokens()
            if msg.turn_id >= min_turn_allowed and (used_tokens + t_cost <= history_token_budget):
                kept.append(msg)
                used_tokens += t_cost
            else:
                evicted.append(msg)

        kept.reverse()
        evicted.reverse()

        # 安全校验：防止孤立的 tool 消息（没有前置 assistant tool_call）破坏配对
        if kept and kept[0].role == "tool":
            orphan = kept.pop(0)
            evicted.append(orphan)

        if evicted:
            self.archived_messages.extend(evicted)
            self.incremental_summarize(evicted)
            # 仅保留活跃窗口在内存中
            self.messages = kept

        return kept

    def build_prompt_context(self, retrieved_long_term_block: str) -> Dict[str, Any]:
        """组装最终送入 LLM 的上下文，并计算前缀缓存（KV Cache）命中情况"""
        prefix_tokens = self._estimate_tokens(self.fixed_prefix)
        prefix_hash = hashlib.md5(self.fixed_prefix.encode("utf-8")).hexdigest()[:12]

        # 计算前缀缓存命中
        cache_hit = (prefix_hash == self._last_prefix_hash)
        cache_hit_tokens = prefix_tokens if cache_hit else 0
        self._last_prefix_hash = prefix_hash
        self._last_prefix_tokens = prefix_tokens

        state_block:str = self.working_state.to_prompt_block()
        """state_block
        '[WorkingState | Session: sess_101]
        - 当前目标: 定位 order-svc 延迟飙升根因
        - 硬性约束: 生产库禁止全表锁
        - 关键产物: 无
        - 执行计划:
            [>] 1. 检查服务状态
            [ ] 2. 读取错误日志
            [ ] 3. 执行分区 SQL 诊断
            [ ] 4. 沉淀排障规则'

        """
        summary_block = f"[滚动摘要]\n{self.rolling_summary}" if self.rolling_summary else "[滚动摘要]\n(暂无)"

        # 计算留给历史消息的可用 Token 预算
        fixed_overhead = (
            prefix_tokens
            + self._estimate_tokens(state_block)
            + self._estimate_tokens(summary_block)
            + self._estimate_tokens(retrieved_long_term_block)
            + config.RESERVED_OUTPUT_TOKENS
        )
        history_budget = max(120, config.CONTEXT_WINDOW_LIMIT - fixed_overhead)
        active_msgs = self.apply_sliding_window(history_budget)

        history_text = "\n".join(f"[{m.role.upper()}|T{m.turn_id}] {m.content}" for m in active_msgs)
        full_prompt = (
            f"{self.fixed_prefix}\n\n"
            f"=== 长期记忆召回 ===\n{retrieved_long_term_block}\n\n"
            f"=== 短期记忆 ===\n{state_block}\n\n{summary_block}\n\n"
            f"=== 最近对话与工具轨迹 (Append-Only) ===\n{history_text}"
        )
        total_tokens = self._estimate_tokens(full_prompt)
        cache_hit_rate = (cache_hit_tokens / total_tokens) * 100 if total_tokens > 0 else 0.0

        return {
            "prompt": full_prompt,
            "stats": {
                "prefix_hash": prefix_hash,
                "prefix_cache_hit": cache_hit,
                "prefix_tokens": prefix_tokens,
                "total_tokens": total_tokens,
                "history_budget": history_budget,
                "kept_messages": len(active_msgs),
                "cache_hit_rate_pct": round(cache_hit_rate, 1),
            }
        }
