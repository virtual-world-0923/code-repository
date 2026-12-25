"""全局配置参数：控制短期记忆预算、长期记忆权重与淘汰阈值"""

# === 短期记忆配置 ===
CONTEXT_WINDOW_LIMIT = 2400      # 模拟模型总上下文 Token 上限
RESERVED_OUTPUT_TOKENS = 400     # 为模型单轮生成预留的 Token
SUMMARY_BUDGET_TOKENS = 350      # 摘要区预算
SLIDING_WINDOW_MAX_TURNS = 3     # 滑窗最多保留最近 N 轮消息
TOOL_OUTPUT_MAX_CHARS = 900      # 单条工具输出最大保留字符数（超出则首尾裁剪）
TOOL_HEAD_CHARS = 350            # 工具输出头部保留字符数
TOOL_TAIL_CHARS = 450            # 工具输出尾部保留字符数

# === 长期记忆配置 ===
MAX_LONG_TERM_MEMORIES = 10      # 长期记忆最大槽位数（故意设小以触发淘汰机制）
TIME_DECAY_LAMBDA = 0.08         # 时间衰减系数 (指数衰减 exp(-lambda * days))
RETRIEVAL_TOP_K = 4              # 默认召回 Top-K 条记忆

# 多因子检索权重
WEIGHT_DENSE = 0.35              # 语义向量相似度权重
WEIGHT_BM25 = 0.30               # 关键词/BM25 精确匹配权重
WEIGHT_RECENCY = 0.15            # 时间新鲜度权重
WEIGHT_IMPORTANCE = 0.15         # 基础重要度权重
WEIGHT_FREQUENCY = 0.05          # 访问频次加权
