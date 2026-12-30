"""领域对象：只描述业务数据，不处理外部 I/O。"""
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field  # 数据校验与设置管理库


def now_utc():
    return datetime.now(timezone.utc)

class MemoryKind(str, Enum):
    SEMANTIC="semantic"; EPISODIC="episodic"; PROCEDURAL="procedural"; REFLECTION="reflection"
class MemoryStatus(str, Enum):
    ACTIVE="active"; SUPERSEDED="superseded"; ARCHIVED="archived"
class TaskStatus(str, Enum):
    PENDING="pending"; RUNNING="running"; COMPLETED="completed"; FAILED="failed"
class StepStatus(str, Enum):
    PENDING="pending"; RUNNING="running"; COMPLETED="completed"; FAILED="failed"

class User(BaseModel):
    user_id: str
    created_at: datetime = Field(default_factory=now_utc)
    metadata: dict[str, Any] = Field(default_factory=dict)

class Session(BaseModel):
    session_id: str
    user_id: str
    created_at: datetime = Field(default_factory=now_utc)
    status: str = "active"
    summary: str = ""

class Message(BaseModel):
    message_id: str
    user_id: str
    session_id: str
    role: str
    content: str
    created_at: datetime = Field(default_factory=now_utc)
    metadata: dict[str, Any] = Field(default_factory=dict)

class Memory(BaseModel):
    model_config = ConfigDict(use_enum_values=True) # 当字段类型是枚举（Enum）时，自动把枚举对象转换成它底层的实际值（如字符串或数字）存入属性中，而不是保留枚举包装对象。
    memory_id: str                                                        # 记忆 ID
    user_id: str                                                          # 记忆所属用户 ID
    memory_kind: MemoryKind                                               # 记忆类型  
    """
    类型	     中文	    作用	                  示例
    Semantic	语义记忆	保存事实、知识、偏好	   用户喜欢 Python
    Episodic	情景记忆	保存经历和事件	           用户昨天完成项目
    Procedural	程序记忆	保存方法和操作流程	       项目测试需要先安装依赖
    Reflection	反思记忆	保存经验和反思	           上次任务失败是因为参数错误
    """

    memory_domain: str                                                    # 记忆所属领域 
    """进一步描述这条记忆具体属于哪个主题或业务领域
    注意，它和 memory_kind 不一样。

    举个例子：

    用户说：
    我喜欢使用 Python，平时主要从事后端开发。

    可以提取出两条记忆：
    memory_kind	      memory_domain	   content
    Semantic	      preference	   用户喜欢 Python
    Semantic	      work	           用户主要从事后端开发
    两条都是 Semantic Memory，但是所属领域不同。

    可以把它们理解为：
    - memory_kind：记忆的类型。
    - memory_domain：记忆的主题分类。

    常见的domain 可以有：
    domain	        含义	        示例
    profile     	个人信息	    用户的职业
    preference	    用户偏好        喜欢 Python
    interest	    用户兴趣        对 Agent 感兴趣
    work	        工作信息	    从事后端开发
    project     	项目信息	    正在开发 Agent
    relationship	人际关系	    同事、朋友
    goal	        目标	        学习 Agent 架构
    skill	        技能	        熟悉 Python
    为什么需要？

    假设用户问：
    我有哪些技术偏好？

    系统可以优先检索：
    memory_domain="preference"


    如果用户问：
    我正在做什么项目？

    可以优先检索：
    memory_domain="project"


    本质：memory_domain 用于细分记忆主题，帮助 Agent 更精确地组织和检索记忆。
    
    """

    content: str                                                          # 记忆内容
    summary: str = ""                                                     # 记忆摘要  
    """
    含义：对记忆内容进行简短概括，方便快速理解和检索。

    例如：
    content = '''
    用户正在使用 Python 3.11 开发 Agent 项目。
    项目使用 PostgreSQL 保存数据。
    目前正在研究 Agent 的长期记忆机制。
    '''

    summary = "用户使用 Python 开发 Agent，研究长期记忆机制。"


    为什么需要单独保存 summary？

    假设系统有 10000 条记忆。
    如果每次检索都需要读取完整的记忆内容，会增加处理成本。
    可以先通过摘要快速判断记忆是否相关，再决定是否需要读取完整内容。

    summary 还可以用于：
    - 记忆列表展示。
    - 快速检索。
    - Prompt 压缩。
    - 记忆聚合。
    - 记忆去重辅助判断。
    """

    confidence: float = 0.9                                               # 记忆可信度 
    """
    含义：系统对这条记忆真实性或提取准确性的信任程度。

    通常使用 0～1 之间的数值。

    例如：
    confidence	含义
    0.99	    非常确定
    0.90	    比较确定
    0.70	    有一定把握
    0.50	    不太确定
    0.20	    很不确定
    举个例子。

    用户明确说：
    我使用 Python 3.11。

    可以记录：
    confidence = 0.99


    但如果用户说：
    我可能准备学习 Python。

    系统提取为：
    用户可能对 Python 感兴趣。

    可以记录：
    confidence = 0.70


    为什么需要？

    假设 Agent 检索到两条记忆：
    记忆	                confidence
    用户使用 Python          0.99
    用户可能使用 Java	     0.40
    当两条记忆发生冲突时，可信度可以作为判断依据之一。

    但要注意：

    confidence 不等于事实真实程度。

    它只是系统对信息的信任评估，LLM 也可能对错误信息给出很高的置信度。
    """

    importance: float = 0.5                                               # 记忆重要程度   
    """
    含义：判断这条记忆对用户或 Agent 是否重要。

    同样通常使用 0～1 之间的数值。

    例如：
    记忆	                    importance
    用户的职业是程序员           0.95
    用户长期使用 Python         0.90
    用户正在学习 Agent	        0.90
    用户昨天吃了什么午餐        0.10
    为什么需要？

    假设 Agent 的长期记忆中有 10000 条记录，但每次只能向 Prompt 注入 5 条。

    系统就需要考虑哪些记忆更值得保留和使用。

    importance 可以参与：
    1. 记忆检索排序。
    2. 记忆保留策略。
    3. 记忆淘汰策略。
    4. Prompt 注入优先级。
    5. 记忆巩固策略。
    这里要特别区分：
    - confidence：这条信息有多可信？
    - importance：这条信息有多重要？
    例如：
    用户昨天买了一杯咖啡。

    这件事情可能完全真实：
    confidence = 0.99
    importance = 0.10


    而：
    用户的职业是医生。

    如果是根据间接信息推测出来的：
    confidence = 0.60
    importance = 0.95


    它可能非常重要，但可信度还不够高。

    本质：confidence 衡量可信程度，importance 衡量保留价值。
    """      
    
    status: MemoryStatus = MemoryStatus.ACTIVE                            # 记忆状态  
    """
    状态	        含义
    ACTIVE	        正常有效，可以参与检索
    ARCHIVED	    已归档
    SUPERSEDED	    已被新记忆替代
    """

    tags: list[str] = Field(default_factory=list)                         # 记忆标签  
    """
    含义：给记忆添加多个关键词标签，方便分类和检索。

    例如：

    用户说：
    我正在使用 Python 开发 Agent 项目。

    可以生成：
    tags = [
        "Python",
        "Agent",
        "开发",
        "编程",
        "技术学习"
    ]


    tags 和 entities 有什么区别？

    这是一个容易混淆的地方。
    对比	    entities	                    tags
    作用	    标记具体实体	                 标记主题和关键词
    内容	    人、组织、技术、地点等	          主题、领域、属性
    示例	    Python、OpenAI、PostgreSQL	    编程、AI、技术学习
    主要用途	实体关联、知识图谱	              分类、关键词检索
    例如：
    entities = [
        "Python",
        "PostgreSQL",
        "Agent"
    ]

    tags = [
        "编程",
        "数据库",
        "人工智能",
        "项目开发"
    ]


    本质：tags 是帮助记忆分类和检索的关键词集合。
    """                             

    entities: list[str] = Field(default_factory=list)                     # 记忆关联的实体
    """记忆关联的实体
    例如，用户说：
        我正在使用 Python 3.11 开发一个 Agent 项目，使用 PostgreSQL 保存数据。
    提取出的记忆可能是：
        Memory(
        content="用户正在使用 Python 3.11 开发 Agent 项目，并使用 PostgreSQL 保存数据。",
        entities=[
            "Python",
            "Python 3.11",
            "Agent",
            "PostgreSQL"
        ]
    )
    """                                                        
    
    source_refs: list[str] = Field(default_factory=list)                  # 记忆来源引用 
    """记录这条记忆是从哪些原始对话或事件中提取出来的
    例如：

    用户在 Session A 中说：
    我喜欢使用 Python。

    系统提取出一条记忆：
    Memory(
        content="用户喜欢使用 Python",
        source_refs=[
            "session_001"
        ]
    )


    后来用户在 Session B 中又说：
    我平时开发主要使用 Python。

    系统发现这两条信息表达相同的意思，于是更新原来的记忆：
    Memory(
        content="用户喜欢使用 Python",
        source_refs=[
            "session_001",
            "session_002"
        ]
    )


    这样就知道这条记忆有两个来源。
    """

    related_memory_ids: list[str] = Field(default_factory=list)           # 关联记忆 ID  
    """含义：记录与当前记忆相关的其他记忆的 ID。

    例如，系统中有三条记忆：
    Memory A
    用户正在学习 Python。
    ID: memory_001

    Memory B
    用户正在学习 Agent 开发。
    ID: memory_002

    Memory C
    用户正在使用 Python 开发 Agent。
    ID: memory_003

    关联关系示意
    memory_001 ⇆ memory_003
    memory_002 ⇆ memory_003


    例如：
    Memory(
        memory_id="memory_003",
        content="用户正在使用 Python 开发 Agent",
        related_memory_ids=[
            "memory_001",
            "memory_002"
        ]
    )

    这样，检索到 memory_003 时，就可以进一步找到与它有关的其他记忆。
    """

    created_at: datetime = Field(default_factory=now_utc)                 # 记忆创建时间                                       
    updated_at: datetime = Field(default_factory=now_utc)                 # 记忆最后更新时间                                       
    access_count: int = 0                                                 # 记忆访问次数       
    version: int = 1                                                      # 记忆版本号  

class TaskStep(BaseModel):
    step_id: str
    task_id: str
    order: int
    description: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: str | None = None

class Task(BaseModel):
    task_id: str
    user_id: str
    session_id: str
    goal: str
    status: TaskStatus = TaskStatus.PENDING
    steps: list[TaskStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=now_utc)
    updated_at: datetime = Field(default_factory=now_utc)

class ToolExecution(BaseModel):
    execution_id: str
    task_id: str
    step_id: str
    tool_name: str
    arguments: dict[str, Any]
    result: Any
    idempotency_key: str
    created_at: datetime = Field(default_factory=now_utc)

class LLMRequest(BaseModel):
    operation: str
    call_id: str
    system_prompt: str
    user_prompt: str
    input_fingerprint: str
class LLMResponse(BaseModel):
    operation: str
    call_id: str
    output: dict[str, Any]
