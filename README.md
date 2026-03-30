# AutoForge: Automated Environment Synthesis for Agentic Reinforcement Learning

这是论文 "AutoForge: Automated Environment Synthesis for Agentic Reinforcement Learning" (arXiv:2512.22857) 的非官方复现。

## 概述

AutoForge 是一个自动化的环境合成框架，用于训练基于LLM的智能体。它通过自动生成可验证的高难度任务，解决了Agentic RL中缺乏大规模高质量训练数据的问题。

### 核心特性

1. **自动化环境合成** - 从工具文档自动生成可执行的模拟环境
2. **工具依赖图** - 构建工具之间的依赖关系，用于生成复杂任务
3. **任务自动生成** - 生成具有ground-truth的高难度任务
4. **ERPO算法** - 环境级强化学习优化算法

## 安装

```bash
# 基础安装
pip install -e .

# 包含训练依赖
pip install -e ".[train]"

# 包含VitaBench支持
pip install -e ".[vitabench]"

# 完整安装
pip install -e ".[all]"
```

## 项目结构

```
autoforge/
├── src/autoforge/
│   ├── synthesis/          # 环境合成模块
│   │   ├── state_generator.py      # 状态结构生成
│   │   ├── function_generator.py   # 工具函数生成
│   │   └── environment_synthesizer.py  # 主合成器
│   │
│   ├── tool_graph/         # 工具图模块
│   │   ├── tool_graph.py           # 工具依赖图
│   │   ├── sequence_generator.py   # 序列生成器
│   │   └── reasoning_node.py       # 推理节点
│   │
│   ├── task_gen/           # 任务生成模块
│   │   └── task_generator.py       # 任务生成器
│   │
│   ├── erpo/               # ERPO算法模块
│   │   ├── config.py               # 配置
│   │   ├── rollout.py              # User-Centric Rollout
│   │   ├── meu.py                  # Masked Erroneous User
│   │   ├── advantage.py            # 环境级优势估计
│   │   └── erpo.py                 # 主算法
│   │
│   └── utils/              # 工具函数
│
├── example.py              # 使用示例
└── pyproject.toml          # 项目配置
```

## 模块详解

### 1. 环境合成 (Environment Synthesis)

**核心思想**: 环境 ε = (S, F)，其中 S 是状态（数据库），F 是操作函数集（工具）。

```python
from autoforge.synthesis import EnvironmentSynthesizer

synthesizer = EnvironmentSynthesizer(llm_client=client)

# 从工具文档生成环境
environment = synthesizer.synthesize_from_docs(tool_docs)

# 或使用VitaBench环境
environment = synthesizer.synthesize_from_vitabench("delivery")
```

**状态结构**:
```python
state_structure = {
    "users": {"id": str, "name": str, "balance": float},
    "orders": {"id": str, "user_id": str, "status": str},
    ...
}
```

### 2. 工具序列生成 (Tool-Sequence Generation)

**核心算法**:
1. 构建工具依赖图 G = (V, E)
2. 通过随机游走采样序列
3. 合并多个序列，移除冗余
4. 插入推理节点
5. 添加边构建DAG

```python
from autoforge.tool_graph import ToolGraph, ToolSequenceGenerator

# 构建工具图
tool_graph = ToolGraph(llm_client=client)
for tool in tools:
    tool_graph.add_node(ToolNode(...))
tool_graph.build_edges()

# 生成复杂序列
generator = ToolSequenceGenerator(tool_graph)
sequence = generator.generate_complex_sequence(
    num_base_sequences=2,
    max_length=8,
    add_reasoning=True,
)
```

**推理节点类型**:
- `aggregate`: 聚合结果 (sum, count, avg)
- `compare`: 比较值 (max, min, sort)
- `filter`: 条件过滤
- `extract`: 字段提取
- `decide`: 决策判断

### 3. 任务生成 (Task Generation)

**输出格式**: Dₖ = (Qₖ, Sₖ, Sₖ*, F)
- Qₖ: 任务描述（自然语言）
- Sₖ: 初始状态
- Sₖ*: 期望最终状态
- F: 可用工具集

```python
from autoforge.task_gen import TaskGenerator

generator = TaskGenerator(environment, llm_client=client)

# 生成单个任务
task = generator.generate_task(tool_sequence, user_profile)

# 批量生成
tasks = generator.generate_batch(sequences)
```

### 4. ERPO算法

**核心组件**:

#### 4.1 User-Centric Rollout
```
User Agent → Policy Agent → Environment → Policy Agent → User Agent → ...
```

用户主导交互，策略Agent响应并调用工具。

#### 4.2 Interleaved Thinking
保留跨轮次的推理内容：
```
<thinking>分析用户需求...</thinking>
我来帮您搜索附近的餐厅。
```

#### 4.3 Masked Erroneous User (MEU)
识别并过滤用户Agent错误导致的失败轨迹：
```python
from autoforge.erpo import MaskedErroneousUser

meu = MaskedErroneousUser(llm_client=client, threshold=0.7)
masks = meu.compute_meu_mask(trajectories, task_descriptions)
# masks: [1.0, 0.0, 1.0, ...]  # 0.0表示用户错误，排除训练
```

#### 4.4 Environment-level Advantage
```python
# 标准GRPO
A = (r - μ_group) / σ_group

# ERPO (更稳定)
A = (r - μ_group) / σ_env
```

### 5. 完整训练流程

```python
from autoforge.erpo import ERPO, ERPOConfig

config = ERPOConfig(
    policy_model="Qwen/Qwen2.5-7B-Instruct",
    user_model="Qwen/Qwen2.5-7B-Instruct",
    num_epochs=3,
    batch_size=8,
    group_size=8,
    meu_enabled=True,
    interleaved_thinking=True,
    environment_level_normalization=True,
)

erpo = ERPO(config, environment, llm_client=client)

# 训练
results = erpo.train(tasks)

# 评估
eval_results = erpo.evaluate(test_tasks)
```

## 与VitaBench的关系

AutoForge可以使用VitaBench作为基础环境：

| AutoForge模块 | VitaBench对应 |
|--------------|---------------|
| Environment | `environment/environment.py` |
| State (DB) | `environment/db.py` |
| Tools | `domains/*/tools/` |
| User Agent | `user/user_simulator.py` |
| Policy Agent | `agent/llm_agent.py` |
| Orchestrator | `orchestrator/orchestrator.py` |
| Evaluator | `evaluator/evaluator_traj.py` |

## 运行示例

```bash
# 生成任务
python example.py --domain delivery --num-tasks 100

# 完整训练
python example.py --domain delivery --train --epochs 3 \
    --enable-meu --enable-thinking \
    --api-key YOUR_API_KEY

# 使用VitaBench环境
python example.py --use-vitabench --domain delivery --train
```

## 引用

如果这个项目对你有帮助，请引用原论文：

```bibtex
@article{autoforge2024,
  title={AutoForge: Automated Environment Synthesis for Agentic Reinforcement Learning},
  author={Cai, Shihao and Fang, Runnan and Wu, Jialong and others},
  journal={arXiv preprint arXiv:2512.22857},
  year={2024}
}
```

## License

MIT License
