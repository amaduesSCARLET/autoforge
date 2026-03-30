"""
例子二：ERPO训练完整流程

这个脚本展示了一批数据如何被用于 ERPO 训练：
1. 加载训练数据
2. User-Centric Rollout (用户主导的交互)
3. 计算奖励
4. MEU过滤 (识别用户错误)
5. 环境级优势估计
6. 策略更新

运行: python examples/erpo_training_example.py
"""

import json
import random
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum

# 简单的numpy替代实现
class np:
    @staticmethod
    def array(x):
        return list(x)

    @staticmethod
    def mean(x):
        x = list(x)
        return sum(x) / len(x) if x else 0

    @staticmethod
    def std(x):
        x = list(x)
        if len(x) < 2:
            return 0
        mean = sum(x) / len(x)
        variance = sum((xi - mean) ** 2 for xi in x) / len(x)
        return math.sqrt(variance)

    @staticmethod
    def exp(x):
        if isinstance(x, list):
            return [math.exp(xi) for xi in x]
        return math.exp(x)

    @staticmethod
    def clip(x, min_val, max_val):
        if isinstance(x, list):
            return [max(min_val, min(max_val, xi)) for xi in x]
        return max(min_val, min(max_val, x))

    @staticmethod
    def minimum(a, b):
        if isinstance(a, list):
            return [min(ai, bi) for ai, bi in zip(a, b)]
        return min(a, b)

# ============================================================================
# 数据结构定义
# ============================================================================

class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    role: MessageRole
    content: str
    tool_calls: Optional[List[Dict]] = None
    thinking: Optional[str] = None  # Interleaved Thinking


@dataclass
class Trajectory:
    """一条完整的交互轨迹"""
    task_id: str
    messages: List[Message] = field(default_factory=list)
    tool_calls: List[Dict] = field(default_factory=list)
    final_reward: float = 0.0
    success: bool = False
    thinking_history: List[str] = field(default_factory=list)


@dataclass
class TrainingTask:
    """训练任务"""
    id: str
    description: str
    initial_state: Dict
    expected_state: Dict
    tools: List[str]


# ============================================================================
# 模拟环境（复用例子一的环境）
# ============================================================================

class MockEnvironment:
    def __init__(self, initial_state):
        self.state = json.loads(json.dumps(initial_state))
        self.order_counter = 0

    def reset(self, state):
        self.state = json.loads(json.dumps(state))
        self.order_counter = 0

    def use_tool(self, tool_name, **kwargs):
        """执行工具调用"""
        if tool_name == "search_restaurants":
            return [{"id": "R001", "name": "川味小馆", "cuisine": "川菜"}]
        elif tool_name == "get_restaurant_menu":
            return [
                {"id": "D001", "name": "宫保鸡丁", "price": 38.0},
                {"id": "D002", "name": "麻婆豆腐", "price": 28.0},
            ]
        elif tool_name == "create_order":
            self.order_counter += 1
            order_id = f"ORDER_{self.order_counter:04d}"
            items = kwargs.get("items", [])
            total = 66.0  # 简化计算
            self.state["orders"][order_id] = {
                "id": order_id,
                "status": "pending",
                "total": total,
                "user_id": kwargs.get("user_id"),
            }
            return {"order_id": order_id, "total": total}
        elif tool_name == "pay_order":
            order_id = kwargs.get("order_id")
            if order_id in self.state["orders"]:
                self.state["orders"][order_id]["status"] = "paid"
                self.state["users"]["U001"]["balance"] -= self.state["orders"][order_id]["total"]
                return {"success": True}
            return {"success": False}
        return {}

    def get_state(self):
        return json.loads(json.dumps(self.state))


# ============================================================================
# 第一步：加载训练数据
# ============================================================================

print("=" * 70)
print("ERPO 训练流程演示")
print("=" * 70)

print("\n【第一步】加载训练数据")
print("-" * 50)

# 模拟加载的训练任务
INITIAL_STATE = {
    "users": {"U001": {"id": "U001", "name": "张三", "balance": 500.0}},
    "restaurants": {"R001": {"id": "R001", "name": "川味小馆"}},
    "dishes": {
        "D001": {"id": "D001", "name": "宫保鸡丁", "price": 38.0},
        "D002": {"id": "D002", "name": "麻婆豆腐", "price": 28.0},
    },
    "orders": {},
}

# 假设从文件加载的任务
training_tasks = [
    TrainingTask(
        id="task_0001",
        description="帮我在川味小馆点一份宫保鸡丁和麻婆豆腐，然后完成支付",
        initial_state=INITIAL_STATE,
        expected_state={
            **INITIAL_STATE,
            "users": {"U001": {"id": "U001", "name": "张三", "balance": 434.0}},  # 500 - 66
            "orders": {"ORDER_0001": {"id": "ORDER_0001", "status": "paid", "total": 66.0}},
        },
        tools=["search_restaurants", "get_restaurant_menu", "create_order", "pay_order"],
    ),
    TrainingTask(
        id="task_0002",
        description="搜索附近的川菜餐厅，看看有什么好吃的",
        initial_state=INITIAL_STATE,
        expected_state=INITIAL_STATE,  # 只是查询，状态不变
        tools=["search_restaurants", "get_restaurant_menu"],
    ),
]

print(f"加载了 {len(training_tasks)} 个训练任务")
for task in training_tasks:
    print(f"  - {task.id}: {task.description[:30]}...")


# ============================================================================
# 第二步：User-Centric Rollout
# ============================================================================

print("\n【第二步】User-Centric Rollout (用户主导的交互)")
print("-" * 50)

class MockLLM:
    """模拟LLM，用于演示"""

    def generate_policy_response(self, messages, tools, thinking_history=None):
        """策略Agent生成响应"""
        # 模拟不同阶段的响应
        turn = len([m for m in messages if m.role == MessageRole.ASSISTANT])

        if turn == 0:
            return {
                "thinking": "用户想点外卖，我需要先搜索餐厅",
                "content": "好的，让我帮您搜索川味小馆。",
                "tool_calls": [{"name": "search_restaurants", "args": {"cuisine": "川菜"}}],
            }
        elif turn == 1:
            return {
                "thinking": "找到餐厅了，现在获取菜单",
                "content": "找到了川味小馆，让我看看菜单。",
                "tool_calls": [{"name": "get_restaurant_menu", "args": {"restaurant_id": "R001"}}],
            }
        elif turn == 2:
            return {
                "thinking": "有宫保鸡丁和麻婆豆腐，正是用户要的",
                "content": "菜单上有宫保鸡丁(¥38)和麻婆豆腐(¥28)，帮您下单。",
                "tool_calls": [{"name": "create_order", "args": {"user_id": "U001", "items": ["D001", "D002"]}}],
            }
        elif turn == 3:
            return {
                "thinking": "订单创建成功，现在支付",
                "content": "订单已创建，总价¥66，正在支付...",
                "tool_calls": [{"name": "pay_order", "args": {"order_id": "ORDER_0001"}}],
            }
        else:
            return {
                "thinking": "任务完成",
                "content": "支付成功！您的订单已提交，请等待配送。",
                "tool_calls": None,
            }

    def generate_user_response(self, messages, task_description):
        """用户Agent生成响应"""
        turn = len([m for m in messages if m.role == MessageRole.USER])

        if turn == 0:
            return task_description
        elif turn < 4:
            return "好的，继续"
        else:
            return "###STOP###"  # 结束信号


def run_rollout(task: TrainingTask, env: MockEnvironment, llm: MockLLM,
                enable_thinking: bool = True) -> Trajectory:
    """
    执行一次完整的 User-Centric Rollout

    流程：User发起 → Policy响应 → 工具执行 → User确认 → 循环...
    """
    env.reset(task.initial_state)
    trajectory = Trajectory(task_id=task.id)

    # 系统提示
    trajectory.messages.append(Message(
        role=MessageRole.SYSTEM,
        content=f"你是一个外卖助手。可用工具: {task.tools}"
    ))

    # 用户发起请求
    user_msg = llm.generate_user_response(trajectory.messages, task.description)
    trajectory.messages.append(Message(role=MessageRole.USER, content=user_msg))

    max_turns = 10
    for turn in range(max_turns):
        # Policy Agent 响应
        response = llm.generate_policy_response(
            trajectory.messages,
            task.tools,
            trajectory.thinking_history if enable_thinking else None
        )

        # 保存 Interleaved Thinking
        if enable_thinking and response.get("thinking"):
            trajectory.thinking_history.append(response["thinking"])

        # 添加助手消息
        trajectory.messages.append(Message(
            role=MessageRole.ASSISTANT,
            content=response["content"],
            tool_calls=response.get("tool_calls"),
            thinking=response.get("thinking"),
        ))

        # 执行工具调用
        if response.get("tool_calls"):
            for tc in response["tool_calls"]:
                result = env.use_tool(tc["name"], **tc.get("args", {}))
                trajectory.tool_calls.append({"call": tc, "result": result})
                trajectory.messages.append(Message(
                    role=MessageRole.TOOL,
                    content=json.dumps(result),
                ))

        # 用户响应
        user_response = llm.generate_user_response(trajectory.messages, task.description)

        if "###STOP###" in user_response:
            trajectory.success = True
            break

        trajectory.messages.append(Message(role=MessageRole.USER, content=user_response))

    # 计算奖励（比较最终状态与期望状态）
    final_state = env.get_state()
    trajectory.final_reward = 1.0 if compare_states(final_state, task.expected_state) else 0.0

    return trajectory


def compare_states(state1, state2):
    """比较两个状态是否匹配"""
    # 简化比较：只检查订单状态
    orders1 = state1.get("orders", {})
    orders2 = state2.get("orders", {})

    if len(orders1) != len(orders2):
        return False

    for order_id, order in orders2.items():
        if order_id not in orders1:
            return False
        if orders1[order_id].get("status") != order.get("status"):
            return False

    return True


# 运行 Rollout
env = MockEnvironment(INITIAL_STATE)
llm = MockLLM()

print("\n运行 Rollout (任务1):")
print("-" * 30)

traj1 = run_rollout(training_tasks[0], env, llm, enable_thinking=True)

print("\n对话轨迹:")
for i, msg in enumerate(traj1.messages):
    if msg.role == MessageRole.SYSTEM:
        continue
    role_name = {"user": "👤 用户", "assistant": "🤖 助手", "tool": "🔧 工具"}
    print(f"\n{role_name.get(msg.role.value, msg.role.value)}:")
    if msg.thinking:
        print(f"  [思考] {msg.thinking}")
    print(f"  {msg.content[:60]}...")
    if msg.tool_calls:
        for tc in msg.tool_calls:
            print(f"  → 调用工具: {tc['name']}")

print(f"\n轨迹统计:")
print(f"  - 总轮次: {len([m for m in traj1.messages if m.role == MessageRole.ASSISTANT])}")
print(f"  - 工具调用: {len(traj1.tool_calls)} 次")
print(f"  - 最终奖励: {traj1.final_reward}")
print(f"  - 任务成功: {traj1.success}")

# Interleaved Thinking 展示
print(f"\nInterleaved Thinking 历史:")
for i, thought in enumerate(traj1.thinking_history):
    print(f"  Turn {i+1}: {thought}")


# ============================================================================
# 第三步：批量采样 (Group Sampling)
# ============================================================================

print("\n\n【第三步】批量采样 (每个任务采样多次)")
print("-" * 50)

GROUP_SIZE = 4  # 每个任务采样4次

all_trajectories = []
task_groups = {}

for task in training_tasks:
    task_groups[task.id] = []

    for sample_idx in range(GROUP_SIZE):
        # 添加一些随机性模拟不同结果
        env = MockEnvironment(task.initial_state)
        traj = run_rollout(task, env, llm)

        # 模拟一些失败的轨迹
        if random.random() < 0.3:
            traj.final_reward = 0.0
            traj.success = False

        all_trajectories.append(traj)
        task_groups[task.id].append(traj)

print(f"总共采样 {len(all_trajectories)} 条轨迹")
print(f"  - 任务数: {len(training_tasks)}")
print(f"  - 每任务采样: {GROUP_SIZE} 次")

for task_id, trajs in task_groups.items():
    rewards = [t.final_reward for t in trajs]
    print(f"\n任务 {task_id}:")
    print(f"  奖励: {rewards}")
    print(f"  成功率: {sum(rewards)/len(rewards)*100:.0f}%")


# ============================================================================
# 第四步：MEU过滤 (识别用户错误)
# ============================================================================

print("\n\n【第四步】MEU过滤 (Masked Erroneous User)")
print("-" * 50)

def analyze_user_error(trajectory: Trajectory) -> tuple:
    """
    分析轨迹失败是否由用户错误导致

    返回: (is_user_error, confidence, reason)
    """
    if trajectory.success:
        return False, 1.0, "任务成功"

    # 检查用户消息中的错误模式
    user_messages = [m for m in trajectory.messages if m.role == MessageRole.USER]

    for i, msg in enumerate(user_messages):
        content = msg.content.lower()

        # 模式1: 用户过早结束
        if "###stop###" in content and i < len(user_messages) - 1:
            return True, 0.8, "用户过早结束对话"

        # 模式2: 用户提供矛盾信息
        if i > 0:
            prev = user_messages[i-1].content.lower()
            if ("要" in prev and "不要" in content) or ("不要" in prev and "要" in content):
                return True, 0.7, "用户信息矛盾"

        # 模式3: 用户无理要求
        if "免费" in content or "不付钱" in content:
            return True, 0.9, "用户无理要求"

    return False, 0.5, "策略错误"


# 模拟一些有用户错误的轨迹
def create_user_error_trajectory():
    """创建一个用户错误导致失败的轨迹"""
    traj = Trajectory(task_id="task_error")
    traj.messages = [
        Message(role=MessageRole.USER, content="帮我点外卖"),
        Message(role=MessageRole.ASSISTANT, content="好的，请问您想吃什么？"),
        Message(role=MessageRole.USER, content="我要川菜"),
        Message(role=MessageRole.ASSISTANT, content="找到川味小馆，要下单吗？"),
        Message(role=MessageRole.USER, content="我不要川菜了，我要粤菜"),  # 矛盾！
        Message(role=MessageRole.ASSISTANT, content="好的，让我搜索粤菜..."),
        Message(role=MessageRole.USER, content="###STOP### 算了不点了"),  # 过早结束
    ]
    traj.success = False
    traj.final_reward = 0.0
    return traj

# 添加一个用户错误轨迹
error_traj = create_user_error_trajectory()
all_trajectories.append(error_traj)

# 计算 MEU 掩码
print("\nMEU 分析结果:")
meu_masks = []
for traj in all_trajectories:
    is_error, confidence, reason = analyze_user_error(traj)

    if is_error and confidence > 0.7:
        mask = 0.0  # 排除
    else:
        mask = 1.0  # 保留

    meu_masks.append(mask)

    if not traj.success:
        status = "❌ 排除 (用户错误)" if mask == 0.0 else "✓ 保留 (策略错误)"
        print(f"  {traj.task_id}: {status} - {reason}")

print(f"\n过滤统计:")
print(f"  - 总轨迹: {len(all_trajectories)}")
print(f"  - 保留: {sum(meu_masks):.0f}")
print(f"  - 排除: {len(meu_masks) - sum(meu_masks):.0f}")


# ============================================================================
# 第五步：环境级优势估计
# ============================================================================

print("\n\n【第五步】环境级优势估计")
print("-" * 50)

def compute_grpo_advantages(rewards):
    """标准 GRPO: 组内标准化"""
    mean = np.mean(rewards)
    std = np.std(rewards) + 1e-8
    return [(r - mean) / std for r in rewards]


def compute_erpo_advantages(group_rewards, all_env_rewards):
    """ERPO: 使用环境级标准差"""
    group_mean = np.mean(group_rewards)
    env_std = np.std(all_env_rewards) + 1e-8  # 使用所有样本计算std

    return [(r - group_mean) / env_std for r in group_rewards]


# 收集所有奖励
all_rewards = [t.final_reward for t in all_trajectories[:-1]]  # 排除error_traj

print("比较 GRPO vs ERPO:")
print("\n假设某个任务组的奖励为: [1.0, 1.0, 0.0, 0.0]")
group_rewards = [1.0, 1.0, 0.0, 0.0]

grpo_adv = compute_grpo_advantages(group_rewards)
print(f"\nGRPO 优势 (组内标准化):")
print(f"  mean = {np.mean(group_rewards):.2f}")
print(f"  std  = {np.std(group_rewards):.4f} (只用4个样本)")
print(f"  优势 = {grpo_adv}")

# 假设环境中有更多历史数据
env_rewards = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]
erpo_adv = compute_erpo_advantages(group_rewards, env_rewards)
print(f"\nERPO 优势 (环境级标准化):")
print(f"  mean = {np.mean(group_rewards):.2f} (组内)")
print(f"  std  = {np.std(env_rewards):.4f} (用12个样本，更稳定)")
print(f"  优势 = {erpo_adv}")

print("\n关键区别:")
print("  GRPO: std 波动大，因为只用当前组的4个样本")
print("  ERPO: std 稳定，因为累积了环境的所有历史样本")


# ============================================================================
# 第六步：策略更新 (PPO Loss)
# ============================================================================

print("\n\n【第六步】策略更新 (PPO Loss)")
print("-" * 50)

def compute_ppo_loss(old_log_probs, new_log_probs, advantages, meu_masks, clip_range=0.2):
    """
    计算 PPO 损失

    L = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A) * meu_mask
    """
    # 计算 ratio = exp(new - old)
    ratio = [math.exp(n - o) for n, o in zip(new_log_probs, old_log_probs)]

    # 裁剪 ratio
    clipped_ratio = [max(1 - clip_range, min(1 + clip_range, r)) for r in ratio]

    # 计算损失
    loss_unclipped = [r * a for r, a in zip(ratio, advantages)]
    loss_clipped = [r * a for r, a in zip(clipped_ratio, advantages)]
    loss = [-min(u, c) for u, c in zip(loss_unclipped, loss_clipped)]

    # 应用 MEU 掩码
    loss = [l * m for l, m in zip(loss, meu_masks)]

    avg_loss = sum(loss) / len(loss)

    return avg_loss, {
        "ratio": ratio,
        "clipped_ratio": clipped_ratio,
        "loss_per_sample": loss,
    }


# 模拟数据
num_samples = 8
old_log_probs = [-1.2, -0.8, -1.5, -2.0, -1.0, -1.3, -0.9, -1.1]
new_log_probs = [-1.0, -0.7, -1.6, -1.8, -0.9, -1.4, -0.8, -1.0]  # 新策略
advantages = [0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5, -0.5]
meu_masks_demo = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]  # 2个被MEU过滤

loss, details = compute_ppo_loss(old_log_probs, new_log_probs, advantages, meu_masks_demo)

print("PPO 更新演示:")
print(f"\n输入数据 (8个样本):")
print(f"  old_log_probs: {old_log_probs}")
print(f"  new_log_probs: {new_log_probs}")
print(f"  advantages:    {advantages}")
print(f"  meu_masks:     {meu_masks_demo}")

print(f"\n计算过程:")
print(f"  ratio = exp(new - old) = {[round(r, 3) for r in details['ratio']]}")
print(f"  clipped_ratio (ε=0.2): {[round(r, 3) for r in details['clipped_ratio']]}")

print(f"\n损失计算:")
print(f"  每样本损失: {[round(l, 4) for l in details['loss_per_sample']]}")
print(f"  (注意: 样本4和8的损失=0，因为被MEU过滤)")
print(f"  平均损失: {loss:.4f}")


# ============================================================================
# 第七步：完整训练循环
# ============================================================================

print("\n\n【第七步】完整训练循环")
print("-" * 50)

class ERPOTrainer:
    """ERPO训练器"""

    def __init__(self, env, llm, config):
        self.env = env
        self.llm = llm
        self.config = config
        self.env_reward_history = []  # 环境级奖励历史

    def train_epoch(self, tasks):
        """训练一个epoch"""
        epoch_stats = {
            "total_trajectories": 0,
            "total_reward": 0,
            "meu_filtered": 0,
            "losses": [],
        }

        for task in tasks:
            # 1. 采样多条轨迹
            trajectories = []
            for _ in range(self.config["group_size"]):
                traj = run_rollout(task, self.env, self.llm)
                trajectories.append(traj)

            rewards = [t.final_reward for t in trajectories]
            self.env_reward_history.extend(rewards)

            # 2. MEU过滤
            meu_masks = []
            for traj in trajectories:
                is_error, conf, _ = analyze_user_error(traj)
                meu_masks.append(0.0 if (is_error and conf > 0.7) else 1.0)

            # 3. 计算优势
            advantages = compute_erpo_advantages(rewards, self.env_reward_history)

            # 4. 计算损失（这里简化，实际需要log_probs）
            masked_advantages = [a * m for a, m in zip(advantages, meu_masks)]
            weighted_rewards = [a * r for a, r in zip(masked_advantages, rewards)]
            loss = -sum(weighted_rewards) / len(weighted_rewards) if weighted_rewards else 0

            # 统计
            epoch_stats["total_trajectories"] += len(trajectories)
            epoch_stats["total_reward"] += sum(rewards)
            epoch_stats["meu_filtered"] += sum(1 for m in meu_masks if m == 0)
            epoch_stats["losses"].append(loss)

        epoch_stats["avg_reward"] = epoch_stats["total_reward"] / epoch_stats["total_trajectories"]
        epoch_stats["avg_loss"] = sum(epoch_stats["losses"]) / len(epoch_stats["losses"]) if epoch_stats["losses"] else 0

        return epoch_stats


# 训练配置
config = {
    "group_size": 4,
    "num_epochs": 3,
    "clip_range": 0.2,
}

trainer = ERPOTrainer(env, llm, config)

print("开始训练:")
print(f"  - 任务数: {len(training_tasks)}")
print(f"  - Epochs: {config['num_epochs']}")
print(f"  - 每任务采样: {config['group_size']}")

for epoch in range(config["num_epochs"]):
    stats = trainer.train_epoch(training_tasks)
    print(f"\nEpoch {epoch + 1}:")
    print(f"  轨迹数: {stats['total_trajectories']}")
    print(f"  平均奖励: {stats['avg_reward']:.3f}")
    print(f"  MEU过滤: {stats['meu_filtered']}")
    print(f"  平均损失: {stats['avg_loss']:.4f}")


# ============================================================================
# 总结
# ============================================================================

print("\n" + "=" * 70)
print("ERPO 训练流程总结")
print("=" * 70)

print("""
完整流程:

┌─────────────────────────────────────────────────────────────────────┐
│                        ERPO 训练循环                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  For each epoch:                                                    │
│    For each task:                                                   │
│                                                                     │
│      1. 【User-Centric Rollout】                                    │
│         User发起 → Policy响应 → Tool执行 → User确认 → ...           │
│         │                                                           │
│         ├── 启用 Interleaved Thinking (保留推理历史)                 │
│         └── 采样 group_size 条轨迹                                  │
│                                                                     │
│      2. 【计算奖励】                                                 │
│         reward = 1.0 if final_state == expected_state else 0.0     │
│                                                                     │
│      3. 【MEU过滤】                                                  │
│         分析失败轨迹 → 识别用户错误 → 设置 mask=0                    │
│                                                                     │
│      4. 【环境级优势估计】                                           │
│         A = (r - μ_group) / σ_env    # 使用历史数据计算std          │
│                                                                     │
│      5. 【策略更新 (PPO)】                                           │
│         L = -min(ratio*A, clip(ratio)*A) * meu_mask                │
│         反向传播，更新策略参数                                        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

关键创新点:

  1. User-Centric Rollout: 用户主导交互，更接近真实场景
  2. Interleaved Thinking: 保留跨轮次推理，避免信息丢失
  3. MEU: 过滤用户错误导致的失败，只学习有意义的样本
  4. Environment-level Advantage: 使用更多样本估计std，更稳定
""")
