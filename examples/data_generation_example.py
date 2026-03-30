"""
例子一：从零开始生成训练数据的完整流程

这个脚本展示了 AutoForge 数据生成管道的每一步：
1. 定义工具文档
2. 合成环境
3. 构建工具依赖图
4. 生成工具序列
5. 生成训练任务

运行: python examples/data_generation_example.py
"""

import json
from pprint import pprint

# ============================================================================
# 第一步：定义工具文档（输入）
# ============================================================================
print("=" * 60)
print("第一步：定义工具文档")
print("=" * 60)

# 这是你提供给 AutoForge 的输入 —— 工具的描述文档
TOOL_DOCS = [
    {
        "name": "search_restaurants",
        "description": "搜索附近的餐厅，返回餐厅列表",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "用户位置"},
                "cuisine": {"type": "string", "description": "菜系类型，如中餐、西餐"},
                "price_range": {"type": "string", "description": "价格范围：低/中/高"},
            },
            "required": ["location"],
        },
        "returns": {"type": "array", "description": "餐厅列表"},
        "tool_type": "read",
    },
    {
        "name": "get_restaurant_menu",
        "description": "获取指定餐厅的菜单",
        "parameters": {
            "type": "object",
            "properties": {
                "restaurant_id": {"type": "string", "description": "餐厅ID"},
            },
            "required": ["restaurant_id"],
        },
        "returns": {"type": "array", "description": "菜品列表，包含名称、价格、描述"},
        "tool_type": "read",
    },
    {
        "name": "get_dish_details",
        "description": "获取菜品的详细信息，包括配料、热量等",
        "parameters": {
            "type": "object",
            "properties": {
                "dish_id": {"type": "string", "description": "菜品ID"},
            },
            "required": ["dish_id"],
        },
        "returns": {"type": "object", "description": "菜品详情"},
        "tool_type": "read",
    },
    {
        "name": "create_order",
        "description": "创建外卖订单",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "用户ID"},
                "restaurant_id": {"type": "string", "description": "餐厅ID"},
                "items": {"type": "array", "description": "订购的菜品列表"},
                "delivery_address": {"type": "string", "description": "配送地址"},
                "note": {"type": "string", "description": "备注"},
            },
            "required": ["user_id", "restaurant_id", "items"],
        },
        "returns": {"type": "object", "description": "订单信息，包含订单ID"},
        "tool_type": "write",
    },
    {
        "name": "pay_order",
        "description": "支付订单",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "订单ID"},
                "payment_method": {"type": "string", "description": "支付方式"},
            },
            "required": ["order_id"],
        },
        "returns": {"type": "object", "description": "支付结果"},
        "tool_type": "write",
    },
    {
        "name": "cancel_order",
        "description": "取消订单",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "订单ID"},
                "reason": {"type": "string", "description": "取消原因"},
            },
            "required": ["order_id"],
        },
        "returns": {"type": "object", "description": "取消结果"},
        "tool_type": "write",
    },
    {
        "name": "get_order_status",
        "description": "查询订单状态",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "订单ID"},
            },
            "required": ["order_id"],
        },
        "returns": {"type": "object", "description": "订单状态信息"},
        "tool_type": "read",
    },
    {
        "name": "calculate_delivery_fee",
        "description": "计算配送费",
        "parameters": {
            "type": "object",
            "properties": {
                "restaurant_id": {"type": "string", "description": "餐厅ID"},
                "delivery_address": {"type": "string", "description": "配送地址"},
            },
            "required": ["restaurant_id", "delivery_address"],
        },
        "returns": {"type": "number", "description": "配送费金额"},
        "tool_type": "read",
    },
]

print(f"定义了 {len(TOOL_DOCS)} 个工具:")
for tool in TOOL_DOCS:
    print(f"  - {tool['name']}: {tool['description'][:30]}...")


# ============================================================================
# 第二步：环境合成 - 生成状态结构和工具实现
# ============================================================================
print("\n" + "=" * 60)
print("第二步：环境合成")
print("=" * 60)

# 状态结构定义（通常由LLM根据工具文档自动生成，这里手动定义示例）
STATE_STRUCTURE = {
    "users": {
        "U001": {
            "id": "U001",
            "name": "张三",
            "phone": "13800138000",
            "address": "北京市朝阳区xxx街道",
            "balance": 500.0,
        }
    },
    "restaurants": {
        "R001": {
            "id": "R001",
            "name": "川味小馆",
            "cuisine": "川菜",
            "rating": 4.5,
            "location": "北京市朝阳区",
            "min_order": 20.0,
        },
        "R002": {
            "id": "R002",
            "name": "江南人家",
            "cuisine": "江浙菜",
            "rating": 4.8,
            "location": "北京市朝阳区",
            "min_order": 30.0,
        },
    },
    "dishes": {
        "D001": {"id": "D001", "restaurant_id": "R001", "name": "宫保鸡丁", "price": 38.0, "calories": 450},
        "D002": {"id": "D002", "restaurant_id": "R001", "name": "麻婆豆腐", "price": 28.0, "calories": 320},
        "D003": {"id": "D003", "restaurant_id": "R001", "name": "水煮鱼", "price": 68.0, "calories": 580},
        "D004": {"id": "D004", "restaurant_id": "R002", "name": "东坡肉", "price": 58.0, "calories": 620},
        "D005": {"id": "D005", "restaurant_id": "R002", "name": "西湖醋鱼", "price": 88.0, "calories": 380},
    },
    "orders": {},  # 初始为空
    "time": "2025-03-26 12:00:00",
    "current_user_id": "U001",
}

print("生成的状态结构:")
print(f"  - users: {len(STATE_STRUCTURE['users'])} 个用户")
print(f"  - restaurants: {len(STATE_STRUCTURE['restaurants'])} 家餐厅")
print(f"  - dishes: {len(STATE_STRUCTURE['dishes'])} 道菜品")
print(f"  - orders: {len(STATE_STRUCTURE['orders'])} 个订单（初始为空）")


# 工具实现（通常由LLM生成，这里手动实现示例）
class MockEnvironment:
    """模拟环境，包含状态和工具实现"""

    def __init__(self, initial_state):
        self.state = json.loads(json.dumps(initial_state))  # 深拷贝
        self.order_counter = 0

    def reset(self, initial_state):
        self.state = json.loads(json.dumps(initial_state))
        self.order_counter = 0

    def search_restaurants(self, location, cuisine=None, price_range=None):
        """搜索餐厅"""
        results = []
        for r in self.state["restaurants"].values():
            if cuisine and r["cuisine"] != cuisine:
                continue
            results.append(r)
        return results

    def get_restaurant_menu(self, restaurant_id):
        """获取餐厅菜单"""
        dishes = []
        for d in self.state["dishes"].values():
            if d["restaurant_id"] == restaurant_id:
                dishes.append(d)
        return dishes

    def get_dish_details(self, dish_id):
        """获取菜品详情"""
        return self.state["dishes"].get(dish_id, {"error": "菜品不存在"})

    def create_order(self, user_id, restaurant_id, items, delivery_address=None, note=None):
        """创建订单"""
        self.order_counter += 1
        order_id = f"ORDER_{self.order_counter:04d}"

        # 计算总价
        total = sum(
            self.state["dishes"][item_id]["price"]
            for item_id in items
            if item_id in self.state["dishes"]
        )

        order = {
            "id": order_id,
            "user_id": user_id,
            "restaurant_id": restaurant_id,
            "items": items,
            "total": total,
            "status": "pending",  # pending -> paid -> delivering -> completed
            "delivery_address": delivery_address or self.state["users"][user_id]["address"],
            "note": note,
        }

        self.state["orders"][order_id] = order
        return {"order_id": order_id, "total": total, "status": "pending"}

    def pay_order(self, order_id, payment_method="balance"):
        """支付订单"""
        if order_id not in self.state["orders"]:
            return {"success": False, "error": "订单不存在"}

        order = self.state["orders"][order_id]
        user = self.state["users"][order["user_id"]]

        if user["balance"] < order["total"]:
            return {"success": False, "error": "余额不足"}

        # 扣款
        user["balance"] -= order["total"]
        order["status"] = "paid"

        return {"success": True, "order_id": order_id, "status": "paid"}

    def cancel_order(self, order_id, reason=None):
        """取消订单"""
        if order_id not in self.state["orders"]:
            return {"success": False, "error": "订单不存在"}

        order = self.state["orders"][order_id]

        # 如果已支付，退款
        if order["status"] == "paid":
            user = self.state["users"][order["user_id"]]
            user["balance"] += order["total"]

        order["status"] = "cancelled"
        return {"success": True, "order_id": order_id}

    def get_order_status(self, order_id):
        """查询订单状态"""
        if order_id not in self.state["orders"]:
            return {"error": "订单不存在"}
        return self.state["orders"][order_id]

    def calculate_delivery_fee(self, restaurant_id, delivery_address):
        """计算配送费"""
        # 简化实现：固定配送费
        return 5.0

    def use_tool(self, tool_name, **kwargs):
        """统一的工具调用接口"""
        tool_map = {
            "search_restaurants": self.search_restaurants,
            "get_restaurant_menu": self.get_restaurant_menu,
            "get_dish_details": self.get_dish_details,
            "create_order": self.create_order,
            "pay_order": self.pay_order,
            "cancel_order": self.cancel_order,
            "get_order_status": self.get_order_status,
            "calculate_delivery_fee": self.calculate_delivery_fee,
        }
        return tool_map[tool_name](**kwargs)

    def get_state_snapshot(self):
        return json.loads(json.dumps(self.state))


env = MockEnvironment(STATE_STRUCTURE)
print("\n环境创建完成，可用工具:")
for tool in TOOL_DOCS:
    print(f"  - {tool['name']}")


# ============================================================================
# 第三步：构建工具依赖图
# ============================================================================
print("\n" + "=" * 60)
print("第三步：构建工具依赖图")
print("=" * 60)

# 工具依赖关系（基于输入输出类型的兼容性）
# 边 A -> B 表示：工具A的输出可以作为工具B的输入

TOOL_GRAPH = {
    "search_restaurants": ["get_restaurant_menu", "calculate_delivery_fee"],
    "get_restaurant_menu": ["get_dish_details", "create_order"],
    "get_dish_details": ["create_order"],
    "create_order": ["pay_order", "cancel_order", "get_order_status"],
    "pay_order": ["get_order_status"],
    "cancel_order": ["get_order_status"],
    "get_order_status": [],
    "calculate_delivery_fee": ["create_order"],
}

print("工具依赖图（邻接表）:")
for tool, neighbors in TOOL_GRAPH.items():
    if neighbors:
        print(f"  {tool} → {neighbors}")
    else:
        print(f"  {tool} → (终止节点)")

print("\n可视化:")
print("""
  search_restaurants ─────► get_restaurant_menu ─────► get_dish_details
          │                        │                        │
          │                        │                        │
          ▼                        ▼                        ▼
  calculate_delivery_fee ──────────────────────────► create_order
                                                          │
                                              ┌───────────┼───────────┐
                                              ▼           ▼           ▼
                                          pay_order  cancel_order  get_order_status
                                              │           │
                                              └─────►─────┘
                                                    │
                                                    ▼
                                              get_order_status
""")


# ============================================================================
# 第四步：生成工具序列
# ============================================================================
print("\n" + "=" * 60)
print("第四步：生成工具序列")
print("=" * 60)

import random

def random_walk(graph, start=None, max_length=8, min_length=3):
    """在工具图上执行随机游走"""
    if start is None:
        start = random.choice(list(graph.keys()))

    sequence = [start]
    current = start

    while len(sequence) < max_length:
        neighbors = graph.get(current, [])
        if not neighbors:
            break
        next_node = random.choice(neighbors)
        sequence.append(next_node)
        current = next_node

    return sequence


# 生成几个工具序列示例
print("随机游走生成的工具序列:")
random.seed(42)  # 固定种子以便复现

sequences = []
for i in range(5):
    seq = random_walk(TOOL_GRAPH, start="search_restaurants")
    sequences.append(seq)
    print(f"\n序列 {i+1}: {' → '.join(seq)}")

# 选择一个序列进行后续演示
selected_sequence = ["search_restaurants", "get_restaurant_menu", "get_dish_details",
                     "create_order", "pay_order", "get_order_status"]
print(f"\n选定的序列: {' → '.join(selected_sequence)}")


# ============================================================================
# 第五步：生成训练任务
# ============================================================================
print("\n" + "=" * 60)
print("第五步：生成训练任务")
print("=" * 60)

def execute_sequence_and_generate_task(env, sequence, user_profile):
    """
    执行工具序列，生成训练任务

    输出: Dₖ = (Qₖ, Sₖ, Sₖ*, F)
    - Qₖ: 任务描述
    - Sₖ: 初始状态
    - Sₖ*: 期望最终状态
    - F: 可用工具
    """
    # 记录初始状态 Sₖ
    env.reset(STATE_STRUCTURE)
    initial_state = env.get_state_snapshot()

    print("\n--- 执行工具序列 ---")
    execution_trace = []

    # 模拟执行序列，收集中间结果
    context = {
        "user_id": "U001",
        "selected_restaurant": None,
        "selected_dishes": [],
        "order_id": None,
    }

    for tool_name in sequence:
        print(f"\n执行工具: {tool_name}")

        if tool_name == "search_restaurants":
            result = env.use_tool("search_restaurants", location="北京市朝阳区", cuisine="川菜")
            context["selected_restaurant"] = result[0]["id"] if result else None
            print(f"  结果: 找到 {len(result)} 家餐厅")
            print(f"  选择: {result[0]['name'] if result else 'None'}")

        elif tool_name == "get_restaurant_menu":
            result = env.use_tool("get_restaurant_menu", restaurant_id=context["selected_restaurant"])
            context["selected_dishes"] = [d["id"] for d in result[:2]]  # 选前两道菜
            print(f"  结果: 菜单有 {len(result)} 道菜")
            print(f"  选择: {[d['name'] for d in result[:2]]}")

        elif tool_name == "get_dish_details":
            for dish_id in context["selected_dishes"]:
                result = env.use_tool("get_dish_details", dish_id=dish_id)
                print(f"  {result['name']}: ¥{result['price']}, {result['calories']}卡")

        elif tool_name == "create_order":
            result = env.use_tool(
                "create_order",
                user_id=context["user_id"],
                restaurant_id=context["selected_restaurant"],
                items=context["selected_dishes"],
            )
            context["order_id"] = result["order_id"]
            print(f"  创建订单: {result['order_id']}, 总价: ¥{result['total']}")

        elif tool_name == "pay_order":
            result = env.use_tool("pay_order", order_id=context["order_id"])
            print(f"  支付结果: {'成功' if result['success'] else '失败'}")

        elif tool_name == "get_order_status":
            result = env.use_tool("get_order_status", order_id=context["order_id"])
            print(f"  订单状态: {result['status']}")

        execution_trace.append({"tool": tool_name, "context": dict(context)})

    # 记录最终状态 Sₖ*
    expected_state = env.get_state_snapshot()

    # 生成任务描述 Qₖ
    task_description = f"""我在{user_profile.get('location', '北京')}，想点一份川菜外卖。
请帮我搜索附近的川菜餐厅，看看菜单，然后帮我下单并完成支付。
我想吃宫保鸡丁和麻婆豆腐。"""

    # 组装训练任务
    training_task = {
        "id": f"task_{random.randint(10000, 99999)}",
        "description": task_description,           # Qₖ
        "initial_state": initial_state,            # Sₖ
        "expected_state": expected_state,          # Sₖ*
        "tools": list(TOOL_GRAPH.keys()),          # F
        "ground_truth_sequence": sequence,         # 用于参考（不给Agent看）
        "execution_trace": execution_trace,
    }

    return training_task


# 生成一个任务
user_profile = {"id": "U001", "location": "北京市朝阳区", "preference": "川菜"}
task = execute_sequence_and_generate_task(env, selected_sequence, user_profile)

print("\n" + "=" * 60)
print("生成的训练任务")
print("=" * 60)

print(f"\n任务ID: {task['id']}")
print(f"\n任务描述 (Qₖ):")
print(f"  {task['description']}")

print(f"\n初始状态 (Sₖ) 摘要:")
print(f"  - 用户余额: ¥{task['initial_state']['users']['U001']['balance']}")
print(f"  - 订单数量: {len(task['initial_state']['orders'])}")

print(f"\n期望最终状态 (Sₖ*) 摘要:")
print(f"  - 用户余额: ¥{task['expected_state']['users']['U001']['balance']}")
print(f"  - 订单数量: {len(task['expected_state']['orders'])}")
if task['expected_state']['orders']:
    order = list(task['expected_state']['orders'].values())[0]
    print(f"  - 新订单: {order['id']}, 状态={order['status']}, 总价=¥{order['total']}")

print(f"\n可用工具 (F): {task['tools']}")

print(f"\n参考工具序列: {' → '.join(task['ground_truth_sequence'])}")


# ============================================================================
# 第六步：批量生成训练数据
# ============================================================================
print("\n" + "=" * 60)
print("第六步：批量生成训练数据")
print("=" * 60)

def generate_training_dataset(env, num_tasks=10):
    """批量生成训练任务"""
    tasks = []

    # 不同的序列模板
    sequence_templates = [
        ["search_restaurants", "get_restaurant_menu", "create_order", "pay_order"],
        ["search_restaurants", "get_restaurant_menu", "get_dish_details", "create_order", "pay_order"],
        ["search_restaurants", "get_restaurant_menu", "create_order", "cancel_order"],
        ["search_restaurants", "calculate_delivery_fee", "get_restaurant_menu", "create_order"],
    ]

    user_profiles = [
        {"id": "U001", "location": "北京市朝阳区", "preference": "川菜"},
        {"id": "U001", "location": "北京市海淀区", "preference": "江浙菜"},
    ]

    for i in range(num_tasks):
        # 随机选择序列和用户
        sequence = random.choice(sequence_templates)
        # 添加一些随机变化
        if random.random() > 0.5:
            sequence = sequence + ["get_order_status"]

        user_profile = random.choice(user_profiles)

        try:
            task = execute_sequence_and_generate_task(env, sequence, user_profile)
            task["id"] = f"task_{i+1:04d}"
            tasks.append(task)
        except Exception as e:
            print(f"生成任务 {i+1} 失败: {e}")
            continue

    return tasks


# 生成数据集（静默模式）
import sys
from io import StringIO

# 临时禁用打印
old_stdout = sys.stdout
sys.stdout = StringIO()

training_data = generate_training_dataset(env, num_tasks=10)

# 恢复打印
sys.stdout = old_stdout

print(f"成功生成 {len(training_data)} 个训练任务")
print("\n数据集预览:")
for i, task in enumerate(training_data[:3]):
    print(f"\n任务 {i+1}:")
    print(f"  描述: {task['description'][:50]}...")
    print(f"  序列: {' → '.join(task['ground_truth_sequence'])}")
    balance_change = task['initial_state']['users']['U001']['balance'] - task['expected_state']['users']['U001']['balance']
    print(f"  余额变化: -¥{balance_change:.1f}")

print(f"\n... 还有 {len(training_data) - 3} 个任务")


# ============================================================================
# 保存数据
# ============================================================================
print("\n" + "=" * 60)
print("保存训练数据")
print("=" * 60)

# 保存为JSON（实际使用时）
output_data = []
for task in training_data:
    output_data.append({
        "id": task["id"],
        "description": task["description"],
        "initial_state": task["initial_state"],
        "expected_state": task["expected_state"],
        "tools": task["tools"],
    })

output_path = "training_tasks.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

print(f"训练数据已保存到: {output_path}")
print(f"总计 {len(output_data)} 个任务")

print("\n" + "=" * 60)
print("数据生成完成！")
print("=" * 60)
print("""
总结:
  1. 输入: 工具文档 (8个工具的描述)
  2. 环境: 状态结构 + 工具实现
  3. 工具图: 8个节点，多条依赖边
  4. 工具序列: 随机游走生成
  5. 输出: 训练任务 Dₖ = (Qₖ, Sₖ, Sₖ*, F)

生成的每个任务包含:
  - 自然语言描述 (用户看到的)
  - 初始状态 (环境的起始状态)
  - 期望状态 (任务完成后应该达到的状态)
  - 可用工具列表
""")
