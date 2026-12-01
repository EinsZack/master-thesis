import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
import os
import math
import random
import heapq
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from common_sim import (
    COMPUTE_TIME_SCALE,
    DEFAULT_DEVICE_CONFIG_SPECS,
    TOKEN_TRANSFER_BYTES,
    append_jsonl,
    build_experiment_record,
    infer_model_param_count,
    load_grouped_samples,
    parse_model_path_args,
    select_torch_device,
    summarize_sync_round_component_times,
)

# ==========================================
# 1. 初始化与模型加载
# ==========================================
device = select_torch_device()
print(f"Using device: {device}")

draft_model_path, target_model_path = parse_model_path_args(
    default_draft_model_path="./model/Qwen2.5-0.5B-Instruct",
    default_target_model_path="./model/Qwen2.5-1.5B-Instruct",
)


if not os.path.exists(draft_model_path) or not os.path.exists(target_model_path):
    raise FileNotFoundError("找不到模型文件夹，请检查 ./model 路径是否正确！")

print("正在从本地加载 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(target_model_path, local_files_only=True)

print("正在从本地加载 草稿模型 (Draft Model)...")
draft_model = AutoModelForCausalLM.from_pretrained(
    draft_model_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True
).to(device)

print("正在从本地加载 目标大模型 (Target Model)...")
target_model = AutoModelForCausalLM.from_pretrained(
    target_model_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True
).to(device)

DRAFT_MODEL_PARAMS = infer_model_param_count(draft_model)
TARGET_MODEL_PARAMS = infer_model_param_count(target_model)

print("模型本地加载完成！")
print(f"Draft 模型参数量: {DRAFT_MODEL_PARAMS / 1e9:.3f}B")
print(f"Target 模型参数量: {TARGET_MODEL_PARAMS / 1e9:.3f}B\n")

PAD_TOKEN_ID = tokenizer.pad_token_id
if PAD_TOKEN_ID is None:
    PAD_TOKEN_ID = tokenizer.eos_token_id


V3_POLICY_FEATURE_DIM = 12
V3_POLICY_INIT_SEED = 2026
V3_POLICY_PATH: Optional[str] = None


class LearnedNodeScorer(nn.Module):
    """Small MLP used as the v3 draft-tree node scoring policy."""

    def __init__(self, feature_dim: int = V3_POLICY_FEATURE_DIM, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


_V3_POLICY_CACHE: Dict[Tuple[str, str], LearnedNodeScorer] = {}
_V3_OPTIMIZER_CACHE: Dict[Tuple[str, str, float], torch.optim.Optimizer] = {}


def get_v3_policy(policy_path: Optional[str] = None) -> LearnedNodeScorer:
    cache_key = (str(policy_path or ""), str(device))
    cached = _V3_POLICY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(V3_POLICY_INIT_SEED)
        policy = LearnedNodeScorer()
    policy = policy.to(device)
    if policy_path:
        payload = torch.load(policy_path, map_location=device)
        state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        policy.load_state_dict(state_dict)
    policy.eval()
    _V3_POLICY_CACHE[cache_key] = policy
    return policy


def get_v3_optimizer(policy_path: Optional[str], lr: float) -> torch.optim.Optimizer:
    policy = get_v3_policy(policy_path)
    cache_key = (str(policy_path or ""), str(device), float(lr))
    cached = _V3_OPTIMIZER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    _V3_OPTIMIZER_CACHE[cache_key] = optimizer
    return optimizer


# ==========================================
# 2. 配置与条件数据类（不变）
# ==========================================

@dataclass
class DeviceSimConfig:
    """单台端侧设备的静态硬件配置"""
    device_id: int
    flops_tflops: float                 # 标称算力（TFLOPS）
    bandwidth_gbps: float               # 标称带宽（Gbps）
    latency_ms: float                   # 单向网络延迟（ms）
    flops_noise_std: float = 0.05       # 每轮算力噪声标准差（乘性高斯）
    bw_noise_std: float = 0.10          # 每轮带宽噪声标准差（乘性高斯）
    burst_prob: float = 0.05            # 每轮发生带宽突增事件的概率
    drop_prob: float = 0.05             # 每轮发生带宽骤降事件的概率
    burst_bw_multiplier: float = 2.0    # 突增事件的带宽乘数（原始带宽的倍数）
    drop_bw_multiplier: float = 0.2     # 驱动事件的带宽乘数（原始带宽的倍数）


@dataclass
class PerDeviceConditions:
    """某轮某设备的动态条件快照"""
    device_id: int
    effective_flops: float     # 本轮有效算力（受噪声和周期影响）
    effective_bandwidth: float # 本轮有效带宽（受噪声、周期和突发事件影响）
    latency_ms: float          # 本轮网络延迟（ms，假设不变）
    event_type: str            # "normal" | "burst" | "drop"


# ==========================================
# 3. 设备运行状态（扩展 EMA + 语义信号 + 轮次决策字段）
# ==========================================

@dataclass
class SimDeviceState:
    """
    端侧设备运行状态。

    新增字段说明：
      EMA 历史统计：供系统层 SystemBudgetAllocator 计算 utility，
                    以及设备层 compute_device_tree_depth 做深度决策。
      语义信号：extract_semantic_stats() 在构树前写入，仅用于设备层深度决策。
      轮次决策结果：round_tree_depth（设备层）、round_allocated_nodes（系统层）
                    每轮刷新，驱动 build_draft_tree 的入参。
    """
    device_id: int
    prompt_text: str
    generated_ids: torch.Tensor      # [1, seq_len]
    steps: int = 0
    finished: bool = False

    # 每轮中间结果（供 batch_verify duck-typing 复用）
    tree_nodes: list = field(default_factory=list)
    paths: list = field(default_factory=list)

    # 生命期累计指标
    total_drafted: int = 0                                # 累计被投机生成的 token 数（树节点数）
    total_accepted: int = 0                               # 累计被接受的 token 数（通过验证的 token 数）
    loop_counts: int = 0                                  # 累计构树轮数（投机轮数）
    tree_node_counts: list = field(default_factory=list)  # 每轮构树节点数（drafted token 数）列表，供分析分布和趋势使用
    tree_depth_counts: list = field(default_factory=list) # 每轮构树深度列表，供分析分布和趋势使用

    # ── 新增：EMA 历史统计 ──────────────────────────────────────────
    # 系统层用：ema_reward_per_node → utility_i = ema_reward / cost
    # 设备层用：ema_accept_depth / ema_accept_rate → 深度启发式
    ema_accept_depth: float = 1.0       # EMA(best_accepted per round)
    ema_accept_rate: float = 0.0        # EMA(best_accepted / (actual_nodes-1))
    ema_reward_per_node: float = 0.0    # EMA(best_accepted / allocated_nodes)

    # ── 新增：语义信号（构树前单次前向，仅设备层读取）──────────────
    last_entropy: float = 0.0           # 当前位置 token 分布熵
    last_margin: float = 0.0            # top-1 与 top-2 概率差

    # ── 新增：当前轮决策结果（每轮开始时写入，构树时读取）──────────
    round_tree_depth: int = 1           # 设备层决定的本轮树深 D_i
    round_allocated_nodes: int = 0      # 系统层分配的本轮节点预算 N_i
    round_effective_nodes: int = 0      # 本轮实际可用于构树的预算，受剩余生成长度约束
    round_tree_width: int = 1           # 根据预算和树深推导的本轮树宽 W_i

    # 当前轮执行结果（每轮刷新）
    round_actual_nodes: int = 0
    round_draft_forward_count: int = 0
    round_actual_depth: int = 0
    round_num_paths: int = 0
    round_accepted_tokens: int = 0

    # 仿真时延（秒）
    round_t_draft: float = 0.0
    round_t_net_send: float = 0.0
    round_t_net_recv: float = 0.0
    cumulative_sim_time: float = 0.0
    cumulative_draft_time: float = 0.0
    cumulative_net_send_time: float = 0.0
    cumulative_net_recv_time: float = 0.0


# ==========================================
# 4. 每轮状态快照（扩展新指标）
# ==========================================

@dataclass
class SimRoundState:
    """
    每轮完整状态快照（仿真轨迹输出）。

    新增字段（对应两层控制设计）：
      系统层输出：target_budget / allocated_nodes / budget_used / budget_utilization
      设备层输出：tree_depth_per_device（D_i per device）
      语义信号：entropy_per_device / margin_per_device
      收益指标：reward_per_node / goodput
      EMA 快照：便于分析决策器的自适应过程
    """
    round_idx: int

    # 系统层
    target_budget: int                          # N_max（硬约束）
    allocated_nodes: Dict[int, int]             # N_i per device
    budget_used: int                            # sum(actual_nodes_built)
    budget_utilization: float                   # actual / sum(allocated)

    # 设备层
    tree_depth_per_device: Dict[int, int]       # D_i per device
    tree_width_per_device: Dict[int, int]       # W_i per device
    actual_nodes_built: Dict[int, int]
    draft_forward_counts: Dict[int, int]
    num_paths: Dict[int, int]

    # 语义信号（构树前提取）
    entropy_per_device: Dict[int, float]        #
    margin_per_device: Dict[int, float]

    # 验证结果
    accepted_tokens: Dict[int, int]
    reward_per_node: Dict[int, float]           # best_accepted / allocated_nodes

    # EMA 状态快照（轮末时各设备的 EMA 值，便于后续分析收敛过程）
    ema_accept_depth_snapshot: Dict[int, float]
    ema_accept_rate_snapshot: Dict[int, float]
    ema_reward_snapshot: Dict[int, float]

    # 物理条件
    conditions: Dict[int, PerDeviceConditions]

    # 仿真时延分量（秒）
    t_draft: Dict[int, float]       # 每设备的 draft 时延
    t_net_send: Dict[int, float]    # 每设备的网络发送时延
    t_net_recv: Dict[int, float]    # 每设备的网络接收时延
    t_verify: float                 # target server验证时延
    t_round_total: float            # 本轮总时延

    # 汇总
    total_accepted: int             # 本轮总接受 token 数
    goodput: float                  # total_accepted / t_round_total（token/s）
    fallback_device_ids: List[int]  # 本轮发生 fallback 的设备列表


# ==========================================
# 5. 动态条件仿真器（不变）用于每轮采样当前设备的算力和带宽，仿真动态环境
# ==========================================

class DynamicConditionSimulator:
    """乘性三重噪声模型：高斯 + 周期 + 离散突变，保证值域始终为正。"""

    def __init__(
        self,
        device_configs: List[DeviceSimConfig],
        seed: Optional[int] = None,
    ):
        self.configs = {cfg.device_id: cfg for cfg in device_configs}
        self._rng = random.Random(seed)

    def sample_round_conditions(
        self, round_idx: int
    ) -> Dict[int, PerDeviceConditions]:
        return {
            did: self._sample_device(cfg, round_idx)
            for did, cfg in self.configs.items()
        }

    def _sample_device(
        self, cfg: DeviceSimConfig, round_idx: int
    ) -> PerDeviceConditions:
        flops_noise = 1.0 + self._rng.gauss(0.0, cfg.flops_noise_std)  # flops的乘性高斯噪声
        bw_noise = 1.0 + self._rng.gauss(0.0, cfg.bw_noise_std)  # 带宽的乘性高斯噪声

        T_flops, T_bw = 20.0, 26.0  # 算力和带宽的周期（轮数）
        periodic_flops = 1.0 + 0.10 * math.sin(2 * math.pi * round_idx / T_flops)  # 算力的周期性变化，±10%
        periodic_bw = 1.0 + 0.10 * math.cos(2 * math.pi * round_idx / T_bw)  # 带宽的周期性变化，±10%

        event_type = "normal"
        event_bw_mult = 1.0
        r = self._rng.random()
        if r < cfg.burst_prob:
            event_type = "burst"  # 带宽突增事件（仿真）
            event_bw_mult = cfg.burst_bw_multiplier
        elif r < cfg.burst_prob + cfg.drop_prob:
            event_type = "drop"  # 带宽骤降事件（仿真）
            event_bw_mult = cfg.drop_bw_multiplier

        return PerDeviceConditions(
            device_id=cfg.device_id,
            effective_flops=max(0.01, cfg.flops_tflops * flops_noise * periodic_flops),
            effective_bandwidth=max(1e-4, cfg.bandwidth_gbps * bw_noise * periodic_bw * event_bw_mult),
            latency_ms=cfg.latency_ms,
            event_type=event_type,
        )


# ==========================================
# 6. 系统层：收益驱动预算分配器
#    （替换原 SyncDecisionMaker 的同步逻辑）
# ==========================================

class SystemBudgetAllocator:
    """
    target server 视角的收益驱动预算分配器。

    核心公式：
        cost_per_node_i = (2 × P_draft × avg_seq_len) / (FLOPS_i × 1e12)
                        + token_bytes / (BW_i × 1e9)
        utility_i       = ema_reward_per_node_i / cost_per_node_i
        N_i             = floor(N_max × utility_i / Σ utility_j)

    硬约束：Σ N_i == target_budget，允许 N_i = 0（该设备本轮不参与投机）。
    冷启动（所有 ema_reward = 0）时均分 target_budget。

    设计对比（vs 原 SyncDecisionMaker）：
      旧：以"让所有设备在时间上拉齐"为目标，用 T_budget 反推 max_nodes，
          慢设备得到更少节点仅因为它"跑得慢"，未考虑它"能带来多少收益"。
      新：以"单位成本带来最多有效 token"为目标，快速且历史收益好的设备
          获得更多预算，历史收益差的设备预算被压缩甚至归零。
    """

    def __init__(
        self,
        target_budget: int,  # 系统单轮验证的总节点预算 N_max（硬约束）
        draft_model_params: float = 500e6,  # 草稿模型参数量（影响计算时延的常数），目前是 0.5B
        token_bytes: float = TOKEN_TRANSFER_BYTES,
        min_explore_nodes: int = 4,  # 保底探索预算：防止设备因早期偶发 fallback 永久被排除
    ):
        self.target_budget = target_budget
        self.draft_params = draft_model_params
        self.token_bytes = token_bytes
        self.min_explore_nodes = min_explore_nodes
        self.valid_modes = {"reward", "cost", "equal"}

    def allocate(
        self,
        conditions: Dict[int, PerDeviceConditions],
        device_states: List[SimDeviceState],
        avg_seq_len: float,
        allocate_mode: str = "reward",
    ) -> Dict[int, int]:
        if allocate_mode not in self.valid_modes:
            raise ValueError(
                f"Unsupported allocate_mode={allocate_mode!r}. "
                f"Expected one of {sorted(self.valid_modes)}."
            )
        state_map = {s.device_id: s for s in device_states}
        device_ids = list(conditions.keys())

        if allocate_mode == "equal":
            n = len(device_ids)
            base = self.target_budget // n
            result = {did: base for did in device_ids}
            result[device_ids[0]] += self.target_budget - base * n
            return result

        # Step 1: 计算每设备的 cost_per_node（计算时延 + 传输时延，秒/节点）
        costs = {}
        for did in device_ids:
            costs[did] = estimate_cost_per_node(
                conditions[did],
                avg_seq_len,
                self.draft_params,
                self.token_bytes,
            )

        # Step 2: utility_i = ema_reward_per_node / cost_per_node
        if allocate_mode == "reward":
            weights = {
                did: state_map[did].ema_reward_per_node / max(1e-12, costs[did])
                for did in device_ids
            }
        else:
            weights = {
                did: 1.0 / max(1e-12, costs[did])
                for did in device_ids
            }
        total_weight = sum(weights.values())

        # Step 3: 冷启动保护 —— 所有 ema_reward 为 0 时均分
        if allocate_mode == "reward" and total_weight <= 0:
            n = len(device_ids)
            base = self.target_budget // n
            result = {did: base for did in device_ids}
            result[device_ids[0]] += self.target_budget - base * n
            return result

        if total_weight <= 0:
            n = len(device_ids)
            base = self.target_budget // n
            result = {did: base for did in device_ids}
            result[device_ids[0]] += self.target_budget - base * n
            return result

        # Step 4: 按 utility 比例向下取整分配，并保证每台设备至少有 min_explore_nodes 节点
        # （防止冷启动时 utility=0 的设备永远无法获得数据而陷入死锁）
        raw = {}
        for did in device_ids:
            proportional = int(self.target_budget * weights[did] / total_weight)
            if allocate_mode == "reward":
                raw[did] = max(self.min_explore_nodes, proportional)
            else:
                raw[did] = proportional

        # Step 5: 调整余量，确保精确等于 target_budget
        return self._fit_to_budget(raw, device_ids)

    def _fit_to_budget(
        self, raw: Dict[int, int], device_ids: List[int]
    ) -> Dict[int, int]:
        """将总量调整到恰好等于 target_budget（余量加给分配最多的设备）。"""
        result = dict(raw)
        diff = self.target_budget - sum(result.values())
        # 分配多的设备先加/减（保持分配结构的相对稳定性）。
        # 这里必须循环到 diff 归零；一次遍历只能每台设备修正 1 个节点，
        # 当 min_explore_nodes 或取整误差导致超额较多时，一次遍历不够。
        while diff != 0 and device_ids:
            sorted_ids = sorted(device_ids, key=lambda d: result[d], reverse=True)
            changed = False
            for did in sorted_ids:
                if diff == 0:
                    break
                if diff > 0:
                    result[did] += 1
                    diff -= 1
                    changed = True
                elif result[did] > 0:
                    result[did] -= 1
                    diff += 1
                    changed = True
            if not changed:
                break
        return result


# ==========================================
# 7. 语义信号提取（新增）
# ==========================================

def extract_semantic_stats(
    draft_model,
    generated_ids: torch.Tensor,
) -> Tuple[float, float]:
    """
    构树前对当前已生成序列做一次轻量前向传播，提取语义状态信号：
      entropy : token 分布信息熵，越大说明当前位置越不确定
      margin  : top-1 与 top-2 概率差，越大说明 draft model 越有把握

    这两个量仅供设备层 compute_device_tree_depth() 使用，
    不参与系统层的预算分配约束。
    """
    with torch.no_grad():
        outputs = draft_model(generated_ids)
        # 转 float32 防止 float16 softmax 溢出产生 NaN
        probs = F.softmax(outputs.logits[:, -1, :].float(), dim=-1)[0]  # [vocab]

    entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
    top2_vals = torch.topk(probs, k=2).values
    margin = (top2_vals[0] - top2_vals[1]).item()
    # 防御：若模型输出异常，回退到安全默认值
    if not math.isfinite(entropy):
        entropy = 1.0
    if not math.isfinite(margin):
        margin = 0.0
    return entropy, margin


# ==========================================
# 8. 设备层：树深启发式决策（新增）
# ==========================================

def estimate_cost_per_node(
    condition: PerDeviceConditions,
    seq_len: float,
    draft_model_params: float,
    token_bytes: float = TOKEN_TRANSFER_BYTES,
) -> float:
    compute_t = COMPUTE_TIME_SCALE * (2.0 * draft_model_params * seq_len) / max(
        1e-12, condition.effective_flops * 1e12
    )
    network_t = token_bytes / max(1.0, condition.effective_bandwidth * 1e9)
    fixed_latency_t = condition.latency_ms / 1000.0
    return compute_t + network_t + fixed_latency_t


def compute_semantic_preferred_depth(
    dev: SimDeviceState,
    d_min: int = 1,
    d_max: int = 8,
    w1: float = 1.0,   # ema_accept_depth 权重
    w2: float = 0.5,   # ema_accept_rate 权重
    w3: float = 0.3,   # entropy 惩罚权重
    w4: float = 0.2,   # margin 奖励权重
) -> int:
    """
    设备层树深决策。

    q_i = w1 × ema_accept_depth + w2 × ema_accept_rate
          - w3 × last_entropy + w4 × last_margin
    D_i = clip(floor(D_min + (D_max - D_min) × sigmoid(q_i)), D_min, D_max)

    q > 0 → sigmoid > 0.5 → 偏深（激进，历史好且当前置信高）
    q < 0 → sigmoid < 0.5 → 偏浅（保守，历史差或当前不确定）

    设计对比（vs 原固定 tree_depth）：
      旧：所有设备共享同一全局 tree_depth，无法区分当前生成难度差异。
      新：每台设备根据自身历史接受表现和当前语义状态独立决定深度，
          高置信 + 历史好的设备更激进，低置信 + 历史差的设备更保守。
    """
    q = (w1 * dev.ema_accept_depth
         + w2 * dev.ema_accept_rate
         - w3 * dev.last_entropy
         + w4 * dev.last_margin)
    # NaN/Inf guard：若输入存在异常值，退回中性深度
    if not math.isfinite(q):
        q = 0.0
    q = max(-20.0, min(20.0, q))   # 防止 exp 溢出
    sigmoid_q = 1.0 / (1.0 + math.exp(-q))
    depth = int(d_min + (d_max - d_min) * sigmoid_q)
    return max(d_min, min(d_max, depth))


def _full_tree_draft_nodes(width: int, depth: int) -> int:
    return sum(width ** level for level in range(1, depth + 1))


def derive_budget_fitted_tree_width(
    allocated_nodes: int,
    tree_depth: int,
) -> int:
    """
    根据本轮可用 draft 节点预算和设备层给出的树深，推导静态树宽。

    选择最大的整数 W，使完整 D 层 W 叉树的 draft 节点数
    W + W^2 + ... + W^D 不超过预算。这样不会像直接 N/D 那样
    先生成过宽树再被 max_nodes 截断成浅树。
    """
    if allocated_nodes <= 0 or tree_depth <= 0:
        return 0
    width = 1
    while _full_tree_draft_nodes(width + 1, tree_depth) <= allocated_nodes:
        width += 1
    return width


def derive_budget_covering_tree_width(
    allocated_nodes: int,
    tree_depth: int,
) -> int:
    if allocated_nodes <= 0 or tree_depth <= 0:
        return 0
    width = 1
    while _full_tree_draft_nodes(width, tree_depth) < allocated_nodes:
        width += 1
    return width


def select_device_tree_shape(
    dev: SimDeviceState,
    condition: PerDeviceConditions,
    effective_nodes: int,
    seq_len: int,
    target_draft_time: float,
    draft_model_params: float,
    d_min: int = 1,
    d_max: int = 8,
    depth_w1: float = 1.0,
    depth_w2: float = 0.5,
    depth_w3: float = 0.3,
    depth_w4: float = 0.2,
    max_single_path_depth: int = 3,
    tree_width_mode: str = "fitted",
) -> Tuple[int, int]:
    """
    联合选择 (depth, width)。

    第一层信号仍然来自语义偏好：
      EMA 接受深度 / 接受率 + 当前 entropy / margin

    但这里会显式加入物理代价约束，避免：
      1. 低算力设备被推到很深的单链，成为同步瓶颈
      2. 预算足够但树宽退化为 1 时，仍盲目追求深度
    """
    if effective_nodes <= 0:
        return 0, 0
    if tree_width_mode not in {"fitted", "fill_budget"}:
        raise ValueError("tree_width_mode must be one of: fitted, fill_budget")

    derive_width = (
        derive_budget_covering_tree_width
        if tree_width_mode == "fill_budget"
        else derive_budget_fitted_tree_width
    )

    max_depth = max(1, min(d_max, effective_nodes))
    min_depth = max(1, min(d_min, max_depth))
    preferred_depth = compute_semantic_preferred_depth(
        dev, min_depth, max_depth, depth_w1, depth_w2, depth_w3, depth_w4
    )
    per_node_cost = estimate_cost_per_node(
        condition, seq_len, draft_model_params
    )
    target_draft_time = max(1e-6, target_draft_time)

    fallback_depth = min_depth
    if derive_width(effective_nodes, fallback_depth) == 1:
        fallback_depth = min(fallback_depth, max_single_path_depth)
    best_depth = max(1, fallback_depth)
    best_width = derive_width(effective_nodes, best_depth)
    best_score = float("-inf")
    best_est_draft_t = float("inf")

    for depth in range(min_depth, max_depth + 1):
        width = derive_width(effective_nodes, depth)
        if width <= 0:
            continue
        if width == 1 and depth > max_single_path_depth:
            continue

        full_nodes = _full_tree_draft_nodes(width, depth)
        estimated_nodes = min(full_nodes, effective_nodes)
        est_draft_t = estimated_nodes * per_node_cost
        est_send_t = compute_t_net_send(
            1, estimated_nodes, condition.effective_bandwidth, condition.latency_ms
        )
        depth_gap = abs(depth - preferred_depth)
        overrun = max(0.0, est_draft_t - target_draft_time) / target_draft_time
        chain_penalty = max(0, depth - 3) if width == 1 else 0.0
        width_bonus = math.log1p(width)
        node_use_bonus = estimated_nodes / max(1, effective_nodes)

        # 语义偏好仍然保留，但显式惩罚超时深链和过大同步代价。
        score = (
            -0.9 * depth_gap
            + 0.7 * width_bonus
            + 0.25 * node_use_bonus
            - 2.0 * overrun
            - 0.35 * chain_penalty
            - 0.20 * (est_send_t / target_draft_time)
        )

        if score > best_score or (
            score == best_score and est_draft_t < best_est_draft_t
        ):
            best_score = score
            best_depth = depth
            best_width = width
            best_est_draft_t = est_draft_t

    return best_depth, best_width


# ==========================================
# 9. 仿真时延纯函数（不变）
# ==========================================

def compute_t_draft_tree(
    tree_nodes: list,
    draft_params: float,
    prompt_seq_len: int,
    effective_flops: float,
) -> float:
    generated_tokens = max(0, len(tree_nodes) - 1)
    return COMPUTE_TIME_SCALE * generated_tokens * (2.0 * draft_params * prompt_seq_len) / (
        effective_flops * 1e12
    )


def compute_t_net_send(
    num_paths: int,
    avg_path_len: float,
    effective_bandwidth: float,
    latency_ms: float,
) -> float:
    bytes_sent = num_paths * avg_path_len * TOKEN_TRANSFER_BYTES
    return bytes_sent / max(1.0, effective_bandwidth * 1e9) + latency_ms / 1000.0


def compute_t_tree_net_send(
    tree_nodes: int,
    effective_bandwidth: float,
    latency_ms: float,
) -> float:
    bytes_sent = tree_nodes * TOKEN_TRANSFER_BYTES
    return bytes_sent / max(1.0, effective_bandwidth * 1e9) + latency_ms / 1000.0


def compute_t_verify_paths(
    target_params: float,
    generated_tokens: int,
    max_seq_len: int,
    cloud_flops: float,
) -> float:
    return COMPUTE_TIME_SCALE * (2.0 * target_params * generated_tokens * max_seq_len) / (
        cloud_flops * 1e12
    )


def compute_t_verify_tree(
    target_params: float,
    active_devices: List[SimDeviceState],
    cloud_flops: float,
) -> float:
    total_tokens = sum(dev.round_actual_nodes for dev in active_devices)
    max_seq_len = max(
        (dev.generated_ids.shape[1] + dev.round_actual_nodes for dev in active_devices),
        default=1,
    )
    return COMPUTE_TIME_SCALE * (2.0 * target_params * total_tokens * max_seq_len) / (
        cloud_flops * 1e12
    )


def compute_t_net_recv(
    tokens_returned: int,
    effective_bandwidth: float,
) -> float:
    return (tokens_returned * TOKEN_TRANSFER_BYTES) / max(1.0, effective_bandwidth * 1e9)


def compute_round_total_time(
    per_device_t_draft: Dict[int, float],
    per_device_t_net_send: Dict[int, float],
    t_verify: float,
    per_device_t_net_recv: Dict[int, float],
) -> float:
    if per_device_t_draft:
        sync_point = max(
            per_device_t_draft[did] + per_device_t_net_send[did]
            for did in per_device_t_draft
        )
    else:
        sync_point = 0.0
    recv_point = max(per_device_t_net_recv.values()) if per_device_t_net_recv else 0.0
    return sync_point + t_verify + recv_point


# ==========================================
# 10. 核心推理函数（来自 edge_cloud_decode.py，不变）
# ==========================================

def build_draft_tree_v1(draft_model, generated_ids, tree_depth, top_k,
                        confidence_threshold, max_tree_nodes, eos_token_id):
    """BFS 方式构建 Draft Tree。"""
    tree_nodes = [{
        'token_id': -1,
        'prob': 1.0,
        'path_prob': 1.0,
        'depth': 0,
        'parent_idx': -1,
        'children_indices': [],
        'sequence': generated_ids[0].clone(),
    }]
    active_indices = [0]

    for d in range(tree_depth):
        if not active_indices or len(tree_nodes) - 1 >= max_tree_nodes:
            break

        batch_seqs = torch.stack([tree_nodes[i]['sequence'] for i in active_indices])
        with torch.no_grad():
            outputs = draft_model(batch_seqs)
            last_logits = outputs.logits[:, -1, :]

        probs = F.softmax(last_logits, dim=-1)
        topk_probs, topk_ids = torch.topk(probs, k=top_k, dim=-1)

        next_active = []
        for i, node_idx in enumerate(active_indices):
            for j in range(top_k):
                p = topk_probs[i, j].item()
                token_id = topk_ids[i, j].item()
                if p < confidence_threshold:
                    continue
                if len(tree_nodes) - 1 >= max_tree_nodes:
                    break
                is_eos = (token_id == eos_token_id)
                new_idx = len(tree_nodes)
                child_token_tensor = torch.tensor(
                    [token_id], dtype=torch.long, device=device
                )
                new_sequence = torch.cat([
                    tree_nodes[node_idx]['sequence'], child_token_tensor
                ])
                tree_nodes.append({
                    'token_id': token_id,
                    'prob': p,
                    'path_prob': tree_nodes[node_idx].get('path_prob', 1.0) * p,
                    'depth': d + 1,
                    'parent_idx': node_idx,
                    'children_indices': [],
                    'sequence': new_sequence,
                })
                tree_nodes[node_idx]['children_indices'].append(new_idx)
                if not is_eos:
                    next_active.append(new_idx)
        active_indices = next_active

    return tree_nodes


def build_draft_tree_v2_adaptive(
    draft_model,
    generated_ids,
    tree_depth,
    top_k,
    confidence_threshold,
    max_tree_nodes,
    eos_token_id,
    low_confidence_penalty: float = 0.10,
    depth_reward: float = 0.25,
    min_draft_tokens: int = 1,
):
    """
    Node-level adaptive draft tree constructor.

    Unlike v1, which first fixes a complete depth/width shape and then expands
    the tree layer by layer, v2 maintains a frontier priority queue. Nodes with
    higher estimated path probability are expanded first, so the same budget can
    be spent on a non-uniform tree. Low-confidence candidates are not hard
    pruned; they receive a lower priority. Therefore every active device with a
    positive budget can still upload at least one verifiable draft token.
    """
    max_tree_nodes = int(max_tree_nodes)
    tree_depth = int(max(1, tree_depth))
    top_k = int(max(1, top_k))
    min_draft_tokens = min(max_tree_nodes, max(0, int(min_draft_tokens)))

    tree_nodes = [{
        'token_id': -1,
        'prob': 1.0,
        'path_prob': 1.0,
        'depth': 0,
        'parent_idx': -1,
        'children_indices': [],
        'sequence': generated_ids[0].clone(),
    }]
    if max_tree_nodes <= 0:
        return tree_nodes

    candidate_heap = []
    push_counter = 0

    def push_candidate(
        parent_idx: int,
        token_id: int,
        prob: float,
        path_prob: float,
        depth: int,
    ) -> None:
        nonlocal push_counter
        confidence_factor = 1.0 if prob >= confidence_threshold else low_confidence_penalty
        score = path_prob * ((1.0 + depth_reward) ** depth) * confidence_factor
        push_counter += 1
        heapq.heappush(
            candidate_heap,
            (-score, push_counter, parent_idx, token_id, prob, path_prob, depth),
        )

    def generate_candidates(parent_idx: int) -> None:
        parent = tree_nodes[parent_idx]
        if parent['depth'] >= tree_depth:
            return

        with torch.no_grad():
            outputs = draft_model(parent['sequence'].unsqueeze(0))
            last_logits = outputs.logits[:, -1, :]

        probs = F.softmax(last_logits.float(), dim=-1)
        k = min(top_k, probs.shape[-1])
        if k <= 0:
            return
        topk_probs, topk_ids = torch.topk(probs, k=k, dim=-1)

        for j in range(k):
            p = topk_probs[0, j].item()
            token_id = topk_ids[0, j].item()
            child_depth = parent['depth'] + 1
            child_path_prob = parent.get('path_prob', 1.0) * p
            push_candidate(parent_idx, token_id, p, child_path_prob, child_depth)

    generate_candidates(0)

    while candidate_heap and len(tree_nodes) - 1 < max_tree_nodes:
        _, _, parent_idx, token_id, p, path_prob, child_depth = heapq.heappop(candidate_heap)
        if len(tree_nodes) - 1 >= min_draft_tokens and p < confidence_threshold:
            break
        parent = tree_nodes[parent_idx]
        if child_depth != parent['depth'] + 1 or child_depth > tree_depth:
            continue

        child_token_tensor = torch.tensor(
            [token_id], dtype=torch.long, device=parent['sequence'].device
        )
        child_sequence = torch.cat([parent['sequence'], child_token_tensor])
        new_idx = len(tree_nodes)
        tree_nodes.append({
            'token_id': token_id,
            'prob': p,
            'path_prob': path_prob,
            'depth': child_depth,
            'parent_idx': parent_idx,
            'children_indices': [],
            'sequence': child_sequence,
        })
        parent['children_indices'].append(new_idx)

        if token_id != eos_token_id and child_depth < tree_depth:
            generate_candidates(new_idx)

    return tree_nodes


def build_v3_candidate_features(
    *,
    prob: float,
    path_prob: float,
    depth: int,
    tree_depth: int,
    sibling_rank: int,
    top_k: int,
    selected_nodes: int,
    max_tree_nodes: int,
    parent_prob: float,
    parent_path_prob: float,
    entropy: float,
    top1_gap: float,
) -> List[float]:
    eps = 1e-12
    return [
        float(prob),
        float(math.log(max(prob, eps))),
        float(path_prob),
        float(math.log(max(path_prob, eps))),
        float(depth / max(1, tree_depth)),
        float(sibling_rank / max(1, top_k - 1)),
        float(selected_nodes / max(1, max_tree_nodes)),
        float((max_tree_nodes - selected_nodes) / max(1, max_tree_nodes)),
        float(parent_prob),
        float(parent_path_prob),
        float(entropy),
        float(top1_gap),
    ]


def build_draft_tree_v3_learned(
    draft_model,
    generated_ids,
    tree_depth,
    top_k,
    confidence_threshold,
    max_tree_nodes,
    eos_token_id,
    policy_path: Optional[str] = None,
    min_draft_tokens: int = 1,
):
    """
    Learned node-level draft tree constructor.

    v3 keeps the node-level priority-queue search, but the queue priority is
    produced directly by a learnable MLP. The fixed v2 path-probability score is
    not used here; v3 learns the expansion order from online verification
    feedback.
    """
    max_tree_nodes = int(max_tree_nodes)
    tree_depth = int(max(1, tree_depth))
    top_k = int(max(1, top_k))
    min_draft_tokens = min(max_tree_nodes, max(0, int(min_draft_tokens)))

    tree_nodes = [{
        'token_id': -1,
        'prob': 1.0,
        'path_prob': 1.0,
        'depth': 0,
        'parent_idx': -1,
        'children_indices': [],
        'sequence': generated_ids[0].clone(),
    }]
    if max_tree_nodes <= 0:
        return tree_nodes

    policy = get_v3_policy(policy_path)
    candidate_heap = []
    push_counter = 0

    def push_candidate(
        parent_idx: int,
        token_id: int,
        prob: float,
        path_prob: float,
        depth: int,
        sibling_rank: int,
        entropy: float,
        top1_gap: float,
    ) -> None:
        nonlocal push_counter
        parent = tree_nodes[parent_idx]
        features = build_v3_candidate_features(
            prob=prob,
            path_prob=path_prob,
            depth=depth,
            tree_depth=tree_depth,
            sibling_rank=sibling_rank,
            top_k=top_k,
            selected_nodes=len(tree_nodes) - 1,
            max_tree_nodes=max_tree_nodes,
            parent_prob=parent.get('prob', 1.0),
            parent_path_prob=parent.get('path_prob', 1.0),
            entropy=entropy,
            top1_gap=top1_gap,
        )
        with torch.no_grad():
            feature_tensor = torch.tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
            score = float(policy(feature_tensor).item())
        push_counter += 1
        heapq.heappush(
            candidate_heap,
            (-score, push_counter, parent_idx, token_id, prob, path_prob, depth, features),
        )

    def generate_candidates(parent_idx: int) -> None:
        parent = tree_nodes[parent_idx]
        if parent['depth'] >= tree_depth:
            return

        with torch.no_grad():
            outputs = draft_model(parent['sequence'].unsqueeze(0))
            last_logits = outputs.logits[:, -1, :]

        probs = F.softmax(last_logits.float(), dim=-1)
        k = min(top_k, probs.shape[-1])
        if k <= 0:
            return
        topk_probs, topk_ids = torch.topk(probs, k=k, dim=-1)
        topk_prob_values = [topk_probs[0, j].item() for j in range(k)]
        topk_mass = max(1e-12, sum(topk_prob_values))
        entropy = -sum((p / topk_mass) * math.log(max(p / topk_mass, 1e-12)) for p in topk_prob_values)
        entropy = entropy / max(1e-12, math.log(max(2, k)))
        top1_gap = topk_prob_values[0] - (topk_prob_values[1] if k > 1 else 0.0)

        for j in range(k):
            p = topk_prob_values[j]
            token_id = topk_ids[0, j].item()
            child_depth = parent['depth'] + 1
            child_path_prob = parent.get('path_prob', 1.0) * p
            push_candidate(
                parent_idx,
                token_id,
                p,
                child_path_prob,
                child_depth,
                sibling_rank=j,
                entropy=entropy,
                top1_gap=top1_gap,
            )

    generate_candidates(0)

    while candidate_heap and len(tree_nodes) - 1 < max_tree_nodes:
        _, _, parent_idx, token_id, p, path_prob, child_depth, features = heapq.heappop(candidate_heap)
        if len(tree_nodes) - 1 >= min_draft_tokens and p < confidence_threshold:
            break
        parent = tree_nodes[parent_idx]
        if child_depth != parent['depth'] + 1 or child_depth > tree_depth:
            continue

        child_token_tensor = torch.tensor(
            [token_id], dtype=torch.long, device=parent['sequence'].device
        )
        child_sequence = torch.cat([parent['sequence'], child_token_tensor])
        new_idx = len(tree_nodes)
        tree_nodes.append({
            'token_id': token_id,
            'prob': p,
            'path_prob': path_prob,
            'depth': child_depth,
            'parent_idx': parent_idx,
            'children_indices': [],
            'sequence': child_sequence,
            'v3_features': features,
        })
        parent['children_indices'].append(new_idx)

        if token_id != eos_token_id and child_depth < tree_depth:
            generate_candidates(new_idx)

    return tree_nodes


def build_draft_tree(draft_model, generated_ids, tree_depth, top_k,
                     confidence_threshold, max_tree_nodes, eos_token_id):
    return build_draft_tree_v1(
        draft_model,
        generated_ids,
        tree_depth,
        top_k,
        confidence_threshold,
        max_tree_nodes,
        eos_token_id,
    )


def count_draft_forward_nodes(tree_nodes) -> int:
    """Count prefixes that actually contribute child candidates in the draft tree."""
    return sum(1 for node in tree_nodes if node['children_indices'])


def enumerate_leaf_paths(tree_nodes):
    """提取所有 root-to-leaf 路径。"""
    paths = []
    for i, node in enumerate(tree_nodes):
        if i == 0:
            continue
        if len(node['children_indices']) == 0:
            path_tokens = []
            idx = i
            while idx != 0:
                path_tokens.append(tree_nodes[idx]['token_id'])
                idx = tree_nodes[idx]['parent_idx']
            path_tokens.reverse()
            paths.append(path_tokens)
    return paths


def _node_path_tokens(tree_nodes, node_idx: int) -> List[int]:
    tokens = []
    idx = node_idx
    while idx != 0:
        tokens.append(tree_nodes[idx]['token_id'])
        idx = tree_nodes[idx]['parent_idx']
    tokens.reverse()
    return tokens


def collect_v3_online_training_examples(
    active_devices: List[SimDeviceState],
    verify_results: Dict,
) -> Tuple[List[List[float]], List[float]]:
    features: List[List[float]] = []
    labels: List[float] = []

    for dev in active_devices:
        result = verify_results.get(dev.device_id)
        if result is None:
            accepted = 0
            best_path_tokens: List[int] = []
        else:
            accepted, best_path_tokens, _ = result
        accepted_prefix = best_path_tokens[:accepted]

        for idx, node in enumerate(dev.tree_nodes or []):
            if idx == 0 or 'v3_features' not in node:
                continue
            path_tokens = _node_path_tokens(dev.tree_nodes, idx)
            is_positive = (
                len(path_tokens) <= accepted
                and path_tokens == accepted_prefix[:len(path_tokens)]
            )
            features.append(node['v3_features'])
            labels.append(1.0 if is_positive else 0.0)

    return features, labels


def update_v3_policy_online(
    *,
    policy_path: Optional[str],
    features: List[List[float]],
    labels: List[float],
    lr: float,
    steps: int,
    max_examples: int,
    positive_weight: float,
) -> Dict[str, float]:
    if not features:
        return {"examples": 0, "positive_examples": 0, "loss": 0.0}

    if max_examples > 0 and len(features) > max_examples:
        paired = list(zip(features, labels))
        random.shuffle(paired)
        paired = paired[:max_examples]
        features, labels = [p[0] for p in paired], [p[1] for p in paired]

    x = torch.tensor(features, dtype=torch.float32, device=device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    policy = get_v3_policy(policy_path)
    optimizer = get_v3_optimizer(policy_path, lr)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(positive_weight), dtype=torch.float32, device=device)
    )

    policy.train()
    loss_value = 0.0
    with torch.enable_grad():
        for _ in range(max(1, int(steps))):
            logits = policy(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            loss_value = float(loss.item())
    policy.eval()

    return {
        "examples": float(len(features)),
        "positive_examples": float(y.sum().item()),
        "loss": loss_value,
    }


def handle_fallback_devices(target_model, fallback_devices, eos_token_id):
    """对本轮无法参与投机的设备，单独调用 target_model 生成一个 token。"""
    for dev in fallback_devices:
        with torch.no_grad():
            output = target_model(dev.generated_ids)
            next_token = torch.argmax(
                output.logits[:, -1, :], dim=-1
            ).unsqueeze(0)
        dev.generated_ids = torch.cat([dev.generated_ids, next_token], dim=-1)
        dev.steps += 1
        if next_token.item() == eos_token_id:
            dev.finished = True


def multi_device_batch_verify(target_model, active_devices):
    """
    合并所有设备的候选路径为一个 batch，单次 target_model 前向传播，
    返回每设备最优路径的验证结果。
    """
    flat_paths, path_device_ids, path_prompt_lens, path_generated_ids = [], [], [], []
    for dev in active_devices:
        prompt_len = dev.generated_ids.shape[1]
        for path in dev.paths:
            flat_paths.append(path)
            path_device_ids.append(dev.device_id)
            path_prompt_lens.append(prompt_len)
            path_generated_ids.append(dev.generated_ids)

    total_paths = len(flat_paths)
    max_seq_len = max(path_prompt_lens[i] + len(flat_paths[i]) for i in range(total_paths))

    batched_input_ids, attention_masks = [], []
    for i in range(total_paths):
        seq = torch.cat([
            path_generated_ids[i][0],
            torch.tensor(flat_paths[i], dtype=torch.long, device=device)
        ])
        real_len = len(seq)
        pad_len = max_seq_len - real_len
        if pad_len > 0:
            seq = torch.cat([seq, torch.full((pad_len,), PAD_TOKEN_ID, dtype=torch.long, device=device)])
        mask = torch.cat([
            torch.ones(real_len, dtype=torch.long, device=device),
            torch.zeros(pad_len, dtype=torch.long, device=device)
        ])
        batched_input_ids.append(seq)
        attention_masks.append(mask)

    batched_input_ids = torch.stack(batched_input_ids)
    attention_masks = torch.stack(attention_masks)

    with torch.no_grad():
        target_outputs = target_model(
            input_ids=batched_input_ids,
            attention_mask=attention_masks
        )
    target_logits = target_outputs.logits

    path_accepted = []
    for i in range(total_paths):
        prompt_len = path_prompt_lens[i]
        path_tokens = flat_paths[i]
        preds = torch.argmax(
            target_logits[i, prompt_len - 1: prompt_len - 1 + len(path_tokens), :],
            dim=-1
        )
        accepted = 0
        for j in range(len(path_tokens)):
            if path_tokens[j] == preds[j].item():
                accepted += 1
            else:
                break
        path_accepted.append(accepted)

    device_best = defaultdict(lambda: {'accepted': 0, 'flat_idx': 0, 'path_tokens': []})
    for i in range(total_paths):
        did = path_device_ids[i]
        if path_accepted[i] > device_best[did]['accepted']:
            device_best[did] = {'accepted': path_accepted[i], 'flat_idx': i, 'path_tokens': flat_paths[i]}

    results = {}
    for did, best in device_best.items():
        prompt_len = path_prompt_lens[best['flat_idx']]
        bonus_token = torch.argmax(
            target_logits[best['flat_idx'], prompt_len - 1 + best['accepted'], :]
        ).reshape(1, 1)
        results[did] = (best['accepted'], best['path_tokens'], bonus_token)

    return results


# ==========================================
# 11. 带两层控制仿真的主函数
# ==========================================

def edge_cloud_sim_decode(
    prompt_texts: List[str],
    target_model,
    draft_model,
    tokenizer,
    device_configs: List[DeviceSimConfig],
    # ── 系统层参数 ──────────────────────────────────────────────────
    target_token_budget: int = 200,     # N_max：target server 每轮可验证节点总量上限
    cloud_flops: float = 100.0,         # 云端算力（TFLOPS）
    draft_model_params: Optional[float] = None,
    target_model_params: Optional[float] = None,
    # ── 设备层参数 ──────────────────────────────────────────────────
    d_min: int = 1,                     # 树深下界
    d_max: int = 8,                     # 树深上界
    depth_w1: float = 1.0,              # ema_accept_depth 权重
    depth_w2: float = 0.5,              # ema_accept_rate 权重
    depth_w3: float = 0.3,              # entropy 惩罚
    depth_w4: float = 0.2,              # margin 奖励
    # ── 固定全局超参（第一版不动态化）──────────────────────────────
    global_top_k: int = 3,
    confidence_threshold: float = 0.3,
    allocate_mode: str = "reward",
    ema_alpha: float = 0.3,             # EMA 平滑系数
    # ── 生成控制 ────────────────────────────────────────────────────
    max_new_tokens: int = 128,
    condition_seed: Optional[int] = None,
    latency_count_mode: str = "actual",
    tree_width_mode: str = "fitted",
    tree_constructor: str = "v1",
    v3_policy_path: Optional[str] = None,
    v3_online_update: bool = False,
    v3_online_lr: float = 1e-3,
    v3_online_steps: int = 1,
    v3_online_max_examples: int = 256,
    v3_online_positive_weight: float = 2.0,
    verbose: bool = True,
) -> Tuple[List[SimRoundState], List[Dict], Dict]:
    """
    两层控制的端云协同 Draft Tree 投机解码仿真。

    系统层（SystemBudgetAllocator）：
        target server 按收益/成本比将固定总预算 N_max 分配给各设备，
        收益好 + 算力强的设备获得更多节点预算，允许 N_i = 0。

    设备层（compute_device_tree_depth）：
        每台设备根据 EMA 历史接受表现 + 当前语义置信，
        独立决定本轮树深 D_i，驱动 build_draft_tree。

    Returns:
        sim_rounds         : 每轮 SimRoundState 列表（完整仿真轨迹）
        per_device_results : 每设备最终结果（含两层控制仿真字段）
        aggregate          : 汇总指标
    """
    eos_token_id = tokenizer.eos_token_id
    num_devices = len(prompt_texts)
    assert num_devices == len(device_configs), \
        "prompt_texts 数量必须与 device_configs 数量一致"

    if draft_model_params is None:
        draft_model_params = infer_model_param_count(draft_model)
    if target_model_params is None:
        target_model_params = infer_model_param_count(target_model)
    if latency_count_mode not in {"actual", "allocated"}:
        raise ValueError("latency_count_mode must be one of: actual, allocated")
    if tree_width_mode not in {"fitted", "fill_budget"}:
        raise ValueError("tree_width_mode must be one of: fitted, fill_budget")
    if tree_constructor not in {"v1", "v2", "v3"}:
        raise ValueError("tree_constructor must be one of: v1, v2, v3")

    # 初始化设备状态
    devices: List[SimDeviceState] = []
    for cfg in device_configs:
        input_ids = tokenizer.encode(
            prompt_texts[cfg.device_id], return_tensors="pt"
        ).to(device)
        devices.append(SimDeviceState(
            device_id=cfg.device_id,
            prompt_text=prompt_texts[cfg.device_id],
            generated_ids=input_ids.clone(),
        ))

    simulator = DynamicConditionSimulator(device_configs, seed=condition_seed)
    budget_allocator = SystemBudgetAllocator(
        target_budget=target_token_budget,
        draft_model_params=draft_model_params,
    )

    if verbose:
        print(f"\n--- 端云协同两层控制仿真推理（{num_devices} 台设备）---")
        print(f"系统层预算: N_max={target_token_budget}  云端算力: {cloud_flops} TFLOPS")
        print(
            f"仿真参数量: draft={draft_model_params / 1e9:.3f}B  "
            f"target={target_model_params / 1e9:.3f}B"
        )
        print(
            f"设备层深度范围: [{d_min}, {d_max}]  "
            f"width=budget-fitted  constructor={tree_constructor}  "
            f"threshold={confidence_threshold}\n"
        )

    sim_rounds: List[SimRoundState] = []
    total_sim_time = 0.0
    total_target_calls = 0
    total_allocated_nodes_all = 0
    total_effective_nodes_all = 0
    total_actual_nodes_all = 0
    total_accepted_all = 0
    v3_online_updates = 0
    v3_online_examples = 0
    v3_online_positive_examples = 0
    v3_online_loss_sum = 0.0
    wall_start = time.time()
    round_idx = 0

    with torch.no_grad():
        while not all(dev.finished for dev in devices):
            # 检查步数上限
            for dev in devices:
                if not dev.finished and dev.steps >= max_new_tokens:
                    dev.finished = True
            if all(dev.finished for dev in devices):
                break

            active_devs = [d for d in devices if not d.finished]

            # ===== Step A: 采样本轮动态条件 =====
            round_conditions = simulator.sample_round_conditions(round_idx)
            active_conditions = {
                d.device_id: round_conditions[d.device_id] for d in active_devs
            }

            # ===== Step B: 计算 avg_seq_len（用于系统层成本估算）=====
            avg_seq_len = sum(
                d.generated_ids.shape[1] for d in active_devs
            ) / len(active_devs)

            # ===== Step C: 系统层 —— 收益驱动预算分配 =====
            budget_map = budget_allocator.allocate(
                active_conditions, active_devs, avg_seq_len, allocate_mode=allocate_mode
            )
            for dev in active_devs:
                dev.round_allocated_nodes = budget_map[dev.device_id]
                dev.round_effective_nodes = min(
                    dev.round_allocated_nodes,
                    max(0, max_new_tokens - dev.steps),
                )
                dev.round_tree_width = 0
                dev.round_actual_nodes = 0
                dev.round_draft_forward_count = 0
                dev.round_actual_depth = 0
                dev.round_num_paths = 0

            seq_len_map = {
                dev.device_id: dev.generated_ids.shape[1] for dev in active_devs
            }
            per_node_costs = {
                dev.device_id: estimate_cost_per_node(
                    active_conditions[dev.device_id],
                    seq_len_map[dev.device_id],
                    draft_model_params,
                )
                for dev in active_devs
            }
            provisional_draft_times = [
                dev.round_effective_nodes * per_node_costs[dev.device_id]
                for dev in active_devs
                if dev.round_effective_nodes > 0
            ]
            if provisional_draft_times:
                round_target_draft_time = (
                    sum(provisional_draft_times) / len(provisional_draft_times)
                )
            else:
                round_target_draft_time = 0.0

            # ===== Step D: 设备层 —— 语义信号提取 + 树深决策 =====
            for dev in active_devs:
                if dev.round_effective_nodes == 0:
                    # N_i=0 设备本轮不构树，跳过语义提取（节省一次前向）
                    continue
                entropy, margin = extract_semantic_stats(draft_model, dev.generated_ids)
                dev.last_entropy = entropy
                dev.last_margin = margin
                chosen_depth, chosen_width = select_device_tree_shape(
                    dev=dev,
                    condition=active_conditions[dev.device_id],
                    effective_nodes=dev.round_effective_nodes,
                    seq_len=seq_len_map[dev.device_id],
                    target_draft_time=round_target_draft_time,
                    draft_model_params=draft_model_params,
                    d_min=d_min,
                    d_max=d_max,
                    depth_w1=depth_w1,
                    depth_w2=depth_w2,
                    depth_w3=depth_w3,
                    depth_w4=depth_w4,
                    tree_width_mode=tree_width_mode,
                )
                dev.round_tree_depth = chosen_depth
                dev.round_tree_width = chosen_width

            # ===== Step E: 构树（N_i=0 直接 fallback）=====
            active_tree_devices: List[SimDeviceState] = []
            fallback_devices: List[SimDeviceState] = []

            for dev in active_devs:
                dev.loop_counts += 1

                if dev.round_effective_nodes == 0:
                    # 显式 fallback：系统层判定本轮不值得给该设备分配预算
                    fallback_devices.append(dev)
                    continue

                if tree_constructor == "v3":
                    tree_nodes = build_draft_tree_v3_learned(
                        draft_model,
                        dev.generated_ids,
                        tree_depth=dev.round_tree_depth,
                        top_k=max(1, min(global_top_k, dev.round_tree_width)),
                        confidence_threshold=confidence_threshold,
                        max_tree_nodes=dev.round_effective_nodes,
                        eos_token_id=eos_token_id,
                        policy_path=v3_policy_path,
                    )
                elif tree_constructor == "v2":
                    tree_nodes = build_draft_tree_v2_adaptive(
                        draft_model,
                        dev.generated_ids,
                        tree_depth=dev.round_tree_depth,
                        top_k=max(1, min(global_top_k, dev.round_tree_width)),
                        confidence_threshold=confidence_threshold,
                        max_tree_nodes=dev.round_effective_nodes,
                        eos_token_id=eos_token_id,
                    )
                else:
                    tree_nodes = build_draft_tree_v1(
                        draft_model, dev.generated_ids,
                        tree_depth=dev.round_tree_depth,
                        top_k=dev.round_tree_width,
                        confidence_threshold=confidence_threshold,
                        max_tree_nodes=dev.round_effective_nodes,
                        eos_token_id=eos_token_id,
                    )

                actual_size = len(tree_nodes)
                actual_draft_nodes = actual_size - 1
                draft_forward_count = count_draft_forward_nodes(tree_nodes)
                actual_depth = max(n['depth'] for n in tree_nodes)
                dev.tree_nodes = tree_nodes
                dev.round_actual_nodes = actual_draft_nodes
                dev.round_draft_forward_count = draft_forward_count
                dev.round_actual_depth = actual_depth
                dev.tree_node_counts.append(actual_draft_nodes)
                dev.tree_depth_counts.append(actual_depth)
                dev.total_drafted += actual_draft_nodes

                dev.paths = enumerate_leaf_paths(tree_nodes)
                dev.round_num_paths = len(dev.paths)

                if dev.paths:
                    active_tree_devices.append(dev)
                else:
                    # 路径为空（置信阈值剪枝）→ 也走 fallback
                    fallback_devices.append(dev)

            # ===== Step F: 处理 fallback 设备 =====
            if fallback_devices:
                handle_fallback_devices(target_model, fallback_devices, eos_token_id)
                # fallback 设备更新 EMA（以 0 收益记录，使系统层逐渐降低其预算）
                for dev in fallback_devices:
                    if dev.round_allocated_nodes > 0:
                        # 有预算但路径为空：记 0 收益，让分配器降低其优先级
                        dev.ema_accept_depth = ema_alpha * 0 + (1 - ema_alpha) * dev.ema_accept_depth
                        dev.ema_accept_rate = ema_alpha * 0 + (1 - ema_alpha) * dev.ema_accept_rate
                        dev.ema_reward_per_node = ema_alpha * 0 + (1 - ema_alpha) * dev.ema_reward_per_node

            # ===== Step G: 计算构树+发送仿真时延 =====
            per_device_t_draft: Dict[int, float] = {}
            per_device_t_net_send: Dict[int, float] = {}
            entropy_snapshot: Dict[int, float] = {}
            margin_snapshot: Dict[int, float] = {}

            for dev in active_tree_devices:
                cond = active_conditions[dev.device_id]
                seq_len = dev.generated_ids.shape[1]   # 用设备实际序列长度
                if latency_count_mode == "allocated":
                    latency_nodes = dev.round_effective_nodes
                    t_d = COMPUTE_TIME_SCALE * latency_nodes * (
                        2.0 * draft_model_params * seq_len
                    ) / (cond.effective_flops * 1e12)
                    t_s = compute_t_tree_net_send(
                        latency_nodes, cond.effective_bandwidth, cond.latency_ms
                    )
                else:
                    t_d = compute_t_draft_tree(dev.tree_nodes, draft_model_params, seq_len, cond.effective_flops)
                    t_s = compute_t_tree_net_send(
                        dev.round_actual_nodes, cond.effective_bandwidth, cond.latency_ms
                    )
                dev.round_t_draft = t_d
                dev.round_t_net_send = t_s
                per_device_t_draft[dev.device_id] = t_d
                per_device_t_net_send[dev.device_id] = t_s
                entropy_snapshot[dev.device_id] = dev.last_entropy
                margin_snapshot[dev.device_id] = dev.last_margin

            # ===== Step H: 批量验证 + 云端仿真时延 =====
            verify_results: Dict = {}
            t_verify = 0.0

            if active_tree_devices:
                t_verify = compute_t_verify_tree(
                    target_model_params, active_tree_devices, cloud_flops
                )
                total_target_calls += 1
                verify_results = multi_device_batch_verify(target_model, active_tree_devices)

            if tree_constructor == "v3" and v3_online_update and active_tree_devices:
                online_features, online_labels = collect_v3_online_training_examples(
                    active_tree_devices,
                    verify_results,
                )
                update_stats = update_v3_policy_online(
                    policy_path=v3_policy_path,
                    features=online_features,
                    labels=online_labels,
                    lr=v3_online_lr,
                    steps=v3_online_steps,
                    max_examples=v3_online_max_examples,
                    positive_weight=v3_online_positive_weight,
                )
                if update_stats["examples"] > 0:
                    v3_online_updates += 1
                    v3_online_examples += int(update_stats["examples"])
                    v3_online_positive_examples += int(update_stats["positive_examples"])
                    v3_online_loss_sum += float(update_stats["loss"])

            # ===== Step I: 分发结果 + EMA 状态更新（闭环反馈）=====
            per_device_t_net_recv: Dict[int, float] = {}
            round_accepted: Dict[int, int] = {}
            round_reward: Dict[int, float] = {}
            ema_depth_snap: Dict[int, float] = {}
            ema_rate_snap: Dict[int, float] = {}
            ema_reward_snap: Dict[int, float] = {}

            for dev in active_tree_devices:
                if dev.device_id not in verify_results:
                    round_accepted[dev.device_id] = 0
                    round_reward[dev.device_id] = 0.0
                    per_device_t_net_recv[dev.device_id] = 0.0
                    # 更新 EMA（无结果视为 0 收益）
                    dev.ema_accept_depth = ema_alpha * 0 + (1 - ema_alpha) * dev.ema_accept_depth
                    dev.ema_accept_rate = ema_alpha * 0 + (1 - ema_alpha) * dev.ema_accept_rate
                    dev.ema_reward_per_node = ema_alpha * 0 + (1 - ema_alpha) * dev.ema_reward_per_node
                    ema_depth_snap[dev.device_id] = dev.ema_accept_depth
                    ema_rate_snap[dev.device_id] = dev.ema_accept_rate
                    ema_reward_snap[dev.device_id] = dev.ema_reward_per_node
                    continue

                best_accepted, best_path_tokens, bonus_token = verify_results[dev.device_id]
                dev.total_accepted += best_accepted
                dev.round_accepted_tokens = best_accepted

                if best_accepted > 0:
                    accepted_tensor = torch.tensor(
                        [best_path_tokens[:best_accepted]], dtype=torch.long, device=device
                    )
                    dev.generated_ids = torch.cat([dev.generated_ids, accepted_tensor], dim=-1)
                dev.generated_ids = torch.cat([dev.generated_ids, bonus_token], dim=-1)
                dev.steps += (best_accepted + 1)
                if bonus_token.item() == eos_token_id:
                    dev.finished = True

                # 接收时延
                cond = active_conditions[dev.device_id]
                t_r = compute_t_net_recv(best_accepted + 1, cond.effective_bandwidth)
                dev.round_t_net_recv = t_r
                per_device_t_net_recv[dev.device_id] = t_r

                # ── EMA 闭环更新 ──────────────────────────────────────
                accept_rate = best_accepted / max(1, dev.round_actual_nodes)
                reward_per_node = best_accepted / max(1, dev.round_effective_nodes)
                dev.ema_accept_depth = ema_alpha * best_accepted + (1 - ema_alpha) * dev.ema_accept_depth
                dev.ema_accept_rate = ema_alpha * accept_rate + (1 - ema_alpha) * dev.ema_accept_rate
                dev.ema_reward_per_node = ema_alpha * reward_per_node + (1 - ema_alpha) * dev.ema_reward_per_node

                round_accepted[dev.device_id] = best_accepted
                round_reward[dev.device_id] = reward_per_node
                ema_depth_snap[dev.device_id] = dev.ema_accept_depth
                ema_rate_snap[dev.device_id] = dev.ema_accept_rate
                ema_reward_snap[dev.device_id] = dev.ema_reward_per_node

                # 累计仿真时延
                dev.cumulative_draft_time += dev.round_t_draft
                dev.cumulative_net_send_time += dev.round_t_net_send
                dev.cumulative_net_recv_time += t_r

            # ===== Step J: 计算本轮总仿真时间 =====
            t_round = compute_round_total_time(
                per_device_t_draft, per_device_t_net_send,
                t_verify, per_device_t_net_recv
            )
            total_sim_time += t_round
            for dev in active_tree_devices:
                dev.cumulative_sim_time += t_round

            # 累计统计
            round_total_accepted = sum(round_accepted.values())
            total_accepted_all += round_total_accepted
            total_allocated_nodes_all += sum(budget_map.values())
            total_effective_nodes_all += sum(d.round_effective_nodes for d in active_devs)
            actual_nodes_this_round = sum(d.round_actual_nodes for d in active_tree_devices)
            total_actual_nodes_all += actual_nodes_this_round
            goodput = round_total_accepted / t_round if t_round > 0 else 0.0

            # ===== Step K: 记录每轮状态快照 =====
            sum_allocated = sum(budget_map.values())
            round_state = SimRoundState(
                round_idx=round_idx,
                target_budget=target_token_budget,
                allocated_nodes=dict(budget_map),
                budget_used=actual_nodes_this_round,
                budget_utilization=actual_nodes_this_round / max(1, sum_allocated),
                tree_depth_per_device={d.device_id: d.round_tree_depth for d in active_tree_devices},
                tree_width_per_device={d.device_id: d.round_tree_width for d in active_tree_devices},
                actual_nodes_built={d.device_id: d.round_actual_nodes for d in active_tree_devices},
                draft_forward_counts={d.device_id: d.round_draft_forward_count for d in active_tree_devices},
                num_paths={d.device_id: d.round_num_paths for d in active_tree_devices},
                entropy_per_device=dict(entropy_snapshot),
                margin_per_device=dict(margin_snapshot),
                accepted_tokens=dict(round_accepted),
                reward_per_node=dict(round_reward),
                ema_accept_depth_snapshot=dict(ema_depth_snap),
                ema_accept_rate_snapshot=dict(ema_rate_snap),
                ema_reward_snapshot=dict(ema_reward_snap),
                conditions=dict(active_conditions),
                t_draft=dict(per_device_t_draft),
                t_net_send=dict(per_device_t_net_send),
                t_net_recv=dict(per_device_t_net_recv),
                t_verify=t_verify,
                t_round_total=t_round,
                total_accepted=round_total_accepted,
                goodput=goodput,
                fallback_device_ids=[d.device_id for d in fallback_devices],
            )
            sim_rounds.append(round_state)

            if verbose:
                alloc_str = " ".join(f"d{did}:{budget_map[did]}" for did in sorted(budget_map))
                depth_str = " ".join(
                    f"d{d.device_id}:{d.round_tree_depth}" for d in active_tree_devices
                )
                width_str = " ".join(
                    f"d{d.device_id}:{d.round_tree_width}" for d in active_tree_devices
                )
                nodes_str = " ".join(
                    f"d{d.device_id}:{d.round_actual_nodes}" for d in active_tree_devices
                )
                acc_str = " ".join(
                    f"d{did}:{round_accepted.get(did, 0)}" for did in sorted(budget_map)
                )
                print(
                    f"Round {round_idx:3d}  "
                    f"N=[{alloc_str}] sum={sum_allocated}/{target_token_budget}  "
                    f"D=[{depth_str}]  "
                    f"W=[{width_str}]  "
                    f"nodes=[{nodes_str}]  "
                    f"acc=[{acc_str}]  "
                    f"goodput={goodput:.2f}tok/s  "
                    f"t={t_round * 1000:.2f}ms  "
                    f"fb={[d.device_id for d in fallback_devices]}"
                )

            round_idx += 1

    wall_time = time.time() - wall_start

    # ==========================================
    # 12. 统计结果
    # ==========================================
    per_device_results = []
    for dev in devices:
        final_text = tokenizer.decode(dev.generated_ids[0], skip_special_tokens=True)
        acceptance_rate = dev.total_accepted / dev.total_drafted if dev.total_drafted > 0 else 0.0
        avg_tree_nodes = sum(dev.tree_node_counts) / dev.loop_counts if dev.loop_counts > 0 else 0.0
        avg_tree_depth = sum(dev.tree_depth_counts) / dev.loop_counts if dev.loop_counts > 0 else 0.0

        per_device_results.append({
            # 与原 edge_cloud_decode 兼容的字段
            'device_id': dev.device_id,
            'prompt_text': dev.prompt_text,
            'final_text': final_text,
            'total_time': wall_time,
            'acceptance_rate': acceptance_rate,
            'total_drafted': dev.total_drafted,
            'total_accepted': dev.total_accepted,
            'avg_tree_nodes': avg_tree_nodes,
            'avg_tree_depth': avg_tree_depth,
            'loop_counts': dev.loop_counts,
            # 两层控制新增字段
            'total_sim_time': dev.cumulative_sim_time,
            'final_ema_accept_depth': dev.ema_accept_depth,
            'final_ema_accept_rate': dev.ema_accept_rate,
            'final_ema_reward_per_node': dev.ema_reward_per_node,
        })

    # 聚合指标（新增两层控制相关统计）
    all_acceptance = [r['acceptance_rate'] for r in per_device_results]
    avg_assigned_depth = (
        sum(rs.tree_depth_per_device[did]
            for rs in sim_rounds
            for did in rs.tree_depth_per_device)
        / max(1, sum(len(rs.tree_depth_per_device) for rs in sim_rounds))
    )

    aggregate = {
        # 原有字段
        'num_devices': num_devices,
        'total_rounds': round_idx,
        'wall_time': wall_time,
        'avg_acceptance_rate': sum(all_acceptance) / len(all_acceptance),
        'total_drafted_all': sum(r['total_drafted'] for r in per_device_results),
        'total_accepted_all': sum(r['total_accepted'] for r in per_device_results),
        'total_target_calls': total_target_calls,
        # 系统层统计
        'target_token_budget': target_token_budget,
        'draft_model_params': draft_model_params,
        'target_model_params': target_model_params,
        'total_allocated_nodes_all': total_allocated_nodes_all,
        'total_effective_nodes_all': total_effective_nodes_all,
        'avg_allocated_nodes_per_round': total_allocated_nodes_all / max(1, round_idx),
        'budget_utilization': total_actual_nodes_all / max(1, total_allocated_nodes_all),
        'effective_budget_utilization': total_actual_nodes_all / max(1, total_effective_nodes_all),
        # 收益统计
        'avg_reward_per_node': total_accepted_all / max(1, total_allocated_nodes_all),
        'avg_reward_per_effective_node': total_accepted_all / max(1, total_effective_nodes_all),
        'total_sim_time': total_sim_time,
        'avg_sim_time_per_round': total_sim_time / max(1, round_idx),
        # 设备层统计
        'avg_tree_depth_assigned': avg_assigned_depth,
        # 超参记录
        'global_top_k': global_top_k,
        'tree_width_policy': 'budget_fitted_complete_tree',
        'tree_constructor': tree_constructor,
        'v3_policy_path': v3_policy_path,
        'v3_online_update': v3_online_update,
        'v3_online_updates': v3_online_updates,
        'v3_online_examples': v3_online_examples,
        'v3_online_positive_examples': v3_online_positive_examples,
        'v3_online_avg_loss': v3_online_loss_sum / max(1, v3_online_updates),
        'confidence_threshold': confidence_threshold,
        'allocate_mode': allocate_mode,
        'd_min': d_min,
        'd_max': d_max,
        'ema_alpha': ema_alpha,
    }

    if verbose:
        print("\n" + "=" * 80)
        print("各设备结果:")
        print("=" * 80)
        for r in per_device_results:
            print(f"\n--- 设备 {r['device_id']} ---")
            print(f"Prompt: {r['prompt_text'][:40]}...")
            print(f"生成文本: {r['final_text'][:100]}...")
            print(f"接受率: {r['acceptance_rate'] * 100:.2f}%  "
                  f"投机/接受: {r['total_drafted']}/{r['total_accepted']}")
            print(f"平均树节点: {r['avg_tree_nodes']:.2f}  平均树深: {r['avg_tree_depth']:.2f}")
            print(f"收敛 EMA — 接受深度: {r['final_ema_accept_depth']:.2f}  "
                  f"接受率: {r['final_ema_accept_rate']:.3f}  "
                  f"单节点收益: {r['final_ema_reward_per_node']:.4f}")

        print("\n" + "=" * 80)
        print("聚合指标:")
        print("=" * 80)
        print(f"设备数: {aggregate['num_devices']}  总轮次: {aggregate['total_rounds']}")
        print(f"实际墙钟时间: {aggregate['wall_time']:.2f}s")
        print(f"总仿真时间: {aggregate['total_sim_time'] * 1000:.2f}ms  "
              f"平均每轮: {aggregate['avg_sim_time_per_round'] * 1000:.2f}ms")
        print(f"系统层 — 总分配节点: {aggregate['total_allocated_nodes_all']}  "
              f"预算利用率: {aggregate['budget_utilization']:.1%}")
        print(f"有效预算利用率: {aggregate['effective_budget_utilization']:.1%}")
        print(f"收益指标 — 平均单节点收益: {aggregate['avg_reward_per_node']:.4f}  "
              f"有效单节点收益: {aggregate['avg_reward_per_effective_node']:.4f}  "
              f"平均树深: {aggregate['avg_tree_depth_assigned']:.2f}")
        print(f"平均接受率: {aggregate['avg_acceptance_rate'] * 100:.2f}%  "
              f"Target Model 调用次数: {aggregate['total_target_calls']}")

    return sim_rounds, per_device_results, aggregate


# ==========================================
# 13. 设备配置
# ==========================================

DEVICE_CONFIGS = [DeviceSimConfig(**spec) for spec in DEFAULT_DEVICE_CONFIG_SPECS]


def make_device_configs(num_devices: int) -> List[DeviceSimConfig]:
    base_specs = list(DEFAULT_DEVICE_CONFIG_SPECS)
    configs = []
    for idx in range(num_devices):
        spec = dict(base_specs[idx % len(base_specs)])
        cycle = idx // len(base_specs)
        spec["device_id"] = idx
        if cycle:
            # Keep the same heterogeneity pattern while making repeated devices
            # slightly distinct for larger-device robustness tests.
            spec["flops_tflops"] *= max(0.7, 1.0 - 0.04 * cycle)
            spec["bandwidth_gbps"] *= max(0.7, 1.0 - 0.03 * cycle)
            spec["latency_ms"] *= 1.0 + 0.05 * cycle
        configs.append(DeviceSimConfig(**spec))
    return configs


# ==========================================
# 14. 数据集驱动的批量推理测试入口
# ==========================================

def run_dataset_eval(
    sample_json: str,
    dataset: Optional[str] = None,
    target_token_budget: int = 40,
    fixed_tree_depth_unused: int = 3,   # 占位，与 baseline 接口对齐，两层控制不使用
    confidence_threshold: float = 0.3,
    allocate_mode: str = "reward",
    max_new_tokens: int = 128,
    condition_seed: int = 42,
    d_min: int = 1,
    d_max: int = 8,
    verbose_per_sample: bool = False,
    output_jsonl: Optional[str] = None,
    method_id: str = "statespec",
    latency_count_mode: str = "actual",
    tree_width_mode: str = "fitted",
    tree_constructor: str = "v1",
    v3_policy_path: Optional[str] = None,
    v3_online_update: bool = False,
    v3_online_lr: float = 1e-3,
    v3_online_steps: int = 1,
    v3_online_max_examples: int = 256,
    v3_online_positive_weight: float = 2.0,
    num_devices_override: Optional[int] = None,
) -> None:
    """
    从 sampling.py 生成的 JSON 文件读取 4 组问题，
    每组对应一台设备，逐题推理，汇总每组及整体的关键指标。
    """
    device_configs = (
        make_device_configs(num_devices_override)
        if num_devices_override is not None
        else DEVICE_CONFIGS
    )
    num_devices = len(device_configs)
    meta, groups = load_grouped_samples(sample_json, num_devices, dataset)
    num_groups = meta["num_groups"]
    group_size = meta["group_size"]
    dataset_name = dataset or meta.get("dataset") or meta.get("source", "unknown")

    assert num_groups == num_devices, (
        f"分组数 ({num_groups}) 必须等于设备数 ({num_devices})"
    )

    print("=" * 80)
    print(f"【两层控制版】GSM8K 数据集推理测试")
    print(f"  采样文件: {sample_json}")
    print(f"  数据集: {dataset_name}")
    print(f"  设备数: {num_devices}  每设备题数: {group_size}  总题数: {num_groups * group_size}")
    print(f"  N_max={target_token_budget}  allocate_mode={allocate_mode}  D_range=[{d_min},{d_max}]  "
          f"tree_constructor={tree_constructor}  threshold={confidence_threshold}  "
          f"max_new_tokens={max_new_tokens}")
    print("=" * 80)

    per_device_acc_rates: Dict[int, List[float]] = {i: [] for i in range(num_devices)}
    per_device_sim_times: Dict[int, List[float]] = {i: [] for i in range(num_devices)}
    all_sim_rounds: List[SimRoundState] = []
    total_v3_online_updates = 0
    total_v3_online_examples = 0
    total_v3_online_positive_examples = 0
    total_v3_online_loss_sum = 0.0

    total_wall_start = time.time()

    for sample_idx in range(group_size):
        prompt_texts = [
            groups[dev_id][sample_idx]["question"]
            for dev_id in range(num_devices)
        ]
        src_indices = [groups[dev_id][sample_idx]["idx"] for dev_id in range(num_devices)]

        print(f"\n{'─' * 70}")
        print(f"[样本 {sample_idx + 1:>2}/{group_size}]  原始行号: {src_indices}")
        for dev_id, prompt in enumerate(prompt_texts):
            print(f"  d{dev_id}: {prompt[:60]}{'...' if len(prompt) > 60 else ''}")

        sim_rounds, per_device_results, aggregate = edge_cloud_sim_decode(
            prompt_texts,
            target_model,
            draft_model,
            tokenizer,
            device_configs=device_configs,
            cloud_flops=100.0,
            target_token_budget=target_token_budget,
            confidence_threshold=confidence_threshold,
            allocate_mode=allocate_mode,
            max_new_tokens=max_new_tokens,
            condition_seed=condition_seed,
            latency_count_mode=latency_count_mode,
            tree_width_mode=tree_width_mode,
            tree_constructor=tree_constructor,
            v3_policy_path=v3_policy_path,
            v3_online_update=v3_online_update,
            v3_online_lr=v3_online_lr,
            v3_online_steps=v3_online_steps,
            v3_online_max_examples=v3_online_max_examples,
            v3_online_positive_weight=v3_online_positive_weight,
            d_min=d_min,
            d_max=d_max,
            verbose=verbose_per_sample,
        )

        all_sim_rounds.extend(sim_rounds)
        sample_updates = int(aggregate.get("v3_online_updates", 0))
        total_v3_online_updates += sample_updates
        total_v3_online_examples += int(aggregate.get("v3_online_examples", 0))
        total_v3_online_positive_examples += int(aggregate.get("v3_online_positive_examples", 0))
        total_v3_online_loss_sum += float(aggregate.get("v3_online_avg_loss", 0.0)) * sample_updates

        for r in per_device_results:
            did = r["device_id"]
            per_device_acc_rates[did].append(r["acceptance_rate"])
            per_device_sim_times[did].append(r["total_sim_time"])

        acc_str = "  ".join(
            f"d{r['device_id']}:{r['acceptance_rate'] * 100:.1f}%"
            for r in per_device_results
        )
        avg_gp_all = (
            sum(rs.goodput for rs in sim_rounds) / len(sim_rounds)
            if sim_rounds else 0.0
        )
        print(f"  → 轮次={aggregate['total_rounds']}  平均goodput={avg_gp_all:.2f}tok/s  "
              f"接受率: {acc_str}")

    total_wall = time.time() - total_wall_start

    print("\n" + "=" * 80)
    print("【两层控制版】全量汇总报告")
    print("=" * 80)
    print(f"总墙钟时间: {total_wall:.1f}s  "
          f"总推理样本数: {num_devices * group_size}  "
          f"总仿真轮次: {len(all_sim_rounds)}")

    print(f"\n{'设备':>4}  {'平均接受率':>10}  {'总仿真时间(ms)':>14}")
    for did in range(num_devices):
        avg_acc = sum(per_device_acc_rates[did]) / len(per_device_acc_rates[did])
        total_sim = sum(per_device_sim_times[did]) * 1000
        print(f"  d{did}  {avg_acc * 100:>9.2f}%  {total_sim:>14.1f}")

    overall_acc = sum(
        v for vals in per_device_acc_rates.values() for v in vals
    ) / (num_devices * group_size)
    total_sim_time = sum(rs.t_round_total for rs in all_sim_rounds)
    total_accepted = sum(rs.total_accepted for rs in all_sim_rounds)
    overall_gp = total_accepted / total_sim_time if total_sim_time > 0 else 0.0
    overall_util = (
        sum(rs.budget_used for rs in all_sim_rounds)
        / max(1, sum(sum(rs.allocated_nodes.values()) for rs in all_sim_rounds))
    )
    print(f"\n整体平均接受率:   {overall_acc * 100:.2f}%")
    print(f"整体平均goodput:  {overall_gp:.2f} tok/s")
    print(f"整体预算利用率:   {overall_util:.1%}")

    total_drafted = sum(rs.budget_used for rs in all_sim_rounds)
    total_draft_forwards = sum(
        sum(rs.draft_forward_counts.values()) for rs in all_sim_rounds
    )
    aggregate_record = {
        "total_rounds": len(all_sim_rounds),
        "wall_time": total_wall,
        "avg_acceptance_rate": overall_acc,
        "total_drafted_all": total_drafted,
        "total_draft_forwards_all": total_draft_forwards,
        "total_accepted_all": total_accepted,
        "total_target_calls": len(all_sim_rounds),
        "target_token_budget": target_token_budget,
        "draft_model_params": DRAFT_MODEL_PARAMS,
        "target_model_params": TARGET_MODEL_PARAMS,
        "budget_utilization": overall_util,
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, len(all_sim_rounds)),
        "avg_goodput": overall_gp,
        "v3_online_updates": total_v3_online_updates,
        "v3_online_examples": total_v3_online_examples,
        "v3_online_positive_examples": total_v3_online_positive_examples,
        "v3_online_avg_loss": total_v3_online_loss_sum / max(1, total_v3_online_updates),
    }
    aggregate_record.update(summarize_sync_round_component_times(all_sim_rounds))
    record = build_experiment_record(
        method=method_id,
        dataset=str(dataset_name),
        sample_path=sample_json,
        draft_model_path=draft_model_path,
        target_model_path=target_model_path,
        num_draft_devices=num_devices,
        target_token_budget=target_token_budget,
        condition_seed=condition_seed,
        aggregate=aggregate_record,
        extra={
            "allocate_mode": allocate_mode,
            "confidence_threshold": confidence_threshold,
            "d_min": d_min,
            "d_max": d_max,
            "total_draft_forwards": total_draft_forwards,
            "draft_forward_per_drafted_token": total_draft_forwards / max(1, total_drafted),
            "latency_count_mode": latency_count_mode,
            "tree_width_mode": tree_width_mode,
            "tree_constructor": tree_constructor,
            "v3_policy_path": v3_policy_path,
            "v3_online_update": v3_online_update,
            "v3_online_lr": v3_online_lr,
            "v3_online_steps": v3_online_steps,
            "v3_online_max_examples": v3_online_max_examples,
            "v3_online_positive_weight": v3_online_positive_weight,
            "v3_online_updates": aggregate_record.get("v3_online_updates", 0),
            "v3_online_examples": aggregate_record.get("v3_online_examples", 0),
            "v3_online_positive_examples": aggregate_record.get("v3_online_positive_examples", 0),
            "v3_online_avg_loss": aggregate_record.get("v3_online_avg_loss", 0.0),
        },
    )
    append_jsonl(output_jsonl, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edge-Cloud 两层控制 数据集推理测试")
    parser.add_argument(
        "--sample_json",
        type=str,
        default="./data/gsm8k/sample_100_4d.json",
        help="sampling.py 生成的 JSON 文件路径",
    )
    parser.add_argument("--dataset", type=str, default=None, help="数据集名称，例如 gsm8k 或 humaneval")
    parser.add_argument("--draft_model_path", type=str, default=draft_model_path, help="Draft model 本地路径")
    parser.add_argument("--target_model_path", type=str, default=target_model_path, help="Target model 本地路径")
    parser.add_argument("--output_jsonl", type=str, default=None, help="追加写入统一实验结果 JSONL")
    parser.add_argument("--budget", type=int, default=32, help="N_max 总节点预算（默认 40）")
    parser.add_argument("--threshold", type=float, default=0.3, help="构树置信阈值（默认 0.3）")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="每题最大生成 token 数")
    parser.add_argument("--seed", type=int, default=42, help="动态条件仿真随机种子")
    parser.add_argument("--d_min", type=int, default=1, help="树深下界（默认 1）")
    parser.add_argument("--d_max", type=int, default=8, help="树深上界（默认 8）")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="打印每题每轮的详细分配信息（调试用）",
    )
    parser.add_argument(
        "--allocate_mode",
        type=str,
        default="cost",
        choices=["reward", "cost", "equal"],
        help="system-layer allocation mode",
    )
    parser.add_argument(
        "--method_id",
        type=str,
        default="statespec",
        help="method id written to unified JSONL",
    )
    parser.add_argument(
        "--latency_count_mode",
        type=str,
        default="actual",
        choices=["actual", "allocated"],
        help="draft/send latency accounting for tree ablations",
    )
    parser.add_argument(
        "--tree_width_mode",
        type=str,
        default="fitted",
        choices=["fitted", "fill_budget"],
        help="tree width selection mode",
    )
    parser.add_argument(
        "--tree_constructor",
        type=str,
        default="v1",
        choices=["v1", "v2", "v3"],
        help="draft tree constructor version",
    )
    parser.add_argument(
        "--v3_policy_path",
        type=str,
        default=None,
        help="optional checkpoint for the v3 learned node scoring policy",
    )
    parser.add_argument(
        "--v3_online_update",
        action="store_true",
        help="enable online updates for the v3 node scoring policy",
    )
    parser.add_argument("--v3_online_lr", type=float, default=1e-3)
    parser.add_argument("--v3_online_steps", type=int, default=1)
    parser.add_argument("--v3_online_max_examples", type=int, default=256)
    parser.add_argument("--v3_online_positive_weight", type=float, default=2.0)
    parser.add_argument(
        "--num_devices",
        type=int,
        default=None,
        help="override the number of draft devices by repeating the default heterogeneous profile",
    )
    args = parser.parse_args()

    run_dataset_eval(
        sample_json=args.sample_json,
        dataset=args.dataset,
        target_token_budget=args.budget,
        confidence_threshold=args.threshold,
        allocate_mode=args.allocate_mode,
        max_new_tokens=args.max_new_tokens,
        condition_seed=args.seed,
        d_min=args.d_min,
        d_max=args.d_max,
        verbose_per_sample=args.verbose,
        output_jsonl=args.output_jsonl,
        method_id=args.method_id,
        latency_count_mode=args.latency_count_mode,
        tree_width_mode=args.tree_width_mode,
        tree_constructor=args.tree_constructor,
        v3_policy_path=args.v3_policy_path,
        v3_online_update=args.v3_online_update,
        v3_online_lr=args.v3_online_lr,
        v3_online_steps=args.v3_online_steps,
        v3_online_max_examples=args.v3_online_max_examples,
        v3_online_positive_weight=args.v3_online_positive_weight,
        num_devices_override=args.num_devices,
    )
