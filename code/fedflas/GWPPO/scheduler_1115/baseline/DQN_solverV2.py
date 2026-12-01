import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math


class FixedSplitIterativeEnv(gym.Env):
    """
    适配 Gymnasium + DQN 的固定切分迭代环境。

    【改进点】
    1. 状态空间完全归一化：
       - Allocation 转换为比例 (0~1)
       - Load 转换为相对值 (0~1)
    2. Gymnasium API 适配 (reset 返回 info, seed 处理)
    """

    def __init__(self, task_env, max_steps=50):
        super().__init__()
        self.task_env = task_env
        self.N = task_env.N
        self.M = task_env.M
        self.num_devices = task_env.num_devices  # M+1
        self.max_steps = max_steps

        # 映射关系
        self.split_idx_map = {0: 4, 1: 9, 2: 16}
        self.split_val_to_idx = {4: 0, 9: 1, 16: 2}

        # 定义一个最大 Split 数量用于归一化 (假设最大是 64 或 16，根据你的场景)
        self.max_split_limit = 64.0

        # --- 1. 动作空间 ---
        # 动作: N * (M+1) * (M+1)
        self.ops_per_client = self.num_devices * self.num_devices
        self.action_space = spaces.Discrete(self.N * self.ops_per_client)

        # --- 2. 观测空间 (完全归一化) ---
        # Part 1: Split Nums (N,) -> 归一化到 0~1
        # Part 2: Allocation Ratio (N * (M+1)) -> 归一化到 0~1 (每个Client的分配占比)
        # Part 3: Relative System Load (M+1) -> 归一化到 0~1 (相对于当前Makespan的比例)
        # Part 4: Absolute Makespan Scale (1,) -> 这是一个标量，帮助 Critic 判断绝对好坏
        obs_dim = self.N + (self.N * self.num_devices) + self.num_devices + 1

        # 神经网络通常喜欢 [-1, 1] 或 [0, 1] 的输入
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        # 内部状态
        self.current_split_nums = np.zeros(self.N, dtype=np.int32)
        self.current_allocation = np.zeros((self.N, self.num_devices), dtype=np.int32)

        self.current_step = 0
        self.last_makespan = 0.0
        self.last_std = 0.0
        self.cached_es_times = np.zeros(self.M, dtype=np.float32)

    def reset(self, seed=None, options=None):
        # Gymnasium 的 reset 需要处理 seed
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.current_step = 0

        # --- 1. 确定 Split Nums ---
        if options and 'fixed_split_nums' in options:
            self.current_split_nums = np.array(options['fixed_split_nums'], dtype=np.int32)
        else:
            # 训练模式：随机采样
            # 模拟 GWO 可能产生的切分 (4, 9, 16)
            indices = np.random.randint(0, 3, size=self.N)
            self.current_split_nums = np.array([self.split_idx_map[i] for i in indices])

        # --- 2. 初始化 Allocation (均匀分配 - Warm Start) ---
        self.current_allocation = np.zeros((self.N, self.num_devices), dtype=np.int32)
        for i in range(self.N):
            n = self.current_split_nums[i]
            if n > 0:
                base = n // self.num_devices
                rem = n % self.num_devices
                self.current_allocation[i] = base
                self.current_allocation[i, :rem] += 1

        # --- 3. 计算初始状态 ---
        client_latencies, es_times = self.task_env._calculate_system_metrics(
            self.current_allocation,
            split_nums_override=self.current_split_nums
        )
        self.last_makespan = np.max(client_latencies)
        self.last_std = np.std(es_times)
        self.cached_es_times = es_times

        return self._get_obs(), {}

    def _get_obs(self):
        """
        生成归一化的高质量 Observation
        """
        # 1. Split Info Norm: (N,)
        # 将 split num 映射到 0~1。例如 16 -> 1.0, 4 -> 0.25
        split_obs = self.current_split_nums / self.max_split_limit

        # 2. Allocation Ratio: (N * num_dev)
        # 关键修改：计算每个设备占该 Client 总任务的比例，而不是除以固定的 16
        # 防止除以 0
        safe_splits = self.current_split_nums.copy()
        safe_splits[safe_splits == 0] = 1
        # Broadcasting除法: (N, M+1) / (N, 1)
        alloc_ratio = self.current_allocation / safe_splits[:, None]
        alloc_obs = alloc_ratio.flatten()

        # 3. Relative Load: (M+1)
        # 将负载除以当前最大的 Makespan，突出谁是瓶颈 (值为1.0的即为瓶颈)
        # 为了数值稳定性，分母加个 epsilon
        current_max_load = max(self.last_makespan, 1e-6)

        # 构造完整负载向量 (Local占位 + ES负载)
        # 注意：这里我们无法轻易获得 Local 负载的具体值(因为它是每个Client不一样的)，
        # 但我们可以放入 0 或者放入平均 Local 负载。
        # 为了简化，我们只放入 ES 负载，前面补 0
        full_load_vector = np.concatenate(([0.0], self.cached_es_times))
        load_obs = full_load_vector / current_max_load

        # 4. Magnitude Feature: (1,)
        # 提供一个绝对值的缩放概念。假设最大可能的 Makespan 是 10.0秒 (根据实际情况调整)
        # 使用 tanh 或者 log 压缩，保证不越界
        # 这里假设 5.0 是一个很大的时间值
        makespan_obs = np.array([np.tanh(self.last_makespan)], dtype=np.float32)

        # 拼接
        obs = np.concatenate([
            split_obs,
            alloc_obs,
            load_obs,
            makespan_obs
        ]).astype(np.float32)

        # 裁剪到 [0, 1] 保证数值安全 (tanh 可能是 -1~1，但时间总是正的)
        return np.clip(obs, 0.0, 1.0)

    def step(self, action):
        # --- 解析动作 ---
        client_id = action // self.ops_per_client
        move_code = action % self.ops_per_client
        from_dev = move_code // self.num_devices
        to_dev = move_code % self.num_devices

        reward = 0
        valid_action = False

        # --- 执行 ---
        if from_dev != to_dev and self.current_allocation[client_id, from_dev] > 0:
            self.current_allocation[client_id, from_dev] -= 1
            self.current_allocation[client_id, to_dev] += 1
            valid_action = True

        # --- 结算 ---
        if valid_action:
            client_latencies, new_es_times = self.task_env._calculate_system_metrics(
                self.current_allocation,
                split_nums_override=self.current_split_nums
            )
            new_makespan = np.max(client_latencies)
            new_std = np.std(new_es_times)
            self.cached_es_times = new_es_times  # 更新缓存

            # --- Reward Shaping (关键) ---
            # 1. 基础改进奖励 (如果 makespan 变小，正奖励)
            delta_makespan = self.last_makespan - new_makespan

            # 2. 缩放奖励幅度
            # 如果 latencies 是 0.x 秒级别，delta 可能是 0.01，这太小了。
            # 我们将其放大，或者根据 relative improvement 计算
            if self.last_makespan > 1e-6:
                pct_improve = delta_makespan / self.last_makespan
                # 鼓励百分比提升：提升 1% 给 1 分
                reward_makespan = pct_improve * 100
            else:
                reward_makespan = delta_makespan * 100

            # 3. 辅助奖励：负载均衡 (权重小一点)
            delta_std = self.last_std - new_std
            reward_std = delta_std * 10  # 适当放大

            # 总奖励
            reward = reward_makespan + reward_std

            self.last_makespan = new_makespan
            self.last_std = new_std
        else:
            # 无效动作惩罚
            # 既然没有改变状态，惩罚不用太重，主要是为了告诉它“这路不通”
            reward = -0.1

        self.current_step += 1
        # Gymnasium 中：terminated (自然结束), truncated (步数耗尽)
        truncated = self.current_step >= self.max_steps
        terminated = False  # 这个任务没有自然结束状态，只有步数限制

        info = {
            "makespan": self.last_makespan,
            "allocation": self.current_allocation.copy()
        }

        return self._get_obs(), reward, terminated, truncated, info


import os
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback


def train_dqn_gymnasium(base_env, total_timesteps=100000):
    # 1. 创建环境并包装
    # 注意：StableBaselines3 需要 VecEnv 来支持 VecNormalize
    env = FixedSplitIterativeEnv(base_env, max_steps=50)
    env = Monitor(env)  # 记录日志

    # 包装进 DummyVecEnv (SB3 要求)
    vec_env = DummyVecEnv([lambda: env])

    # 关键：使用 VecNormalize 自动归一化 Reward 和 Observation
    # norm_obs=True: 虽然我们手动归一化了，但这个可以将其标准化到均值0方差1，配合ReLU效果更好
    # norm_reward=True: 动态调整奖励比例，非常重要！防止 reward 过大或过小
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 2. 目录设置
    log_dir = "./logs/dqn_gymnasium"
    save_dir = "./models/dqn_gymnasium"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    # 3. 模型参数调整
    model = DQN(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=1e-4,  # 如果震荡，尝试减小到 5e-5
        buffer_size=100000,
        learning_starts=5000,  # 增加预热时间
        batch_size=128,
        gamma=0.95,
        train_freq=4,  # 降低更新频率，增加稳定性
        gradient_steps=1,
        target_update_interval=1000,  # 目标网络更新慢一点
        exploration_fraction=0.5,  # 长时间的探索
        exploration_final_eps=0.05,
        tensorboard_log=log_dir,
        device="auto"
    )

    # 4. 回调
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=save_dir, name_prefix="dqn_norm")

    print(f"--- Starting DQN Gymnasium Training ({total_timesteps} steps) ---")
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback, tb_log_name="DQN_Run")

    # 5. 保存
    # 注意：保存模型的同时，必须保存 VecNormalize 的统计数据，否则测试时无法还原
    model.save(os.path.join(save_dir, "dqn_final.zip"))
    vec_env.save(os.path.join(save_dir, "vec_normalize.pkl"))
    print("Training Finished & Statistics Saved.")

    return model, vec_env


def test_dqn_gymnasium(model_path, stats_path, base_env, gwo_split_nums):
    # 1. 重建环境
    env = FixedSplitIterativeEnv(base_env, max_steps=50)
    vec_env = DummyVecEnv([lambda: env])

    # 2. 加载统计数据 (非常重要！)
    vec_env = VecNormalize.load(stats_path, vec_env)
    # 测试时不要更新统计数据，也不要归一化 reward
    vec_env.training = False
    vec_env.norm_reward = False

    # 3. 加载模型
    model = DQN.load(model_path, env=vec_env)

    print("\n=== Testing with Gymnasium & Normalized Obs ===")

    # VecEnv 的 reset 稍微不同，我们无法直接传 options
    # 所以我们需要 hack 一下或者使用 env_method
    # 简单的方法：手动设置内部 env 的 split (只能用于 DummyVecEnv)
    vec_env.envs[0].reset(options={'fixed_split_nums': gwo_split_nums})
    obs = vec_env.reset()  # 这会再次调用 reset，但我们可以让它保持 options

    # 更好的方式：在 Loop 里直接 set
    # 由于 VecEnv 封装比较深，这里为了测试方便，我们假设 vec_env.reset() 后
    # 我们强制覆盖内部的 split_nums
    vec_env.envs[0].current_split_nums = np.array(gwo_split_nums, dtype=np.int32)
    # 重新计算初始状态
    client_lat, es_t = vec_env.envs[0].task_env._calculate_system_metrics(
        vec_env.envs[0].current_allocation,
        split_nums_override=gwo_split_nums
    )
    vec_env.envs[0].last_makespan = np.max(client_lat)
    vec_env.envs[0].cached_es_times = es_t
    # 重新获取 obs 并归一化
    obs = vec_env.envs[0]._get_obs()
    obs = vec_env.normalize_obs(obs)  # 手动调用归一化

    done = False
    best_makespan = float('inf')

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        # VecEnv step 返回的是数组
        obs, rewards, dones, infos = vec_env.step([action])

        info = infos[0]
        current = info['makespan']
        if current < best_makespan:
            best_makespan = current

        done = dones[0]

    print(f"Final Best Makespan: {best_makespan:.4f}")

