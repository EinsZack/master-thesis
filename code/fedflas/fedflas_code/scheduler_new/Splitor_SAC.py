from typing import final

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import copy

class SACNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(SACNetwork, self).__init__()
        # Actor
        self.actor_fc1 = nn.Linear(state_dim, hidden_dim)
        self.actor_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

        # Critic (Q1, Q2)
        self.q1_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q1_out = nn.Linear(hidden_dim, 1)

        self.q2_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q2_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q2_out = nn.Linear(hidden_dim, 1)

        # Value
        self.value_fc1 = nn.Linear(state_dim, hidden_dim)
        self.value_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.value_out = nn.Linear(hidden_dim, 1)

    def forward_actor(self, state):
        x = self.relu(self.actor_fc1(state))
        x = self.relu(self.actor_fc2(x))
        mu = self.mu(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, -5, 1)
        return mu, log_std

    def forward_q(self, state, action, q_net=1):
        x = torch.cat([state, action], dim=-1)
        if q_net == 1:
            x = self.relu(self.q1_fc1(x))
            x = self.relu(self.q1_fc2(x))
            return self.q1_out(x)
        else:
            x = self.relu(self.q2_fc1(x))
            x = self.relu(self.q2_fc2(x))
            return self.q2_out(x)

    def forward_value(self, state):
        x = self.relu(self.value_fc1(state))
        x = self.relu(self.value_fc2(x))
        return self.value_out(x)

    def actor_parameters(self):
        return list(self.actor_fc1.parameters()) + list(self.actor_fc2.parameters()) + \
               list(self.mu.parameters()) + list(self.log_std.parameters())

    def q1_parameters(self):
        return list(self.q1_fc1.parameters()) + list(self.q1_fc2.parameters()) + list(self.q1_out.parameters())

    def q2_parameters(self):
        return list(self.q2_fc1.parameters()) + list(self.q2_fc2.parameters()) + list(self.q2_out.parameters())

    def value_parameters(self):
        return list(self.value_fc1.parameters()) + list(self.value_fc2.parameters()) + list(self.value_out.parameters())

class SACAgent:
    def __init__(self, state_dim, action_dim, env, client_num, es_num):
        self.env = env
        self.client_num = client_num
        self.es_num = es_num
        self.M = es_num + 1
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = state_dim
        self.action_dim = action_dim  # 1 (n) + M (allocation)
        self.split_options = [4, 9, 16]

        # 网络
        self.network = SACNetwork(state_dim, action_dim).to(self.device)
        self.target_network = copy.deepcopy(self.network).to(self.device)
        self.target_network.eval()

        # 优化器
        self.actor_optimizer = optim.Adam(self.network.actor_parameters(), lr=3e-4)
        self.q1_optimizer = optim.Adam(self.network.q1_parameters(), lr=3e-4)
        self.q2_optimizer = optim.Adam(self.network.q2_parameters(), lr=3e-4)
        self.value_optimizer = optim.Adam(self.network.value_parameters(), lr=3e-4)

        # 熵系数
        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.tensor(np.log(0.01), requires_grad=True, device=self.device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=3e-4)

        # 经验回放
        self.replay_buffer = []
        self.max_buffer_size = 100000
        self.batch_size = 256

        self.gamma = 0.5
        self.tau = 0.01  # 更快软更新

        # 奖励平滑基准
        self.reward_baseline = None

    def compute_reward(self, allocation):
        max_time_vector = self.env.get_all_time_new(allocation)
        max_time = max_time_vector.max()

        if self.reward_baseline is None:
            self.reward_baseline = max_time

        # 使用滑动平均更新baseline
        self.reward_baseline = 0.99 * self.reward_baseline + 0.01 * max_time

        # 奖励归一化（可选加权）
        reward = - max_time / (self.reward_baseline + 1e-6)
        return reward, max_time

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        batch = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.replay_buffer[i] for i in batch])
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Q网络更新
        q1 = self.network.forward_q(states, actions, q_net=1)
        q2 = self.network.forward_q(states, actions, q_net=2)

        with torch.no_grad():
            mu, log_std = self.network.forward_actor(next_states)
            std = log_std.exp()
            dist = Normal(mu, std)
            next_actions = dist.rsample()
            next_log_prob = dist.log_prob(next_actions).sum(dim=-1, keepdim=True)
            next_actions = torch.tanh(next_actions)
            next_q1 = self.target_network.forward_q(next_states, next_actions, q_net=1)
            next_q2 = self.target_network.forward_q(next_states, next_actions, q_net=2)
            next_q = torch.min(next_q1, next_q2)
            next_v = next_q - self.log_alpha.exp() * next_log_prob

        q_target = rewards + (1 - dones) * self.gamma * next_v
        q1_loss = ((q1 - q_target) ** 2).mean()
        q2_loss = ((q2 - q_target) ** 2).mean()

        self.q1_optimizer.zero_grad()
        q1_loss.backward(retain_graph=True)
        self.q1_optimizer.step()

        self.q2_optimizer.zero_grad()
        q2_loss.backward(retain_graph=True)
        self.q2_optimizer.step()

        # 策略网络更新
        mu, log_std = self.network.forward_actor(states)
        log_std = torch.clamp(log_std, -4, 1)  # 缩小范围
        std = log_std.exp()
        dist = Normal(mu, std)
        sampled_actions = dist.rsample()
        log_prob = dist.log_prob(sampled_actions).sum(dim=-1, keepdim=True)
        sampled_actions = torch.tanh(sampled_actions)

        q1 = self.network.forward_q(states, sampled_actions, q_net=1)
        q2 = self.network.forward_q(states, sampled_actions, q_net=2)
        q = torch.min(q1, q2)

        actor_loss = (self.log_alpha.exp() * log_prob - q).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 更新 alpha
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # 目标网络软更新
        for param, target_param in zip(self.network.parameters(), self.target_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    # class SACAgent:
#     def __init__(self, state_dim, action_dim, env, client_num, es_num):
#         self.env = env
#         self.client_num = client_num
#         self.es_num = es_num
#         self.M = es_num + 1
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.state_dim = state_dim
#         self.action_dim = action_dim  # 1 (n) + M (allocation)
#         self.split_options = [4, 9, 16]
#
#         # 网络
#         self.network = SACNetwork(state_dim, action_dim).to(self.device)
#         self.target_network = copy.deepcopy(self.network).to(self.device)
#         self.target_network.eval()
#         self.reward_baseline = 50  # 奖励基线
#
#         # 优化器
#         self.actor_optimizer = optim.Adam(self.network.actor_parameters(), lr=3e-4)
#         self.q1_optimizer = optim.Adam(self.network.q1_parameters(), lr=3e-4)
#         self.q2_optimizer = optim.Adam(self.network.q2_parameters(), lr=3e-4)
#         self.value_optimizer = optim.Adam(self.network.value_parameters(), lr=3e-4)
#
#         # 熵系数
#         self.target_entropy = -float(action_dim)
#         self.log_alpha = torch.tensor(np.log(0.01), requires_grad=True, device=self.device)
#         self.alpha_optimizer = optim.Adam([self.log_alpha], lr=3e-4)
#         self.auto_alpha = True
#         self.alpha_train_start = 1000  # 1000 step 后才训练 α
#
#         # 经验回放
#         self.replay_buffer = []
#         self.max_buffer_size = 100000
#         self.batch_size = 256
#
#         self.gamma = 0.5
#         self.tau = 0.01  # 软更新系数
#
    def get_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            mu, log_std = self.network.forward_actor(state)
            std = log_std.exp()
            dist = Normal(mu, std)
            if deterministic:
                action = mu
            else:
                action = dist.rsample()
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
            action = self.network.tanh(action)  # [-1, 1]

        # 转换动作
        action_np = action.cpu().numpy()
        action_list = action_np.reshape(self.client_num, (self.M + 1))
        allocation_list = []
        n_list = []
        for i in range(self.client_num):
            action_c = action_list[i]
            n_prob = (action_c[0] + 1) / 2  # [0, 1]
            if n_prob < 0.33:
                n = 4
            elif n_prob < 0.66:
                n = 9
            else:
                n = 16

            n_list.append(n)

            alloc_probs = (action_c[1:] + 1) / 2  # [0, 1]
            # alloc_probs = alloc_probs / alloc_probs.sum()  # 归一化
            sum_probs = alloc_probs.sum()
            if sum_probs < 1e-6:
                # fallback: 平均分
                alloc_probs = np.ones_like(alloc_probs) / len(alloc_probs)
            else:
                alloc_probs = alloc_probs / sum_probs
            allocation = np.round(alloc_probs * n).astype(int)

            # 调整分配
            current_sum = allocation.sum()
            while current_sum != n:
                diff = n - current_sum
                if diff > 0:
                    idx = np.argmax(alloc_probs)
                    allocation[idx] += 1
                else:
                    idx = np.argmax(allocation)
                    if allocation[idx] > 0:
                        allocation[idx] -= 1
                current_sum = allocation.sum()
            allocation = np.clip(allocation, 0, n)
            allocation_list.append(allocation)
        # 转成np
        allocation_list = np.array(allocation_list)
        n = np.array(n_list)
        checksum = allocation_list.sum(axis=1)
        if np.any(checksum == 0):
            print("Error: split_num_list contains zero values, check pre_alloc:", checksum)
            return None

        if np.any(n == 0):
            print("Error: split_num_list contains zero values, check pre_alloc:", n)
            return None

        return (n, allocation_list), log_prob.cpu().numpy(), action.cpu().numpy()
#
#     def compute_reward(self, allocation):
#         # allocation = np.array(allocation)
#         max_time = self.env.get_all_time_new(allocation)
#         # es_loads = [
#         #     sum(allocation[j + 1] * (self.env.es_time_list[client_idx][j][0] + self.env.es_time_list[client_idx][j][1]))
#         #     for j in range(self.es_num)
#         # ]
#         # variance = np.var(es_loads)
#         # es2_tasks = allocation[3]
#         final_time = max_time.max()
#
#         self.reward_baseline = 0.99 * self.reward_baseline + 0.01 * final_time
#         reward = - final_time / (self.reward_baseline + 1e-6)
#
#         # reward = -0.1 * final_time
#         return reward, final_time
#
    def add_to_buffer(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))
        if len(self.replay_buffer) > self.max_buffer_size:
            self.replay_buffer.pop(0)
#
#     def update(self, episode):
#         if len(self.replay_buffer) < self.batch_size:
#             return
#
#         # 采样
#         batch = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
#         states, actions, rewards, next_states, dones = zip(*[self.replay_buffer[i] for i in batch])
#         states = torch.FloatTensor(states).to(self.device)
#         actions = torch.FloatTensor(actions).to(self.device)
#         rewards = torch.FloatTensor(rewards).to(self.device)
#         next_states = torch.FloatTensor(next_states).to(self.device)
#         dones = torch.FloatTensor(dones).to(self.device)
#
#         # 当前 Q 值
#         q1 = self.network.forward_q(states, actions, q_net=1)
#         q2 = self.network.forward_q(states, actions, q_net=2)
#
#         # 目标 V 值
#         with torch.no_grad():
#             mu, log_std = self.network.forward_actor(next_states)
#             std = log_std.exp()
#             dist = Normal(mu, std)
#             next_actions = dist.rsample()
#             next_log_prob = dist.log_prob(next_actions).sum(dim=-1, keepdim=True)
#             next_actions = self.network.tanh(next_actions)
#             next_q1 = self.target_network.forward_q(next_states, next_actions, q_net=1)
#             next_q2 = self.target_network.forward_q(next_states, next_actions, q_net=2)
#             next_q = torch.min(next_q1, next_q2)
#             next_v = next_q - self.log_alpha.exp() * next_log_prob
#
#         # Q 目标
#         q_target = rewards + (1 - dones) * self.gamma * next_v
#
#         # Q 损失
#         q1_loss = ((q1 - q_target) ** 2).mean()
#         q2_loss = ((q2 - q_target) ** 2).mean()
#
#         # 更新 Q 网络
#         self.q1_optimizer.zero_grad()
#         q1_loss.backward(retain_graph=True)
#         self.q1_optimizer.step()
#
#         self.q2_optimizer.zero_grad()
#         q2_loss.backward(retain_graph=True)
#         self.q2_optimizer.step()
#
#         # 价值损失
#         mu, log_std = self.network.forward_actor(states)
#         std = log_std.exp()
#         dist = Normal(mu, std)
#         actions = dist.rsample()
#         log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
#         actions = self.network.tanh(actions)
#         q1 = self.network.forward_q(states, actions, q_net=1)
#         q2 = self.network.forward_q(states, actions, q_net=2)
#         q = torch.min(q1, q2)
#         value = self.network.forward_value(states)
#         value_loss = ((value - (q - self.log_alpha.exp() * log_prob)) ** 2).mean()
#
#         # 更新价值网络
#         self.value_optimizer.zero_grad()
#         value_loss.backward(retain_graph=True)
#         self.value_optimizer.step()
#
#         # 策略损失
#         actor_loss = (self.log_alpha.exp() * log_prob - q).mean()
#
#         # 更新策略网络
#         self.actor_optimizer.zero_grad()
#         actor_loss.backward(retain_graph=True)
#         self.actor_optimizer.step()
#
#         # 熵系数
#         alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
#
#         # 更新熵系数
#         # self.alpha_optimizer.zero_grad()
#         # alpha_loss.backward(retain_graph=True)
#         # self.alpha_optimizer.step()
#         if self.auto_alpha and episode > self.alpha_train_start:
#             self.alpha_optimizer.zero_grad()
#             alpha_loss.backward()
#             self.alpha_optimizer.step()
#
#         # 软更新目标网络
#         for param, target_param in zip(self.network.parameters(), self.target_network.parameters()):
#             target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def train(self, episodes=6000):
        for episode in range(episodes):
            # c = np.random.randint(0, self.client_num)
            estc = np.array(self.env.es_time_list).sum(axis=0)
            cstc = np.array(self.env.client_time_list).sum(axis=1)
            estc = np.sum(estc, axis=1)
            # cstc = np.sum(cstc, axis=0)

            state = np.concatenate([
                cstc,
                estc
            ])

            # 获取动作
            (n, allocation), _, raw_action = self.get_action(state, deterministic=False)
            # self.env.renew_one_time(c, n)



            # 计算奖励
            reward, max_time = self.compute_reward(allocation)

            # 下一状态（假设单步终止，下一状态与当前相同）
            next_state = state.copy()
            done = 1.0

            # 存储到缓冲区
            self.add_to_buffer(state, raw_action, reward, next_state, done)

            # 更新
            self.update()

            if episode % 100 == 0:
                print(f"Episode {episode}",
                      f"Reward: {reward:.2f}, Max Time: {max_time:.8f}")

    def generate_allocation(self):
        estc = np.array(self.env.es_time_list).sum(axis=0)
        cstc = np.array(self.env.client_time_list).sum(axis=1)
        estc = np.sum(estc, axis=1)
        # cstc = np.sum(cstc, axis=0)

        state = np.concatenate([
            cstc,
            estc
        ])

        (n, allocation), _, _ = self.get_action(state, deterministic=True)
        return n, allocation

class Splitor_SAC(object):
    def __init__(self, data_sample, ES_list, Client_list, env):
        self.data_sample = data_sample
        self.ES_list = ES_list
        self.Client_list = Client_list
        self.ES_power_list = np.array([es.MFLOPs for es in self.ES_list])
        self.env = env

        self.client_num = len(Client_list)
        self.es_num = len(ES_list)
        self.M = self.es_num + 1
        # state_dim = 1 + self.es_num + 1 + self.es_num  # cstc, estc, client_mflops, es_powers
        state_dim = self.client_num + self.es_num  # cstc, estc, client_mflops, es_powers
        action_dim = self.client_num * (1 + self.M)  # n + allocation

        self.sac_agent = SACAgent(state_dim, action_dim, env, self.client_num, self.es_num)

        # 训练 SAC 模型
        self.sac_agent.train(episodes=5000)

    def get_split_numlist(self):
        C = len(self.Client_list)


        best_distribution_num_list = np.zeros(C)
        best_dist_list = []

        # for c in range(C):
        n, allocation = self.sac_agent.generate_allocation()
        # best_distribution_num_list[c] = n
        # self.env.renew_one_time(c, n)
        # best_dist_list.append(allocation.tolist())

        # if sum(allocation) != n:
        #     raise ValueError(f"Client {c}: Allocation sum {sum(allocation)} does not equal split number {n}")
        # if len(allocation) != self.M:
        #     raise ValueError(f"Client {c}: Allocation length {len(allocation)} does not match M={self.M}")


        return n, allocation