import numpy as np
import torch
import torch.nn as nn


class PPONetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PPONetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.actor = nn.Linear(128, action_dim)
        self.critic = nn.Linear(128, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, state):
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        action_probs = self.softmax(self.actor(x))
        value = self.critic(x)
        return action_probs, value


class PPOAgent:
    def __init__(self, state_dim, action_dim, env, client_num, es_num):
        self.env = env
        self.client_num = client_num
        self.es_num = es_num
        self.M = es_num + 1
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = PPONetwork(state_dim, action_dim).to(self.device)
        self.policy_old = PPONetwork(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=0.0003)
        self.gamma = 0.5
        self.eps_clip = 0.2
        self.k_epochs = 4  # 更新次数
        self.action_dim = action_dim
        self.split_options = [4, 9, 16]

    def get_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            action_probs, value = self.policy_old(state)
        if deterministic:
            action = torch.argmax(action_probs, dim=-1).cpu().numpy()
        else:
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample().cpu().numpy()
        return action.item(), action_probs.cpu().numpy(), value.cpu().numpy()

    def compute_reward(self, allocation, client_idx, last_time):
        # 这是一个逐步分配问题，所以每次分配应该使并行时间增加量尽可能少，所以奖励为和上一轮的分配时间差
        allocation = np.array(allocation)
        max_time = self.env.get_client_time(allocation, client_idx)

        time_reward = last_time - max_time
        reward = 0.1*time_reward

        return reward, max_time

    def update(self, memory):
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory['rewards']), reversed(memory['is_terminals'])):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + self.gamma * discounted_reward
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        old_states = torch.tensor(memory['states'], dtype=torch.float32).to(self.device)
        old_actions = torch.tensor(memory['actions'], dtype=torch.int64).to(self.device)
        old_logprobs = torch.tensor(memory['logprobs'], dtype=torch.float32).to(self.device)

        for _ in range(self.k_epochs):
            action_probs, state_values = self.policy(old_states)
            dist = torch.distributions.Categorical(action_probs)
            logprobs = dist.log_prob(old_actions)
            ratios = torch.exp(logprobs - old_logprobs)

            advantages = rewards - state_values.squeeze()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2).mean() + 0.5 * nn.MSELoss()(state_values.squeeze(), rewards)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())

    def train(self, episodes=1000):
        memory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'logprobs': [],
            'is_terminals': [],
            'values': []
        }

        for episode in range(episodes):
            c = np.random.randint(0, self.client_num)
            n = np.random.choice(self.split_options)
            self.env.renew_one_time(c, n)

            # time_list = self.env.get

            estc = np.array(self.env.es_time_list[c])
            cstc = np.array(self.env.client_time_list[c])

            estc = np.sum(estc, axis=1)
            cstc = np.sum(cstc, axis=0)

            allocation = np.zeros(self.M, dtype=int)
            state = np.concatenate([
                [n],
                allocation,
                [cstc],
                estc,
            ])

            episode_reward = 0.0
            last_time = 0.0
            max_time = 0.0
            for t in range(n):
                action, action_probs, value = self.get_action(state, deterministic=False)
                logprob = np.log(action_probs[action] + 1e-10)

                allocation[action] += 1
                reward, max_time = self.compute_reward(allocation, c, last_time)
                episode_reward += reward

                memory['states'].append(state.copy())
                memory['actions'].append(action)
                memory['rewards'].append(reward)
                memory['logprobs'].append(logprob)
                memory['values'].append(value.item())
                memory['is_terminals'].append(t == n - 1)

                state[1:self.M + 1] = allocation
                state[0] = n - sum(allocation)

                last_time = max_time

            self.update(memory)
            memory = {k: [] for k in memory}

            if episode % 100 == 0:
                print(f"Episode {episode}, Client {c}, Split Num {n}, "
                      f"Reward: {episode_reward / n:.2f}, Max Time: {max_time:.2f}")

    def generate_allocation(self, client_idx, n):
        allocation = np.zeros(self.M, dtype=int)
        estc = np.array(self.env.es_time_list[client_idx])
        cstc = np.array(self.env.client_time_list[client_idx])

        estc = np.sum(estc, axis=1)
        cstc = np.sum(cstc, axis=0)
        state = np.concatenate([
            [n],
            allocation,
            [cstc],
            estc
        ])

        for _ in range(n):
            action, _, _ = self.get_action(state, deterministic=True)
            allocation[action] += 1
            state[1:self.M + 1] = allocation
            state[0] = n - sum(allocation)

        return allocation


class Splitor_RS_PPO(object):
    def __init__(self, data_sample, ES_list, Client_list, env):
        self.data_sample = data_sample
        self.ES_list = ES_list
        self.Client_list = Client_list
        self.ES_power_list = np.array([es.MFLOPs for es in self.ES_list])
        self.env = env

        self.client_num = len(Client_list)
        self.es_num = len(ES_list)
        self.M = self.es_num + 1
        # state_dim = 1 + self.M + self.es_num * 2 + 1
        state_dim = 1 + self.M + self.es_num + 1
        action_dim = self.M
        self.ppo_agent = PPOAgent(state_dim, action_dim, env, self.client_num, self.es_num)

        # 训练 PPO 模型
        self.ppo_agent.train(episodes=4000)

    def get_split_numlist(self):
        client_batches = [client.num_batches for client in self.Client_list]
        client_MFLOPs = [client.MFLOPs for client in self.Client_list]
        C = len(self.Client_list)
        split_options = [4, 9, 16]
        growth_rate = 1.12
        now_size = 1.0

        best_distribution_num_list = np.zeros(C)
        best_dist_list = []

        for c in range(C):
            n = np.random.choice(split_options)
            best_distribution_num_list[c] = n
            self.env.renew_one_time(c, n)
            allocation = self.ppo_agent.generate_allocation(c, n)
            best_dist_list.append(allocation.tolist())

            if sum(allocation) != n:
                raise ValueError(f"Client {c}: Allocation sum {sum(allocation)} does not equal split number {n}")
            if len(allocation) != self.M:
                raise ValueError(f"Client {c}: Allocation length {len(allocation)} does not match M={self.M}")

            now_size *= growth_rate

        return best_distribution_num_list, np.array(best_dist_list)