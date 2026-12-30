"""Train B10 policy with Double DQN and keep the best greedy checkpoint."""
from __future__ import annotations

import argparse
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import dataset
import student


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-update", type=int, default=10)
    parser.add_argument("--eps-decay", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = dataset.create_env(seed=args.seed)

    policy = student.DQN(dataset.STATE_DIM, dataset.ACTION_DIM).to(device)
    target = student.DQN(dataset.STATE_DIM, dataset.ACTION_DIM).to(device)
    target.load_state_dict(policy.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    memory = deque(maxlen=args.capacity)
    steps_done = 0
    best = -1.0
    start = time.time()

    def choose(state):
        nonlocal steps_done
        eps = 0.05 + (1.0 - 0.05) * np.exp(-steps_done / args.eps_decay)
        steps_done += 1
        if random.random() < eps:
            return random.randrange(dataset.ACTION_DIM)
        with torch.no_grad():
            q = policy(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(1).item())

    def optimize():
        if len(memory) < args.batch_size:
            return 0.0
        batch = random.sample(memory, args.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(states, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.tensor(next_states, dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)
        q = policy(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_actions = policy(next_states).argmax(1, keepdim=True)
            next_q = target(next_states).gather(1, next_actions).squeeze(1)
            target_q = rewards + args.gamma * next_q * (1 - dones)
        loss = F.smooth_l1_loss(q, target_q)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return float(loss.item())

    def evaluate(episodes=10):
        policy.eval()
        rewards = []
        for i in range(episodes):
            state, _ = env.reset(seed=10000 + args.seed + i)
            done = False
            total = 0.0
            while not done:
                with torch.no_grad():
                    q = policy(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
                action = int(q.argmax(1).item())
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total += reward
            rewards.append(total)
        policy.train()
        return float(np.mean(rewards))

    for episode in range(1, args.episodes + 1):
        state, _ = env.reset(seed=args.seed + episode)
        done = False
        total = 0.0
        while not done:
            action = choose(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            memory.append((state, action, reward, next_state, done))
            state = next_state
            total += reward
            optimize()
        if episode % args.target_update == 0:
            target.load_state_dict(policy.state_dict())
        if episode % 20 == 0:
            avg = evaluate()
            elapsed = time.time() - start
            mark = ""
            if avg > best:
                best = avg
                torch.save(policy.state_dict(), "results/dqn_model_best.pth")
                mark = " *best*"
            print(
                f"episode {episode:3d} train={total:5.1f} eval10={avg:6.1f} "
                f"eps={0.05 + 0.95 * np.exp(-steps_done / args.eps_decay):.3f} "
                f"elapsed={elapsed:.1f}s{mark}",
                flush=True,
            )
    print(f"best greedy eval: {best:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
