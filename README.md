# 🧠 Q-Learning vs SARSA — Reinforcement Learning from Scratch

Implementation of **Q-Learning** (off-policy) and **SARSA** (on-policy) tabular RL algorithms from scratch on the `CliffWalking-v0` environment using **Gymnasium**. Both agents achieve canonical results matching theoretical expectations.

## 🧠 Algorithms

### Q-Learning (Off-Policy)
Updates Q-values using the **greedy next action** regardless of what the agent actually does:

```
Q(s, a) ← Q(s, a) + α * [r + γ * max_a' Q(s', a') - Q(s, a)]
```

### SARSA (On-Policy)
Updates Q-values using the **actual next action** taken by the epsilon-greedy policy:

```
Q(s, a) ← Q(s, a) + α * [r + γ * Q(s', a') - Q(s, a)]
```
## 🌍 Environment — CliffWalking-v0

- **Grid**: 4×12, start = bottom-left, goal = bottom-right
- **Cliff**: bottom row between start and goal (instant -100 reward)
- **Step reward**: -1 per step
- **Actions**: Up, Down, Left, Right

## 📊 Results

| Algorithm  | Policy     | Learned Path     | Avg Reward |
|------------|------------|------------------|------------|
| SARSA      | On-policy  | Safe (away from cliff) | **-17** |
| Q-Learning | Off-policy | Optimal (cliff-edge)   | **-13** |

- **SARSA** learns the **safe path** — avoids the cliff due to epsilon-greedy exploration risk awareness.
- **Q-Learning** learns the **optimal path** — hugs the cliff edge for shortest route, ignoring exploration noise during updates.

This matches canonical RL theory (Sutton & Barto, Example 6.6).

## 🛠️ Tech Stack

| Component       | Library/Tool        |
|-----------------|---------------------|
| RL Environment  | Gymnasium           |
| Language        | Python 3.x          |
| Numerics        | NumPy               |
| Visualization   | Matplotlib          |

## 🏗️ Implementation Details

- **Q-Table**: initialized to zeros, shape `(num_states, num_actions)`
- **Epsilon-greedy**: used during **training** for exploration
- **Greedy (argmax)**: used during **inference/evaluation** — no exploration
- **Hyperparameters**:
  - Learning rate α = 0.1
  - Discount factor γ = 0.99
  - Epsilon ε = 0.1 (fixed)
  - Episodes = 500

## 🔑 Key Insight — On-Policy vs Off-Policy

| Property         | SARSA (On-Policy)         | Q-Learning (Off-Policy)      |
|------------------|---------------------------|------------------------------|
| Update target    | Q(s', a') — action taken  | max Q(s', a') — best action  |
| Exploration aware| ✅ Yes                    | ❌ No                        |
| Learned path     | Safe (suboptimal)         | Optimal (risky)              |
| Convergence      | To ε-greedy optimal policy| To true optimal policy       |
