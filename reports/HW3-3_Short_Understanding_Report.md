# HW3-3 Short Understanding Report
## Enhance DQN for Random Mode with Training Tips

## 一、作業目標

本次作業是延續 HW3-1 和 HW3-2 的 DQN 實作，將原本以 PyTorch notebook 形式撰寫的 DQN 訓練流程，轉換成較模組化、較適合專案管理的 **PyTorch Lightning** 版本。

本題的環境設定為 **random mode**。在 random mode 中，player、goal、pit、wall 的位置可能在每個 episode 中改變，因此 agent 不能只記住固定路線，而是必須學會根據目前 state 做出較一般化的決策。

本次實作的重點包含：

1. 將 DQN 訓練流程轉換為 PyTorch Lightning 架構
2. 在 random mode Gridworld 中訓練 agent
3. 加入 training tips 來改善 DQN 訓練穩定性
4. 評估 agent 的 win rate 和 average reward

---

## 二、Random Mode 的困難點

在 HW3-1 的 static mode 中，Gridworld 的地圖配置是固定的。agent 只要反覆訓練，就有機會學到一條固定路線。

在 HW3-2 的 player mode 中，player 的起點會改變，但 goal、pit、wall 仍大致固定。

而在本題 HW3-3 的 random mode 中，player、goal、pit、wall 都可能改變位置，因此每一個 episode 的任務都可能不同。這使得 agent 需要學到的是一個更具泛化能力的 Q-function，而不是單純背誦某一個固定地圖的解法。

程式中使用：

```python
game = Gridworld(size=4, mode="random")
```

來建立 random mode 的 Gridworld。

---

## 三、從 PyTorch 轉換成 PyTorch Lightning

原本的 DQN 程式通常會把所有訓練流程寫在一個 for loop 中，例如：

1. 建立 environment
2. 選擇 action
3. 執行 action
4. 儲存 experience
5. 從 replay buffer 抽樣
6. 計算 target Q-value
7. 計算 loss
8. 呼叫 `loss.backward()` 和 `optimizer.step()`

在本次實作中，這些流程被整理到 PyTorch Lightning 的 `LightningModule` 裡：

```python
class LightningDQN(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.online_net = DQN()
        self.target_net = DQN()
        self.replay = ReplayBuffer(config.replay_size)
        self.loss_fn = nn.SmoothL1Loss()
```

這樣的好處是，模型、optimizer、scheduler、training step 和 logging 都可以被包裝在同一個 class 中，讓程式更清楚，也比較適合放在 GitHub 專案中維護。

---

## 四、DQN Model 結構

本次實作仍保留 Chapter 3 DQN 的基本概念：輸入 state，輸出四個 action 的 Q-value。

```python
class DQN(nn.Module):
    def __init__(self, input_dim=64, hidden1=150, hidden2=100, output_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, output_dim),
        )
```

在 Gridworld 中，state 會被轉成 64 維向量，模型最後輸出 4 個 Q-value，分別代表：

| Action | 意義 |
|---|---|
| 0 | Up |
| 1 | Down |
| 2 | Left |
| 3 | Right |

因此，模型輸出的意義是：

```text
Q(s, up), Q(s, down), Q(s, left), Q(s, right)
```

---

## 五、Experience Replay Buffer

DQN 的訓練資料來自 agent 與環境互動所產生的 transition。每一筆 transition 包含：

```text
(state, action, reward, next_state, done)
```

程式中使用 `ReplayBuffer` 儲存這些經驗：

```python
self.replay = ReplayBuffer(config.replay_size)
```

每次 agent 執行一個 action 後，會將 experience 存入 replay buffer：

```python
self.replay.push(self.state, action_idx, reward, next_state, done)
```

當 replay buffer 中資料量足夠時，程式會隨機抽樣 mini-batch：

```python
states, actions, rewards, next_states, dones = self.replay.sample(
    self.config.batch_size,
    self.device
)
```

這樣可以降低連續樣本之間的相關性，使訓練更穩定。

---

## 六、Target Network

本次實作使用兩個 network：

| Network | 功能 |
|---|---|
| `online_net` | 實際被訓練、負責 action selection |
| `target_net` | 用來計算 target Q-value，增加訓練穩定性 |

一開始會將 online network 的參數複製到 target network：

```python
self.target_net.load_state_dict(self.online_net.state_dict())
```

訓練過程中，每隔固定步數同步一次：

```python
if self.global_step % self.config.target_sync_interval == 0:
    self.target_net.load_state_dict(self.online_net.state_dict())
```

target network 的好處是避免 target Q-value 每一步都劇烈變動，讓 DQN 的學習目標比較穩定。

---

## 七、Double-DQN-style Target Calculation

本次程式除了 target network，也加入 Double DQN 的 target 計算方式作為 stabilizer。

```python
with torch.no_grad():
    next_actions = self.online_net(next_states).argmax(dim=1)
    next_q_values = self.target_net(next_states).gather(
        1,
        next_actions.unsqueeze(1)
    ).squeeze(1)
    targets = rewards + self.config.gamma * (1.0 - dones) * next_q_values
```

這段程式把 target 計算分成兩個步驟：

1. 使用 `online_net` 選出 next state 中 Q-value 最大的 action
2. 使用 `target_net` 評估該 action 的 Q-value

這樣可以降低 basic DQN 中直接取 `max Q` 可能造成的 Q-value overestimation 問題。

---

## 八、Training Tips：Huber Loss

原本 DQN 常使用 MSE loss，但本次實作改用 Huber loss，也就是 PyTorch 中的：

```python
self.loss_fn = nn.SmoothL1Loss()
```

Huber loss 對於非常大的 TD error 比 MSE loss 更不敏感，因此在 random mode 這種較不穩定的環境中，可以避免模型因為少數極端誤差而產生過大的更新。

---

## 九、Training Tips：Gradient Clipping

DQN 在訓練時可能會出現 gradient 過大的情況，導致參數更新不穩定。因此本次實作加入 gradient clipping：

```python
self.clip_gradients(
    optimizer,
    gradient_clip_val=self.config.gradient_clip_val,
    gradient_clip_algorithm="norm",
)
```

gradient clipping 的目的是限制 gradient norm，避免單次更新幅度過大。這對 random mode 特別重要，因為環境變化較大，TD target 的變動也可能較明顯。

---

## 十、Training Tips：Learning Rate Scheduling

本次實作使用 cosine learning-rate scheduler：

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max(1, self.config.total_steps),
    eta_min=self.config.min_lr,
)
```

learning rate scheduler 的作用是讓 learning rate 隨訓練過程逐漸調整。訓練初期可以使用較大的 learning rate 加快學習，後期則降低 learning rate，讓模型更新更細緻、更穩定。

---

## 十一、Training Tips：Epsilon Decay

DQN 使用 epsilon-greedy policy 來選擇 action。

```python
def epsilon(self) -> float:
    progress = min(1.0, self.global_step / max(1, self.config.epsilon_decay_steps))
    return self.config.epsilon_start + progress * (
        self.config.epsilon_end - self.config.epsilon_start
    )
```

訓練初期 epsilon 較高，agent 會較常隨機探索；隨著訓練進行，epsilon 逐漸下降，agent 會越來越依賴 DQN 預測出的 Q-value 選擇 action。

這樣可以平衡 exploration 和 exploitation。

---

## 十二、Lightning Training Step 解說

本次實作的核心訓練流程在 `training_step()` 中：

```python
def training_step(self, batch, batch_idx):
    optimizer = self.optimizers()
    scheduler = self.lr_schedulers()

    self.environment_step()

    if len(self.replay) < max(self.config.warmup_steps, self.config.batch_size):
        return None

    states, actions, rewards, next_states, dones = self.replay.sample(
        self.config.batch_size,
        self.device
    )
```

這段程式先與環境互動一步，將 transition 存入 replay buffer。當 replay buffer 中資料不足時，先不訓練，稱為 warmup。這可以避免模型在資料太少時就開始過度更新。

接著計算目前 action 的 Q-value：

```python
q_values = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
```

然後計算 target Q-value，使用 Huber loss，並更新模型：

```python
loss = self.loss_fn(q_values, targets)
optimizer.zero_grad()
self.manual_backward(loss)
self.clip_gradients(...)
optimizer.step()
scheduler.step()
```

這就是 PyTorch Lightning 版本的 DQN training loop。

---

## 十三、Evaluation

訓練完成後，程式會使用 greedy policy 測試 agent，也就是不再使用隨機探索，而是直接選擇 Q-value 最大的 action。

```python
action_idx = int(model.online_net(state_tensor).argmax(dim=1).item())
```

最後輸出：

| Metric | 說明 |
|---|---|
| `win_rate` | 測試 episode 中成功到達 goal 的比例 |
| `avg_reward` | 測試 episode 的平均 reward |
| `episodes` | 測試次數 |

輸出會被儲存到：

```text
runs/hw3_3/metrics.json
```

---

## 十四、我的理解

透過 HW3-3，我理解到 random mode 比 static mode 和 player mode 更困難，因為 agent 面對的不再是固定地圖，而是多種不同配置的 Gridworld。因此，DQN 需要學到的是更通用的 state-action value function。

我也理解到，將原本的 PyTorch 訓練流程轉換成 PyTorch Lightning，並不是改變 DQN 的數學原理，而是讓程式架構更清楚。LightningModule 將 model、optimizer、scheduler、training step 和 logging 統一管理，使程式更適合整理成 GitHub 專案。

在 training tips 的部分，我認為最重要的是 experience replay、target network 和 gradient clipping。Experience replay 可以降低資料相關性，target network 可以穩定 target Q-value，gradient clipping 則可以避免參數更新過大。Huber loss 和 learning-rate scheduling 也能進一步讓訓練更穩定。

此外，這份實作也加入 Double-DQN-style target calculation。它使用 online network 選擇 next action，再使用 target network 評估該 action 的 Q-value。這樣可以降低 basic DQN 中 Q-value overestimation 的問題。

---

## 十五、結論

本次 HW3-3 的主要成果是將 DQN 從一般 PyTorch training loop 轉換為 PyTorch Lightning 版本，並在 random mode Gridworld 中加入多種 training tips。

本次實作包含：

- PyTorch Lightning DQN
- Random mode Gridworld
- Experience Replay Buffer
- Target Network
- Double-DQN-style target calculation
- Huber Loss
- Gradient Clipping
- Learning Rate Scheduling
- Epsilon Decay
- Win rate / average reward evaluation

整體而言，這些技巧的目的都是讓 DQN 在更困難、更不穩定的 random mode 中學得更穩定。透過這次作業，我更清楚了解 DQN 不只是神經網路加上 Q-learning，實際訓練時還需要許多穩定化技巧，才能讓 agent 在變動較大的環境中有效學習。
