##数据加载
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import random
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    print(f"随机种子已设置为: {seed}")

set_seed(42)

file_path = 'D:\ppp\Stock\Data\AAPL.csv'
df = pd.read_csv(file_path)
df.columns = [c.lower() for c in df.columns]
df = df.tail(10000).reset_index(drop=True)

#特征工程 (全部转为相对值)
# A. 基础对数收益率
df['log_ret'] = np.log(df['close'] / df['close'].shift(1))

# B. 均线偏离率 (Price Deviation) - 替代原始价格
df['ma5'] = df['close'].rolling(window=5).mean()#五日移动平均线
df['ma20'] = df['close'].rolling(window=20).mean()
df['ma60'] = df['close'].rolling(window=60).mean()
df['dist_ma5'] = df['close'] / df['ma5'] - 1
df['dist_ma20'] = df['close'] / df['ma20'] - 1
df['dist_ma60'] = df['close'] / df['ma60'] - 1

# C. 相对波动特征
df['high_low_ratio'] = (df['high'] - df['low']) / df['close']
df['close_open_ratio'] = (df['close'] - df['open']) / df['close']

# D. 成交量变化率
df['vol_ma20'] = df['volume'].rolling(window=20).mean()
df['vol_change'] = df['volume'] / (df['vol_ma20'] + 1e-8) - 1

# E. MACD (本身就是差值，无需大幅修改，但可以归一化)
ema12 = df['close'].ewm(span=12, adjust=False).mean()
ema26 = df['close'].ewm(span=26, adjust=False).mean()
df['macd'] = ema12 - ema26
# 将 MACD 转换为相对于价格的比例，消除价格绝对值影响
df['macd_ratio'] = df['macd'] / df['close']

# F. RSI
delta = df['close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['rsi'] = 100 - (100 / (1 + rs))
df['rsi'] = df['rsi'] / 100.0  # 归一化到 0-1

# G. ATR 比例 (Normalized ATR)
high_low = df['high'] - df['low']
high_close = np.abs(df['high'] - df['close'].shift())
low_close = np.abs(df['low'] - df['close'].shift())
ranges = pd.concat([high_low, high_close, low_close], axis=1)
true_range = np.max(ranges, axis=1)
atr = true_range.rolling(14).mean()
df['natr'] = atr / df['close'] # ATR 相对于价格的比例

# --- 3. 构建预测目标 ---
# 未来 5 日收益率
df['target_5d'] = df['close'].shift(-5) / df['close'] - 1

# 去除空值
df = df.dropna().reset_index(drop=True)

# 4. 划分与标准化
total_len = len(df)
train_size = int(total_len * 0.8)
val_size = int(total_len*0.1)

train_df = df.iloc[:train_size].copy()
val_df = df.iloc[train_size:train_size+val_size].copy()
test_df = df.iloc[train_size+val_size:].copy()

print(f"数据划分: 训练集 {len(train_df)} 条, 验证集{len(val_df)} ,测试集 {len(test_df)} 条")

feature_cols = [
    'log_ret', 
    'dist_ma5', 'dist_ma20', 'dist_ma60', 
    'high_low_ratio', 'close_open_ratio', 
    'vol_change', 
    'macd_ratio', 'rsi', 'natr'
]

print(f"使用的平稳特征: {feature_cols}")

#分别进行数据标准化
scaler = StandardScaler()
train_scaled_np = scaler.fit_transform(train_df[feature_cols])##fit 计算了训练集 train_df 的均值和标准差
val_scaled_np= scaler.transform(val_df[feature_cols])#用训练集的均值方差进行标准化
test_scaled_np = scaler.transform(test_df[feature_cols])

df_train_scaled = pd.DataFrame(train_scaled_np, columns=feature_cols)  ## 转化DataFrame含列名和索引信息
df_train_scaled['split'] = 'train'
df_val_scaled = pd.DataFrame(val_scaled_np,columns=feature_cols)
df_val_scaled['split'] = 'validation'
df_test_scaled = pd.DataFrame(test_scaled_np, columns=feature_cols)
df_test_scaled['split'] = 'test'

df_scaled = pd.concat([df_train_scaled, df_val_scaled, df_test_scaled], axis=0).reset_index(drop=True)
df_scaled['target_5d'] = df['target_5d'].values
df_scaled['true_close'] = df['close'].values

if 'date' in df.columns:
    df_scaled['date'] = df['date'].values

df_scaled.to_csv('processed_data_5d.csv', index=False)
print("✅ 数据预处理完成。")
                                                                                                                           
##数据可视化
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False 

def analyze_processed_data(file_path):
    df = pd.read_csv(file_path)
    
    # 提取特征列
    exclude_cols = ['target_5d', 'true_close', 'split', 'date']
    feature_cols = [c for c in df.columns if c not in exclude_cols] 
    print(f"特征列表: {feature_cols}")
    
    # 图表 1: 原始价格走势与数据划分 (Train/Val/Test Split)
    plt.figure(figsize=(15, 6))
    plt.plot(df.index, df['true_close'], color='black', alpha=0.3, label='Close Price')
    
    # 根据 split 染色
    train_idx = df[df['split'] == 'train'].index
    val_idx = df[df['split'] == 'validation'].index
    test_idx = df[df['split'] == 'test'].index
    
    plt.plot(train_idx, df.loc[train_idx, 'true_close'], color="#238ad4", label='训练集 (Train)')
    plt.plot(val_idx, df.loc[val_idx, 'true_close'], color='#ff7f0e', label='验证集 (Validation)')
    plt.plot(test_idx, df.loc[test_idx, 'true_close'], color='#2ca02c', label='测试集 (Test)')
    
    plt.title('原始价格走势与数据集划分 (Data Split Visualization)', fontsize=14)
    plt.xlabel('时间步 (Time Step)')
    plt.ylabel('价格 (Price)')
    plt.legend()
    plt.show()
    
    # 图表 2: 特征分布箱线图 (Box Plot) - 检查异常值
    plt.figure(figsize=(15, 8))
    # 使用 melt 将数据转换为长格式以便绘图
    df_melted = df[feature_cols].melt(var_name='Feature', value_name='Standardized Value')
    
    sns.boxplot(x='Feature', y='Standardized Value', data=df_melted, palette="Set3")
    plt.title('标准化特征分布 (检查是否存在极端异常值)', fontsize=14)
    plt.xticks(rotation=45)
    plt.grid(True, axis='y')
    
    # 限制 y 轴范围，防止极个别离谱的异常值压缩了整体图形
    # 如果数据正常，大部分应该在 -3 到 3 之间
    plt.ylim(-10, 10) 
    plt.show()
    
    # 图表 3: 预测目标分布 (Target Distribution)

    plt.figure(figsize=(10, 5))
    sns.histplot(df['target_5d'], bins=50, kde=True, color='purple')
    
    # 标出 0 线
    plt.axvline(0, color='red', linestyle='--', alpha=0.6)
    plt.title('预测目标分布 (未来5日收益率)', fontsize=14)
    plt.xlabel('5日收益率')
    plt.ylabel('频次')
    
    # 计算偏度
    skewness = df['target_5d'].skew()
    plt.text(0.05, 0.9, f'偏度 (Skew): {skewness:.2f}', transform=plt.gca().transAxes)
    plt.show()

    # 图表 4: 相关性热力图 (Correlation Heatmap)
    plt.figure(figsize=(12, 10))
    # 计算特征与目标的相关性
    cols_to_corr = feature_cols + ['target_5d']
    corr_matrix = df[cols_to_corr].corr()
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool)) # 只显示下三角
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', 
                vmin=-1, vmax=1, center=0, square=True, linewidths=.5)
    
    plt.title('特征与目标相关性热力图', fontsize=14)
    plt.show()

# --- 运行分析 ---
file_path = 'processed_data_5d.csv'
if __name__ == "__main__":
    import os
    if os.path.exists(file_path):
        analyze_processed_data(file_path)
    else:
        print(f"❌ 找不到文件 {file_path}")
正在读取文件: processed_data_5d.csv ...
特征列表: ['log_ret', 'dist_ma5', 'dist_ma20', 'dist_ma60', 'high_low_ratio', 'close_open_ratio', 'vol_change', 'macd_ratio', 'rsi', 'natr'] 
#GRU
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import random

# --- 1. 全局配置 ---
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)

CONFIG = {
    'window_size': 30,       # 保持 20 不变
    'feature_dim': 10,       
    'hidden_dim': 64,        # 📉 再次降低：32 -> 16 (挤压信息，去噪)
    'layer_dim': 2,          # 保持 1 层
    'output_dim': 1,         
    'batch_size': 128,       # 📈 增大 Batch Size：64 -> 128 (让梯度更稳定)
    'learning_rate': 0.001,  
    'num_epochs': 50,        # 不需要跑太久，通常前 10-20 轮最好
    'dropout': 0.6,          # 📈 极高 Dropout：防止依赖特定神经元
    'threshold': 0.001,      # 阈值
    'file_path': 'processed_data_5d.csv',
    'model_save_path': 'gru_lightweight.pth' # 改名
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"💻 使用设备: {device}")

# 2.Dataset
class StockDataset(Dataset):
    def __init__(self, csv_file, split_type, window_size, threshold=0.0):
        if not os.path.exists(csv_file): raise FileNotFoundError(f"Missing {csv_file}")
        df = pd.read_csv(csv_file)
        self.data = df[df['split'] == split_type].reset_index(drop=True)
        exclude_cols = ['target_5d', 'true_close', 'split', 'date']
        self.feature_cols = [c for c in self.data.columns if c not in exclude_cols]
        
        targets_raw = self.data['target_5d'].values
        self.targets_binary = (targets_raw > threshold).astype(np.float32)

        self.features = torch.tensor(self.data[self.feature_cols].values, dtype=torch.float32)
        self.targets = torch.tensor(self.targets_binary, dtype=torch.float32)
        self.window_size = window_size

    def __len__(self): 
        # 返回数据集的总样本数
        return max(0, len(self.features) - self.window_size)
    
    def __getitem__(self, idx):
        return self.features[idx : idx + self.window_size], self.targets[idx + self.window_size - 1].unsqueeze(0)

#3. 换成 GRU 模型 (更轻量)
class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, dropout=0.5):
        super(GRUModel, self).__init__()
        
        self.layer_norm = nn.LayerNorm(input_dim)#层归一化
        
        self.gru = nn.GRU(
            input_size=input_dim, 
            hidden_size=hidden_dim, 
            num_layers=layer_dim, 
            batch_first=True
        )
        
        # 独立的 Dropout 层
        self.dropout = nn.Dropout(dropout)
        
        # 输出层
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer_norm(x)
        out, _ = self.gru(x)
        
        # 取最后一个时间步，并经过 Dropout
        last_step = self.dropout(out[:, -1, :])
        
        return self.fc(last_step)

# --- 4. 训练主流程 ---
if __name__ == "__main__":
    train_dataset = StockDataset(CONFIG['file_path'], 'train', CONFIG['window_size'], CONFIG['threshold'])
    val_dataset = StockDataset(CONFIG['file_path'], 'validation', CONFIG['window_size'], CONFIG['threshold'])
    test_dataset = StockDataset(CONFIG['file_path'], 'test', CONFIG['window_size'], CONFIG['threshold'])

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    # 初始化 GRU
    model = GRUModel(CONFIG['feature_dim'], CONFIG['hidden_dim'], CONFIG['layer_dim'], CONFIG['output_dim'], CONFIG['dropout']).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    
    # [关键] 增大 weight_decay 到 0.05 (强力抑制过拟合)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=0.05)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    train_losses, val_losses = [], []
    best_val_ic = -100.0
    
    print(f"\n🚀 开始训练 GRU (Hidden: {CONFIG['hidden_dim']}, Dropout: {CONFIG['dropout']})...")

    for epoch in range(CONFIG['num_epochs']):
        # --- Train ---
        model.train()
        r_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            r_loss += loss.item()
        train_loss = r_loss / len(train_loader)
        
        # --- Val ---
        model.eval()
        v_loss = 0.0
        preds, targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                v_loss += loss.item()
                preds.extend(torch.sigmoid(logits).cpu().numpy().flatten())
                targets.extend(y.cpu().numpy().flatten())
        
        val_loss = v_loss / len(val_loader)
        
        if np.std(preds) < 1e-6: ic = 0.0
        else: ic = np.corrcoef(preds, targets)[0, 1]
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        # 保存逻辑
        save_msg = ""
        if ic > best_val_ic:
            best_val_ic = ic
            torch.save(model.state_dict(), CONFIG['model_save_path'])
            save_msg = "🔥 Best IC!"
        
        print(f"Epoch {epoch+1:02d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | IC: {ic:.4f} {save_msg}")

    # --- 结果可视化 ---
    print(f"\n✅ 训练结束。最佳验证集 IC: {best_val_ic:.4f}")
    
    plt.figure(figsize=(15, 6))
    
    # 1. Loss
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Val')
    plt.title('GRU Training Process')
    plt.legend()
    plt.grid()

    # 2. Test Prediction
    if os.path.exists(CONFIG['model_save_path']):
        model.load_state_dict(torch.load(CONFIG['model_save_path'], weights_only=True))
    
    model.eval()
    t_preds, t_targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            t_preds.extend(torch.sigmoid(model(x)).cpu().numpy().flatten())
            t_targets.extend(y.cpu().numpy().flatten())
            
    plt.subplot(1, 2, 2)
    limit = 150
    plt.plot(t_targets[:limit], label='True', color='grey', alpha=0.3, linestyle='--')
    plt.plot(t_preds[:limit], label='Pred (Prob)', color='tab:blue')
    plt.axhline(0.5, color='red', linestyle=':', alpha=0.5)
    
    test_ic = np.corrcoef(t_preds, t_targets)[0, 1]
    plt.title(f'Test Prediction (IC: {test_ic:.4f})')
    plt.legend()
    plt.grid()
    plt.show()  
#接入改善信号
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces

# Stable Baselines3 库
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# 防止 Windows 下 OpenMP 报错
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 0. 配置优化
CONFIG = {
    'data_file': 'data_for_rl_enhanced.csv',
    'initial_balance': 100000,
    'commission': 0.001,
    'train_steps': 80000, # 信号清晰后，不需要过多的 Steps 即可收敛
    'signal_threshold': 0.6, # 提高阈值，过滤虚假震荡
}

def load_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到文件 {file_path}，请先运行信号增强处理脚本。")
    df = pd.read_csv(file_path)
    return df

# 1. 环境定义优化 (适配优化后的 Z-Score)
class StockTradingEnvEnhanced(gym.Env):
    """
    针对 Damped Z-Score 深度优化的交易环境
    """
    def __init__(self, df):
        super(StockTradingEnvEnhanced, self).__init__()
        self.df = df.reset_index(drop=True).fillna(0)
        self.max_steps = len(self.df) - 1
        
        # 排除非特征列
        exclude_cols = ['date', 'true_close', 'split', 'target_5d', 
                        'gru_raw_prob', 'gru_signal_z', 'gru_signal_enhanced', 'prob_up']
        self.feature_cols = [c for c in self.df.columns if c in self.df.columns and c not in exclude_cols]
        
        # 提取数据
        self.features = self.df[self.feature_cols].values.astype(np.float32)
        self.prices = self.df['true_close'].values
        self.signals = self.df['gru_signal_enhanced'].values 
        
        # 动作空间: 0=观望/维持, 1=买入/增持, 2=卖出/减持
        self.action_space = spaces.Discrete(3)
        
        # 观察空间: 市场特征 + 信号(1) + 持仓状态(1) + 现金比率(1)
        self.obs_dim = len(self.feature_cols) + 3
        self.observation_space = spaces.Box(low=-10, high=10, shape=(self.obs_dim,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 60 # 跳过 rolling window 预热期
        self.balance = CONFIG['initial_balance']
        self.shares = 0
        self.net_worth = CONFIG['initial_balance']
        self.last_net_worth = CONFIG['initial_balance']
        self.peak = CONFIG['initial_balance']
        return self._get_obs(), {}

    def _get_obs(self):
        market_data = self.features[self.current_step]
        signal = self.signals[self.current_step]
        has_pos = 1.0 if self.shares > 0 else 0.0
        cash_ratio = self.balance / (self.net_worth + 1e-8)
        return np.concatenate((market_data, [signal, has_pos, cash_ratio])).astype(np.float32)

    def step(self, action):
        current_price = self.prices[self.current_step]
        current_signal = self.signals[self.current_step]
        executed = False
        
        # --- 核心改进：信号驱动的动态调仓逻辑 ---
        if action == 1: # 买入
            if self.balance > 0 and current_signal > CONFIG['signal_threshold']:
                # 根据信号强度分配仓位：信号越强，买得越多
                # Z-Score 从 0.7 到 2.0 映射到 30% 到 100% 的现金使用率
                pos_scale = np.clip((current_signal - 0.7) / 1.3 + 0.3, 0.1, 1.0)
                available_cash = self.balance * pos_scale
                
                shares_to_buy = int(available_cash / (current_price * (1 + CONFIG['commission'])))
                if shares_to_buy > 0:
                    self.balance -= shares_to_buy * current_price * (1 + CONFIG['commission'])
                    self.shares += shares_to_buy
                    executed = True

        elif action == 2: # 卖出
            if self.shares > 0:
                # 信号如果掉下 -0.7，视为危险信号，强制清仓；否则正常减持
                sell_ratio = 1.0 if current_signal < -0.7 else 0.5
                shares_to_sell = int(self.shares * sell_ratio)
                if shares_to_sell > 0:
                    self.balance += shares_to_sell * current_price * (1 - CONFIG['commission'])
                    self.shares -= shares_to_sell
                    executed = True

        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        # 更新净值 (使用下一步的价格以体现损益)
        next_price = self.prices[self.current_step] if not done else current_price
        self.net_worth = self.balance + self.shares * next_price
        
        # --- 奖励函数优化：去除硬性干预 ---
        # 1. 基础奖励：收益率
        reward = np.log(self.net_worth / (self.last_net_worth + 1e-8)) * 100
        
        # 2. 风险奖励：惩罚回撤，鼓励平稳增长
        if self.net_worth > self.peak: self.peak = self.net_worth
        drawdown = (self.peak - self.net_worth) / (self.peak + 1e-8)
        reward -= drawdown * 0.2
        
        self.last_net_worth = self.net_worth
        
        obs = self._get_obs()
        return obs, reward, done, False, {'net_worth': self.net_worth, 'signal': current_signal, 'executed': executed}

# ==============================================================================
# 2. 训练、回测与绘图主程序
# ==============================================================================
if __name__ == "__main__":
    # 加载数据
    df = load_data(CONFIG['data_file'])
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)

    # 1. 训练
    print("🚀 正在使用优化后的 PPO 算法进行训练...")
    env_train = DummyVecEnv([lambda: StockTradingEnvEnhanced(train_df)])
    env_train = VecNormalize(env_train, norm_obs=True, norm_reward=True)
    
    # 调整学习率和 Batch 大小以提高收敛稳定性
    model = PPO("MlpPolicy", env_train, verbose=1, learning_rate=1e-4, n_steps=2048, batch_size=256, ent_coef=0.005)
    model.learn(total_timesteps=CONFIG['train_steps'])
    
    model.save("ppo_zscore_optimized")
    env_train.save("vec_norm_zscore.pkl")

    # 2. 回测
    print("\n🔍 正在对测试集进行回测验证...")
    env_test = DummyVecEnv([lambda: StockTradingEnvEnhanced(test_df)])
    env_test = VecNormalize.load("vec_norm_zscore.pkl", env_test)
    env_test.training = False # 关闭归一化参数更新
    env_test.norm_reward = False

    obs = env_test.reset()
    history = {'net_worth': [], 'signal': [], 'price': []}
    
    for i in range(len(test_df) - 62):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, infos = env_test.step(action)
        info = infos[0]
        history['net_worth'].append(info['net_worth'])
        history['signal'].append(info['signal'])
        # 对应当前价格
        history['price'].append(test_df['true_close'].iloc[i + 60])
        if done: break

    # 3. 结果可视化
    plt.figure(figsize=(14, 10))
    
    # 净值曲线
    ax1 = plt.subplot(2, 1, 1)
    nw = np.array(history['net_worth'])
    returns = (nw - nw[0]) / nw[0] * 100
    ax1.plot(returns, label='AI Strategy (Damped Z-Score)', color='red', linewidth=2)
    # 基准收益 (买入持有)
    prices = np.array(history['price'])
    bench = (prices - prices[0]) / prices[0] * 100
    ax1.plot(bench, label='Benchmark (Buy & Hold)', color='gray', linestyle='--')
    ax1.set_title("策略收益率对比 (%)")
    ax1.legend()
    ax1.grid(True)

    # 信号强度监控
    ax2 = plt.subplot(2, 1, 2, sharex=ax1)
    ax2.plot(history['signal'], color='green', alpha=0.6, label='Z-Score Signal')
    ax2.axhline(CONFIG['signal_threshold'], color='red', linestyle='--', label='Buy Threshold')
    ax2.axhline(-CONFIG['signal_threshold'], color='blue', linestyle='--', label='Sell Threshold')
    ax2.set_title("底层信号强度监控 (Z-Score)")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()                                                                                                                                                                                                                                                                                                                              
