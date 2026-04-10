# 🏎️ Next-Gen AI Formula 1 Strategy Engine

> Production-grade, AI-powered F1 race strategy system combining real telemetry data, ML tire modeling, Monte Carlo simulation, and Deep Reinforcement Learning.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Tire_Model-017CEE?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FastF1](https://img.shields.io/badge/FastF1-Telemetry-E10600?style=for-the-badge)

---

## 🏁 Overview

This system simulates real-world F1 decision-making under uncertainty — just like the strategy teams on the pit wall. It consists of **5 integrated subsystems**:

| Module | Description |
|--------|-------------|
| 📡 **Telemetry Engine** | FastF1-based data ingestion with caching & preprocessing |
| 🧠 **Tire Degradation Model** | 3 competing ML models (Linear, Random Forest, XGBoost) |
| 🎲 **Race Simulator** | Monte Carlo engine with Safety Car, VSC, traffic effects |
| 🤖 **RL Agent** | Dueling Double DQN that learns optimal pit strategy |
| ⚡ **Live Dashboard** | 5-tab Streamlit UI with real-time strategy recommendations |

---

## 📸 Dashboard Preview

The dashboard provides interactive visualizations for telemetry analysis, tire degradation, strategy simulation, RL agent training, and live race recommendations — all styled with an F1-inspired dark theme.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- macOS: `brew install libomp` (required for XGBoost)

### Installation

```bash
# Clone the repository
git clone https://github.com/zaaammmiiinnn/f1-strategy-engine.git
cd f1-strategy-engine

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Dashboard
```bash
streamlit run dashboard/app.py
```
Dashboard runs at `http://localhost:8501`

### Run the Full Pipeline
```bash
# Run everything: data → tire model → simulation → RL → strategy
python3 main.py --step all

# Or run individual steps:
python3 main.py --step data       # Load & preprocess F1 data
python3 main.py --step tire       # Train tire degradation models
python3 main.py --step sim        # Monte Carlo race simulation
python3 main.py --step rl         # Train RL agent
python3 main.py --step realtime   # Real-time strategy demo

# Custom race selection
python3 main.py --year 2024 --gp "Monza" --step all
```

---

## 🏗️ Architecture

```
f1_strategy_engine/
├── config/
│   └── settings.yaml              # All configuration parameters
├── src/
│   ├── data_engine/
│   │   ├── telemetry.py            # FastF1 data ingestion & caching
│   │   └── preprocessor.py         # Feature engineering & cleaning
│   ├── tire_model/
│   │   ├── features.py             # Feature engineering (9 features)
│   │   ├── models.py               # Linear / RF / XGBoost models
│   │   └── evaluator.py            # Model comparison & selection
│   ├── simulator/
│   │   ├── race_sim.py             # Full race simulation engine
│   │   ├── stochastic.py           # SC / VSC / Yellow flag events
│   │   └── monte_carlo.py          # Monte Carlo wrapper (500+ sims)
│   ├── rl_agent/
│   │   ├── environment.py          # Gym-style F1 environment
│   │   ├── dqn.py                  # Dueling Double DQN agent
│   │   ├── replay_buffer.py        # Experience replay buffer
│   │   └── trainer.py              # Training loop & evaluation
│   ├── strategy/
│   │   ├── rule_based.py           # Heuristic baseline strategy
│   │   └── realtime.py             # Real-time recommendations + XAI
│   └── utils/
│       ├── logger.py               # Centralized logging
│       └── helpers.py              # Config, timing, utilities
├── dashboard/
│   └── app.py                      # 5-tab Streamlit dashboard
├── main.py                         # Pipeline orchestrator
└── requirements.txt
```

---

## 🧠 Technical Details

### Tire Degradation Modeling
- **Features**: TireAge, TireAge², TireAge³, CompoundEncoded, FuelLoadEst, LapPct, interaction terms
- **Models**: Linear Regression (baseline), Random Forest (200 trees), XGBoost (300 boosted trees)
- **Evaluation**: 5-fold cross-validation, RMSE, MAE, R², automatic best model selection
- **Output**: Degradation curves with confidence intervals per compound

### Race Simulation
- **Stochastic events**: Safety Car (3%/lap), Virtual Safety Car (2%), Yellow Flag (1%)
- **Traffic**: Dirty air penalty up to 1.5s, DRS benefit within 1s gap
- **Pit stops**: 23s ± 1.5s base, reduced under SC (30%) and VSC (60%)
- **Monte Carlo**: 500+ simulations per strategy, outcome distributions

### Reinforcement Learning
- **Architecture**: Dueling DQN with Double Q-Learning
- **Network**: [8] → 128 → 128 → 64 → [4] with BatchNorm
- **State**: Race progress, tire age, position, gaps, compound (8 dims)
- **Actions**: Stay Out, Pit→Soft, Pit→Medium, Pit→Hard
- **Training**: Epsilon-greedy (1.0→0.01), soft target updates, Huber loss

### Explainable AI
Every strategy recommendation includes human-readable explanations:
- Tire state analysis (age vs cliff)
- Gap dynamics (undercut opportunities)
- Safety car impact assessment
- Q-value context from the RL agent

---

## ⚙️ Configuration

All parameters are centralized in `config/settings.yaml`:

```yaml
# Tire Model
tire_model:
  random_forest:
    n_estimators: 200
    max_depth: 12

# Simulation
simulator:
  pit_stop_loss: 23.0
  stochastic:
    safety_car_prob: 0.03

# RL Agent
rl_agent:
  learning_rate: 0.001
  gamma: 0.99
  num_episodes: 5000
```

---

## 📊 Dashboard Tabs

1. **📡 Telemetry** — Lap time scatter (color-coded by compound), tire strategy overview for all drivers
2. **🔬 Tire Analysis** — Degradation curves, model comparison table, feature importance charts
3. **🎲 Simulation** — Monte Carlo results, strategy comparison, position & time distributions
4. **🤖 RL Agent** — Training curves, RL vs rule-based comparison, epsilon decay
5. **⚡ Live Strategy** — Lap-by-lap recommendations, position trace, Q-value heatmap, decision confidence

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Data | FastF1, Pandas, NumPy |
| ML Models | scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Config | YAML |

---

## 📄 License

This project is for educational and research purposes. F1 data is provided via the FastF1 library from the official F1 timing system.

---

<p align="center">
  Built with ❤️ for Formula 1<br>
  <strong>Think like a strategist. Code like an engineer.</strong>
</p>
