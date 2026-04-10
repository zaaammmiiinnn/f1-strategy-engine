"""
F1 Strategy Engine — Streamlit Dashboard.

Pro-level interactive dashboard with:
- Tab 1: Telemetry visualization
- Tab 2: Tire degradation analysis  
- Tab 3: Race simulation & Monte Carlo
- Tab 4: RL Agent performance
- Tab 5: Live strategy recommendations
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.utils.helpers import load_config, compound_to_color, format_lap_time
from src.data_engine.telemetry import DataEngine
from src.data_engine.preprocessor import DataPreprocessor
from src.tire_model.evaluator import ModelEvaluator
from src.tire_model.features import TireFeatureEngineer
from src.simulator.race_sim import RaceSimulator, RaceStrategy
from src.simulator.monte_carlo import MonteCarloSimulator
from src.strategy.rule_based import RuleBasedStrategy
from src.strategy.realtime import RealtimeStrategyEngine
from src.rl_agent.dqn import DQNAgent
from src.rl_agent.trainer import RLTrainer

# ═══════════════════════════════════════════════════════
# Page Configuration
# ═══════════════════════════════════════════════════════

st.set_page_config(
    page_title="F1 Strategy Engine",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════
# Custom CSS — F1-Inspired Dark Theme
# ═══════════════════════════════════════════════════════

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    :root {
        --f1-red: #E10600;
        --f1-dark: #15151E;
        --f1-darker: #0D0D14;
        --f1-gray: #2D2D3B;
        --f1-light: #F1F1F3;
        --soft-red: #FF3333;
        --medium-yellow: #FFC300;
        --hard-white: #FFFFFF;
        --inter-green: #39B54A;
        --wet-blue: #00AEEF;
    }

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #E10600 0%, #900400 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(225, 6, 0, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: 2px;
        margin: 0;
        text-transform: uppercase;
    }
    .main-header p {
        color: rgba(255,255,255,0.8);
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, #1E1E2E, #2A2A3C);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border-left: 4px solid var(--f1-red);
        margin-bottom: 0.8rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.3);
    }
    .metric-card h3 {
        color: #888;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin: 0 0 0.3rem 0;
    }
    .metric-card .value {
        color: white;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .metric-card .delta {
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }
    .metric-card .delta.positive { color: #39B54A; }
    .metric-card .delta.negative { color: #FF3333; }

    /* Strategy recommendation box */
    .strategy-box {
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        font-weight: 600;
        font-size: 1.1rem;
        text-align: center;
        letter-spacing: 1px;
    }
    .strategy-box.stay {
        background: linear-gradient(135deg, #1a4d2e, #0d2e1a);
        border: 2px solid #39B54A;
        color: #39B54A;
    }
    .strategy-box.pit {
        background: linear-gradient(135deg, #4d1a1a, #2e0d0d);
        border: 2px solid #FF3333;
        color: #FF3333;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #15151E 0%, #0D0D14 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: var(--f1-red);
        font-weight: 700;
        letter-spacing: 1px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: #1E1E2E;
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #E10600, #900400) !important;
        color: white !important;
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(145deg, #1a1a2e, #252538);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border-left: 3px solid #00AEEF;
        margin: 0.5rem 0;
    }
    .info-box p {
        color: #ccc;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# Caching & Data Loading
# ═══════════════════════════════════════════════════════

@st.cache_data(ttl=3600)
def load_session_data(year: int, gp: str, session_type: str = "R"):
    """Load and cache F1 session data."""
    config = load_config()
    engine = DataEngine(config)
    engine.load_session(year, gp, session_type)
    laps = engine.get_laps()
    drivers = engine.get_all_drivers()
    race_info = engine.get_race_info()
    weather = engine.get_weather()
    return laps, drivers, race_info, weather


@st.cache_data(ttl=3600)
def preprocess_data(_laps):
    """Preprocess and cache lap data."""
    config = load_config()
    preprocessor = DataPreprocessor(config)
    return preprocessor.build_model_dataset(_laps)


@st.cache_resource(ttl=3600)
def train_tire_models(_model_data):
    """Train and cache tire models."""
    config = load_config()
    evaluator = ModelEvaluator(config)
    evaluator.register_models()
    comparison = evaluator.evaluate_all(_model_data)
    return evaluator, comparison


# ═══════════════════════════════════════════════════════
# Plotly Theme
# ═══════════════════════════════════════════════════════

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(21, 21, 30, 0.8)",
    plot_bgcolor="rgba(21, 21, 30, 0.5)",
    font=dict(family="Inter, sans-serif", color="#F1F1F3"),
    margin=dict(l=60, r=30, t=50, b=50),
    legend=dict(
        bgcolor="rgba(30,30,46,0.8)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
    ),
)

COMPOUND_COLORS = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFC300", 
    "HARD": "#FFFFFF",
    "INTERMEDIATE": "#39B54A",
    "WET": "#00AEEF",
}


def apply_layout(fig, title=""):
    """Apply consistent layout to Plotly figures."""
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=16, color="#fff")))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)")
    return fig


# ═══════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>🏎️ F1 Strategy Engine</h1>
    <p>Next-Gen AI-Powered Race Strategy • Tire Modeling • Monte Carlo Simulation • Deep RL</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔧 Configuration")
    
    year = st.selectbox("📅 Season", [2024, 2023, 2022], index=0)
    
    GP_LIST = [
        "Bahrain", "Saudi Arabia", "Australia", "Japan", "China",
        "Miami", "Imola", "Monaco", "Canada", "Spain",
        "Austria", "Great Britain", "Hungary", "Belgium",
        "Netherlands", "Monza", "Azerbaijan", "Singapore",
        "United States", "Mexico", "Brazil", "Las Vegas", "Abu Dhabi",
    ]
    gp = st.selectbox("🏁 Grand Prix", GP_LIST, index=0)
    
    st.markdown("---")
    st.markdown("## 📊 Status")
    
    data_loaded = False
    try:
        laps, drivers, race_info, weather = load_session_data(year, gp)
        data_loaded = True
        
        st.success(f"✅ Data loaded: {race_info.get('event_name', gp)}")
        st.metric("Total Laps", race_info.get("total_laps", "N/A"))
        st.metric("Drivers", race_info.get("num_drivers", "N/A"))
        
        driver = st.selectbox("🏎️ Focus Driver", drivers, index=0)
        
    except Exception as e:
        st.error(f"❌ Failed to load data: {e}")
        st.info("💡 Make sure FastF1 cache is enabled and you have internet connectivity.")
        driver = None
        laps = pd.DataFrame()
        drivers = []
        race_info = {}
        weather = None

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#666; font-size:0.75rem; padding-top:1rem;'>
        Powered by FastF1 • PyTorch • XGBoost<br>
        Built with ❤️ for F1
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# Main Content — Tabs
# ═══════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📡 Telemetry",
    "🔬 Tire Analysis", 
    "🎲 Simulation",
    "🤖 RL Agent",
    "⚡ Live Strategy",
])

# ─── Tab 1: Telemetry ────────────────────────────────

with tab1:
    if data_loaded and driver:
        st.markdown(f"### 📡 Telemetry — {driver}")
        
        driver_laps = laps[laps["Driver"] == driver].copy()
        
        if "LapTime" in driver_laps.columns:
            driver_laps["LapTimeSec"] = driver_laps["LapTime"].dt.total_seconds()
            driver_laps = driver_laps.dropna(subset=["LapTimeSec"])
            # Filter outliers for display
            median = driver_laps["LapTimeSec"].median()
            driver_laps = driver_laps[
                (driver_laps["LapTimeSec"] > median * 0.93) & 
                (driver_laps["LapTimeSec"] < median * 1.1)
            ]
        
        if len(driver_laps) > 0 and "LapTimeSec" in driver_laps.columns:
            # Metrics row
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                fastest = driver_laps["LapTimeSec"].min()
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Fastest Lap</h3>
                    <div class="value">{format_lap_time(fastest)}</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                avg_time = driver_laps["LapTimeSec"].mean()
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Average Lap</h3>
                    <div class="value">{format_lap_time(avg_time)}</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                num_pit = driver_laps["PitInTime"].notna().sum() if "PitInTime" in driver_laps.columns else 0
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Pit Stops</h3>
                    <div class="value">{int(num_pit)}</div>
                </div>
                """, unsafe_allow_html=True)
            with col4:
                compounds = driver_laps["Compound"].unique().tolist() if "Compound" in driver_laps.columns else []
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Compounds Used</h3>
                    <div class="value">{', '.join(compounds)}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")

            # Lap time scatter plot
            fig_laps = px.scatter(
                driver_laps, x="LapNumber", y="LapTimeSec",
                color="Compound" if "Compound" in driver_laps.columns else None,
                color_discrete_map=COMPOUND_COLORS,
                size_max=8,
            )
            fig_laps.update_traces(marker=dict(size=7, line=dict(width=0.5, color="rgba(0,0,0,0.3)")))
            apply_layout(fig_laps, f"Lap Times — {driver}")
            fig_laps.update_yaxes(title="Lap Time (seconds)", autorange="reversed")
            fig_laps.update_xaxes(title="Lap Number")
            st.plotly_chart(fig_laps, use_container_width=True)

            # Tire strategy visualization (all drivers)
            st.markdown("### 🔧 Tire Strategy Overview (All Drivers)")
            
            stints = laps[["Driver", "Stint", "Compound", "LapNumber"]].dropna()
            stints_agg = stints.groupby(["Driver", "Stint", "Compound"]).agg(
                StintLength=("LapNumber", "count"),
                StartLap=("LapNumber", "min"),
            ).reset_index().sort_values(["Driver", "Stint"])
            
            fig_strat = go.Figure()
            unique_drivers = sorted(stints_agg["Driver"].unique())
            
            for drv in unique_drivers:
                drv_stints = stints_agg[stints_agg["Driver"] == drv]
                left = 0
                for _, stint in drv_stints.iterrows():
                    color = COMPOUND_COLORS.get(stint["Compound"], "#888")
                    fig_strat.add_trace(go.Bar(
                        y=[drv], x=[stint["StintLength"]],
                        orientation="h",
                        marker=dict(color=color, line=dict(color="rgba(0,0,0,0.5)", width=1)),
                        base=left,
                        name=stint["Compound"],
                        showlegend=False,
                        hovertemplate=f'{drv}: {stint["Compound"]} ({stint["StintLength"]} laps)<extra></extra>',
                    ))
                    left += stint["StintLength"]
            
            apply_layout(fig_strat, "Tire Strategy — All Drivers")
            fig_strat.update_xaxes(title="Lap Number")
            fig_strat.update_layout(barmode="stack", height=600)
            st.plotly_chart(fig_strat, use_container_width=True)

        else:
            st.warning("No valid lap time data available for this driver.")
    else:
        st.info("👈 Select a race and driver from the sidebar to view telemetry.")

# ─── Tab 2: Tire Analysis ────────────────────────────

with tab2:
    if data_loaded:
        st.markdown("### 🔬 Tire Degradation Analysis")
        
        with st.spinner("Preprocessing data & training models..."):
            try:
                model_data = preprocess_data(laps)
                evaluator, comparison = train_tire_models(model_data)
                
                # Model comparison table
                st.markdown("#### Model Comparison")
                st.dataframe(
                    comparison.style.highlight_min(subset=["test_rmse"], color="#1a4d2e")
                    .highlight_max(subset=["test_r2"], color="#1a4d2e")
                    .format("{:.4f}"),
                    use_container_width=True,
                )
                
                # Degradation curves
                st.markdown("#### Degradation Curves by Compound")
                curves = evaluator.generate_degradation_curves(
                    compounds=["SOFT", "MEDIUM", "HARD"],
                    max_laps=40,
                    total_race_laps=race_info.get("total_laps", 57),
                )
                
                best_model_name = evaluator.best_model_name
                if best_model_name and best_model_name in curves:
                    curve_df = curves[best_model_name]
                    fig_deg = px.line(
                        curve_df, x="TireAge", y="PredictedLapTime",
                        color="Compound",
                        color_discrete_map=COMPOUND_COLORS,
                        markers=True,
                    )
                    fig_deg.update_traces(line=dict(width=3), marker=dict(size=4))
                    apply_layout(fig_deg, f"Predicted Tire Degradation ({best_model_name})")
                    fig_deg.update_xaxes(title="Tire Age (Laps)")
                    fig_deg.update_yaxes(title="Predicted Lap Time (s)")
                    st.plotly_chart(fig_deg, use_container_width=True)
                
                # Feature importance
                st.markdown("#### Feature Importance")
                importances = evaluator.get_feature_importances()
                for model_name, imp in importances.items():
                    sorted_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)
                    names = [x[0] for x in sorted_imp[:10]]
                    values = [x[1] for x in sorted_imp[:10]]
                    
                    fig_imp = go.Figure(go.Bar(
                        x=values, y=names,
                        orientation="h",
                        marker=dict(color="#E10600", line=dict(color="#FF6B6B", width=1)),
                    ))
                    apply_layout(fig_imp, f"Feature Importance — {model_name}")
                    fig_imp.update_layout(height=400, yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig_imp, use_container_width=True)

            except Exception as e:
                st.error(f"Modeling error: {e}")
                st.info("This can happen if there's insufficient training data. Try a different race.")
    else:
        st.info("👈 Load race data first.")

# ─── Tab 3: Simulation ──────────────────────────────

with tab3:
    st.markdown("### 🎲 Monte Carlo Race Simulation")
    
    col_a, col_b = st.columns(2)
    with col_a:
        n_sims = st.slider("Number of Simulations", 50, 1000, 200, 50)
    with col_b:
        base_lap = st.slider("Base Lap Time (s)", 80.0, 100.0, 90.0, 0.5)

    total_race_laps = race_info.get("total_laps", 57) if data_loaded else 57

    if st.button("🚀 Run Simulation", type="primary"):
        config = load_config()
        config["simulator"]["num_laps"] = total_race_laps
        
        rb = RuleBasedStrategy(config)
        mc = MonteCarloSimulator(config)

        # Get tire model if trained
        tire_model = None
        if data_loaded:
            try:
                model_data = preprocess_data(laps)
                evaluator, _ = train_tire_models(model_data)
                tire_model = evaluator.get_best_model()
            except Exception:
                pass

        strategies = {
            "1-Stop: M→H": rb.generate_strategy(total_race_laps, "MEDIUM", "one_stop"),
            "1-Stop: S→H": rb.generate_strategy(total_race_laps, "SOFT", "one_stop"),
            "2-Stop: S→M→H": rb.generate_strategy(total_race_laps, "SOFT", "two_stop"),
            "Aggressive: S→S→M→H": rb.generate_strategy(total_race_laps, "SOFT", "aggressive"),
        }

        with st.spinner(f"Running {n_sims} simulations × {len(strategies)} strategies..."):
            comparison = mc.compare_strategies(
                strategies, tire_model=tire_model,
                n_simulations=n_sims,
            )

        # Results
        st.markdown("#### Strategy Comparison")
        display_cols = ["mean_time", "std_time", "mean_position", "p_podium", "p_points", "p_win"]
        available = [c for c in display_cols if c in comparison.columns]
        st.dataframe(
            comparison[available].style.format("{:.3f}").highlight_min(
                subset=["mean_time"], color="#1a4d2e"
            ),
            use_container_width=True,
        )

        # Position distribution chart
        st.markdown("#### Finishing Position Distribution")
        fig_pos = go.Figure()
        colors = ["#E10600", "#FFC300", "#00AEEF", "#39B54A"]
        
        for i, (name, row) in enumerate(comparison.iterrows()):
            if "position_distribution" in row and isinstance(row["position_distribution"], dict):
                pos_dist = row["position_distribution"]
                positions = sorted(pos_dist.keys())
                probs = [pos_dist[p] for p in positions]
            else:
                positions = list(range(1, 21))
                probs = [0.05] * 20
            
            fig_pos.add_trace(go.Bar(
                x=positions, y=probs,
                name=name,
                marker_color=colors[i % len(colors)],
                opacity=0.8,
            ))
        
        apply_layout(fig_pos, "Probability of Each Finishing Position")
        fig_pos.update_xaxes(title="Position", dtick=1)
        fig_pos.update_yaxes(title="Probability", tickformat=".0%")
        fig_pos.update_layout(barmode="group")
        st.plotly_chart(fig_pos, use_container_width=True)

        # Race time distribution
        st.markdown("#### Race Time Distribution")
        fig_time = go.Figure()
        for i, name in enumerate(strategies.keys()):
            single_result = mc.run(strategies[name], tire_model, base_lap, n_simulations=n_sims, show_progress=False)
            fig_time.add_trace(go.Histogram(
                x=single_result["total_times"],
                name=name,
                marker_color=colors[i % len(colors)],
                opacity=0.6,
                nbinsx=30,
            ))
        
        apply_layout(fig_time, "Distribution of Total Race Times")
        fig_time.update_xaxes(title="Total Time (seconds)")
        fig_time.update_yaxes(title="Count")
        fig_time.update_layout(barmode="overlay")
        st.plotly_chart(fig_time, use_container_width=True)

# ─── Tab 4: RL Agent ────────────────────────────────

with tab4:
    st.markdown("### 🤖 Reinforcement Learning Agent")
    
    col1, col2 = st.columns(2)
    with col1:
        rl_episodes = st.slider("Training Episodes", 500, 10000, 2000, 500)
    with col2:
        rl_eval = st.slider("Eval Interval", 50, 500, 100, 50)

    if st.button("🧠 Train RL Agent", type="primary"):
        config = load_config()
        config["rl_agent"]["num_episodes"] = rl_episodes
        config["rl_agent"]["eval_interval"] = rl_eval
        
        # Get tire model if available
        tire_model = None
        if data_loaded:
            try:
                model_data = preprocess_data(laps)
                evaluator, _ = train_tire_models(model_data)
                tire_model = evaluator.get_best_model()
            except Exception:
                pass
        
        trainer = RLTrainer(config=config, tire_model=tire_model)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Training
        with st.spinner("Training RL Agent... This may take a few minutes."):
            results = trainer.train(num_episodes=rl_episodes)
        
        progress_bar.progress(100)
        status_text.success("Training complete!")
        
        # Results metrics
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("RL Avg Position", f"P{results['final_eval_position']:.1f}")
        with col_b:
            st.metric("Rule-Based Position", f"P{results['final_rb_position']:.1f}")
        with col_c:
            winner = "RL Agent ✓" if results["rl_wins"] else "Rule-Based"
            st.metric("Winner", winner)
        with col_d:
            st.metric("Episodes Trained", results["total_episodes"])
        
        # Training reward curve
        training_data = trainer.get_training_data()
        
        fig_reward = go.Figure()
        fig_reward.add_trace(go.Scatter(
            x=training_data["episode"],
            y=training_data["reward"],
            mode="lines",
            name="Episode Reward",
            line=dict(color="rgba(225, 6, 0, 0.3)", width=1),
        ))
        if "reward_smooth" in training_data.columns:
            fig_reward.add_trace(go.Scatter(
                x=training_data["episode"],
                y=training_data["reward_smooth"],
                mode="lines",
                name="Moving Average (100)",
                line=dict(color="#E10600", width=3),
            ))
        apply_layout(fig_reward, "Training Reward Over Episodes")
        fig_reward.update_xaxes(title="Episode")
        fig_reward.update_yaxes(title="Total Reward")
        st.plotly_chart(fig_reward, use_container_width=True)
        
        # RL vs Rule-Based comparison
        comp_data = trainer.get_comparison_data()
        if len(comp_data) > 0:
            fig_comp = make_subplots(rows=1, cols=2, subplot_titles=["Average Reward", "Average Position"])
            
            fig_comp.add_trace(go.Scatter(
                x=comp_data["episode"], y=comp_data["rl_reward"],
                name="RL Agent", line=dict(color="#E10600", width=2),
            ), row=1, col=1)
            fig_comp.add_trace(go.Scatter(
                x=comp_data["episode"], y=comp_data["rb_reward"],
                name="Rule-Based", line=dict(color="#FFC300", width=2, dash="dash"),
            ), row=1, col=1)
            
            fig_comp.add_trace(go.Scatter(
                x=comp_data["episode"], y=comp_data["rl_position"],
                name="RL Agent", line=dict(color="#E10600", width=2),
                showlegend=False,
            ), row=1, col=2)
            fig_comp.add_trace(go.Scatter(
                x=comp_data["episode"], y=comp_data["rb_position"],
                name="Rule-Based", line=dict(color="#FFC300", width=2, dash="dash"),
                showlegend=False,
            ), row=1, col=2)
            
            apply_layout(fig_comp, "RL Agent vs Rule-Based Strategy")
            fig_comp.update_yaxes(title="Reward", row=1, col=1)
            fig_comp.update_yaxes(title="Position", autorange="reversed", row=1, col=2)
            fig_comp.update_xaxes(title="Episode")
            fig_comp.update_layout(height=450)
            st.plotly_chart(fig_comp, use_container_width=True)
        
        # Epsilon decay
        fig_eps = go.Figure(go.Scatter(
            x=training_data["episode"],
            y=training_data["epsilon"],
            mode="lines",
            line=dict(color="#00AEEF", width=2),
            fill="tozeroy",
            fillcolor="rgba(0, 174, 239, 0.1)",
        ))
        apply_layout(fig_eps, "Exploration Rate (Epsilon) Decay")
        fig_eps.update_xaxes(title="Episode")
        fig_eps.update_yaxes(title="Epsilon")
        st.plotly_chart(fig_eps, use_container_width=True)
    
    else:
        st.markdown("""
        <div class="info-box">
            <p>
                <strong>Deep Q-Network (DQN)</strong> — The RL agent learns optimal pit stop 
                strategy by playing thousands of simulated races. It uses a dueling architecture 
                with double Q-learning for stable training.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        **Agent Architecture:**
        - **State**: Race progress, tire age, position, gaps, compound (8 dims)
        - **Actions**: Stay out, Pit→Soft, Pit→Medium, Pit→Hard 
        - **Reward**: Minimize lap time + position gains + end-of-race bonus
        - **Network**: Dueling DQN (128→128→64) with Double Q-Learning
        """)

# ─── Tab 5: Live Strategy ───────────────────────────

with tab5:
    st.markdown("### ⚡ Live Race Strategy Simulation")
    
    col1, col2 = st.columns(2)
    with col1:
        start_compound = st.selectbox("Starting Compound", ["MEDIUM", "SOFT", "HARD"], index=0)
    with col2:
        live_laps = st.number_input(
            "Race Distance (laps)", 
            min_value=10, max_value=78, 
            value=race_info.get("total_laps", 57) if data_loaded else 57,
        )

    if st.button("🏁 Simulate Live Race", type="primary"):
        config = load_config()
        config["simulator"]["num_laps"] = int(live_laps)
        
        tire_model = None
        if data_loaded:
            try:
                model_data = preprocess_data(laps)
                evaluator, _ = train_tire_models(model_data)
                tire_model = evaluator.get_best_model()
            except Exception:
                pass
        
        engine = RealtimeStrategyEngine(config=config, tire_model=tire_model)
        
        # Try to load trained agent
        try:
            engine.agent.load()
        except Exception:
            pass
        
        with st.spinner("Simulating live race..."):
            race_log = engine.simulate_live_race(total_laps=int(live_laps), start_compound=start_compound)
        
        if len(race_log) > 0:
            # Pit stop decisions
            pit_rows = race_log[race_log["action"] > 0]
            
            if len(pit_rows) > 0:
                st.markdown("#### 🔴 Pit Stop Decisions")
                for _, row in pit_rows.iterrows():
                    css_class = "pit"
                    st.markdown(f"""
                    <div class="strategy-box {css_class}">
                        LAP {int(row['lap'])} — {row['action_name']} (Confidence: {row['confidence']:.0%})
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(f"""
                    <div class="info-box">
                        <p>💡 {row['explanation']}</p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="strategy-box stay">
                    NO PIT STOPS RECOMMENDED — STAYED OUT ENTIRE RACE
                </div>
                """, unsafe_allow_html=True)
            
            # Position trace
            st.markdown("#### 📈 Position Throughout Race")
            fig_position = go.Figure()
            fig_position.add_trace(go.Scatter(
                x=race_log["lap"],
                y=race_log["position"],
                mode="lines+markers",
                line=dict(color="#E10600", width=3),
                marker=dict(size=4),
                name="Position",
            ))
            
            # Mark pit stops
            if len(pit_rows) > 0:
                fig_position.add_trace(go.Scatter(
                    x=pit_rows["lap"],
                    y=pit_rows["position"],
                    mode="markers",
                    marker=dict(size=15, color="#FFC300", symbol="triangle-down", line=dict(width=2, color="black")),
                    name="Pit Stop",
                ))
            
            apply_layout(fig_position, "Race Position")
            fig_position.update_yaxes(title="Position", autorange="reversed", dtick=1)
            fig_position.update_xaxes(title="Lap")
            st.plotly_chart(fig_position, use_container_width=True)
            
            # Q-value heatmap
            st.markdown("#### 🧠 AI Action Scores by Lap")
            q_data = race_log["q_values"].apply(pd.Series)
            q_data.columns = ["Stay Out", "Pit→Soft", "Pit→Medium", "Pit→Hard"]
            q_data.index = race_log["lap"]
            
            fig_heat = go.Figure(go.Heatmap(
                z=q_data.T.values,
                x=q_data.index,
                y=q_data.columns,
                colorscale=[
                    [0, "#0D0D14"],
                    [0.25, "#1a1a4d"],
                    [0.5, "#4d1a4d"],
                    [0.75, "#E10600"],
                    [1.0, "#FFC300"],
                ],
                hovertemplate="Lap %{x}<br>%{y}: %{z:.2f}<extra></extra>",
            ))
            apply_layout(fig_heat, "Q-Values (Action Preference) Over Race")
            fig_heat.update_xaxes(title="Lap")
            fig_heat.update_layout(height=350)
            st.plotly_chart(fig_heat, use_container_width=True)
            
            # Confidence over time
            st.markdown("#### 📊 Decision Confidence")
            fig_conf = go.Figure(go.Scatter(
                x=race_log["lap"],
                y=race_log["confidence"],
                mode="lines",
                fill="tozeroy",
                line=dict(color="#39B54A", width=2),
                fillcolor="rgba(57, 181, 74, 0.15)",
            ))
            apply_layout(fig_conf, "Strategy Confidence Over Race")
            fig_conf.update_xaxes(title="Lap")
            fig_conf.update_yaxes(title="Confidence", tickformat=".0%", range=[0, 1])
            st.plotly_chart(fig_conf, use_container_width=True)
        
        else:
            st.warning("No race data generated.")
    
    else:
        st.markdown("""
        <div class="info-box">
            <p>
                <strong>Live Strategy Mode</strong> — Simulates a real race lap-by-lap.
                At each lap, the AI agent evaluates the race state and recommends
                whether to pit and which compound to use. Each decision includes 
                a human-readable explanation.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════════

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <strong>F1 Strategy Engine v2.0</strong> — Next-Gen AI Race Strategy<br>
    FastF1 • XGBoost • PyTorch DQN • Monte Carlo • Streamlit<br>
    <small>Data provided by the official F1 timing system via FastF1</small>
</div>
""", unsafe_allow_html=True)
