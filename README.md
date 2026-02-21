# Early Warning System for Civil Unrest

🚨 **Predictive monitoring system for regional social instability.**

This project combines Gradient Boosting, Structural VAR modeling, and Causal Discovery to identify drivers of social unrest. It is designed to be a full-stack analytical prototype, integrating real-world data from ACLED, the World Bank, and Yahoo Finance.

## Features
- **Regional Heatmaps**: Track risk scores across 8 target countries.
- **Causal Discovery**: Understand the root causes of unrest (e.g., fuel price shocks).
- **Sentiment Monitoring**: Daily tracking of social media stress levels.
- **Forecasting**: 7-day forward risk projections using Structural VAR.
- **Hybrid Data Engine**: Seamless switching between Real-world and Synthetic data modes.

## Tech Stack
- **Dashboard**: Streamlit, Plotly
- **Modeling**: Scikit-Learn (HistGB), Statsmodels (VAR), LiNGAM
- **Data Ingestion**: ACLED API, World Bank API (wbgapi), Yahoo Finance (yfinance)
- **Hardening**: Hybrid data alignment, automated data frequency synchronization.

## Quick Start
1. **Clone the repo**:
   ```bash
   git clone <your-repo-url>
   cd projectalpha
   ```
2. **Setup environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Run the pipeline**:
   ```bash
   # Synthetic mode (Default fallback)
   python main.py --mode synthetic
   
   # Real-world mode (Requires .env keys)
   python main.py --mode real
   ```
4. **Launch Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

## Documentation
- See [DEPLOYMENT.md](./DEPLOYMENT.md) for hosting on Streamlit Cloud.
- See individual modules in `models/` and `engine/` for analytical details.
