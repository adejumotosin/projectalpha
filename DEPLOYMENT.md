# Deployment Guide: Streamlit Cloud

Follow these steps to host the Early Warning System on Streamlit Cloud.

## 1. Repository Preparation
Ensure your repository contains the following files at the root:
- `requirements.txt`
- `dashboard/app.py`
- `config.py`
- All necessary data and model directories.

## 2. Connect to Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/).
2. Connect your GitHub account.
3. Select this repository and the `main` branch.
4. Set the main file path to `dashboard/app.py`.

## 3. Configure Secrets
The pipeline requires API keys for "Real" mode. In the Streamlit Cloud dashboard, go to **Settings > Secrets** and add your variables:

```toml
ACLED_EMAIL = "your-email@example.com"
# Provide EITHER Key OR Password
ACLED_KEY = "your-acled-key-if-found"
ACLED_PASSWORD = "your-acled-password-if-key-not-found"
OPENWEATHER_API_KEY = "your-key"
```

The `config.py` will automatically pick these up from the cloud environment.

## 4. Initialization
The first time you run in the cloud, the dashboard will look for results in `output/results/`.
> [!NOTE]
> Since GitHub typically ignores outputs, the cloud app will initially show a "No data found" warning.
> You can trigger the pipeline in a separate script or pre-commit the synthetic results to ensure the dashboard has data to display immediately.

## 5. Persistence
Streamlit Cloud has an ephemeral filesystem. For persistent data across reboots, consider connecting a Google Sheet or Snowflake database as a data source.
