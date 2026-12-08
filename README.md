# Local Air Quality (AQI) Machine Learning Forecaster

An applied machine learning project using Python and `scikit-learn` to forecast next-day Air Quality Index (AQI) levels using daily meteorological and traffic indicators.

## 1. Problem Statement
Sudden spikes in particulate matter and Air Quality Index (AQI) affect student outdoor athletics and asthma management. Simple persistence forecasts (assuming tomorrow's air quality will equal today's) often fail when wind speed or temperature shifts overnight. This project tests whether an ensemble **Random Forest Regressor** can outperform a persistence baseline.

## 2. Methodology & Tech Stack
* **Language & Libraries:** Python, `pandas`, `numpy`, `scikit-learn`, `matplotlib`
* **Input Features:** Daily Temperature (°F), Wind Speed (MPH), Relative Humidity (%), Commuter Traffic Index, Current-Day AQI, and 1-Day Lagged AQI.
* **Validation Split:** Chronological 80/20 train-test split to prevent data leakage from future dates.

## 3. Results & Visual Analysis
![Model Results and Feature Importance](results_chart.png)

| Metric | Naive Baseline (Tomorrow = Today) | Random Forest ML Model |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | ~8.62 AQI points | **~5.94 AQI points** |
| **Relative Error Reduction** | — | **~31.1% Lower Error** |

*(Note: Exact metrics above reflect the default random seed (`42`) in the script; update these numbers if you plug in a custom local CSV).*

## 4. Key Takeaways & Limitations
* **What the Model Learned:** Feature importance rankings showed that wind speed and current-day AQI were the strongest predictors of next-day air stagnation.
* **Failure Modes:** The tree-based model under-predicted sudden, extreme spikes caused by external shocks not present in daily weather inputs (such as regional wildfire smoke plumes). Adding upstream satellite smoke data is the logical next step.
