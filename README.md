# Predicting Tomorrow's AQI with Multi-Model Machine Learning

This project uses recent weather, pollution, and traffic data to predict the next day's Air Quality Index (AQI) and compares three different AI models to see which is the most accurate.

---

## 1. Real World Application

When wind stops blowing and temperatures rise, car exhaust gets trapped near the ground in a process called thermal inversion (shown below). If an asthmatic student assumes that tomorrow's air will be the same as today's, they will be caught off guard when pollution spikes overnight.

![Thermal Inversion](thermal.png)

The goal of this project is to determine:
1. Whether weather patterns, traffic patterns, and multi-day pollution momentum improve predictive power over raw weather observations.

2. How three different AI models compare across weather tests while growing the training window and testing their accuracy in the long term vs. short term.

     a. Ridge Regression: Draws a linear formula from past training inputs to predict the future, while adding a penalty to prevent numbers from getting too big.
   
     b. Random Forest: Averages many decision trees on random slices of data or features for tricky, non-linear patterns.
   
     c. Gradient Boosted Decision Trees: Builds decision trees one after another, with each correcting the previous's mistake.

---

## 2. Feature Engineering Architecture
To capture temporal inertia and non-linear atmospheric interactions without leaking future data, the pipeline constructs **17 input features** across four categories:

| Feature Category | Engineered Variables | Physical / Statistical Justification |
| :--- | :--- | :--- |
| **Meteorological & Anthropogenic** | `Temp_F`, `Wind_MPH`, `Humidity_Pct`, `Pressure_hPa`, `Traffic_Index`, `Is_Weekday` | Captures primary emission sources (weekday commuter volume) and boundary-layer dispersion conditions. |
| **Autoregressive & Momentum** | `AQI_Today`, `AQI_Lag_1`, `AQI_Lag_2`, `AQI_Delta_1d` | Models multi-day particulate carryover and first-order day-over-day acceleration ($\Delta \text{AQI}$). |
| **Rolling Volatility Windows** | `AQI_Roll_Mean_3d`, `AQI_Roll_Std_3d`, `AQI_Roll_Mean_7d` | Separates short-term regime shifts (3-day mean/std) from weekly baseline accumulation (7-day mean). |
| **Interaction & Cyclical** | `Stagnation_Index`, `Temp_Humidity_Interaction`, `Season_Sin`, `Season_Cos` | Models non-linear trapping ($\frac{\text{Temp} \times \text{Traffic}}{\text{Wind} + 1}$) and maps calendar day $d \in [1, 365]$ onto the unit circle using $\sin(2\pi d/365.25)$ and $\cos(2\pi d/365.25)$. |

---

## 3. Experimental Design & Validation Protocol
Standard $k$-fold cross-validation randomly shuffles observations, introducing **look-ahead data leakage** in time-series tasks. To enforce strict chronological integrity:
* **Train / Test Partition:** Chronological 80/20 split across a 730-day dataset (first 80% for training/validation, final 20% held out as unseen future data).
* **Cross-Validation:** 5-fold expanding-window `TimeSeriesSplit` applied strictly within the training partition.
* **Evaluation Metrics:** Mean Absolute Error ($\text{MAE}$), Root Mean Squared Error ($\text{RMSE}$, which penalizes extreme outlier misses), and Coefficient of Determination ($R^2$).

---

## 4. Empirical Results & Diagnostic Dashboard

![4-Panel Diagnostic Dashboard](result_chart.png)

*(Note: Quantitative metrics below reflect the benchmark output under fixed random seed `42` for reproducibility).*

| Model Architecture | 5-Fold TimeSeries CV MAE | Out-of-Sample Test MAE | Out-of-Sample Test RMSE | Out-of-Sample $R^2$ | Error Reduction vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Persistence ($\hat{y}_{t+1} = y_t$)** | — | ~13.97 AQI | ~18.92 AQI | ~0.27 | 0.0% (Baseline) |
| **Ridge Regression (L2 Linear)** | ~9.16 AQI | ~8.77 AQI | ~13.11 AQI | ~0.65 | **~37.2% Lower MAE** |
| **Random Forest (Bagging Ensemble)** | ~7.43 AQI | ~7.13 AQI | ~12.23 AQI | ~0.70 | **~49.0% Lower MAE** |
| **Gradient Boosting (Boosted Trees)** | ~7.33 AQI | **~6.97 AQI** | **~12.01 AQI** | **~0.71** | **~50.1% Lower MAE** |

---

## 5. Error Diagnostics & Scientific Takeaways
1. **Non-Linearity Dominance:** Tree-based ensembles (Random Forest and Gradient Boosting) outperformed L2 linear regression, confirming that atmospheric particulate accumulation follows non-linear thresholds (such as wind dispersion following a logarithmic decay rather than a linear slope).
2. **Feature Importance Hierarchy (Panel C):** The engineered `Stagnation_Index`, `Wind_MPH`, and `AQI_Today` dominated split importance, proving that composite physical interaction terms provide stronger signal than isolated weather readings.
3. **Heteroscedastic Residual Tail (Panel D):** While the models achieved tight calibration between AQI 20 and 110, the calibration scatter plot reveals systematic under-prediction on extreme right-tail events ($\text{AQI} > 130$). Because sudden exogenous shocks (such as regional wildfire smoke plumes) occur independently of local temperature and traffic, future iterations require coupling local meteorology with upstream satellite aerosol optical depth (AOD) feeds.

---

## 6. Repository Structure & Reproducibility
* `air_quality_forecaster.ipynb` — Full Python training, feature engineering, and diagnostic visualization notebook.
* `result_chart.png` — 4-panel out-of-sample evaluation figure.
