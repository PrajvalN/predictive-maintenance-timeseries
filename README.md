# Predictive Maintenance Time Series Analysis

A portfolio-grade predictive maintenance analytics project built using NASA’s C-MAPSS turbofan engine degradation simulation dataset.

This project demonstrates how time-series sensor data can be transformed into actionable reliability insights and Remaining Useful Life (RUL) predictions to support proactive maintenance planning in industrial and operational environments.

---

## Project Objective

The objective of this project is to estimate **Remaining Useful Life (RUL)** of aircraft engines using historical multivariate sensor readings.

By building a predictive baseline and reliability-oriented visualizations, this workflow shows how analytics teams can:

- anticipate equipment failures
- prioritize maintenance schedules
- reduce unplanned downtime
- improve operational efficiency and asset utilization

---

## Why Predictive Maintenance Matters

In manufacturing, aviation, and energy operations, unexpected equipment failure can result in:

- costly downtime
- safety risks
- supply chain disruption
- inefficient resource allocation

Predictive maintenance enables organizations to transition from **reactive repairs to data-driven proactive maintenance strategies.**

This project simulates that real-world analytics workflow using publicly available industrial degradation data.

---

## Dataset

This project uses the NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) turbofan engine degradation dataset.

The dataset is publicly available from the NASA Prognostics Center of Excellence and NASA Open Data Portal:

- https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

Reference:
Saxena, A. & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. NASA Ames Prognostics Data Repository.

Note: Raw dataset files are intentionally excluded from version control to keep the repository lightweight.

Recommended subset for this repository:

### FD001 Dataset Characteristics

- 100 training engine trajectories  
- 100 test engine trajectories  
- single operating condition  
- single fault mode  
- gradual degradation pattern  

This makes FD001 ideal for building an interpretable baseline predictive maintenance model.

---

### Required Files

Place the following files inside the `data/` directory:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

These files are intentionally excluded from version control.

---

## Repository Structure

predictive-maintenance-timeseries/
│
├── data/
│   └── .gitkeep
├── images/
├── src/
│   └── run_analysis.py
├── requirements.txt
├── .gitignore
└── README.md

---

## Analytical Workflow

The analysis script performs the following steps:

1. Data Loading and Preparation  
2. Exploratory Analysis  
3. Time-Series Feature Engineering  
4. Predictive Modeling  
5. Model Evaluation  
6. Reliability-Oriented Visualization  

---

## Skills Demonstrated

- Predictive Maintenance Analytics  
- Time Series Feature Engineering  
- Reliability Analytics Concepts  
- Python Data Analysis (pandas / numpy)  
- Machine Learning with scikit-learn  
- Data Visualization (matplotlib / plotly)  
- Industrial Analytics Storytelling  
- Operational Decision Support Modeling  

---

## Results

The baseline Random Forest model achieved:

- RMSE: 42.38  
- MAE: 32.11  
- R²: 0.48  

---

## Sample Visualizations

### Sensor Degradation Trend
![Sensor Trend](images/sensor_trend.png)

### Predicted vs Actual Remaining Useful Life
![Predicted vs Actual RUL](images/predicted_vs_actual_rul.png)

### Reliability-Style Survival Curve
![Survival Curve](images/survival_curve.png)

---

## Business and Operational Insights

- Engines exhibit measurable sensor degradation trends prior to failure events.  
- Remaining Useful Life predictions can enable proactive maintenance scheduling.  
- Reliability-style visualization supports fleet-level failure risk estimation.  
- Predictive analytics workflows can help reduce unexpected downtime and improve asset planning decisions.  

---

## Ideas for Future Enhancements

- Apply Weibull reliability modeling for failure-time estimation  
- Compare baseline Random Forest with Gradient Boosting or XGBoost  
- Extend analysis to FD002–FD004 datasets  
- Build an interactive Plotly or Streamlit maintenance dashboard  

---

## How to Run

python3 -m venv .venv  
source .venv/bin/activate  
pip install -r requirements.txt  
python src/run_analysis.py  