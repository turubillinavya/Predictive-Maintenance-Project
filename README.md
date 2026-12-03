# AI-Based Predictive Maintenance System

## 1. Project Overview

The **AI-Based Predictive Maintenance System** uses Machine Learning to predict potential machine failures before they occur.

Traditional maintenance often depends on fixed schedules or repairs after a machine breaks down. This project uses machine sensor data to identify patterns that indicate possible failures.

The system uses a Random Forest classification model to predict machine failure based on operating conditions such as air temperature, process temperature, rotational speed, torque, and tool wear.

## 2. Problem Statement

Unexpected machine failures can cause:
- Production delays.
- Increased maintenance costs.
- Equipment damage.
- Reduced productivity.

The main goal of this project is to develop a machine learning system that can identify machines at risk of failure and help industries take preventive action.

## 3. Objectives

- Analyze machine operating data.
- Preprocess and clean the dataset.
- Identify important features affecting machine failure.
- Train a Random Forest classification model.
- Improve failure detection by tuning the prediction threshold.
- Develop an interactive dashboard to display predictions.

## 4. Dataset Description

This project uses the **AI4I 2020 Predictive Maintenance Dataset**.

The dataset contains machine operating information, including:

| Feature | Description |
|---|---|
| Air temperature | Temperature of surrounding air |
| Process temperature | Machine process temperature |
| Rotational speed | Machine speed in RPM |
| Torque | Rotational force |
| Tool wear | Usage time of the tool |
| Machine failure | Indicates whether machine failure occurred |

The machine type is also included as a categorical feature.

**Target variable:** `Machine failure`

- `0` – No machine failure
- `1` – Machine failure

## 5. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Plotly
- Joblib

## 6. Project Workflow

The project follows these steps:

1. **Data Collection:** Load the AI4I 2020 dataset.
2. **Data Preprocessing:** Clean the dataset and prepare the features.
3. **Feature Engineering:** Select relevant machine operating parameters and encode categorical data.
4. **Model Training:** Train
