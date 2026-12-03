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
4. **Model Training:** Train a Random Forest classification model.
5. **Threshold Tuning:** Adjust the classification threshold to improve failure detection.
6. **Model Evaluation:** Evaluate the model using accuracy, precision, recall, F1-score, and confusion matrix.
7. **Dashboard Development:** Use Streamlit to provide an interactive prediction interface.

## 7. Machine Learning Algorithm

### Random Forest Classifier

Random Forest is a supervised machine learning algorithm that combines multiple decision trees to make predictions.

Each decision tree produces a prediction, and the Random Forest combines their results to make the final classification.

**Why Random Forest?**

- Handles different types of input features.
- Can model complex relationships.
- Provides feature importance information.
- Works well for classification problems.

### Threshold Optimization

The classification threshold was adjusted to improve the detection of machine failures.

The selected threshold is **0.30**.

A lower threshold helps identify more potential failures, although it can also increase false alarms.

## 8. Model Performance

The final model was evaluated on a separate test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 94.8% |
| Precision | 38.6% |
| Recall | 89.7% |
| F1-Score | 54.0% |

### Confusion Matrix

```text
                 Predicted
                 Normal  Failure

Actual Normal     1835      97
Actual Failure       7      61
```

### Result Interpretation

- 61 actual machine failures were correctly detected.
- 7 actual failures were missed.
- 97 normal machines were incorrectly flagged as potential failures.
- 1835 normal machines were correctly identified.

The model achieves **89.7% recall**, meaning it detects most of the actual machine failures in the test dataset.

However, its precision is lower because some normal machines are incorrectly identified as potential failures.

## 9. Project Folder Structure

```text
Predictive-Maintenance-Project/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   │   ├── ai4i2020.csv
│   │   └── ai4i_dataset.zip
│   │
│   └── processed/
│       └── ai4i_processed.csv
│
├── models/
│   ├── final_model.pkl
│   ├── improved_random_forest.pkl
│   └── random_forest_model.pkl
│
├── reports/
│   └── feature_importance.png
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_final.py
│   ├── improved_model.py
│   ├── feature_importance.py
│   └── tune_threshold.py
│
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/turubillinavya/Predictive-Maintenance-Project.git
```

### Step 2: Open the Project Folder

```bash
cd Predictive-Maintenance-Project
```

### Step 3: Create a Virtual Environment

```bash
python3 -m venv .venv
```

### Step 4: Activate the Virtual Environment

```bash
source .venv/bin/activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the Dashboard

```bash
streamlit run app/dashboard.py
```

The Streamlit dashboard will open in your browser.

## 11. Future Enhancements

- Integrate real-time machine sensor data.
- Explore additional machine learning algorithms.
- Reduce false positive predictions.
- Add maintenance alerts and notifications.
- Deploy the dashboard on a cloud platform.

## 12. Conclusion

This project demonstrates how machine learning can support predictive maintenance in industrial environments.

By analyzing machine operating conditions, the system identifies potential failures and helps maintenance teams take preventive action.

The project aims to reduce unexpected breakdowns, improve equipment reliability, and support better maintenance planning.

---

## Author

**Navya Turubilli**

GitHub: https://github.com/turubillinavya

**Project:** AI-Based Predictive Maintenance System
