# Fog Node Prediction System Using Explainable AI

## Project Overview

The **Fog Node Prediction System Using Explainable AI (XAI)** is a machine learning-based system designed to predict the condition of fog nodes and identify whether a node is operating normally, overloaded, or at risk of failure.

The system uses fog-node performance parameters such as CPU utilization, memory usage, bandwidth, queue length, request rate, and response latency to make predictions.

Explainable AI techniques such as **SHAP** and **LIME** are used to explain the reasons behind the predictions and identify which features have the greatest influence on the model's decision.

---

## Objectives

* Predict the current condition of a fog node.
* Identify overloaded fog nodes.
* Detect nodes that may be at risk of failure.
* Use machine learning for automated fog-node classification.
* Provide understandable explanations for model predictions.
* Provide prediction results through a backend API.
* Display prediction and explanation results through a web dashboard.

---

## System Architecture

The overall system follows the architecture:

```text
IoT Devices
     |
     v
Fog Nodes
     |
     v
Prediction & XAI Module
     |
     +---- Machine Learning Model
     |
     +---- SHAP / LIME Explanation
     |
     v
Backend API
     |
     v
Frontend Dashboard
     |
     v
Cloud
```

The prediction module analyzes fog-node metrics and determines the current operational condition of the node.

---

## Input Features

The system uses the following parameters for prediction:

1. **CPU Utilization** - Percentage of CPU resources being used.
2. **Memory Usage** - Percentage of memory being utilized.
3. **Bandwidth** - Network bandwidth available or being used.
4. **Queue Length** - Number of requests waiting to be processed.
5. **Request Rate** - Number/rate of incoming requests.
6. **Response Latency** - Time taken by the fog node to respond to requests.

---

## Prediction Classes

The system classifies fog nodes into three categories:

| Class        | Description                                                 |
| ------------ | ----------------------------------------------------------- |
| Normal       | The fog node is operating under normal conditions.          |
| Overloaded   | The fog node is experiencing high resource or request load. |
| Failure Risk | The fog node has conditions that may lead to failure.       |

---

## Machine Learning Models

The system uses machine learning models to predict the fog-node condition.

### Random Forest

Random Forest is used as one of the baseline classification models. It combines multiple decision trees to produce a more reliable prediction.

### XGBoost

XGBoost is used as an advanced gradient-boosting model for classification. It can handle complex relationships between fog-node performance parameters and node conditions.

### LSTM

An LSTM-based approach can be used for sequential fog-node metrics and time-series prediction, where previous measurements can influence future predictions.

---

## Explainable AI

The system uses Explainable AI to make the machine learning predictions easier to understand.

### SHAP

**SHAP (SHapley Additive exPlanations)** explains the contribution of each feature to a prediction.

For example, if the system predicts that a node is **Overloaded**, SHAP can show that high CPU utilization, high request rate, and high response latency contributed significantly to the prediction.

### LIME

**LIME (Local Interpretable Model-agnostic Explanations)** provides an explanation for an individual prediction by identifying the input features that have the greatest influence on that prediction.

---

## Backend

The backend is developed using **Python** and is responsible for handling machine learning predictions and communication with the frontend.

The backend performs the following tasks:

* Receives fog-node performance data.
* Processes and validates input data.
* Loads trained machine learning models.
* Performs fog-node condition prediction.
* Generates explainable AI results.
* Sends prediction results to the frontend.
* Supports dataset generation and model training.

---

## Backend Files

### dataset_generator.py

This script is responsible for generating the dataset containing fog-node performance parameters and corresponding node conditions.

### train_models.py

This script trains the machine learning models using the generated dataset and prepares the trained models for prediction.

### app.py

This is the main backend application that provides the API used by the frontend for sending input data and receiving prediction results.

### requirements.txt

This file contains the Python libraries and dependencies required to run the backend.

---

## Backend Workflow

```text
Input Fog Node Metrics
        |
        v
Data Processing
        |
        v
Trained ML Model
        |
        v
Prediction
        |
        +----------------+
        |                |
        v                v
   Node Status       XAI Analysis
        |                |
        +-------+--------+
                |
                v
          Backend API
                |
                v
        Frontend Dashboard
```

---

## API Communication

The frontend communicates with the backend using API requests.

A prediction request contains fog-node parameters such as:

```json
{
  "cpu_utilization": 75,
  "memory_usage": 68,
  "bandwidth": 45,
  "queue_length": 30,
  "request_rate": 80,
  "response_latency": 150
}
```

The backend processes these values and returns the predicted node condition along with explanation information.

Example:

```json
{
  "prediction": "Overloaded",
  "explanation": {
    "cpu_utilization": "High contribution",
    "response_latency": "High contribution"
  }
}
```

---

## Dataset Generation

The dataset is generated using the `dataset_generator.py` script.

Run:

```bash
python dataset_generator.py
```

The generated dataset contains fog-node performance metrics and their corresponding operational conditions.

---

## Model Training

The machine learning models are trained using:

```bash
python train_models.py
```

The trained models are then used by the backend to perform predictions.

---

## Running the Backend

Navigate to the backend directory:

```bash
cd D:\FogNodePrediction\backend
```

Activate the virtual environment:

```bash
..\.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the backend:

```bash
python app.py
```

---

## Project Structure

```text
FogNodePrediction/
│
├── backend/
│   ├── app.py
│   ├── dataset_generator.py
│   ├── train_models.py
│   ├── requirements.txt
│   ├── models/
│   └── ...
│
├── frontend/
│   ├── src/
│   ├── package.json
│   └── ...
│
└── README.md
```

---

## Frontend Dashboard

The frontend provides a dashboard through which users can:

* Enter fog-node parameters.
* Submit prediction requests.
* View the predicted node condition.
* View feature contributions.
* Understand why the model produced a particular prediction.
* Monitor fog-node performance.

---

## Technologies Used

### Programming Languages

* Python
* JavaScript
* HTML
* CSS

### Machine Learning

* Scikit-learn
* Random Forest
* XGBoost
* LSTM

### Explainable AI

* SHAP
* LIME

### Frontend

* React
* JavaScript
* HTML
* CSS

### Fog Computing

* iFogSim2
* YAFS

---

## Model Evaluation

The machine learning models can be evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

These metrics are used to measure the classification performance of the prediction models.

---

## Use Cases

The system can be used for:

* Fog-node monitoring.
* Load prediction.
* Overload detection.
* Failure-risk detection.
* Resource management.
* Intelligent task allocation.
* Predictive maintenance.
* Edge and fog computing environments.

---

## Advantages

* Predicts fog-node conditions automatically.
* Detects overloaded nodes.
* Identifies potential failure-risk conditions.
* Uses machine learning for intelligent prediction.
* Provides explanations using SHAP and LIME.
* Can be connected to a web-based dashboard.
* Helps administrators understand the reasons behind predictions.

---

## Future Enhancements

* Real-time fog-node monitoring.
* Integration with live IoT devices.
* Real-time alerts for overloaded or failure-risk nodes.
* Automatic task migration between fog nodes.
* Improved time-series prediction using LSTM.
* AWS/cloud deployment.
* Advanced SHAP and LIME visualizations.
* Integration with real iFogSim2/YAFS simulation data.

---

## Conclusion

The **Fog Node Prediction System Using Explainable AI** combines fog computing, machine learning, and Explainable AI to predict fog-node conditions and provide understandable reasons for each prediction.

By combining **Random Forest, XGBoost, SHAP, and LIME**, the system aims to provide both accurate predictions and transparent decision-making for fog-node monitoring and management.
