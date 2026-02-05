# Unsupervised learning Model-deployment-with-FAST-API
# Store Clustering Project

![Python](https://img.shields.io/badge/Python-3.x-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## Overview

This project implements a machine learning–based store clustering system and exposes the trained model via a FastAPI REST API. The system groups stores into meaningful clusters using business-related features to support strategic decision-making.

The project includes:

* Data analysis and model training in a Jupyter Notebook
* Deployment of the trained model as a RESTful API

---

## Project Structure

```text
├── store_clustering.ipynb        # Data preprocessing, analysis, and model training
├── app.py                        # FastAPI application
├── scaler.joblib                 # Saved StandardScaler
├── kmeans_model.joblib           # Trained KMeans model
├── feature_columns.joblib        # Feature ordering reference
├── cluster_labels.joblib         # Cluster ID → label mapping
├── README.md                     # Project documentation
```

---

## Features Used for Clustering

The model uses the following numerical features:

* Marketing_Spend – Store marketing expenditure
* Store_Size – Physical size of the store
* Competitor_Price_Index – Pricing level relative to competitors

All features are scaled before clustering to ensure unbiased distance calculations.

---

## Model Training

Model development is handled in the Jupyter Notebook and includes:

* Data exploration and cleaning
* Feature selection and validation
* Feature scaling using StandardScaler
* Store segmentation using KMeans clustering
* Cluster interpretation and labeling
* Exporting trained artifacts with joblib

---

## API Usage

The FastAPI application loads the trained model and provides endpoints for inference.

### Root Endpoint

```http
GET /
```

Returns a welcome message confirming the API is active.

### Predict Cluster

```http
POST /predict_cluster/
```

#### Request Body

```json
{
  "Marketing_Spend": 50000,
  "Store_Size": 120,
  "Competitor_Price_Index": 1.1
}
```

#### Response Example

```json
{
  "cluster_id": 2,
  "store_category": "High Growth Stores"
}
```

---

## Technologies Used

* Python
* FastAPI
* Scikit-learn
* NumPy
* Pydantic
* Joblib
* Jupyter Notebook

---

## Getting Started

### Install Dependencies

```bash
pip install fastapi uvicorn scikit-learn joblib numpy
```

### Run the API Server

```bash
uvicorn app:app --reload
```

### API Documentation

```text
http://127.0.0.1:8000/docs
```

---

## Use Cases

* Store performance segmentation
* Targeted marketing strategies
* Competitive pricing analysis
* Business expansion planning

---

## Future Enhancements

* Add more business features
* Persist predictions in a database
* Dockerize the application
* Deploy to cloud platforms
* Implement model monitoring and retraining

---

## Author

Muchiri Dennis

Data Analytics and Machine Learning
