from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

scaler = joblib.load('scaler.joblib')
kmeans = joblib.load('kmeans_model.joblib')
feature_columns = joblib.load('feature_columns.joblib')
cluster_labels = joblib.load('cluster_labels.joblib')

app = FastAPI(tittle='Store Clustering API')

class StoreData(BaseModel):
    Marketing_Spend: float
    Store_Size: float
    Competitor_Price_Index: float
    
@app.get('/')
def root():
    return {'message': 'Welcome to the Store Clustering API'}

@app.post('/predict_cluster/')
def predict_cluster(data: StoreData):
    input_data = np.array([[getattr(data, col) for col in feature_columns]])
    x_scaled = scaler.transform(input_data)
    cluster_id = kmeans.predict(x_scaled)[0]
    store_category = cluster_labels.get(cluster_id, 'Unknown')
    return {
        'cluster_id': int(cluster_id), 
        'store_category': store_category
        }