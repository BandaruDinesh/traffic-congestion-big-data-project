# Real-Time Traffic Congestion Prediction Using Big Data Analytics

## Project Overview

This project implements an end-to-end big data pipeline using Apache Spark and Databricks to analyze traffic congestion patterns using NYC Taxi trip data. The system follows a Lakehouse architecture with Bronze, Silver, and Gold layers and includes machine learning for trip duration prediction.

The project demonstrates data ingestion, transformation, analytics, visualization, and predictive modeling using scalable big data technologies.

---

## Technologies Used

- Apache Spark
- Databricks
- PySpark
- Spark SQL
- Delta Lake
- Machine Learning (Random Forest Regression)
- Python

---

## Dataset

- NYC Yellow Taxi Trip Dataset
- File Format: Parquet
- Source: NYC Taxi & Limousine Commission

Dataset Features:
- Pickup and drop-off timestamps
- Pickup and drop-off locations
- Trip distance
- Fare amount
- Passenger count

---

## Lakehouse Architecture

The pipeline follows a layered architecture:

### Bronze Layer
- Stores raw taxi trip data
- Data preserved in Delta format

### Silver Layer
- Cleans missing and invalid values
- Performs feature engineering
- Creates pickup hour, pickup day, and trip duration

### Gold Layer
- Aggregates analytics-ready data
- Generates traffic insights and trends

---

## Project Workflow

NYC Taxi Dataset  
       ↓  
Databricks Unity Catalog Volume  
       ↓  
Bronze Layer (Raw Delta Data)  
       ↓  
Silver Layer (Cleaned & Feature Engineered Data)  
       ↓  
Gold Layer (Aggregated Analytics Data)  
       ↓  
Spark SQL Queries & Visualizations  
       ↓  
Machine Learning Prediction Model  

---

## Spark SQL Analytics

The project includes SQL-based analytics such as:
- Busiest pickup hours
- High congestion locations
- Trip duration trends
- Distance vs duration analysis

---

## Machine Learning Model

A Random Forest Regression model is used to predict trip duration.

### Features Used
- Pickup hour
- Pickup day
- Pickup location
- Drop-off location
- Trip distance

### Evaluation Metrics
- RMSE: 6.705
- MAE: 4.244

---

## Key Insights

- The busiest pickup hour was 18 with 206,136 trips.
- Pickup location ID 44 showed the highest average trip duration.
- Traffic congestion varies significantly across different times of day.
- Trip distance alone does not fully explain trip duration.

---

## Repository Structure

```text
Traffic_Congestion_Big_Data_Project/
│
├── notebook/
├── report/
├── screenshots/
├── dataset/
└── README.md
