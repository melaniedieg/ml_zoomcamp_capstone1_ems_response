# Forecasting NYC EMS Response Times

ML Zoomcamp — Capstone Project 1

## Problem Description

Emergency medical service (EMS) response times vary with incident demand,
operational workload, recent system performance, and temporal conditions.
Anticipating periods of elevated response times could help inform operational
planning and resource allocation.

This project develops a machine learning model to forecast the mean response
time of high-priority EMS incidents in each NYC borough over the next hour,
using information available at the time of prediction.

This is a borough-level forecasting model rather than a prediction of
individual ambulance arrival times.

## Data

The project uses publicly available
[NYC EMS Incident Dispatch Data](https://data.cityofnewyork.us/d/76xm-jjuj)
from NYC Open Data.

- Study period: January 2023–December 2024
- Approximately 3.25 million incident records
- Five NYC boroughs
- 85,689 labeled borough-hour observations
- 32 predictor variables
- Target: mean response time in seconds for eligible incidents with
  initial severity levels 1–3

An additional day of data from December 2022 was downloaded to initialize
historical features.

## Exploratory Data Analysis and Feature Engineering

The exploratory analysis examines temporal and geographic variation in
response times, incident demand, operational workload, and recent response
performance.

The final predictors include:

- Borough, hour, day of week, and month
- Citywide and borough-level incident demand over the previous
  15, 30, and 60 minutes
- Recent high-priority incident volume
- Incidents awaiting assignment or arrival on scene
- Incident lifecycle stages over the previous six hours
- Recent average response times over the previous hour and 24 hours

Features are constructed from information available before the forecast
time to reduce temporal data leakage. Recent response-time averages are
calculated using completed arrivals rather than incident creation times.

The exploratory analysis, feature development, model comparisons, and
hyperparameter tuning are documented in `cap_1_nb.ipynb`.

## Model Development

Initial experiments investigated individual incident-level predictions.
The modeling target was subsequently aggregated to borough-hour observations
to focus on system-level operational forecasting.

The final model uses XGBoost to predict deviations from the borough's
rolling 24-hour response-time average:

**Forecast = Rolling 24-hour average + Predicted residual**

The preprocessing and estimator are stored together in a scikit-learn
pipeline, including categorical encoding and numerical imputation.

Training observations are weighted by the square root of the number
of eligible incidents in each target hour.

The model was evaluated using chronological splits rather than randomly
partitioning the time series. Model selection used validation data from
July–September 2024, and the final holdout covers October–December 2024.

September 30 was excluded from final training to leave a gap before
the holdout period.

## Model Performance

Performance on the final chronological holdout:

| Model | MAE (sec) | RMSE (sec) | R² |
|---|---:|---:|---:|
| Seasonal baseline | 68.619 | 96.268 | 0.129 |
| Rolling 24-hour baseline | 76.596 | 102.143 | 0.019 |
| Residual XGBoost | 64.418 | 90.081 | 0.237 |

The residual XGBoost model reduces mean absolute error by approximately
6.1% relative to the seasonal baseline and 15.9% relative to the rolling
24-hour baseline.

## Repository Structure

- `cap_1_nb.ipynb`: EDA, feature development and model evaluation
- `download_data.py`: Download source data
- `prepare_data.py`: Generate hourly features and targets
- `train.py`: Train and evaluate the final model
- `predict.py`: FastAPI prediction service
- `test_predict.py`: Example API client
- `sample_request.json`: Example historical forecast inputs
- `requirements.txt`: Python dependencies
- `Dockerfile`: Container configuration
- `models/ems_hourly_model.joblib`: Trained model artifact

## Reproducing the Project

Clone the repository:

```bash
git clone https://github.com/melaniedieg/ml_zoomcamp_capstone1_ems_response.git
cd ml_zoomcamp_capstone1_ems_response
```

The project was developed using Python 3.13.5.

Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the data, construct the features, and train the model:

```bash
python download_data.py
python prepare_data.py
python train.py
```

Raw data are excluded from the repository because of their size.
The download and feature preparation scripts recreate the required datasets.
The download may take considerable time, and future updates to the source
dataset may affect reproducibility.

## Local Deployment

The repository includes a trained model, so retraining is not required
to test the prediction service.

Start the FastAPI server:

```bash
python -m uvicorn predict:app --host 0.0.0.0 --port 8000
```

Interactive API documentation:

http://localhost:8000/docs

In a separate terminal, run:

```bash
python test_predict.py
```

## Docker Deployment

Build the image:

```bash
docker build -t ems-predictor .
```

Run the container:

```bash
docker run --rm -p 8000:8000 ems-predictor
```

Test the service:

```bash
python test_predict.py
```

Stop the non-containerized service before starting Docker on the same port.

## Cloud Deployment

The Dockerized FastAPI service is deployed on Render.

[Live API documentation](https://ml-zoomcamp-capstone1-ems-response.onrender.com/docs)

Health check:

https://ml-zoomcamp-capstone1-ems-response.onrender.com/health

To generate a prediction using the deployed service:

```bash
curl --max-time 120 \
  -X POST \
  -H "Content-Type: application/json" \
  --data @sample_request.json \
  https://ml-zoomcamp-capstone1-ems-response.onrender.com/predict
```

Example response:

```json
{
  "predicted_response_seconds": 437.1349785788018,
  "predicted_response_minutes": 7.285582976313363
}
```

The same prediction was reproduced locally, inside Docker, and through
the cloud deployment.

The free hosting instance may take up to a minute or longer to respond
after a period of inactivity.

## Limitations and Future Work

- The model explains a modest proportion of hourly response-time variation.
- Borough-level aggregation obscures neighborhood-level differences.
- Hours with relatively few eligible incidents have more variable targets.
- Incident lifecycle counts are workload proxies rather than direct
  measurements of ambulance availability.
- The model does not directly incorporate traffic conditions, vehicle
  locations, staffing levels, or hospital capacity.
- The prediction service requires prepared input features and is not
  connected to a live EMS data feed.

Future work could incorporate spatial accessibility, real-time traffic,
vehicle availability, and probabilistic forecasting methods.

This is an educational research project using public data, not a
production emergency dispatch or resource allocation system.

## Deployment Reproducibility

The included render.yaml defines the Docker web service configuration.
To recreate the deployment, connect this repository to Render using a
Blueprint or create a Docker web service with the equivalent settings.

The existing deployment was configured through the Render dashboard.
Inference was also verified in a fresh Python virtual environment,
with no dependency conflicts reported by pip check.
