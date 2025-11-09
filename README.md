# 🧠 Ad Click Prediction System

An end-to-end **Machine Learning web application** that predicts the likelihood of a user clicking on an advertisement based on demographic and behavioral data.  
Built using **FastAPI**, **XGBoost**, **PostgreSQl**, and **Docker**, and deployed on **Render Cloud**.

---

## 🚀 Features

- 🔍 **Machine Learning Model** — Predicts ad click probability using an optimized XGBoost classifier.  
- ⚡ **FastAPI Backend** — High-performance REST API with Swagger UI for live testing.  
- 💾 **Postgres Integration** — Stores user inputs and predictions in a relational database.  
- 🖥️ **Interactive Frontend** — Simple HTML/JavaScript interface for real-time predictions.  
- 🐳 **Dockerized Application** — Fully containerized for easy deployment and portability.  
- ☁️ **Deployed on Render** — Public API endpoint accessible via the cloud.

---

## 🧩 Tech Stack

**Frontend:** HTML, CSS, JavaScript  
**Backend:** FastAPI, SQLAlchemy, Uvicorn  
**Database:** PostgreSQl  
**Machine Learning:** XGBoost, Pandas, NumPy, Scikit-learn  
**Deployment:** Docker, Render Cloud

---

## 📁 Project Structure
```Ad_Click_Prediction_Project/
│
├── backend/
│   ├── main.py                # FastAPI app (routes, prediction, database logic)
│   ├── models.py              # SQLAlchemy models
│   ├── schemas.py             # Pydantic schemas
│   ├── database.py            # Database connection
│   ├── model/
│   │   └── xgb_best_model.joblib   # Trained XGBoost model
│   └── requirements.txt       # Python dependencies
│
├── frontend/
│   └── index.html             # Frontend interface for predictions
│
├── Dockerfile                 # Container setup
├── .env                       # Environment variables (DB credentials, etc.)
└── README.md
```
---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/Ad_Click_Prediction_Project.git
cd Ad_Click_Prediction_Project
```
### 2️⃣ Create a Virtual Environment
```
python -m venv venv
venv\Scripts\activate   # For Windows
# or
source venv/bin/activate  # For Linux/Mac
```
### 3️⃣ Install Dependencies
```
pip install -r backend/requirements.txt
```
### 4️⃣ Run the Backend (FastAPI)
```
cd backend
uvicorn main:app --reload
```

## 🐳 Run with Docker
### Build Image
```
docker build -t ad-click-prediction .
```
### Run Container
```
docker run -d -p 8000:8000 ad-click-prediction
```
## 🧠 Example API Usage (Swagger)
### Endpoint: /predict

### Method: POST
### Request Body:
```
{
  "user_features": {
    "age": 29,
    "gender": "Male",
    "device_type": "Mobile",
    "ad_position": "Top",
    "browsing_history": "Shopping",
    "time_of_day": "Evening"
  }
}
```

⭐ If you like this project, give it a star on GitHub — it really helps!

