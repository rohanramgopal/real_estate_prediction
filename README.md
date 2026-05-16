# 🏡 Real Estate Price Prediction and Market Analysis System

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black?style=for-the-badge&logo=flask)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-success?style=for-the-badge)
![Bootstrap](https://img.shields.io/badge/Bootstrap-5-purple?style=for-the-badge&logo=bootstrap)
![MySQL](https://img.shields.io/badge/MySQL-Database-blue?style=for-the-badge&logo=mysql)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

# 📌 Overview

The **Real Estate Price Prediction and Market Analysis System** is a full-stack Machine Learning web application designed to estimate property prices in Bengaluru using historical housing market data.

The platform combines:

- 📊 Machine Learning based valuation
- 📈 Market trend analysis
- 🔐 Secure user authentication
- 🏘️ Property analytics dashboard
- 📉 Visual insights and comparisons
- 🧠 Intelligent prediction engine

This system helps users, buyers, investors, and real estate analysts evaluate property values more accurately using AI-driven predictions.

---

# ✨ Features

## 🔐 Secure Authentication
- User Registration
- Login & Logout
- Session Management
- Protected Dashboard Access

---

## 🧠 ML Price Prediction
Predict house prices using:
- 📍 Location
- 📐 Square Feet Area
- 🛏️ BHK
- 🚿 Bathrooms
- 🌇 Balconies

The system uses trained ML models to estimate realistic market prices.

---

## 📊 Market Analysis Dashboard
Interactive visual analytics including:
- Price trends by location
- Average area-wise property cost
- BHK distribution charts
- Top premium locations
- Property comparison insights

---

## 🕓 Prediction History
- Stores previous user predictions
- View past evaluated properties
- Track market estimates over time

---

## 🎨 Modern Professional UI
- Responsive Design
- Bootstrap 5 Layout
- Glassmorphism UI Effects
- Mobile Friendly Dashboard
- Smooth Animations

---

# 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Frontend | HTML5, CSS3, JavaScript, Bootstrap 5 |
| Backend | Python Flask |
| Machine Learning | Scikit-learn, XGBoost, Pandas, NumPy |
| Database | MySQL |
| Visualization | Matplotlib, Seaborn |
| Model Storage | Pickle |
| Templates | Jinja2 |

---

# 🧠 Machine Learning Workflow

The ML pipeline performs:

- Data Cleaning
- Missing Value Handling
- Feature Engineering
- Categorical Encoding
- Outlier Removal
- Model Training
- Evaluation & Prediction

### Algorithms Used
- Linear Regression
- Random Forest Regression
- XGBoost Regression

The best-performing model is saved and used for live predictions.

---

# 🏗️ Architecture Diagram

```mermaid
flowchart TD

A[👤 User Browser] --> B[🌐 Frontend UI]

subgraph Frontend
    B1[🏠 Home Page]
    B2[🔐 Login/Register]
    B3[📊 Dashboard]
    B4[🏡 Prediction Form]
    B5[📈 Analytics Charts]
end

B --> B1
B --> B2
B --> B3
B --> B4
B --> B5

B -->|HTTP Requests| C[⚙️ Flask Backend]

subgraph Backend
    C1[Authentication Module]
    C2[Prediction Engine]
    C3[Analytics Module]
    C4[History Management]
end

C --> C1
C --> C2
C --> C3
C --> C4

subgraph MachineLearning
    M1[Dataset Processing]
    M2[Feature Engineering]
    M3[Model Training]
    M4[Price Prediction]
end

C2 --> M4
M1 --> M2
M2 --> M3
M3 --> M4

subgraph Database
    D1[(MySQL Database)]
end

C1 --> D1
C4 --> D1

subgraph Files
    F1[model.pkl]
    F2[columns.json]
    F3[Dataset CSV]
end

M3 --> F1
M3 --> F2
M1 --> F3
```

---

# 📂 Project Structure

```bash
real_estate_prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── database.sql
├── README.md
│
├── dataset/
│   └── Bengaluru_House_Data.csv
│
├── model/
│   ├── model.pkl
│   └── columns.json
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   └── prediction.html
│
└── instance/
```

---

# ⚙️ Setup Instructions

# 1️⃣ Clone Repository

```bash
git clone git@github.com:rohanramgopal/real_estate_prediction.git

cd real_estate_prediction
```

---

# 2️⃣ Create Virtual Environment

## Mac/Linux

```bash
python3 -m venv venv

source venv/bin/activate
```

## Windows

```bash
python -m venv venv

venv\Scripts\activate
```

---

# 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 4️⃣ Database Setup

1. Open MySQL / phpMyAdmin
2. Create database:

```sql
CREATE DATABASE real_estate_db;
```

3. Import:

```bash
database.sql
```

---

# 5️⃣ Train Machine Learning Model

```bash
python train_model.py
```

Generated files:
- `model/model.pkl`
- `model/columns.json`

---

# 6️⃣ Run Application

```bash
python app.py
```

Open browser:

```text
http://127.0.0.1:5000
```

---

# 📈 Visualization Features

The dashboard includes:
- 📊 Price Distribution Graphs
- 📍 Location-wise Trends
- 🏘️ BHK Comparison Charts
- 📉 Average Market Rates
- 📌 Premium Area Analysis

---

# 🔒 Security Features

- Password Hashing
- Session Authentication
- Secure Login System
- Protected User Routes
- Input Validation

---

# 🚀 Future Enhancements

- 🔥 AI Chatbot for Property Consultation
- 🗺️ Google Maps Integration
- 📱 Mobile App Version
- ☁️ Cloud Deployment
- 📊 Advanced Deep Learning Models
- 🏘️ Rental Price Prediction
- 📍 Live Market Data APIs
- 🤖 Recommendation Engine

---

# 💡 Real World Applications

- Property Valuation
- Real Estate Investment Analysis
- Builder Market Research
- Housing Market Forecasting
- Buyer/Seller Decision Support
- Smart Property Comparison

---

# 🧪 Sample Prediction Inputs

| Feature | Example |
|---|---|
| Location | Whitefield |
| Sqft | 1200 |
| BHK | 3 |
| Bathrooms | 2 |
| Balconies | 1 |

---

# 👨‍💻 Author

## Rohan Ramgopal

Software Developer | AI/ML Enthusiast | Data Engineering & Full Stack Development

- Python Developer
- ML Engineer
- Flask Backend Developer
- Data Analytics Enthusiast

---

# ⭐ Support

If you found this project useful:

⭐ Star the repository  
🍴 Fork the project  
📢 Share with others  

---

# 📜 License

This project is licensed under the MIT License.
