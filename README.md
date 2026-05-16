# Real Estate Price Prediction and Market Analysis System

A full-stack Machine Learning application built for predicting house prices in Bengaluru. This project utilizes historical house data to provide accurate valuations and market insights.

## Features
- **Secure Authentication**: User registration and login system.
- **ML Price Prediction**: Predict house prices based on Location, Sqft, BHK, Bathrooms, and Balconies.
- **Market Analysis Dashboard**: Visualizations of price trends, BHK distributions, and popular locations.
- **Prediction History**: Track and view previous property evaluations.
- **Modern UI**: Clean, professional design with glassmorphism effects and responsive layout.

## Tech Stack
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **Backend**: Python Flask
- **Machine Learning**: Scikit-learn, XGBoost, Pandas, NumPy
- **Database**: MySQL
- **Visualization**: Matplotlib, Seaborn

## Setup Instructions

### 1. Prerequisites
- Python 3.8+
- MySQL Server (XAMPP/WAMP or standalone)

### 2. Database Setup
1. Open your MySQL client (e.g., phpMyAdmin).
2. Create a database named `real_estate_db`.
3. Import the `database.sql` file provided in the project root.

### 3. Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 4. Training the Model
Run the training script to generate the machine learning model:
```bash
python train_model.py
```
This will create `model/model.pkl` and `model/columns.json`.

### 5. Running the Application
Start the Flask server:
```bash
python app.py
```
Visit `http://127.0.0.1:5000` in your browser.

## Project Structure
- `dataset/`: Contains the house price dataset.
- `model/`: Stores the trained ML model and feature columns.
- `static/`: CSS, JS, and image assets.
- `templates/`: Jinja2 HTML templates.
- `app.py`: Main backend logic.
- `train_model.py`: ML pipeline for data cleaning and training.
- `database.sql`: SQL schema for the application.

## Developed for
Final Year Major Project.
