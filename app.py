from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import json
import numpy as np
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Set backend to non-interactive
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
from datetime import datetime
import random

app = Flask(__name__)
app.secret_key = 'real_estate_secret_key'

# ML Model Loading
MODEL_PATH = 'model/model.pkl'
COLUMNS_PATH = 'model/columns.json'

model = None
data_columns = None

def load_ml_assets():
    global model, data_columns
    if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
        model = joblib.load(MODEL_PATH)
        with open(COLUMNS_PATH, "r") as f:
            data_columns = json.load(f)['data_columns']
    else:
        print("Model or columns file not found. Please run train_model.py first.")

load_ml_assets()

# Database Configuration
DATABASE = 'real_estate.db'

def get_db_connection():
    try:
        conn = sqlite3.connect(DATABASE)
        conn.row_factory = sqlite3.Row
        return conn
    except Exception as err:
        print(f"Error: {err}")
        return None

def init_db():
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        # Create users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        # Create predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                location TEXT NOT NULL,
                sqft REAL NOT NULL,
                bhk INTEGER NOT NULL,
                bath INTEGER NOT NULL,
                balcony INTEGER NOT NULL,
                predicted_price REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        ''')
        conn.commit()
        conn.close()

init_db()

def format_currency(price_in_lakhs, country='India'):
    """
    Formats the price from Lakhs into Millions or Billions.
    Handles legacy corrupted data gracefully and supports global currencies.
    """
    try:
        price_in_lakhs = float(price_in_lakhs)
    except (ValueError, TypeError):
        return "Invalid Data"
    
    exchange_rates = {
        'India': ('₹', 1),
        'USA': ('$', 0.012), 
        'UK': ('£', 0.0094), 
        'UAE': ('AED', 0.044) 
    }
    symbol, rate = exchange_rates.get(country, ('₹', 1))
    
    if country == 'India':
        if price_in_lakhs >= 10000:
            val = price_in_lakhs / 10000
            return f"{symbol} {val:.2f} Billion"
        elif price_in_lakhs >= 10:
            val = price_in_lakhs / 10
            return f"{symbol} {val:.2f} Million"
        else:
            return f"{symbol} {price_in_lakhs:.2f} Lakhs"
    else:
        raw_val = price_in_lakhs * 100000 * rate
        if raw_val >= 1000000:
            return f"{symbol} {(raw_val/1000000):.2f}M"
        else:
            return f"{symbol} {raw_val:,.2f}"


# Auth Setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin):
    def __init__(self, id, full_name, email):
        self.id = id
        self.full_name = full_name
        self.email = email

@login_manager.user_loader
def load_user(user_id):
    conn = get_db_connection()
    if not conn: return None
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    user_data = cursor.fetchone()
    conn.close()
    if user_data:
        return User(user_data['id'], user_data['full_name'], user_data['email'])
    return None

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        full_name = request.form.get('full_name')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if password != confirm_password:
            flash('Passwords do not match!', 'danger')
            return redirect(url_for('signup'))

        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')

        conn = get_db_connection()
        if not conn:
            flash('Database connection error!', 'danger')
            return redirect(url_for('signup'))
            
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO users (full_name, email, password) VALUES (?, ?, ?)",
                           (full_name, email, hashed_password))
            conn.commit()
            flash('Account created successfully! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists!', 'danger')
        finally:
            conn.close()

    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        conn = get_db_connection()
        if not conn:
            flash('Database connection error!', 'danger')
            return redirect(url_for('login'))
            
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        user_data = cursor.fetchone()
        conn.close()

        if user_data and check_password_hash(user_data['password'], password):
            user_obj = User(user_data['id'], user_data['full_name'], user_data['email'])
            login_user(user_obj)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password!', 'danger')

    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully!', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    try:
        conn = get_db_connection()
        recent_predictions = []
        stats = {'total': 0, 'avg_price': 0}
        
        if conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 5", (current_user.id,))
            rows = cursor.fetchall()
            
            # Convert rows to list of dicts and handle date parsing
            for row in rows:
                pred = dict(row)
                # SQLite timestamps are strings, parse them if needed
                try:
                    dt = datetime.strptime(pred['created_at'], '%Y-%m-%d %H:%M:%S')
                    pred['formatted_date'] = dt.strftime('%Y-%m-%d')
                except:
                    pred['formatted_date'] = pred['created_at']
                
                # Format price for display
                display_p = format_currency(pred['predicted_price'])
                if display_p == "Invalid Data":
                    continue # Skip corrupted legacy data
                
                pred['display_price'] = display_p
                recent_predictions.append(pred)
            
            cursor.execute("SELECT COUNT(*) as total, AVG(predicted_price) as avg_price FROM predictions WHERE user_id = ?", (current_user.id,))
            stats_data = cursor.fetchone()
            if stats_data:
                stats['total'] = stats_data['total']
                stats['avg_price'] = round(stats_data['avg_price'] or 0, 2)
            conn.close()
            
        return render_template('dashboard.html', recent_predictions=recent_predictions, stats=stats)
    except Exception as e:
        print(f"Dashboard Error: {str(e)}")
        flash(f"Error loading dashboard: {str(e)}", "danger")
        return redirect(url_for('index'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    locations = []
    if data_columns:
        # Filter out the numeric columns to get only location names
        numeric_cols = ['total_sqft', 'bath', 'bhk', 'balcony']
        locations = [col for col in data_columns if col not in numeric_cols]
        
    if request.method == 'POST':
        try:
            location = request.form.get('location')
            sqft = float(request.form.get('total_sqft'))
            bhk = int(request.form.get('bhk'))
            bath = int(request.form.get('bath'))
            balcony = int(request.form.get('balcony'))
            property_type = request.form.get('property_type', 'Apartment')
            country = request.form.get('country', 'India')

            if not model or not data_columns:
                load_ml_assets()

            # Prepare input array
            x = np.zeros(len(data_columns))
            x[0] = sqft
            x[1] = bath
            x[2] = bhk
            
            try:
                x[data_columns.index('total_sqft')] = sqft
                x[data_columns.index('bath')] = bath
                x[data_columns.index('bhk')] = bhk
                if 'balcony' in data_columns:
                    x[data_columns.index('balcony')] = balcony
                
                loc_index = data_columns.index(location.lower())
                x[loc_index] = 1
            except:
                pass

            prediction = float(round(model.predict([x])[0], 2))
            
            # Adjust prediction based on property type (Mock feature)
            if property_type == 'Land':
                prediction *= 1.5
            elif property_type == 'Building':
                prediction *= 2.0
            
            # Save to database (saving original un-converted prediction for consistency)
            conn = get_db_connection()
            if conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO predictions (user_id, location, sqft, bhk, bath, balcony, predicted_price) VALUES (?, ?, ?, ?, ?, ?, ?)",
                               (current_user.id, location, sqft, bhk, bath, balcony, prediction))
                conn.commit()
                conn.close()

            display_prediction = format_currency(prediction, country)
            
            # AI Insights Mock Generation
            random.seed(location + property_type)
            market_growth = round(random.uniform(-2.5, 8.5), 1)
            demand_level = random.choice(["High", "Medium", "High", "Very High", "Low"])
            
            return render_template('prediction.html', 
                                   prediction=display_prediction, 
                                   locations=locations, 
                                   success=True,
                                   market_growth=market_growth,
                                   demand_level=demand_level)
        except Exception as e:
            flash(f'Error in prediction: {str(e)}', 'danger')
            return redirect(url_for('predict'))

    return render_template('prediction.html', locations=locations)

@app.route('/analysis')
@login_required
def analysis():
    try:
        # Load dataset for analysis
        dataset_path = 'dataset/Bengaluru_House_Data.csv'
        if not os.path.exists(dataset_path):
            flash("Dataset file missing. Analysis cannot be generated.", "danger")
            return redirect(url_for('dashboard'))
            
        df = pd.read_csv(dataset_path)
        
        # Preprocess slightly for better charts
        df.dropna(subset=['price', 'total_sqft'], inplace=True)
        
        # Generate Charts
        charts = {}
        
        # 1. Price Distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(df[df['price'] < 500]['price'], kde=True, color='#8A7650')
        plt.title('House Price Distribution (Below 500 Lakhs)')
        charts['price_dist'] = get_plot_url()
        
        # 2. BHK Distribution
        plt.figure(figsize=(10, 6))
        # Safely convert size to bhk
        df['bhk_clean'] = df['size'].astype(str).str.split().str[0].str.extract('(\d+)').fillna(0).astype(int)
        sns.countplot(x='bhk_clean', data=df[df['bhk_clean'] < 10], palette='viridis')
        plt.title('Distribution of BHK Types')
        plt.xlabel('BHK')
        charts['bhk_dist'] = get_plot_url()
        
        # 3. Top Locations
        plt.figure(figsize=(12, 6))
        top_locations = df['location'].value_counts().head(10)
        sns.barplot(x=top_locations.values, y=top_locations.index, palette='magma')
        plt.title('Top 10 Most Popular Locations')
        charts['top_loc'] = get_plot_url()
        
        # 4. Market Demand vs Supply (Mock Data for real estate)
        plt.figure(figsize=(10, 6))
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        supply = [1200, 1300, 1250, 1400, 1350, 1500]
        demand = [1100, 1350, 1400, 1600, 1550, 1800]
        plt.plot(months, supply, marker='o', label='Supply (Listings)', linewidth=2, color='#3498db')
        plt.plot(months, demand, marker='s', label='Demand (Searches)', linewidth=2, color='#e74c3c')
        plt.fill_between(months, supply, demand, where=([d > s for d, s in zip(demand, supply)]), interpolate=True, color='red', alpha=0.1)
        plt.fill_between(months, supply, demand, where=([d <= s for d, s in zip(demand, supply)]), interpolate=True, color='blue', alpha=0.1)
        plt.title('Market Demand vs Supply Trend')
        plt.xlabel('Month')
        plt.ylabel('Units')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        charts['demand_supply'] = get_plot_url()

        return render_template('analysis.html', charts=charts)
    except Exception as e:
        print(f"Analysis Error: {str(e)}")
        flash(f"Error generating analysis: {str(e)}", "danger")
        return redirect(url_for('dashboard'))

@app.route('/map')
@login_required
def map_view():
    return render_template('map.html')

@app.route('/calculator')
@login_required
def calculator():
    return render_template('calculator.html')

def get_plot_url():
    img = BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    return f"data:image/png;base64,{plot_url}"

if __name__ == '__main__':
    app.run(debug=True, port=5001)
