import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Paths
DATASET_PATH = 'dataset/Bengaluru_House_Data.csv'
MODEL_DIR = 'model'
COLUMNS_PATH = os.path.join(MODEL_DIR, 'columns.json')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')

def preprocess_data(df):
    print("Preprocessing data...")
    # Drop unnecessary columns
    df = df.drop(['area_type', 'society', 'availability'], axis='columns')
    
    # Drop null values
    df = df.dropna()
    
    # Convert size to bhk
    df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))
    df = df.drop(['size'], axis='columns')
    
    # Handle total_sqft ranges
    def convert_sqft_to_num(x):
        tokens = x.split('-')
        if len(tokens) == 2:
            return (float(tokens[0]) + float(tokens[1])) / 2
        try:
            return float(x)
        except:
            return None
            
    df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
    df = df[df.total_sqft.notnull()]
    
    # Feature Engineering
    df['price_per_sqft'] = df['price'] * 100000 / df['total_sqft']
    
    # Dimensionality Reduction for location
    df.location = df.location.apply(lambda x: x.strip())
    location_stats = df.groupby('location')['location'].agg('count').sort_values(ascending=False)
    location_stats_less_than_10 = location_stats[location_stats <= 10]
    df.location = df.location.apply(lambda x: 'other' if x in location_stats_less_than_10 else x)
    
    # Outlier Removal
    # 1. Sqft per BHK
    df = df[~(df.total_sqft/df.bhk < 300)]
    
    # 2. Price per sqft outliers
    def remove_pps_outliers(df):
        df_out = pd.DataFrame()
        for key, subdf in df.groupby('location'):
            m = np.mean(subdf.price_per_sqft)
            st = np.std(subdf.price_per_sqft)
            reduced_df = subdf[(subdf.price_per_sqft > (m - st)) & (subdf.price_per_sqft <= (m + st))]
            df_out = pd.concat([df_out, reduced_df], ignore_index=True)
        return df_out
    
    df = remove_pps_outliers(df)
    
    # 3. BHK outliers (Price of 3BHK should be > 2BHK in same location)
    def remove_bhk_outliers(df):
        exclude_indices = np.array([])
        for location, location_df in df.groupby('location'):
            bhk_stats = {}
            for bhk, bhk_df in location_df.groupby('bhk'):
                bhk_stats[bhk] = {
                    'mean': np.mean(bhk_df.price_per_sqft),
                    'std': np.std(bhk_df.price_per_sqft),
                    'count': bhk_df.shape[0]
                }
            for bhk, bhk_df in location_df.groupby('bhk'):
                stats = bhk_stats.get(bhk - 1)
                if stats and stats['count'] > 5:
                    exclude_indices = np.append(exclude_indices, bhk_df[bhk_df.price_per_sqft < (stats['mean'])].index.values)
        return df.drop(exclude_indices, axis='index')
    
    df = remove_bhk_outliers(df)
    
    # 4. Bathroom outliers
    df = df[df.bath < df.bhk + 2]
    
    # Final cleanup
    df = df.drop(['price_per_sqft'], axis='columns')
    
    # One Hot Encoding
    dummies = pd.get_dummies(df.location)
    df = pd.concat([df, dummies.drop('other', axis='columns')], axis='columns')
    df = df.drop('location', axis='columns')
    
    return df

def train_models(df):
    X = df.drop(['price'], axis='columns')
    y = df.price
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(),
        'Random Forest': RandomForestRegressor(n_estimators=100),
        'XGBoost': XGBRegressor()
    }
    
    best_model = None
    best_score = -1
    best_name = ""
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        score = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        results[name] = {'R2': score, 'MAE': mae, 'RMSE': rmse}
        print(f"{name} - R2: {score:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")
        
        if score > best_score:
            best_score = score
            best_model = model
            best_name = name
            
    print(f"\nBest Model: {best_name} with R2 Score: {best_score:.4f}")
    
    # Save Model and Columns
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    joblib.dump(best_model, MODEL_PATH)
    
    columns = {
        'data_columns': [col.lower() for col in X.columns]
    }
    with open(COLUMNS_PATH, "w") as f:
        f.write(json.dumps(columns))
        
    print("Model and columns saved successfully.")
    return results

if __name__ == "__main__":
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        df_processed = preprocess_data(df)
        train_models(df_processed)
    else:
        print(f"Error: Dataset not found at {DATASET_PATH}")
