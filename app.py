from flask import Flask, render_template, request, redirect, url_for, session
import mysql.connector
import hashlib
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# ------------------ DATABASE CONNECTION ------------------
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': 'root',
    'port': 3306,
    'database': 'power_theft_db'
}

def get_db_connection():
    try:
        return mysql.connector.connect(**db_config)
    except mysql.connector.Error as err:
        print(f"DB error: {err}")
        return None

# ------------------ LOAD ML MODELS & FEATURE COLUMNS ------------------
try:
    model = joblib.load(r'models\xgboost_model.pkl')
    scaler = joblib.load(r'models\scaler (1).pkl')
    feature_columns = joblib.load(r'models\feature_columns.pkl')
    print("✅ XGBoost model, scaler, and feature columns loaded")
except Exception as e:
    print(f"❌ Load error: {e}")
    model = None
    scaler = None
    feature_columns = None

# Numerical columns (we can extract from feature_columns if needed, but keep for clarity)
num_cols = ['Voltage', 'Current', 'Power_Factor', 'Energy_Consumption',
            'Meter_Read', 'Frequency', 'Phase_A_Voltage', 'Phase_B_Voltage',
            'Phase_C_Voltage', 'Load_Profile']

# ------------------ HELPER: Preprocess input ------------------
def preprocess_input(data_dict):
    """Convert user input to model-ready DataFrame with exact training columns."""
    # Create a single-row DataFrame
    df_input = pd.DataFrame([data_dict])
    
    # One-hot encode categorical columns (same as training)
    cat_cols = ['Geolocation', 'Weather_Condition']
    df_encoded = pd.get_dummies(df_input, columns=cat_cols, drop_first=True)
    
    # Ensure all feature columns from training are present (fill missing with 0)
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    
    # Reorder columns exactly as during training
    df_encoded = df_encoded[feature_columns]
    
    # Scale numerical columns
    df_encoded[num_cols] = scaler.transform(df_encoded[num_cols])
    
    return df_encoded
      
# ------------------ ROUTES ------------------
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = hashlib.sha256(request.form['password'].encode()).hexdigest()

        conn = get_db_connection()
        if conn is None:
            return render_template('register.html', error="Database connection failed")
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO users (name, email, password) VALUES (%s, %s, %s)",
                           (name, email, password))
            conn.commit()
            return redirect(url_for('login'))
        except mysql.connector.IntegrityError:
            return render_template('register.html', error="Email already registered")
        finally:
            cursor.close()
            conn.close()
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = hashlib.sha256(request.form['password'].encode()).hexdigest()

        conn = get_db_connection()
        if conn is None:
            return render_template('login.html', error="Database connection failed")
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE email = %s AND password = %s", (email, password))
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        if user:
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            return redirect(url_for('predict'))
        else:
            return render_template('login.html', error="Invalid email or password")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if model is None or scaler is None or feature_columns is None:
        return render_template('predict.html', error="ML models not loaded. Please contact admin.")

    prediction = None
    confidence = None
    error = None

    if request.method == 'POST':
        try:
            # Collect form data
            input_data = {
                'Voltage': float(request.form['voltage']),
                'Current': float(request.form['current']),
                'Power_Factor': float(request.form['power_factor']),
                'Energy_Consumption': float(request.form['energy_consumption']),
                'Meter_Read': float(request.form['meter_read']),
                'Frequency': float(request.form['frequency']),
                'Phase_A_Voltage': float(request.form['phase_a']),
                'Phase_B_Voltage': float(request.form['phase_b']),
                'Phase_C_Voltage': float(request.form['phase_c']),
                'Load_Profile': int(request.form['load_profile']),
                'Geolocation': request.form['geolocation'],
                'Weather_Condition': request.form['weather']
            }

            # Preprocess
            features_df = preprocess_input(input_data)

            # Predict
            pred = model.predict(features_df)[0]
            prob = model.predict_proba(features_df)[0][1]  # probability of theft (class 1)

            # Debug (check terminal)
            print(f"Prediction: {pred}, Theft probability: {prob:.4f}")

            prediction = "🚨 THEFT SUSPECTED" if pred == 1 else "✅ NORMAL CONSUMPTION"
            confidence = prob if pred == 1 else 1 - prob

        except Exception as e:
            error = f"Prediction error: {str(e)}"
            print(error)

    return render_template('predict.html', prediction=prediction, confidence=confidence, error=error)

if __name__ == '__main__':
    app.run(debug=True, port=5000)