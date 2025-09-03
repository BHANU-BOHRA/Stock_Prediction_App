from flask import Flask, render_template, request, jsonify
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import pandas as pd
import numpy as np

app = Flask(__name__, template_folder='template')

model = LinearRegression()
scaler = StandardScaler()

error_percentage = None

def initialize_model():
    """Initialize and train the model with train_test_split and calculate error"""
    global error_percentage
    
    try:
        data = pd.read_csv('stock_price_data.csv')
        print(data)
        
        X = data[['Low', 'High']]
        y = data['Next_Day_Price']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        error_percentage = (mae / y_test.mean()) * 100  
        
        print(f"Model trained successfully. Mean Absolute Error: {mae}, Error Percentage: {error_percentage:.2f}%")
        
        return True
    except Exception as e:
        print(f"Error initializing model: {str(e)}")
        return False

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        low = float(request.form['low'])
        high = float(request.form['high'])
        
        if low > high:
            return jsonify({
                'error': 'Low price cannot be greater than high price'
            }), 400
        
        if low < 0 or high < 0:
            return jsonify({
                'error': 'Prices cannot be negative'
            }), 400
        
        input_data = pd.DataFrame([[low, high]], columns=['Low', 'High'])
        input_scaled = scaler.transform(input_data)
        
        prediction = model.predict(input_scaled)[0]       
 
        prediction_std = np.std([low, high])
        confidence_interval = prediction_std * 1.96
        
        return jsonify({
            'prediction': round(prediction, 2),
            'confidence_lower': round(prediction - confidence_interval, 2),
            'confidence_upper': round(prediction + confidence_interval, 2),
            'error_percentage': round(error_percentage, 2)
        })
    
    except ValueError:
        return jsonify({
            'error': 'Please enter valid numeric values'
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

if __name__ == '__main__':
    if initialize_model():
        print("Model initialized successfully!")
        app.run(debug=True)
    else:
        print("Error initializing model. Please check your data file.")
