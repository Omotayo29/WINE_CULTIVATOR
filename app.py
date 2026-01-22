
from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine # To get target_names

# 1. Initialize the Flask application
app = Flask(__name__)

# 2. Load the previously saved model and scaler
loaded_model = joblib.load('random_forest_model.joblib')
loaded_scaler = joblib.load('standard_scaler.joblib')

# 3. Define the list of selected features and target names
selected_features = ['alcohol', 'malic_acid', 'ash', 'magnesium', 'flavanoids', 'proline']

# Re-load wine dataset temporarily to get target names, or hardcode them
wine_data = load_wine()
target_names = wine_data.target_names

# 4. Create a route for the home page (rendering index.html)
@app.route('/')
def home():
    return render_template('index.html')

# 5. Create a route for prediction requests
@app.route('/predict', methods=['POST'])
def predict():
    # Retrieve feature values from the form data
    features = [
        float(request.form['alcohol']),
        float(request.form['malic_acid']),
        float(request.form['ash']),
        float(request.form['magnesium']),
        float(request.form['flavanoids']),
        float(request.form['proline'])
    ]

    # Convert to NumPy array and then to pandas DataFrame with correct column names
    new_wine_sample_df = pd.DataFrame(np.array(features).reshape(1, -1), columns=selected_features)

    # Scale the new data point using the loaded scaler
    new_wine_sample_scaled = loaded_scaler.transform(new_wine_sample_df)

    # Make a prediction using the loaded model
    predicted_class_index = loaded_model.predict(new_wine_sample_scaled)[0]

    # Map the predicted class index to its corresponding target name
    predicted_cultivar = target_names[predicted_class_index]

    return f"Predicted Wine Cultivar: {predicted_cultivar}"

# 6. Run the Flask application
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False) # use_reloader=False to avoid running twice in some environments
