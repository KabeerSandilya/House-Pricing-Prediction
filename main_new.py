import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, flash
from werkzeug.utils import secure_filename
import os
import joblib
import io

MODEL_FILE = 'model.pkl'
PIPELINE_FILE = 'pipeline.pkl'
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXT = {'csv'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-for-local-only')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def build_pipeline(num_attribs, cat_attribs):

    # Pipeline for numerical columns
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Pipeline for categorical columns
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Construct the full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline

def train_model():

    if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
        print("Training model...")
        # Train the model
        housing = pd.read_csv("housing.csv")
        housing['income_cat'] = pd.cut(housing['median_income'], 
                                       bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], 
                                       labels=[1, 2, 3, 4, 5])
        split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

        for train_index, test_index in split.split(housing, housing['income_cat']):
            housing = housing.iloc[train_index].drop("income_cat", axis=1)

        housing_labels = housing['median_house_value'].copy()
        housing_features = housing.drop("median_house_value", axis=1)
        
        num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
        cat_attribs = ['ocean_proximity']

        pipeline = build_pipeline(num_attribs, cat_attribs)
        housing_prepared = pipeline.fit_transform(housing_features)

        model = RandomForestRegressor(random_state=42)
        model.fit(housing_prepared, housing_labels)

        joblib.dump(model, MODEL_FILE)
        joblib.dump(pipeline, PIPELINE_FILE)
        print("Model trained and saved!")
    else:
        print("Loading existing model...")

# Train model on startup
train_model()

# Load model and pipeline
model = joblib.load(MODEL_FILE)
pipeline = joblib.load(PIPELINE_FILE)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    try:
        data = request.json
        
        # Create DataFrame from input
        input_df = pd.DataFrame([data])
        
        # Transform using pipeline
        transformed = pipeline.transform(input_df)
        
        # Make prediction
        prediction = model.predict(transformed)[0]
        
        return jsonify({
            'success': True,
            'prediction': float(prediction),
            'prediction_formatted': f"${prediction:,.2f}"
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    """Make predictions on uploaded CSV"""
    try:
        if 'file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(request.referrer)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.referrer)
        
        if not file.filename.endswith('.csv'):
            flash('Only CSV files are allowed', 'error')
            return redirect(request.referrer)
        
        # Read CSV
        df = pd.read_csv(file)
        
        # Make predictions
        transformed = pipeline.transform(df)
        predictions = model.predict(transformed)
        
        # Add predictions to dataframe
        df['predicted_median_house_value'] = predictions
        
        # Save to bytes buffer
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        # Return as downloadable file
        return send_file(
            io.BytesIO(output.getvalue().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name='predictions.csv'
        )
    
    except Exception as e:
        flash(f'Error: {str(e)}', 'error')
        return redirect(request.referrer)

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch predict via API"""
    try:
        data = request.json
        
        # Create DataFrame from list of inputs
        input_df = pd.DataFrame(data)
        
        # Transform using pipeline
        transformed = pipeline.transform(input_df)
        
        # Make predictions
        predictions = model.predict(transformed)
        
        return jsonify({
            'success': True,
            'predictions': [float(p) for p in predictions]
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True)