import os
import pickle
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
import matplotlib.pyplot as plt
import io
import base64
import csv
from datetime import datetime
from functools import wraps

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'default_secret_key_for_dev_only')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

def load_model(path):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load model {path}: {e}")
        return None

model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

models_1 = {
    'rf': load_model(os.path.join(model_dir, 'rf1_model.pkl')),
    'knn': load_model(os.path.join(model_dir, 'knn1_model.pkl')),
    'dt': load_model(os.path.join(model_dir, 'dt1_model.pkl')),
    'svc': load_model(os.path.join(model_dir, 'svc1_model.pkl')),
    'lr': load_model(os.path.join(model_dir, 'logistic_regression1_model.pkl')),
    'xgb': load_model(os.path.join(model_dir, 'xgb1_model.pkl')),
}

models_2 = {
    'rf': load_model(os.path.join(model_dir, 'random_forest_model2.pkl')),
    'knn': load_model(os.path.join(model_dir, 'knn2_model.pkl')),
    'dt': load_model(os.path.join(model_dir, 'dt2_model.pkl')),
    'lr': load_model(os.path.join(model_dir, 'logistic_regression2_model.pkl')),
    'xgb': load_model(os.path.join(model_dir, 'xgboost_model2.pkl')),
}

FEATURE_MAPPING = {
    1: {
        'models': models_1,
        'features': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                     'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'],
        'template': 'predict.html'
    },
    2: {
        'models': models_2,
        'features': ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
                     'cholesterol', 'gluc', 'smoke', 'alco', 'active'],
        'template': 'predict2.html',
        }
}

MODEL_DISPLAY_NAMES = {
    'rf': 'Random Forest',
    'knn': 'K-Nearest Neighbors',
    'dt': 'Decision Tree',
    'svc': 'Support Vector Machine',
    'lr': 'Logistic Regression',
    'xgb': 'XGBoost'
}

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def home():
    return render_template('home.html' if 'user_id' in session else 'index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        email = request.form.get('email')

        if User.query.filter_by(username=username).first():
            return render_template('signup.html', message="Username already exists!")
        hashed_pw = bcrypt.generate_password_hash(password).decode('utf-8')
        user = User(username=username, password=hashed_pw, email=email)
        db.session.add(user)
        db.session.commit()
        return redirect(url_for('login'))

    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form['username']).first()
        if user and bcrypt.check_password_hash(user.password, request.form['password']):
            session['user_id'] = user.id
            return redirect(url_for('home'))
        return render_template('login.html', message="Invalid username or password.")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect(url_for('home'))

@app.route('/feedback', methods=['GET', 'POST'])
@login_required
def feedback():
    feedback_file = 'feedback_data.csv'
    if request.method == 'POST':
        name = request.form.get('name', 'Anonymous')
        email = request.form.get('email')
        rating = request.form.get('rating')
        comments = request.form.get('comments')

        with open(feedback_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if os.path.getsize(feedback_file) == 0:
                writer.writerow(['timestamp', 'name', 'email', 'rating', 'comments'])
            writer.writerow([datetime.now(), name, email, rating, comments])

        return render_template('feedback.html', message="Thanks for your feedback!")
    return render_template('feedback.html')
@app.route('/about')
@login_required
def about():
    return render_template('about.html')
def model_prediction(model, df, model_name):
    try:
        if hasattr(model, 'feature_names_in_'):
            df = df[model.feature_names_in_]
        prediction = model.predict(df)[0]
        prob = model.predict_proba(df)[0][1] if hasattr(model, 'predict_proba') else float(prediction)
        diagnosis = "The person has heart disease." if prediction == 1 else "The person does not have heart disease."

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(['No Heart Disease', 'Heart Disease'], [1 - prob, prob], color=['green', 'red'])
        ax.set_ylim(0, 1)
        ax.set_title(f'{model_name} Prediction')
        ax.set_ylabel('Probability')
        plt.tight_layout()

        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        graph = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)

        return {'diagnosis': diagnosis, 'probability': prob, 'graph_url': f'data:image/png;base64,{graph}'}
    except Exception as e:
        print(f"[{model_name}] Prediction error: {e}")
        return {'diagnosis': f"Error in {model_name}", 'probability': 0.0, 'graph_url': None}

@app.route('/predict/<int:feature_set>', methods=['GET', 'POST'])
@login_required
def predict(feature_set):
    config = FEATURE_MAPPING.get(feature_set)
    if not config:
        return render_template('error.html', error="Invalid feature set.")

    if request.method == 'POST':
        try:
            # Step 1: Get input data
            data = {f: float(request.form[f]) for f in config['features']}
            print(f"[DEBUG] Raw input: {data}")

            # Step 2: Convert to DataFrame
            df = pd.DataFrame([data])

            # Step 3: Rename features if needed
            if 'rename_features' in config:
                df.rename(columns=config['rename_features'], inplace=True)
                print(f"[DEBUG] Renamed features: {df.columns.tolist()}")

            # Step 4: Predict using each model
            results = {}
            for m, mod in config['models'].items():
                if not mod:
                    print(f"[ERROR] Model {m} is None.")
                    continue
                model_name = MODEL_DISPLAY_NAMES.get(m, m)
                print(f"[INFO] Predicting with {model_name}")
                results[model_name] = model_prediction(mod, df.copy(), model_name)

            # Step 5: Determine selected model
            selected_model_key = request.form.get('model_name')
            selected_model_name = MODEL_DISPLAY_NAMES.get(selected_model_key, next(iter(results), None))

            return render_template(config['template'], results=results,
                                   selected_model_name=selected_model_name,
                                   error=None)
        except Exception as e:
            print(f"[FATAL] Prediction failure: {e}")
            return render_template(config['template'], error=str(e),
                                   results=None, selected_model_name=None)

    return render_template(config['template'], results=None, selected_model_name=None)

@app.route('/result_analysis')
@login_required
def result_analysis():
    return render_template('result_analysis.html', data={
        "accuracy_svm": 75.0, "accuracy_knn": 66.0, "accuracy_dt": 70.0,
        "accuracy_rf": 76.0, "accuracy_lr": 77.0,"accuracy_xgb":74.0,
        "precision_svm": 72.0, "precision_knn": 67.0, "precision_dt":69.0,
        "precision_rf": 71.0, "precision_lr": 74.0,"precision_xgb":71.0,
        "recall_svm": 89.0, "recall_knn": 70.0, "recall_dt": 80.0,
        "recall_rf": 87.0, "recall_lr": 91.0,"recall_xgb":87.0
    })

@app.route('/result_analysis2')
@login_required
def result_analysis2():
    return render_template('result_analysis2.html', data={
        "accuracy_lr": 71.0, "accuracy_knn": 71.0, "accuracy_dt": 65.0,
        "accuracy_rf": 73.0, "accuracy_xgb": 74.0,
        "precision_lr": 72.0, "precision_knn": 73.0, "precision_dt": 74.0,
        "precision_rf": 76.0, "precision_xgb": 76.0,
        "recall_lr": 66.0, "recall_knn": 66.0, "recall_dt": 70.0,
        "recall_rf": 68.0, "recall_xgb": 69.0
    })

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
