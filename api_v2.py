#!/usr/bin/env python3

import re

from flask import Flask, request, jsonify
from flask_cors import CORS

import joblib
import pandas as pd
import numpy as np
import os
import html
from datetime import datetime
import mysql.connector
from sklearn.model_selection import train_test_split
from lime import lime_tabular

import shap
import dalex as dx
import eli5
from lime.lime_tabular import LimeTabularExplainer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import base64
from io import BytesIO
import plotly.io as pio
import json
import threading
from pathlib import Path

app = Flask(__name__)
CORS(app)

# Thread-safe lock untuk file operations
predictions_lock = threading.Lock()

# ======================================================
# DATABASE CONFIG
# ======================================================

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3307"))
DB_USER = os.getenv("DB_USER", "endpoint")
DB_PASSWORD = os.getenv("DB_PASSWORD", "rahasial3p0")
DB_NAME = os.getenv("DB_NAME", "endpoint")
DB_TABLE_TRANSACTION = os.getenv("DB_TABLE_TRANSACTION", "transaction_enose")
DB_DEFAULT_USER_KEY = int(os.getenv("DB_DEFAULT_USER_KEY", "1"))
DB_DEFAULT_TYPE = os.getenv("DB_DEFAULT_TYPE", "greentea")
MULTICLASS_DECODE_MAP = {
    0: "A",
    1: "C",
    2: "D",
    3: "E",
    4: "F",
}

# ======================================================
# PATH
# ======================================================

dir_path = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.join(dir_path, "model")
predictions_path = os.path.join(dir_path, "predictions")

# Create predictions folder if not exists
if not os.path.exists(predictions_path):
    os.makedirs(predictions_path)

feature_names = [
    "MQ9","MQ4","TGS2602","MQ6","MQ5",
    "TGS2620","MQ138","MQ3","TGS822","MQ7"
]

# ======================================================
# LOAD MODEL
# ======================================================

classifier = joblib.load(os.path.join(model_path,"t-nose_classification.sav"))
regressor  = joblib.load(os.path.join(model_path,"t-nose_regression.sav"))
scaler     = joblib.load(os.path.join(model_path,"scaler_new.sav"))

X_train_scaled = joblib.load(os.path.join(model_path,"X_train_scaled_full.sav"))

# ======================================
# DALEX GLOBAL EXPLAINERS
# ======================================

# ======================================
# DALEX DATA
# ======================================

dalex_data = pd.DataFrame(X_train_scaled, columns=feature_names)

# ======================================
# DALEX CLASS EXPLAINERS (PER CLASS)
# ======================================

dalex_explainers_class = []

for i in range(len(classifier.classes_)):

    def predict_proba_factory(idx):
        def predict_proba(model, data):
            proba = model.predict_proba(data)
            return proba[:, idx]
        return predict_proba

    explainer = dx.Explainer(
        model=classifier,
        data=dalex_data,
        predict_function=predict_proba_factory(i),
        label=f"Class_{classifier.classes_[i]}",
        verbose=False
    )

    dalex_explainers_class.append(explainer)

# ======================================
# DALEX REGRESSION EXPLAINER
# ======================================

dalex_explainer_reg = dx.Explainer(
    model=regressor,
    data=dalex_data,
    label="Regression",
    verbose=False
)

if isinstance(X_train_scaled,pd.DataFrame):
    lime_background = X_train_scaled.values
    dalex_data = X_train_scaled
else:
    lime_background = X_train_scaled
    dalex_data = pd.DataFrame(X_train_scaled,columns=feature_names)

# ======================================================
# INITIALIZE EXPLAINERS
# ======================================================

explainer_class = shap.Explainer(classifier)
explainer_reg   = shap.Explainer(regressor)

dalex_explainer_class = dx.Explainer(
    classifier,
    data=dalex_data,
    y=None,
    label="Classification",
    verbose=False
)

dalex_explainer_reg = dx.Explainer(
    regressor,
    data=dalex_data,
    y=None,
    label="Regression",
    verbose=False
)

lime_explainer_class = LimeTabularExplainer(
    training_data=lime_background,
    feature_names=feature_names,
    class_names=[str(c) for c in classifier.classes_],
    mode="classification",
    discretize_continuous=False
)

lime_explainer_reg = LimeTabularExplainer(
    training_data=lime_background,
    feature_names=feature_names,
    mode="regression",
    discretize_continuous=False
)

# ======================================================
# SHAP
# ======================================================

def generate_shap_classification(scaled_df, class_idx):

    shap_values = explainer_class(scaled_df)

    shap_vals = shap_values.values[0,:,class_idx]
    base_val  = shap_values.base_values[0][class_idx]

    explanation = shap.Explanation(
        values=shap_vals,
        base_values=base_val,
        data=scaled_df.values[0],
        feature_names=feature_names
    )

    fig = plt.figure()

    shap.plots.waterfall(explanation,show=False)

    buf = BytesIO()
    plt.savefig(buf,format="png",bbox_inches="tight")
    buf.seek(0)

    img = base64.b64encode(buf.read()).decode()

    plt.close()

    return img


def generate_shap_regression(scaled_df):

    shap_values = explainer_reg(scaled_df)

    explanation = shap.Explanation(
        values=shap_values.values[0],
        base_values=shap_values.base_values[0],
        data=scaled_df.values[0],
        feature_names=feature_names
    )

    fig = plt.figure()

    shap.plots.waterfall(explanation,show=False)

    buf = BytesIO()
    plt.savefig(buf,format="png",bbox_inches="tight")
    buf.seek(0)

    img = base64.b64encode(buf.read()).decode()

    plt.close()

    return img

# ======================================================
# LIME
# ======================================================

def generate_lime_classification(scaled_df):

    instance = scaled_df.values[0]

    def predict_wrapper(x):
        return classifier.predict_proba(pd.DataFrame(x,columns=feature_names))

    explanation = lime_explainer_class.explain_instance(
        data_row=instance,
        predict_fn=predict_wrapper,
        num_features=10,
        num_samples=10000,
        top_labels=1
    )

    label = explanation.top_labels[0]

    return explanation.as_html(labels=[label])


def generate_lime_regression(scaled_df):

    instance = scaled_df.values[0]

    def predict_wrapper(x):
        return regressor.predict(pd.DataFrame(x,columns=feature_names))

    explanation = lime_explainer_reg.explain_instance(
        data_row=instance,
        predict_fn=predict_wrapper,
        num_features=10,
        num_samples=10000
    )

    return explanation.as_html()

# ======================================================
# DALEX
# ======================================================

def generate_dalex_classification(scaled_df, class_idx):

    explainer = dalex_explainers_class[class_idx]

    breakdown = explainer.predict_parts(
        scaled_df,
        type="break_down"
    )

    fig = breakdown.plot(show=False)

    html_plot = pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn"
    )

    return html_plot


def generate_dalex_regression(scaled_df):

    breakdown = dalex_explainer_reg.predict_parts(
        scaled_df,
        type="break_down"
    )

    fig = breakdown.plot(show=False)

    html_plot = pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn"
    )

    return html_plot

# ======================================================
# ELI5
# ======================================================

def generate_eli5_classification(scaled_df):

    exp = eli5.explain_prediction(
        classifier,
        scaled_df.values[0],
        feature_names=feature_names,
        target_names=[str(c) for c in classifier.classes_],
        top=10
    )

    html_full = eli5.format_as_html(exp)

    # hapus teks penjelasan ELI5
    html_clean = re.sub(
        r'Explained as:.*?Caveats:.*?</ol>',
        '',
        html_full,
        flags=re.S
    )

    return html_clean


def generate_eli5_regression(scaled_df):

    exp = eli5.explain_prediction(
        regressor,
        scaled_df.values[0],
        feature_names=feature_names,
        top=10
    )

    html_full = eli5.format_as_html(exp)

    table = re.search(r"<table.*?</table>", html_full, re.S)

    return table.group(0) if table else html_full

# ======================================================
# HTML GENERATOR
# ======================================================

def generate_xai_html(scaled_df,predicted_class,probabilities,prediction):

    class_idx = np.argmax(probabilities)

    shap_class = generate_shap_classification(scaled_df,class_idx)
    shap_reg   = generate_shap_regression(scaled_df)

    lime_class = generate_lime_classification(scaled_df)
    lime_reg   = generate_lime_regression(scaled_df)

    dalex_class = generate_dalex_classification(scaled_df,class_idx)
    dalex_reg   = generate_dalex_regression(scaled_df)

    eli5_class = generate_eli5_classification(scaled_df)
    eli5_reg   = generate_eli5_regression(scaled_df)

    classification_html = f"""
<h1>Classification Result</h1>
<h2>Class: {predicted_class}</h2>
<h3>Probability: {max(probabilities):.3f}</h3>

<h2>SHAP</h2>
<img src="data:image/png;base64,{shap_class}" width="900">

<h2>DALEX</h2>
{dalex_class}

<h2>LIME</h2>
{lime_class}

<h2>ELI5</h2>
{eli5_class}
"""

    regression_html = f"""
<h1>Regression Result</h1>
<h2>Predicted Value: {prediction:.3f}</h2>

<h2>SHAP</h2>
<img src="data:image/png;base64,{shap_reg}" width="900">

<h2>DALEX</h2>
{dalex_reg}

<h2>LIME</h2>
{lime_reg}

<h2>ELI5</h2>
{eli5_reg}
"""

    return classification_html,regression_html

# ======================================================
# GLOBAL STORAGE (FILE-BASED)
# ======================================================

def save_prediction_to_file(device_id, prediction_data):
    """
    Simpan prediksi ke file JSON per device
    """
    try:
        with predictions_lock:
            file_path = os.path.join(predictions_path, f"{device_id}.json")
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(prediction_data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"Error saving prediction for {device_id}: {str(e)}")
        return False

def load_prediction_from_file(device_id):
    """
    Baca prediksi dari file JSON per device
    """
    try:
        with predictions_lock:
            file_path = os.path.join(predictions_path, f"{device_id}.json")
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        return None
    except Exception as e:
        print(f"Error loading prediction for {device_id}: {str(e)}")
        return None

def list_all_devices():
    """
    Daftar semua file prediksi yang tersedia
    """
    try:
        with predictions_lock:
            devices = []
            if os.path.exists(predictions_path):
                for file in os.listdir(predictions_path):
                    if file.endswith(".json"):
                        device_id = file[:-5]  # Remove .json extension
                        devices.append(device_id)
            return devices
    except Exception as e:
        print(f"Error listing devices: {str(e)}")
        return []


# ======================================================
# DATABASE STORAGE (ADDITIONAL)
# ======================================================

def get_db_connection():
    return mysql.connector.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        connection_timeout=5
    )


def init_predictions_table():
    """
    Inisialisasi tabel penyimpanan prediksi di database.
    Tidak menghentikan aplikasi jika DB belum tersedia.
    """
    try:
        mydb = get_db_connection()
        mycursor = mydb.cursor()

        sql = f"""
        CREATE TABLE IF NOT EXISTS {DB_TABLE_TRANSACTION} (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            device_id VARCHAR(120) NOT NULL,
            type VARCHAR(50) NOT NULL,
            data_send LONGTEXT NOT NULL,
            value LONGTEXT NOT NULL,
            date_time DATETIME NOT NULL,
            user_key INT NOT NULL,
            INDEX idx_device_time (device_id, date_time),
            INDEX idx_date_time (date_time)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """

        mycursor.execute(sql)
        mydb.commit()

        mycursor.close()
        mydb.close()

        print(f"DB table ready: {DB_TABLE_TRANSACTION}")
    except Exception as e:
        print(f"Warning: DB table init failed: {str(e)}")


def build_transaction_enose_payload(prediction_data):
    """
    Bentuk payload untuk transaction_enose sesuai format yang diminta.
    """
    input_features = prediction_data["input_features"]
    data_send = [{name: float(value)} for name, value in zip(feature_names, input_features)]

    multiclass_raw = prediction_data.get("multiclass", "A")
    if isinstance(multiclass_raw, np.ndarray):
        multiclass_raw = multiclass_raw.item() if multiclass_raw.size == 1 else multiclass_raw[0]

    if isinstance(multiclass_raw, bytes):
        multiclass_raw = multiclass_raw.decode("utf-8", errors="ignore")

    if isinstance(multiclass_raw, str):
        multiclass_value = multiclass_raw
    else:
        multiclass_value = MULTICLASS_DECODE_MAP.get(int(multiclass_raw), "A")


    value = [{
        "Class": "Baik",
        "Score": [round(float(prediction_data["regression_value"]), 1)],
        "Multiclass": [multiclass_value]
    }]

    return {
        "device_id": prediction_data["device_id"],
        "type": DB_DEFAULT_TYPE,
        "data_send": data_send,
        "value": value,
        "date_time": prediction_data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "user_key": DB_DEFAULT_USER_KEY
    }


def save_prediction_to_db(prediction_data):
    """
    Simpan prediksi ke database.
    Fitur tambahan, tidak menggantikan penyimpanan file JSON.
    """
    try:
        transaction_payload = build_transaction_enose_payload(prediction_data)
        mydb = get_db_connection()
        mycursor = mydb.cursor()

        sql = f"""
        INSERT INTO {DB_TABLE_TRANSACTION}
        (device_id, type, data_send, value, date_time, user_key)
        VALUES (%s, %s, %s, %s, %s, %s)
        """

        check_sql = f"""
        SELECT COUNT(*)
        FROM {DB_TABLE_TRANSACTION}
        WHERE device_id = %s
          AND type = %s
          AND date_time = %s
        """

        parsed_date_time = datetime.strptime(transaction_payload["date_time"], "%Y-%m-%d %H:%M:%S")

        data_send_json = json.dumps(transaction_payload["data_send"], ensure_ascii=False)
        value_json = json.dumps(transaction_payload["value"], ensure_ascii=False)

        values = (
            transaction_payload["device_id"],
            transaction_payload["type"],
            data_send_json,
            value_json,
            parsed_date_time,
            int(transaction_payload["user_key"])
        )

        dedup_values = (
            transaction_payload["device_id"],
            transaction_payload["type"],
            parsed_date_time,
        )

        mycursor.execute(check_sql, dedup_values)
        existing_count = mycursor.fetchone()[0]

        if existing_count > 0:
            print(f"Skip duplicate DB insert for device: {transaction_payload['device_id']}")
            mycursor.close()
            mydb.close()
            return True

        mycursor.execute(sql, values)
        mydb.commit()

        mycursor.close()
        mydb.close()

        return True
    except Exception as e:
        print(f"Error saving prediction to DB for {prediction_data.get('device_id', 'unknown')}: {str(e)}")
        return False


# Inisialisasi tabel DB sekali saat startup.
init_predictions_table()

# ======================================================
# PREDICT
# ======================================================


# ======================================================
# XAI STRUCTURE
# ======================================================

def extract_top_features(feature_names, impacts, values=None, top_n=5):

    data = []

    for i, f in enumerate(feature_names):

        item = {
            "feature": f,
            "impact": float(impacts[i])
        }

        if values is not None:
            item["value"] = float(values[i])

        data.append(item)

    data = sorted(data, key=lambda x: abs(x["impact"]), reverse=True)

    return data[:top_n]

def shap_structured_classification(scaled_df, class_idx):

    shap_values = explainer_class(scaled_df)

    impacts = shap_values.values[0,:,class_idx]

    return extract_top_features(
        feature_names,
        impacts,
        scaled_df.values[0]
    )

def shap_structured_regression(scaled_df):

    shap_values = explainer_reg(scaled_df)

    impacts = shap_values.values[0]

    return extract_top_features(
        feature_names,
        impacts,
        scaled_df.values[0]
    )

def predict_proba_wrapper(x):

    x_df = pd.DataFrame(x, columns=feature_names)

    return classifier.predict_proba(x_df)

def lime_structured_classification(scaled_df):

    explanation = lime_explainer_class.explain_instance(
        scaled_df.values[0],
        predict_proba_wrapper,
        num_features=10,
        top_labels=1
    )

    label = explanation.top_labels[0]

    features = explanation.as_list(label=label)

    data = []

    for f, impact in features[:5]:

        data.append({
            "feature": f,
            "impact": float(impact)
        })

    return data

def predict_wrapper(x):

    x_df = pd.DataFrame(x, columns=feature_names)

    return regressor.predict(x_df)

def lime_structured_regression(scaled_df):

    explanation = lime_explainer_reg.explain_instance(
        scaled_df.values[0],
        predict_wrapper,
        num_features=10
    )

    features = explanation.as_list()

    data = []

    for f, impact in features[:5]:

        data.append({
            "feature": f,
            "impact": float(impact)
        })

    return data

def dalex_structured_classification(scaled_df, class_idx):

    explainer = dalex_explainers_class[class_idx]

    breakdown = explainer.predict_parts(
        scaled_df,
        type="break_down"
    )

    df = breakdown.result

    data = []

    for _, row in df.iterrows():

        feature = str(row["variable"])
        impact = float(row["contribution"])

        # filter baseline
        if feature.lower() in ["intercept", "prediction"]:
            continue

        # hilangkan nilai sensor
        feature = feature.split("=")[0].strip()

        data.append({
            "feature": feature,
            "impact": impact
        })

    # ambil top impact
    data = sorted(data, key=lambda x: abs(x["impact"]), reverse=True)[:5]

    return data

def dalex_structured_regression(scaled_df):

    breakdown = dalex_explainer_reg.predict_parts(
        scaled_df,
        type="break_down"
    )

    df = breakdown.result

    df = df[df.variable != "_baseline_"]

    data = []

    for _, r in df.head(5).iterrows():

        data.append({
            "feature": r["variable"],
            "impact": float(r["contribution"])
        })

    return data

def eli5_structured_classification(scaled_df, class_idx):

    exp = eli5.explain_prediction(
        classifier,
        scaled_df.values[0],
        feature_names=feature_names
    )

    # ambil class yang diprediksi
    target = exp.targets[class_idx]

    weights = target.feature_weights

    all_weights = weights.pos + weights.neg

    # urutkan berdasarkan pengaruh terbesar
    all_weights = sorted(
        all_weights,
        key=lambda x: abs(x.weight),
        reverse=True
    )

    data = []

    for w in all_weights:

        feature = str(w.feature)

        if feature.lower() in ["<bias>", "bias"]:
            continue

        data.append({
            "feature": feature,
            "impact": float(w.weight)
        })

        if len(data) >= 5:
            break

    return data

def eli5_structured_regression(scaled_df):

    exp = eli5.explain_prediction(
        regressor,
        scaled_df.values[0],
        feature_names=feature_names,
        top=10
    )

    weights = exp.targets[0].feature_weights

    all_weights = weights.pos + weights.neg

    all_weights = sorted(
        all_weights,
        key=lambda x: abs(x.weight),
        reverse=True
    )

    data = []

    for w in all_weights[:5]:

        data.append({
            "feature": w.feature,
            "impact": float(w.weight)
        })

    return data


@app.route("/enose_greentea/predict",methods=["POST"])
def predict():
    """
    Endpoint prediksi - menerima device_id dan data sensor
    
    Request JSON format:
    {
        "device_id": "e-nose_1",
        "data": [[sensor1, sensor2, ..., sensor10]]
    }
    """
    data = request.get_json()
    
    # Validasi device_id
    if 'device_id' not in data:
        return jsonify({
            "status": "error",
            "error": "Missing device_id in request"
        }), 400
    
    device_id = data['device_id']
    
    if 'data' not in data:
        return jsonify({
            "status": "error",
            "error": "Missing data in request"
        }), 400

    input_df = pd.DataFrame(data["data"], columns=feature_names)
    input_data = input_df.values

    scaled = scaler.transform(input_df)
    scaled = np.clip(scaled,0,10)

    scaled_df = pd.DataFrame(scaled,columns=feature_names)

    class_pred = classifier.predict(scaled_df)[0]
    class_proba = classifier.predict_proba(scaled_df)[0]
    class_idx = np.argmax(class_proba)

    reg_pred = regressor.predict(scaled_df)[0]
    multiclass_pred = MULTICLASS_DECODE_MAP.get(int(class_pred), "A")

    xai_class,xai_reg = generate_xai_html(
        scaled_df,
        class_pred,
        class_proba,
        reg_pred
    )
    xai_structured = {
        "classification":{
            "shap": shap_structured_classification(scaled_df, class_idx),
            "lime": lime_structured_classification(scaled_df),
            "dalex": dalex_structured_classification(scaled_df, class_idx),
            "eli5": eli5_structured_classification(scaled_df, class_idx)
        },
        "regression":{
            "shap": shap_structured_regression(scaled_df),
            "lime": lime_structured_regression(scaled_df),
            "dalex": dalex_structured_regression(scaled_df),
            "eli5": eli5_structured_regression(scaled_df)
        }
    }

    prediction_data = {
        "device_id": device_id,
        "input_features":input_data[0].tolist(),
        "classification":str(class_pred),
        "regression_value":float(reg_pred),
        "multiclass": str(multiclass_pred),
        "xai_classification_html":xai_class,
        "xai_regression_html":xai_reg,
        "xai_structured": xai_structured,
        "timestamp":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status":"success"
    }
    
    # Simpan ke file JSON
    save_success = save_prediction_to_file(device_id, prediction_data)
    
    if save_success:
        print(f"✅ Prediction saved for device: {device_id}")
    else:
        print(f"❌ Failed to save prediction for device: {device_id}")

    # Simpan juga ke DB tanpa mengubah alur JSON/file yang sudah ada.
    db_save_success = save_prediction_to_db(prediction_data)
    if db_save_success:
        print(f"✅ Prediction inserted to DB for device: {device_id}")
    else:
        print(f"⚠️ DB insert failed for device: {device_id}")

    return jsonify({
        "device_id": device_id,
        "classification":str(class_pred),
        "regression_value":float(reg_pred),
        "status":"success"
    })


# ======================================================
# LATEST
# ======================================================

@app.route("/enose_greentea/latest",methods=["GET"])
def latest():
    """
    Endpoint untuk ambil prediksi terakhir per device
    
    Query parameter:
    - device_id: ID device yang akan diambil datanya (wajib)
    
    Response: JSON dengan seluruh data prediksi termasuk XAI
    """
    device_id = request.args.get('device_id')
    
    if not device_id:
        return jsonify({
            "status": "error",
            "error": "Missing device_id parameter"
        }), 400
    
    prediction = load_prediction_from_file(device_id)
    
    if prediction is None:
        return jsonify({
            "status": "no data",
            "error": f"No prediction data for device: {device_id}",
            "device_id": device_id
        }), 404

    return jsonify(prediction)

# ======================================================
# DEVICES LIST
# ======================================================

@app.route("/enose_greentea/devices", methods=["GET"])
def devices():
    """
    Endpoint untuk list semua device yang memiliki prediksi
    
    Response: JSON dengan array device_id
    """
    device_list = list_all_devices()
    
    return jsonify({
        "devices": device_list,
        "count": len(device_list),
        "status": "success"
    })


# ======================================================
# HEALTH
# ======================================================

@app.route("/enose_greentea/health",methods=["GET"])
def health():

    return jsonify({
        "status":"running",
        "timestamp":datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })


# ======================================================
# ======================================================
# API_LAMA MERGED SECTION - DO NOT EDIT
# ======================================================
# ======================================================

# E-nose Daging Sapi
model_meat_classification = dir_path + '/model/knn_e-nose_meat_classification_model.sav'
model_meat_regression = dir_path + '/model/knn_e-nose_meat_regression_model.sav'
scaler_meat_dir = dir_path + '/model/scaler_meat.sav'

# Punya Tora
model_jk_classification = dir_path + '/model/jenis_kelamin_model.sav'

# E-nose tea
model_tea_classification = dir_path + '/model/e-nose_greentea_classification_model.sav'
classifier_tea = joblib.load(model_tea_classification)
model_tea_regression = dir_path + '/model/e-nose_greentea_regression_model.sav'
regressor_tea = joblib.load(model_tea_regression)
scaler_tea_dir = dir_path + '/model/greentea_scaler.sav'
scaler_tea = joblib.load(scaler_tea_dir)
model_tea_multiclass = dir_path + '/model/e-nose_greentea_multiclass_model.sav'
multiclass_tea = joblib.load(model_tea_multiclass)
df_tea = pd.read_excel(dir_path + '/data/Dataset T-Nose 2024.xlsx')

app.config['SECRET_KEY'] = 'eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJwdWJsaWNfaWQiOiI5OTRlZmIxNi01N2Y3LTQwZmItYTgyZi1kYmFhNGZiYTUwODEiLCJleHAiOjE2NjA5NzIyNjF9.oKQl5BMeQq1RGsHvqG2ROBn0Qb3iYyNpphOGZpG0oKk'


def getLabel(x):
    if(x==1):
        res='excellent'
    elif(x==2):
        res='good'
    elif(x==3):
        res='acceptable'
    else:
        res='spoiled'
    return res


def sinkronisasi_tvc_meat(kelas, tvc):
    if kelas=='excellent':
        if tvc > 3:
            tvc = [2.99]
    elif kelas=='good':
        if tvc < 3 or tvc > 4:
            tvc = [3.99]
    elif kelas=='acceptable':
        if tvc < 4 or tvc > 5:
            tvc = [4.99]
    elif kelas == 'spoiled':
        if tvc < 5:
            tvc = [5.0]
    return tvc


def sinkronisasi_tvc_seafood(kelas, tvc):
    if kelas=='good':
        if tvc > 4:
            tvc = [3.99]
    elif kelas=='acceptable':
        if tvc < 4 or tvc > 5:
            tvc = [4.99]
    elif kelas=='marginal':
        if tvc < 5 or tvc > 5.7:
            tvc = [5.69]
    elif kelas == 'spoiled':
        if tvc < 5.7:
            tvc = [5.7]
    return tvc


def xai_green_tea(data,device_id):
    df = df_tea.dropna(subset=['Class','Score','Kategori'])
    features = (df.loc[:, ['MQ3','TGS822','TGS2602','MQ5','MQ138', 'TGS2620']])
    label_diskrit = (df['Class'])
    X_train, X_test, y_train, y_test = train_test_split(features, label_diskrit, test_size=0.3, random_state=0)
    X_train = scaler_tea.transform(X_train)

    feature_names = ['Alcohol', 'Organic solvent vapors', 'VOCs, ammonia, H2S', 'Butane, propane,methane', 'Toluene, acetone, alcohol, hydrogen', 'Alcohol Organic Vapor']
    class_names = ['0','1']
    lime_explainer = lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )
    explanation = lime_explainer.explain_instance(
    data_row=data, predict_fn=multiclass_tea.predict_proba, top_labels=1, num_features=6)
    explanation.save_to_file("/home/intsys-repository.telkomuniversity.ac.id/public_html/apps/end_point"+"/explanation_kualitas_"+device_id+".html")

    class_names = ['A','C','D','E','F']
    lime_explainer = lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )
    explanation = lime_explainer.explain_instance(
    data_row=data, predict_fn=multiclass_tea.predict_proba, top_labels=1, num_features=6)
    explanation.save_to_file("/home/intsys-repository.telkomuniversity.ac.id/public_html/apps/end_point"+"/explanation_kategori_"+device_id+".html")

    lime_explainer = lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        mode='regression'
    )
    explanation = lime_explainer.explain_instance(
    data_row=data, predict_fn=multiclass_tea.predict_proba, top_labels=1, num_features=6)
    explanation.save_to_file("/home/intsys-repository.telkomuniversity.ac.id/public_html/apps/end_point"+"/explanation_organoleptik_"+device_id+".html")


def insert_transaction(user_key, device_id, type, data_send, value):
    mydb = mysql.connector.connect(
      host="localhost",
      user="endpoint",
      password="rahasial3p0",
      database="endpoint"
    )

    mycursor = mydb.cursor()

    sql = "INSERT INTO transaction_enose (user_key, device_id, type, data_send, value) VALUES (%s, %s, %s, %s, %s)"
    val = (user_key, device_id, type, data_send, value)
    mycursor.execute(sql, val)

    mydb.commit()

    print(mycursor.rowcount, "record inserted.")


def insert_transaction_object(user_key, device_id, type, value):
    mydb = mysql.connector.connect(
      host="localhost",
      user="endpoint",
      password="rahasial3p0",
      database="endpoint"
    )

    mycursor = mydb.cursor()

    sql = "INSERT INTO transaction_object_detection (user_key, device_id, type, value) VALUES (%s, %s, %s, %s)"
    val = (user_key, device_id, type, value)
    mycursor.execute(sql, val)

    mydb.commit()

    print(mycursor.rowcount, "record inserted.")


def get_chatID(device_id):
    mydb = mysql.connector.connect(
      host="localhost",
      user="endpoint",
      password="rahasial3p0",
      database="endpoint"
    )
    print('alat:',device_id)
    mycursor = mydb.cursor()

    mycursor.execute("SELECT DISTINCT chatID FROM user AS u JOIN device_user_mapping AS dum ON u.user_name=dum.user_name JOIN device AS d ON dum.device_id=d.device_id WHERE d.device_id=%s", (device_id,))
    myresult = mycursor.fetchall()

    for x in myresult:
        print(x)

    mycursor.close()
    mydb.close()

    return myresult


@app.route('/', methods = ['GET', 'POST'])
def home():
    if(request.method == 'GET'):
        data = "Welcome to electronic nose API"
        return jsonify({'data': data})


@app.route('/home/<int:num>', methods = ['GET'])
def disp(num):
    return jsonify({'data': num**2})


@app.route('/enose_meat', methods=['POST'])
def process_json_meat():
    content_type = request.headers.get('Content-Type')
    token = request.headers.get('x-access-token')
    if(token == app.config['SECRET_KEY']):
        if (content_type == 'application/json'):
            json_req = request.json
            data=[]
            for i in json_req['data']:
                data.append(i)

            df = pd.DataFrame(data, columns = ['MQ136','MQ137','MQ5','MQ8'])
            print(df)
            features = scaler_meat.transform(df)
            hasil = pd.DataFrame(columns = ['class','TVC'])
            for feat in features:
                feat = np.array([feat])
                meat_class = getLabel(classifier_meat.predict(feat))
                tvc = sinkronisasi_tvc_meat(meat_class,regressor_meat.predict(feat))
                tvc = tvc[0]
                new_row = {'class':meat_class,'TVC':tvc}
                hasil = hasil.append(new_row,ignore_index=True)
            json_rep = hasil.to_json(orient='index')
            print(json_rep)
            return json_rep
        else:
            return jsonify({'response':'Content-Type not supported!'})
    else:
        return jsonify({'response':'Invalid token!'})


@app.route('/enose_seafood', methods=['POST'])
def process_json_seafood():
    content_type = request.headers.get('Content-Type')
    token = request.headers.get('x-access-token')
    if(token == app.config['SECRET_KEY']):
        if (content_type == 'application/json'):
            json_req = request.json
            data=[]
            for i in json_req['data']:
                data.append(i)

            df = pd.DataFrame(data, columns = ['MQ136','MQ137','MQ5','MQ8'])
            print(df)
            features = scaler_seafood.transform(df)
            hasil = pd.DataFrame(columns = ['class','TVC'])
            for feat in features:
                feat = np.array([feat])
                seafood_class = classifier_seafood.predict(feat)
                tvc = sinkronisasi_tvc_seafood(seafood_class,regressor_seafood.predict(feat))
                tvc = tvc[0]
                new_row = {'class':seafood_class[0],'TVC':tvc}
                hasil = hasil.append(new_row,ignore_index=True)
                hasil = pd.concat(hasil,new_row)
            json_rep = hasil.to_json(orient='index')
            data_send = df.to_json(orient="records")
            insert_transaction(token, 'seafood', data_send, json_rep)
            print(json_rep)
            return json_rep
        else:
            return jsonify({'response':'Content-Type not supported!'})
    else:
        return jsonify({'response':'Invalid token!'})


@app.route('/enose_greentea', methods=['GET', 'POST'])
def process_json_greentea():
    content_type = request.headers.get('Content-Type')
    token = request.headers.get('x-access-token')
    device_id = request.headers.get('User-Agent')
    print(content_type)
    print(token)
    if(token == app.config['SECRET_KEY']):
        if (content_type == 'application/json'):
            json_req = request.json
            print(json_req)
            data=[]
            for i in json_req['data']:
                data.append(i)

            df = pd.DataFrame(data, columns =['MQ3','TGS822','TGS2602','MQ5','MQ138', 'TGS2620'])
            print(df)
            features = scaler_tea.transform(df)
            hasil = pd.DataFrame(columns = ['Class','Score'])
            for feat in features:
                feat = np.array([feat])
                greentea_class = classifier_tea.predict(feat)
                score = regressor_tea.predict(feat)
                greentea_multiclass = multiclass_tea.predict(feat)
                if(greentea_class==0):
                    greentea_class='Baik'
                else:
                    greentea_class='Cacat Mutu'
                new_row = {'Class':greentea_class,'Multiclass':greentea_multiclass,'Score':score}
                hasil = pd.concat([hasil, pd.DataFrame([new_row])])
            xai_green_tea(feat[0],device_id)
            json_rep = hasil.to_json(orient='index')
            data_send = df.to_json(orient="records")
            insert_transaction(token, device_id, 'greentea', data_send, json_rep)
            print('hasil: ',hasil)
            print('json_rep: ',json_rep)
            print('data_send: ',data_send)
            return json_rep
        else:
            return jsonify({'response':'Content-Type not supported!'})
    else:
        return jsonify({'response':'Invalid token!'})


@app.route('/object_detection', methods=['GET', 'POST'])
def process_json_object_detection():
    content_type = request.headers.get('Content-Type')
    token = request.headers.get('x-access-token')
    device_id = request.headers.get('User-Agent')
    print(content_type)
    if(token == app.config['SECRET_KEY']):
        if (content_type == 'application/json'):
            json_req = request.json
            print(json_req)
            data=[]
            for i in json_req['data']:
                data.append(i)
                insert_transaction_object(token, device_id, i[0],i[1])

            print('data:',data)
            df = pd.DataFrame(data, columns =['type','value'])
            print('df:',df)
            return jsonify({'response':'success!'})
        else:
            return jsonify({'response':'Content-Type not supported!'})
    else:
        return jsonify({'response':'Invalid token!'})


@app.route('/object_chatid', methods=['GET', 'POST'])
def process_get_chatID():
    content_type = request.headers.get('Content-Type')
    token = request.headers.get('x-access-token')
    device_id = request.headers.get('User-Agent')
    if(token == app.config['SECRET_KEY']):
        hasil = get_chatID(device_id)
        return jsonify({'response':hasil})
    else:
        return jsonify({'response':'Invalid token!'})


# ======================================================
# START
# ======================================================


if __name__ == '__main__':
    #website_url = 'intsys-repository.telkomuniversity.ac.id:8080'
    website_url = '10.251.251.172:8080'
    #website_url = '127.0.0.1:8080'
    app.config['SERVER_NAME'] = website_url
    app.run()
