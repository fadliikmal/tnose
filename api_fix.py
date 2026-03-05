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


app = Flask(__name__)
CORS(app)

# ======================================================
# PATH
# ======================================================

dir_path = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.join(dir_path, "model")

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
# GLOBAL STORAGE
# ======================================================

last_prediction = None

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


@app.route("/predict",methods=["POST"])
def predict():

    global last_prediction

    data = request.get_json()

    input_data = np.array(data["data"])

    scaled = scaler.transform(input_data)
    scaled = np.clip(scaled,0,10)

    scaled_df = pd.DataFrame(scaled,columns=feature_names)

    class_pred = classifier.predict(scaled_df)[0]
    class_proba = classifier.predict_proba(scaled_df)[0]
    class_idx = np.argmax(class_proba)

    reg_pred = regressor.predict(scaled_df)[0]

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

    last_prediction = {
        "input_features":input_data[0].tolist(),
        "classification":str(class_pred),
        "regression_value":float(reg_pred),
        "xai_classification_html":xai_class,
        "xai_regression_html":xai_reg,
        "xai_structured": xai_structured,
        "timestamp":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status":"success"
    }

    return jsonify({
        "classification":str(class_pred),
        "regression_value":float(reg_pred),
        "status":"success"
    })


# ======================================================
# LATEST
# ======================================================

@app.route("/latest",methods=["GET"])
def latest():

    global last_prediction

    if last_prediction is None:
        return jsonify({"status":"no data"}),404

    return jsonify(last_prediction)


# ======================================================
# HEALTH
# ======================================================

@app.route("/health",methods=["GET"])
def health():

    return jsonify({
        "status":"running",
        "timestamp":datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })


# ======================================================
# START
# ======================================================

if __name__ == "__main__":

    print("T-NOSE XAI API STARTED")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )