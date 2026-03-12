import json, os
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE, "output", "top_rules.json")) as f:
    TOP_RULES = json.load(f)

with open(os.path.join(BASE, "output", "metadata.json")) as f:
    META = json.load(f)

with open(os.path.join(BASE, "output", "feature_meta.json")) as f:
    FEATURE_META = json.load(f)

MODEL = joblib.load(os.path.join(BASE, "output", "model.pkl"))


@app.route("/")
def index():
    return render_template("index.html", meta=META, rules=TOP_RULES[:20])


@app.route("/api/rules")
def api_rules():
    return jsonify(TOP_RULES)


@app.route("/api/meta")
def api_meta():
    return jsonify(META)


@app.route("/api/feature_meta")
def api_feature_meta():
    return jsonify({
        "item_columns": FEATURE_META["item_columns"],
        "target_item": META["target_item"]
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    bought = set(data.get("items", []))

    all_cols = FEATURE_META["feature_columns"]
    item_cols = set(FEATURE_META["item_columns"])
    top_rules = FEATURE_META["top_rules"]

    row = {col: int(col in bought) for col in all_cols if col in item_cols}

    for rule in top_rules:
        ant = set(rule["antecedents"])
        row[rule["col"]] = int(ant.issubset(bought))

    vec = np.array([[row.get(col, 0) for col in all_cols]])

    prob = float(MODEL.predict_proba(vec)[0][1])
    prediction = prob >= 0.5

    return jsonify({
        "probability": round(prob, 4),
        "prediction": prediction,
        "target_item": META["target_item"]
    })


@app.route("/output/plots/<path:filename>")
def serve_plot(filename):
    plots_dir = os.path.join(BASE, "output", "plots")
    return send_from_directory(plots_dir, filename)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
