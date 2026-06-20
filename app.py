# Deeva Jain | 0827CI231032

from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# =========================
# LOAD MODEL + FEATURES
# =========================

model = joblib.load("laptop_price_model_v3.pkl")
features = joblib.load("features_v3.pkl")


# =========================
# BADGE FUNCTION
# =========================

def get_badge(price):

    if price < 50000:
        return "📚 Student Warrior"

    elif price < 90000:
        return "⚡ Productivity Beast"

    elif price < 140000:
        return "🔥 Power User"

    else:
        return "🎮 Gaming Monster"


# =========================
# HOME ROUTE
# =========================

@app.route('/')
def home():

    return render_template(
        "index.html",
        prediction_text="",
        badge="",
        form_data={}
    )


# =========================
# PREDICT ROUTE
# =========================

@app.route('/predict', methods=['POST'])
def predict():

    try:

        data = {

            "brand": request.form.get("brand"),

            "Ram": float(request.form.get("Ram", 8)),
            "ROM": float(request.form.get("ROM", 512)),

            "Ram_type": request.form.get("Ram_type"),
            "ROM_type": request.form.get("ROM_type"),

            "Cores": float(request.form.get("Cores", 4)),
            "Threads": float(request.form.get("Threads", 8)),

            "PPI": float(request.form.get("PPI", 141)),

            "spec_rating": float(
                request.form.get("spec_rating", 70)
            ),

            "CPU_Score": float(
                request.form.get("CPU_Score", 60)
            ),

            "GPU_Score": float(
                request.form.get("GPU_Score", 40)
            ),

            "OS": request.form.get("OS"),

            "warranty": float(
                request.form.get("warranty", 1)
            )
        }

        # Convert to DataFrame
        input_df = pd.DataFrame([data])

        # Same encoding as training
        input_encoded = pd.get_dummies(
            input_df,
            columns=[
                "brand",
                "Ram_type",
                "ROM_type",
                "OS"
            ]
        )

        # Match training columns
        final_input = input_encoded.reindex(
            columns=features,
            fill_value=0
        )

        # Prediction
        pred_log = model.predict(final_input)[0]

        # Reverse log transformation
        prediction = np.expm1(pred_log)

        # Badge
        badge = get_badge(prediction)

        return render_template(
            "index.html",
            prediction_text=f"💰 Predicted Price: ₹{int(prediction):,}",
            badge=badge,
            form_data=request.form
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction_text=f"❌ Error: {str(e)}",
            badge="",
            form_data=request.form
        )


# =========================
# RUN APP
# =========================

if __name__ == "__main__":
    app.run(debug=True)