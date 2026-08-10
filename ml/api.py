"""
TexTwin AI
Python ML API Service
"""

from flask import Flask, request, jsonify

from textwin_ai import TexTwinAI


app = Flask(__name__)

ai = TexTwinAI()


@app.get("/health")
def health():

    return jsonify({
        "status": "OK",
        "service": "TexTwin AI",
        "version": "1.0.0"
    })


@app.post("/predict")
def predict():

    try:

        data = request.get_json()

        required = [
            "Temperature",
            "Vibration",
            "RPM",
            "Humidity",
            "Power",
            "Running_Hours"
        ]

        missing = [
            field
            for field in required
            if field not in data
        ]

        if missing:

            return jsonify({
                "success": False,
                "message": "Missing sensor fields",
                "missing": missing
            }), 400

        result = ai.predict(

            temperature=float(data["Temperature"]),

            vibration=float(data["Vibration"]),

            rpm=int(data["RPM"]),

            humidity=float(data["Humidity"]),

            power=float(data["Power"]),

            running_hours=float(
                data["Running_Hours"]
            )
        )

        return jsonify({
            "success": True,
            "data": result
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=8000,
        debug=False
    )