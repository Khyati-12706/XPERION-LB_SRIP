from flask import Flask, jsonify
import random
import time

app = Flask(__name__)

@app.route("/")
def home():
    return jsonify({
        "status": "running",
        "server": "load-balancer-app",
        "timestamp": time.time()
    })

@app.route("/health")
def health():
    return jsonify({"status": "healthy"})

@app.route("/metrics-sim")
def metrics():
    # Simulates real server metrics
    return jsonify({
        "cpu":          round(random.uniform(0.3, 0.9), 3),
        "ram":          round(random.uniform(0.4, 0.85), 3),
        "latency_ms":   round(random.uniform(20, 150), 2),
        "requests_sec": round(random.uniform(50, 250), 1),
        "energy_w":     round(random.uniform(100, 240), 2)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)