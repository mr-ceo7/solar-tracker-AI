import os
import json
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string, send_file
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor

app = Flask(__name__)

# ═══════════════════════════════════════════════════════════
#  PREMIUM GLASSMORPHIC HTML TEMPLATE
# ═══════════════════════════════════════════════════════════

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Helios-AI Training Studio</title>
  <style>
    :root {
      --bg-color: #080c14;
      --panel-bg: rgba(15, 23, 42, 0.75);
      --border-color: rgba(168, 85, 247, 0.2);
      --glow-color: #a855f7;
      --text-color: #f8fafc;
      --text-muted: #64748b;
      --accent-color: #0ea5e9;
    }
    body {
      background-color: var(--bg-color);
      color: var(--text-color);
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      margin: 0;
      padding: 30px 20px;
      display: flex;
      flex-direction: column;
      align-items: center;
      min-height: 100vh;
    }
    .container {
      width: 100%;
      max-width: 750px;
    }
    header {
      text-align: center;
      margin-bottom: 40px;
    }
    h1 {
      font-size: 2.8rem;
      margin: 0;
      background: linear-gradient(135deg, #a855f7 0%, #0ea5e9 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      filter: drop-shadow(0 0 15px rgba(168, 85, 247, 0.25));
    }
    .subtitle {
      color: var(--text-muted);
      margin-top: 8px;
      font-size: 1.1rem;
    }
    .panel {
      background: var(--panel-bg);
      border: 1px solid var(--border-color);
      border-radius: 20px;
      padding: 32px;
      margin-bottom: 28px;
      backdrop-filter: blur(16px);
      box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.5);
    }
    h2 {
      margin-top: 0;
      font-size: 1.4rem;
      color: var(--glow-color);
      border-bottom: 1px solid var(--border-color);
      padding-bottom: 12px;
    }
    .form-group {
      margin-bottom: 24px;
    }
    label {
      display: block;
      font-weight: 600;
      margin-bottom: 8px;
      color: var(--text-color);
    }
    select {
      width: 100%;
      background-color: #0f172a;
      border: 1px solid var(--border-color);
      border-radius: 8px;
      color: white;
      padding: 12px;
      font-size: 1rem;
      outline: none;
      cursor: pointer;
    }
    .btn {
      background: linear-gradient(135deg, #a855f7 0%, #0ea5e9 100%);
      border: none;
      color: white;
      padding: 14px 28px;
      border-radius: 8px;
      cursor: pointer;
      font-weight: bold;
      transition: all 0.2s ease;
      display: inline-block;
      text-decoration: none;
      box-shadow: 0 0 15px rgba(168, 85, 247, 0.25);
      text-align: center;
      width: 100%;
      box-sizing: border-box;
      font-size: 1rem;
    }
    .btn:hover {
      transform: translateY(-2px);
      box-shadow: 0 0 25px rgba(168, 85, 247, 0.45);
    }
    .btn-danger {
      background: linear-gradient(135deg, #334155 0%, #1e293b 100%);
      box-shadow: 0 0 12px rgba(51, 65, 85, 0.2);
    }
    .btn-danger:hover {
      box-shadow: 0 0 20px rgba(51, 65, 85, 0.4);
    }
    .file-input {
      display: none;
    }
    .file-label {
      border: 2px dashed var(--border-color);
      border-radius: 12px;
      padding: 30px;
      display: flex;
      flex-direction: column;
      align-items: center;
      cursor: pointer;
      transition: all 0.2s ease;
      background: rgba(15, 23, 42, 0.4);
    }
    .file-label:hover {
      border-color: var(--glow-color);
      background: rgba(15, 23, 42, 0.6);
    }
    .file-label span {
      margin-top: 12px;
      color: var(--text-muted);
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 16px;
      margin-bottom: 24px;
    }
    .metric-card {
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid var(--border-color);
      padding: 16px;
      border-radius: 8px;
      text-align: center;
    }
    .metric-val {
      font-size: 1.6rem;
      font-weight: bold;
      color: var(--glow-color);
      margin-bottom: 4px;
    }
    .metric-label {
      font-size: 0.85rem;
      color: var(--text-muted);
    }
    .table-wrapper {
      max-height: 250px;
      overflow-y: auto;
      border: 1px solid var(--border-color);
      border-radius: 8px;
      margin-top: 16px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
    }
    th, td {
      border-bottom: 1px solid var(--border-color);
      padding: 10px;
      text-align: left;
      font-size: 0.9rem;
    }
    th {
      color: var(--glow-color);
      background-color: #0f172a;
      position: sticky;
      top: 0;
    }
    pre {
      background-color: #020617;
      border: 1px solid var(--border-color);
      padding: 16px;
      border-radius: 8px;
      overflow-x: auto;
      color: #a855f7;
      max-height: 250px;
      font-size: 0.85rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Helios-AI Studio</h1>
      <p class="subtitle">Edge AI Tracking Calibration Engine</p>
    </header>

    {% if not trained %}
    <div class="panel">
      <h2>Upload Dataset & Select AI Model</h2>
      <form action="/train" method="POST" enctype="multipart/form-data">
        <div class="form-group">
          <label class="file-label">
            <svg style="width: 54px; height: 54px; fill: var(--text-muted);" viewBox="0 0 24 24">
              <path d="M19.35 10.04C18.67 6.59 15.64 4 12 4 9.11 4 6.6 5.64 5.35 8.04 2.34 8.36 0 10.91 0 14c0 3.31 2.69 6 6 6h13c2.76 0 5-2.24 5-5 0-2.64-2.05-4.78-4.65-4.96zM14 13v4h-4v-4H7l5-5 5 5h-3z"/>
            </svg>
            <span id="file-name-display">Drop tracker_data.csv here or click to upload</span>
            <input type="file" name="csv_file" class="file-input" id="csv_file" required onchange="updateFileName()">
          </label>
        </div>

        <div class="form-group">
          <label for="model_type">Regression Algorithm</label>
          <select name="model_type" id="model_type">
            <option value="linear">Multivariate Linear Regression</option>
            <option value="mlp">Multi-layer Perceptron (MLP) Neural Network</option>
          </select>
        </div>

        <button type="submit" class="btn">Execute Machine Learning Pipeline</button>
      </form>
    </div>
    {% else %}
    <div class="panel">
      <h2>Model Evaluation & Validation Metrics</h2>
      
      <div class="metrics">
        <div class="metric-card">
          <div class="metric-val">{{ r2_h }} / {{ r2_v }}</div>
          <div class="metric-label">R&sup2; Score (H / V)</div>
        </div>
        <div class="metric-card">
          <div class="metric-val">{{ mae_h }}&deg; / {{ mae_v }}&deg;</div>
          <div class="metric-label">Mean Absolute Error (H / V)</div>
        </div>
      </div>

      <h2>Actual vs. Predicted Angles</h2>
      <div class="table-wrapper">
        <table>
          <thead>
            <tr>
              <th>Sample #</th>
              <th>Actual (H/V)</th>
              <th>Predicted (H/V)</th>
              <th>Error (H/V)</th>
            </tr>
          </thead>
          <tbody>
            {% for r in results_table %}
            <tr>
              <td>{{ r.idx }}</td>
              <td>{{ r.actual }}</td>
              <td>{{ r.pred }}</td>
              <td>{{ r.err }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>

    <div class="panel">
      <h2>Download Edge Parameters</h2>
      <p style="margin-bottom: 20px; color: var(--text-muted); font-size: 0.95rem;">
        Save the parameter file below and drag-and-drop it directly into your Helios-AI Control Center web portal. No code compilation needed!
      </p>
      <a href="/download" class="btn" style="margin-bottom: 20px;">Download model_params.json</a>
      <a href="/" class="btn btn-danger">Train Another Model</a>

      <h2 style="margin-top: 30px;">Model Parameters Preview</h2>
      <pre><code>{{ params_preview }}</code></pre>
    </div>
    {% endif %}

    <div style="text-align: center; color: var(--text-muted); font-size: 0.85rem; margin-top: 20px;">
      YSK 2026 Predictive Solar Optimization | Kisii School
    </div>
  </div>

  <script>
    function updateFileName() {
      const fileInput = document.getElementById('csv_file');
      const nameDisplay = document.getElementById('file-name-display');
      if (fileInput.files.length > 0) {
        nameDisplay.textContent = fileInput.files[0].name;
      }
    }
  </script>
</body>
</html>
"""

# ═══════════════════════════════════════════════════════════
#  FLASK ROUTING LOGIC
# ═══════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, trained=False)

@app.route('/train', methods=['POST'])
def train():
    if 'csv_file' not in request.files:
        return "No file uploaded", 400
    
    file = request.files['csv_file']
    model_type = request.form.get('model_type', 'linear')
    
    if file.filename == '':
        return "Empty file uploaded", 400
    
    # Load dataset
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return f"Failed to parse CSV file: {e}", 400
    
    # Check headers
    required_cols = ['posH', 'posV', 'tl', 'tr', 'bl', 'br']
    for c in required_cols:
        if c not in df.columns:
            return f"Missing required column in CSV: {c}", 400
            
    # Calculate normalized LDR inputs to maintain intensity invariance
    ldr_sum = df['tl'] + df['tr'] + df['bl'] + df['br']
    # Avoid division by zero
    ldr_sum = ldr_sum.replace(0, 1.0)
    
    df['n_tl'] = df['tl'] / ldr_sum
    df['n_tr'] = df['tr'] / ldr_sum
    df['n_bl'] = df['bl'] / ldr_sum
    df['n_br'] = df['br'] / ldr_sum
    
    # Prepare features and targets
    X = df[['n_tl', 'n_tr', 'n_bl', 'n_br']].values
    y = df[['posH', 'posV']].values
    
    params_dict = {}
    
    if model_type == 'linear':
        model = LinearRegression()
        model.fit(X, y)
        
        y_pred = model.predict(X)
        
        # Format model_params
        # Intercept, weights from n_tl, n_tr, n_bl, n_br
        params_dict = {
            "model_type": "linear",
            "w_h": [
                float(model.intercept_[0]),
                float(model.coef_[0][0]),
                float(model.coef_[0][1]),
                float(model.coef_[0][2]),
                float(model.coef_[0][3])
            ],
            "w_v": [
                float(model.intercept_[1]),
                float(model.coef_[1][0]),
                float(model.coef_[1][1]),
                float(model.coef_[1][2]),
                float(model.coef_[1][3])
            ]
        }
    else: # MLP Neural Network
        # Fit multi-output MLP regressor matching C++ layouts (4 inputs -> 8 hidden neurons -> 2 outputs)
        model = MLPRegressor(
            hidden_layer_sizes=(8,),
            activation='relu',
            solver='lbfgs',
            max_iter=5000,
            random_state=42
        )
        model.fit(X, y)
        y_pred = model.predict(X)
        
        # Format MLP arrays to nested list format
        w1 = model.coefs_[0].T.tolist()        # transpose shape (4,8) to (8,4)
        b1 = model.intercepts_[0].tolist()     # shape (8,)
        w2 = model.coefs_[1].T.tolist()        # transpose shape (8,2) to (2,8)
        b2 = model.intercepts_[1].tolist()     # shape (2,)
        
        params_dict = {
            "model_type": "mlp",
            "w1": w1,
            "b1": b1,
            "w2": w2,
            "b2": b2
        }

    # Compute evaluation statistics
    r2_h = float(np.clip(1.0 - (np.sum((y[:, 0] - y_pred[:, 0])**2) / np.sum((y[:, 0] - np.mean(y[:, 0]))**2)), 0.0, 1.0))
    r2_v = float(np.clip(1.0 - (np.sum((y[:, 1] - y_pred[:, 1])**2) / np.sum((y[:, 1] - np.mean(y[:, 1]))**2)), 0.0, 1.0))
    
    mae_h = float(np.mean(np.abs(y[:, 0] - y_pred[:, 0])))
    mae_v = float(np.mean(np.abs(y[:, 1] - y_pred[:, 1])))
    
    # Save parameters to a temporary path
    temp_path = '/tmp/model_params.json'
    with open(temp_path, 'w') as f:
        json.dump(params_dict, f, indent=2)
        
    # Format actual vs prediction table (first 25 samples for visualization safety)
    results_table = []
    for idx, (act, prd) in enumerate(zip(y[:40], y_pred[:40])):
        err_h = abs(act[0] - prd[0])
        err_v = abs(act[1] - prd[1])
        results_table.append({
            "idx": idx + 1,
            "actual": f"{int(act[0])}&deg; / {int(act[1])}&deg;",
            "pred": f"{int(prd[0])}&deg; / {int(prd[1])}&deg;",
            "err": f"{err_h:.1f}&deg; / {err_v:.1f}&deg;"
        })
        
    preview = json.dumps(params_dict, indent=2)
    
    return render_template_string(
        HTML_TEMPLATE,
        trained=True,
        r2_h=f"{r2_h:.3f}",
        r2_v=f"{r2_v:.3f}",
        mae_h=f"{mae_h:.1f}",
        mae_v=f"{mae_v:.1f}",
        results_table=results_table,
        params_preview=preview
    )

@app.route('/download')
def download():
    path = '/tmp/model_params.json'
    if not os.path.exists(path):
        return "Model not trained yet", 400
    return send_file(path, as_attachment=True, download_name='model_params.json')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
