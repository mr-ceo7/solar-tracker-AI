/*
 * ============================================================
 *  HELIOS-AI  —  ESP-01 Master Controller & Edge AI Portal
 * ============================================================
 *  Primary controller of the solar tracker system. Handles:
 *    - Web Server AP dashboard (192.168.4.1)
 *    - LittleFS calibration standards log (tracker_data.csv)
 *    - In-memory Edge AI model inference (Linear/MLP)
 *    - Loads dynamic AI weights from model_params.json
 *    - Streams commands to/from the Arduino Uno/Nano slave.
 *
 *  YSK 2026  |   Kisii School  |  Predictive Solar Optimization
 * ============================================================
 */

#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <LittleFS.h>
#include <ArduinoJson.h>
#include <math.h>

// ─── Preset Configurations ──────────────────────────────────
const char* AP_SSID = "Helios-AI-Portal";
const char* AP_PASS = "solar1234";

// ─── Dynamic AI Model Parameters ────────────────────────────
struct ModelParams {
  String modelType = "linear";
  float lin_w_h[5] = {90.0, 0.0, 0.0, 0.0, 0.0}; // intercept, wTL, wTR, wBL, wBR (Horizontal)
  float lin_w_v[5] = {75.0, 0.0, 0.0, 0.0, 0.0}; // intercept, wTL, wTR, wBL, wBR (Vertical)
  
  float mlp_w1[8][4];
  float mlp_b1[8];
  float mlp_w2[2][8]; // row 0: H weight, row 1: V weight
  float mlp_b2[2] = {90.0, 75.0}; // H, V biases
  
  bool loaded = false;
};
ModelParams activeModel;

// ─── Telemetry Variables ────────────────────────────────────
int tl = 0, tr = 0, bl = 0, br = 0;
int posH = 90, posV = 90;
float voltage = 0.0;
String currentMode = "REACTIVE";

// ─── Web Server Setup ───────────────────────────────────────
ESP8266WebServer server(80);

// ─── Serial Buffers ─────────────────────────────────────────
char serialBuf[64];
int serialLen = 0;

// ─── Forward Declarations ───────────────────────────────────
bool loadModelParams();
void runEdgeInference();

// ─── AI Inference Code ──────────────────────────────────────
void runEdgeInference() {
  if (!activeModel.loaded) return;
  
  // Calculate LDR sum and normalize inputs to make model intensity-invariant
  float sum = tl + tr + bl + br;
  float inputs[4];
  if (sum > 0.0) {
    inputs[0] = (float)tl / sum;
    inputs[1] = (float)tr / sum;
    inputs[2] = (float)bl / sum;
    inputs[3] = (float)br / sum;
  } else {
    inputs[0] = 0.25; inputs[1] = 0.25; inputs[2] = 0.25; inputs[3] = 0.25;
  }
  
  int predH = 90;
  int predV = 90;
  
  if (activeModel.modelType == "linear") {
    float h = activeModel.lin_w_h[0] + 
              activeModel.lin_w_h[1] * inputs[0] + 
              activeModel.lin_w_h[2] * inputs[1] + 
              activeModel.lin_w_h[3] * inputs[2] + 
              activeModel.lin_w_h[4] * inputs[3];
              
    float v = activeModel.lin_w_v[0] + 
              activeModel.lin_w_v[1] * inputs[0] + 
              activeModel.lin_w_v[2] * inputs[1] + 
              activeModel.lin_w_v[3] * inputs[2] + 
              activeModel.lin_w_v[4] * inputs[3];
              
    predH = (int)constrain(h, 0, 180);
    predV = (int)constrain(v, 0, 150);
  } 
  else if (activeModel.modelType == "mlp") {
    float hidden[8];
    // Hidden Layer (ReLU activation)
    for (int i = 0; i < 8; i++) {
      float h_sum = activeModel.mlp_b1[i];
      for (int j = 0; j < 4; j++) {
        h_sum += activeModel.mlp_w1[i][j] * inputs[j];
      }
      hidden[i] = (h_sum < 0.0) ? 0.0 : h_sum;
    }
    
    // Output Layer (Linear activation)
    float h_out = activeModel.mlp_b2[0];
    float v_out = activeModel.mlp_b2[1];
    for (int i = 0; i < 8; i++) {
      h_out += activeModel.mlp_w2[0][i] * hidden[i];
      v_out += activeModel.mlp_w2[1][i] * hidden[i];
    }
    
    predH = (int)constrain(h_out, 0, 180);
    predV = (int)constrain(v_out, 0, 150);
  }
  
  // Send prediction values to Arduino co-processor
  Serial.print("MOVE:");
  Serial.print(predH);
  Serial.print(",");
  Serial.println(predV);
}

// ─── File Operations (model_params.json / tracker_data.csv) ──
bool loadModelParams() {
  if (!LittleFS.exists("/model_params.json")) {
    activeModel.loaded = false;
    return false;
  }
  
  File file = LittleFS.open("/model_params.json", "r");
  if (!file) return false;
  
#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument doc;
#else
  DynamicJsonDocument doc(2048);
#endif

  DeserializationError error = deserializeJson(doc, file);
  file.close();
  
  if (error) {
    activeModel.loaded = false;
    return false;
  }
  
  activeModel.modelType = doc["model_type"] | "linear";
  
  if (activeModel.modelType == "linear") {
    JsonArray w_h = doc["w_h"];
    JsonArray w_v = doc["w_v"];
    for (int i = 0; i < 5; i++) {
      activeModel.lin_w_h[i] = w_h[i] | 0.0;
      activeModel.lin_w_v[i] = w_v[i] | 0.0;
    }
  } 
  else if (activeModel.modelType == "mlp") {
    JsonArray w1 = doc["w1"];
    JsonArray b1 = doc["b1"];
    JsonArray w2 = doc["w2"];
    JsonArray b2 = doc["b2"];
    
    activeModel.mlp_b2[0] = b2[0] | 90.0;
    activeModel.mlp_b2[1] = b2[1] | 75.0;
    
    for (int i = 0; i < 8; i++) {
      JsonArray row = w1[i];
      for (int j = 0; j < 4; j++) {
        activeModel.mlp_w1[i][j] = row[j] | 0.0;
      }
      activeModel.mlp_b1[i] = b1[i] | 0.0;
      activeModel.mlp_w2[0][i] = w2[0][i] | 0.0;
      activeModel.mlp_w2[1][i] = w2[1][i] | 0.0;
    }
  }
  
  activeModel.loaded = true;
  return true;
}

// ─── Web Interface HTML ──────────────────────────────────────
const char HTTP_INDEX[] PROGMEM = R"raw(
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Helios-AI Control Center</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap');
    
    :root {
      --bg-dark: #070b19;
      --bg-card: rgba(16, 24, 48, 0.65);
      --border-glow: rgba(56, 189, 248, 0.15);
      --primary: #0ea5e9;
      --primary-glow: rgba(14, 165, 233, 0.3);
      --accent: #a855f7;
      --accent-glow: rgba(168, 85, 247, 0.25);
      --success: #10b981;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', sans-serif;
      background-color: var(--bg-dark);
      background-image: 
        radial-gradient(circle at 5% 5%, rgba(14, 165, 233, 0.08) 0%, transparent 40%),
        radial-gradient(circle at 95% 95%, rgba(168, 85, 247, 0.06) 0%, transparent 40%);
      color: var(--text-main);
      min-height: 100vh;
      padding: 24px;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    .container { width: 100%; max-width: 1000px; }
    
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 24px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border-glow);
    }
    
    h1 {
      font-family: 'Outfit', sans-serif;
      font-size: 2.1rem;
      font-weight: 700;
      background: linear-gradient(135deg, #0ea5e9 0%, #a855f7 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    
    .status-pills { display: flex; gap: 10px; }
    .status-pill {
      background: rgba(15, 23, 42, 0.5);
      border: 1px solid var(--border-glow);
      padding: 6px 14px;
      border-radius: 99px;
      font-size: 0.8rem;
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--text-muted);
    }
    .status-pill.active { color: var(--text-main); border-color: rgba(56, 189, 248, 0.35); }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; background-color: var(--text-muted); }
    .status-dot.active { background-color: var(--success); box-shadow: 0 0 8px var(--success); }

    .grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 24px; }
    @media (max-width: 868px) {
      .grid { grid-template-columns: 1fr; }
      header { flex-direction: column; align-items: flex-start; gap: 16px; }
      .status-pills { width: 100%; }
    }

    .card {
      background: var(--bg-card);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid var(--border-glow);
      border-radius: 16px;
      padding: 24px;
      box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
      margin-bottom: 24px;
    }

    .card-title {
      font-family: 'Outfit', sans-serif;
      font-size: 1.15rem;
      font-weight: 600;
      color: var(--primary);
      margin-bottom: 18px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .card-title.accent { color: var(--accent); }

    /* 3D Panel CSS */
    .stage {
      perspective: 400px;
      height: 180px;
      display: flex;
      justify-content: center;
      align-items: center;
      background: rgba(7, 10, 19, 0.5);
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.02);
      overflow: hidden;
      margin-bottom: 20px;
    }
    .panel-3d {
      width: 140px;
      height: 90px;
      background: linear-gradient(135deg, #1e293b 0%, #0b1528 100%);
      border: 2px solid var(--primary);
      border-radius: 8px;
      transform-style: preserve-3d;
      transition: transform 0.25s ease;
      box-shadow: 0 0 25px var(--primary-glow);
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 3px;
      padding: 5px;
    }
    .panel-cell {
      background: rgba(14, 165, 233, 0.25);
      border: 0.5px solid rgba(14, 165, 233, 0.5);
      border-radius: 2px;
    }

    .ldr-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }
    .ldr-node {
      background: rgba(7, 10, 19, 0.4);
      border: 1px solid rgba(255, 255, 255, 0.03);
      padding: 12px;
      border-radius: 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .ldr-lbl { font-size: 0.85rem; color: var(--text-muted); }
    .ldr-val { font-family: monospace; font-weight: bold; color: #facc15; }

    .telemetry-row {
      display: flex;
      justify-content: space-between;
      padding: 10px 0;
      border-bottom: 1px solid rgba(255, 255, 255, 0.03);
      font-size: 0.9rem;
    }
    .telemetry-row:last-child { border-bottom: none; }
    .telemetry-val { font-family: monospace; font-weight: bold; }

    /* Button Group Options */
    .btn-group { display: flex; gap: 8px; margin-bottom: 20px; }
    .btn-opt {
      flex: 1;
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid var(--border-glow);
      padding: 10px;
      border-radius: 10px;
      color: var(--text-muted);
      cursor: pointer;
      font-weight: 600;
      font-size: 0.85rem;
      transition: all 0.2s ease;
      text-align: center;
    }
    .btn-opt.active {
      background: linear-gradient(135deg, var(--primary) 0%, #3b82f6 100%);
      color: white;
      border-color: rgba(56, 189, 248, 0.4);
      box-shadow: 0 4px 12px var(--primary-glow);
    }

    .slider-container { margin-bottom: 16px; }
    .slider-lbl { display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 6px; }
    .slider-val { font-family: monospace; font-weight: bold; color: var(--primary); }
    input[type=range] {
      width: 100%;
      height: 6px;
      background: #1e293b;
      border-radius: 99px;
      outline: none;
      -webkit-appearance: none;
    }
    input[type=range]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: var(--primary);
      cursor: pointer;
      box-shadow: 0 0 10px var(--primary-glow);
    }
    input[type=range]:disabled::-webkit-slider-thumb {
      background: #475569;
      cursor: not-allowed;
      box-shadow: none;
    }

    .btn {
      width: 100%;
      background: linear-gradient(135deg, var(--accent) 0%, #7c3aed 100%);
      color: white;
      border: none;
      padding: 12px;
      border-radius: 10px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 4px 12px var(--accent-glow);
      transition: all 0.2s ease;
      text-align: center;
      text-decoration: none;
      display: inline-block;
    }
    .btn:hover { transform: translateY(-1px); box-shadow: 0 6px 16px var(--accent-glow); }
    .btn-sec { background: rgba(255, 255, 255, 0.05); border: 1px solid var(--border-glow); color: white; box-shadow: none; }
    .btn-sec:hover { background: rgba(255, 255, 255, 0.08); box-shadow: none; }

    .dropzone {
      border: 2px dashed rgba(168, 85, 247, 0.3);
      border-radius: 12px;
      padding: 20px;
      text-align: center;
      cursor: pointer;
      background: rgba(168, 85, 247, 0.02);
      transition: all 0.2s ease;
    }
    .dropzone:hover { border-color: var(--accent); background: rgba(168, 85, 247, 0.05); }
    .dropzone p { font-size: 0.8rem; color: var(--text-muted); margin-top: 6px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Helios-AI Portal</h1>
      <div class="status-pills">
        <div class="status-pill active">
          <div class="status-dot active" id="ai-status-dot"></div>
          AI: <span id="ai-model-status">Inactive</span>
        </div>
        <div class="status-pill active">
          <div class="status-dot active"></div>
          Node AP Active
        </div>
      </div>
    </header>

    <div class="grid">
      <!-- Left Column: Visualizers -->
      <div>
        <div class="card">
          <div class="card-title">Real-Time Orientation (3D Visualizer)</div>
          <div class="stage">
            <div class="panel-3d" id="panel-3d">
              <div class="panel-cell"></div><div class="panel-cell"></div><div class="panel-cell"></div><div class="panel-cell"></div>
              <div class="panel-cell"></div><div class="panel-cell"></div><div class="panel-cell"></div><div class="panel-cell"></div>
            </div>
          </div>
          <div class="ldr-grid">
            <div class="ldr-node"><span class="ldr-lbl">Top Left (TL)</span><span class="ldr-val" id="val-tl">0</span></div>
            <div class="ldr-node"><span class="ldr-lbl">Top Right (TR)</span><span class="ldr-val" id="val-tr">0</span></div>
            <div class="ldr-node"><span class="ldr-lbl">Bottom Left (BL)</span><span class="ldr-val" id="val-bl">0</span></div>
            <div class="ldr-node"><span class="ldr-lbl">Bottom Right (BR)</span><span class="ldr-val" id="val-br">0</span></div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">Device Telemetry</div>
          <div class="telemetry-row">
            <span class="ldr-lbl">Horizontal Servo Position:</span>
            <span class="telemetry-val" id="lbl-posh">90°</span>
          </div>
          <div class="telemetry-row">
            <span class="ldr-lbl">Vertical Servo Position:</span>
            <span class="telemetry-val" id="lbl-posv">90°</span>
          </div>
          <div class="telemetry-row">
            <span class="ldr-lbl">Simulated Panel Voltage:</span>
            <span class="telemetry-val" id="lbl-voltage" style="color:var(--success);">0.00 V</span>
          </div>
        </div>
      </div>

      <!-- Right Column: Controls -->
      <div>
        <div class="card">
          <div class="card-title">Tracker Operating Mode</div>
          <div class="btn-group">
            <div class="btn-opt" id="opt-reactive" onclick="setMode('reactive')">Reactive</div>
            <div class="btn-opt" id="opt-manual" onclick="setMode('manual')">Manual</div>
            <div class="btn-opt" id="opt-ai" onclick="setMode('ai')">AI-Edge</div>
          </div>

          <div class="slider-container">
            <div class="slider-lbl">
              <span class="ldr-lbl">Manual Horizontal Control</span>
              <span class="slider-val"><span id="slide-val-h">90</span>°</span>
            </div>
            <input type="range" id="slide-h" min="0" max="180" value="90" oninput="moveServo()" disabled>
          </div>

          <div class="slider-container" style="margin-bottom: 24px;">
            <div class="slider-lbl">
              <span class="ldr-lbl">Manual Vertical Control</span>
              <span class="slider-val"><span id="slide-val-v">90</span>°</span>
            </div>
            <input type="range" id="slide-v" min="0" max="150" value="90" oninput="moveServo()" disabled>
          </div>
        </div>

        <div class="card">
          <div class="card-title accent">AI Dataset Calibration Log</div>
          <p class="ldr-lbl" style="margin-bottom: 16px;">
            Tilt the panel manually to face the sun directly under clear sky, then log the point. The CSV file can be downloaded to train the predictive neural network.
          </p>
          <div class="btn-group" style="margin-bottom: 12px;">
            <button class="btn" style="flex:1.2;" onclick="logDataPoint()">Record Position</button>
            <a href="/download_csv" class="btn btn-sec" style="flex:1; line-height:22px;">Download Dataset</a>
          </div>
          <button class="btn btn-sec" style="border-color: rgba(239, 68, 68, 0.2); color:#ef4444;" onclick="clearLog()">Clear Logging Data</button>
        </div>

        <div class="card">
          <div class="card-title accent">Edge AI Controller Deployer</div>
          <div class="dropzone" id="dropzone" onclick="document.getElementById('file-upload').click()">
            <svg style="width: 28px; height: 28px; fill: var(--accent); margin: 0 auto 6px;" viewBox="0 0 24 24">
              <path d="M19.35 10.04C18.67 6.59 15.64 4 12 4 9.11 4 6.6 5.64 5.35 8.04 2.34 8.36 0 10.91 0 14c0 3.31 2.69 6 6 6h13c2.76 0 5-2.24 5-5 0-2.64-2.05-4.78-4.65-4.96zM14 13v4h-4v-4H7l5-5 5 5h-3z"/>
            </svg>
            <p>Click to upload model_params.json</p>
            <input type="file" id="file-upload" style="display:none;" onchange="uploadModelFile(this.files[0])">
          </div>
          <div id="upload-status" style="font-size: 0.8rem; text-align: center; margin-top: 10px; color: var(--text-muted);"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let currentActiveMode = 'REACTIVE';
    
    function setMode(mode) {
      fetch('/mode?mode=' + mode, { method: 'POST' })
        .then(res => {
          if (res.ok) {
            updateModeUI(mode.toUpperCase());
          }
        });
    }

    function updateModeUI(mode) {
      currentActiveMode = mode;
      document.querySelectorAll('.btn-opt').forEach(el => el.classList.remove('active'));
      
      const activeBtn = document.getElementById('opt-' + mode.toLowerCase());
      if (activeBtn) activeBtn.classList.add('active');

      const isManual = (mode === 'MANUAL');
      document.getElementById('slide-h').disabled = !isManual;
      document.getElementById('slide-v').disabled = !isManual;
    }

    function moveServo() {
      const h = document.getElementById('slide-h').value;
      const v = document.getElementById('slide-v').value;
      document.getElementById('slide-val-h').textContent = h;
      document.getElementById('slide-val-v').textContent = v;
      
      fetch('/move?posH=' + h + '&posV=' + v, { method: 'POST' });
    }

    function logDataPoint() {
      fetch('/log', { method: 'POST' })
        .then(res => res.text())
        .then(msg => alert(msg));
    }

    function clearLog() {
      if (confirm("Are you sure you want to delete all calibration data?")) {
        fetch('/clear_log', { method: 'POST' })
          .then(res => res.text())
          .then(msg => alert(msg));
      }
    }

    function uploadModelFile(file) {
      if (!file) return;
      const statusDiv = document.getElementById('upload-status');
      statusDiv.textContent = "Uploading parameters...";
      
      const formData = new FormData();
      formData.append('model_file', file);
      
      fetch('/deploy_model', {
        method: 'POST',
        body: formData
      })
      .then(res => res.text())
      .then(msg => {
        statusDiv.textContent = msg;
        fetchTelemetry(); // Force reload telemetry to update active AI status
      })
      .catch(err => {
        statusDiv.textContent = "Upload failed.";
      });
    }

    function fetchTelemetry() {
      fetch('/status')
        .then(res => res.json())
        .then(data => {
          // Update LDR displays
          document.getElementById('val-tl').textContent = data.tl;
          document.getElementById('val-tr').textContent = data.tr;
          document.getElementById('val-bl').textContent = data.bl;
          document.getElementById('val-br').textContent = data.br;

          // Update servo text and sliders
          document.getElementById('lbl-posh').textContent = data.posH + '°';
          document.getElementById('lbl-posv').textContent = data.posV + '°';
          
          if (currentActiveMode !== 'MANUAL') {
            document.getElementById('slide-h').value = data.posH;
            document.getElementById('slide-v').value = data.posV;
            document.getElementById('slide-val-h').textContent = data.posH;
            document.getElementById('slide-val-v').textContent = data.posV;
          }

          // Update voltage
          document.getElementById('lbl-voltage').textContent = data.voltage.toFixed(2) + ' V';

          // Update active mode button UI if different
          const serverMode = data.mode.toUpperCase();
          if (serverMode !== currentActiveMode) {
            updateModeUI(serverMode);
          }

          // AI Model Status Indicator
          const aiPill = document.getElementById('ai-model-status');
          const aiDot = document.getElementById('ai-status-dot');
          if (data.ai_loaded) {
            aiPill.textContent = "Active (" + data.model_type.toUpperCase() + ")";
            aiDot.style.backgroundColor = "var(--success)";
          } else {
            aiPill.textContent = "Inactive";
            aiDot.style.backgroundColor = "var(--text-muted)";
          }

          // 3D Panel rotation animation calculation
          const panel3d = document.getElementById('panel-3d');
          const rotY = (data.posH - 90) * 0.45; // limit tilt angle visual range
          const rotX = (data.posV - 75) * 0.45;
          panel3d.style.transform = 'rotateY(' + rotY + 'deg) rotateX(' + (-rotX) + 'deg)';
        });
    }

    // Drag-and-drop support
    const dropzone = document.getElementById('dropzone');
    dropzone.addEventListener('dragover', (e) => { e.preventDefault(); });
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      if (e.dataTransfer.files.length > 0) {
        uploadModelFile(e.dataTransfer.files[0]);
      }
    });

    // Start background polling
    setInterval(fetchTelemetry, 800);
    fetchTelemetry();
  </script>
</body>
</html>
)raw";

// ─── Web Route Handlers ──────────────────────────────────────
void handleRoot() {
  server.send_P(200, "text/html", HTTP_INDEX);
}

void handleStatus() {
  String json;
  json.reserve(256);
  json += "{";
  json += "\"mode\":\"" + currentMode + "\",";
  json += "\"posH\":" + String(posH) + ",";
  json += "\"posV\":" + String(posV) + ",";
  json += "\"tl\":" + String(tl) + ",";
  json += "\"tr\":" + String(tr) + ",";
  json += "\"bl\":" + String(bl) + ",";
  json += "\"br\":" + String(br) + ",";
  json += "\"voltage\":" + String(voltage, 2) + ",";
  json += "\"ai_loaded\":" + String(activeModel.loaded ? "true" : "false") + ",";
  json += "\"model_type\":\"" + activeModel.modelType + "\"";
  json += "}";
  server.send(200, "application/json", json);
}

void handleMode() {
  if (server.hasArg("mode")) {
    String modeArg = server.arg("mode");
    modeArg.toUpperCase();
    if (modeArg == "REACTIVE" || modeArg == "AI" || modeArg == "MANUAL") {
      currentMode = modeArg;
      
      // Transmit new mode state to Arduino co-processor
      Serial.print("MODE:");
      Serial.println(currentMode);
      
      server.send(200, "text/plain", "Mode updated to " + currentMode);
      return;
    }
  }
  server.send(400, "text/plain", "Invalid Mode");
}

void handleMove() {
  if (server.hasArg("posH") && server.hasArg("posV")) {
    int h = server.arg("posH").toInt();
    int v = server.arg("posV").toInt();
    
    // Transmit manual move to Arduino co-processor
    Serial.print("MOVE:");
    Serial.print(h);
    Serial.print(",");
    Serial.println(v);
    
    server.send(200, "text/plain", "Move command sent");
  } else {
    server.send(400, "text/plain", "Missing Parameters");
  }
}

void handleLog() {
  // Heap and space verification to maintain filesystem safety
  if (ESP.getFreeHeap() < 6144) {
    server.send(500, "text/plain", "Failsafe: System heap critically low");
    return;
  }
  
  FSInfo fs_info;
  if (LittleFS.info(fs_info)) {
    size_t freeSpace = fs_info.totalBytes - fs_info.usedBytes;
    if (freeSpace < 15360) {
      server.send(570, "text/plain", "Failsafe: Disk space low");
      return;
    }
  }

  // 50KB Cap limit on log file sizes
  if (LittleFS.exists("/tracker_data.csv")) {
    File checkFile = LittleFS.open("/tracker_data.csv", "r");
    if (checkFile) {
      size_t fileSize = checkFile.size();
      checkFile.close();
      if (fileSize >= 51200) {
        server.send(571, "text/plain", "Failsafe: CSV database log cap reached (50KB)");
        return;
      }
    }
  }

  bool exists = LittleFS.exists("/tracker_data.csv");
  File file = LittleFS.open("/tracker_data.csv", "a");
  if (!file) {
    server.send(500, "text/plain", "Failed to open dataset log");
    return;
  }

  if (!exists) {
    file.println("posH,posV,tl,tr,bl,br");
  }
  file.printf("%d,%d,%d,%d,%d,%d\n", posH, posV, tl, tr, bl, br);
  file.close();

  // Play success chime on Arduino co-processor
  Serial.println("BEEP:CLICK");

  server.send(200, "text/plain", "Data point recorded successfully!");
}

void handleClearLog() {
  if (LittleFS.exists("/tracker_data.csv")) {
    LittleFS.remove("/tracker_data.csv");
  }
  server.send(200, "text/plain", "Calibration log cleared.");
}

void handleDownloadCsv() {
  if (!LittleFS.exists("/tracker_data.csv")) {
    server.send(404, "text/plain", "Dataset file empty or not created yet.");
    return;
  }
  File file = LittleFS.open("/tracker_data.csv", "r");
  server.streamFile(file, "text/csv");
  file.close();
}

void handleDeployModel() {
  if (server.hasArg("model_file") || server.args() > 0) {
    // Read the uploaded file payload
    String modelJson = server.arg(0);
    
    // Test validation of JSON content structure
#if ARDUINOJSON_VERSION_MAJOR >= 7
    JsonDocument doc;
#else
    DynamicJsonDocument doc(2048);
#endif
    DeserializationError error = deserializeJson(doc, modelJson);
    
    if (error) {
      Serial.println("BEEP:ERROR");
      server.send(400, "text/plain", "Upload aborted: Invalid JSON format");
      return;
    }
    
    // Save to LittleFS
    File file = LittleFS.open("/model_params.json", "w");
    if (!file) {
      Serial.println("BEEP:ERROR");
      server.send(500, "text/plain", "Failed to write parameter file");
      return;
    }
    file.print(modelJson);
    file.close();
    
    // Attempt parser reload
    if (loadModelParams()) {
      Serial.println("BEEP:SUCCESS");
      server.send(200, "text/plain", "Model weights deployed successfully!");
    } else {
      Serial.println("BEEP:ERROR");
      server.send(500, "text/plain", "Model syntax error: failed verification reload");
    }
  } else {
    server.send(400, "text/plain", "Missing payload");
  }
}

void handleDownloadModel() {
  if (!LittleFS.exists("/model_params.json")) {
    server.send(404, "text/plain", "No deployed parameters available.");
    return;
  }
  File file = LittleFS.open("/model_params.json", "r");
  server.streamFile(file, "application/json");
  file.close();
}

// ─── Setup ──────────────────────────────────────────────────
void setup() {
  // Use hardware serial at 9600 to match Arduino co-processor
  Serial.begin(9600);
  
  LittleFS.begin();
  
  // Load AI weights if available
  loadModelParams();

  // Establish local Access Point
  WiFi.softAP(AP_SSID, AP_PASS);

  // Configure REST Web Server Routes
  server.on("/", HTTP_GET, handleRoot);
  server.on("/status", HTTP_GET, handleStatus);
  server.on("/mode", HTTP_POST, handleMode);
  server.on("/move", HTTP_POST, handleMove);
  server.on("/log", HTTP_POST, handleLog);
  server.on("/clear_log", HTTP_POST, handleClearLog);
  server.on("/download_csv", HTTP_GET, handleDownloadCsv);
  server.on("/deploy_model", HTTP_POST, handleDeployModel);
  server.on("/download_model", HTTP_GET, handleDownloadModel);
  
  server.begin();
}

// ─── Main Loop ──────────────────────────────────────────────
void loop() {
  server.handleClient();
  
  // Parse incoming data packets from Arduino Slave co-processor
  // Format: DATA:tl,tr,bl,br,posH,posV,voltage
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (serialLen > 0) {
        serialBuf[serialLen] = '\0';
        
        if (strncmp(serialBuf, "DATA:", 5) == 0) {
          char* pData = serialBuf + 5;
          int tl_val, tr_val, bl_val, br_val, posH_val, posV_val;
          float volt_val;
          if (sscanf(pData, "%d,%d,%d,%d,%d,%d,%f", &tl_val, &tr_val, &bl_val, &br_val, &posH_val, &posV_val, &volt_val) == 7) {
            tl = tl_val;
            tr = tr_val;
            bl = bl_val;
            br = br_val;
            posH = posH_val;
            posV = posV_val;
            voltage = volt_val;
            
            // Execute real-time Edge AI tracking when set to AI mode
            if (currentMode == "AI") {
              runEdgeInference();
            }
          }
        }
        serialLen = 0;
      }
    } else if (serialLen < sizeof(serialBuf) - 1) {
      serialBuf[serialLen++] = c;
    }
  }
}
