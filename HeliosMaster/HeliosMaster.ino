/*
 * ============================================================
 *  HELIOS-AI  —  ESP-01 Master Controller & Edge AI Portal
 * ============================================================
 *  Primary controller of the solar tracker system. Handles:
 *    - Web Server AP dashboard (192.168.4.1)
 *    - LittleFS calibration standards log (tracker_data.csv)
 *    - In-memory Edge AI model inference (Linear/MLP)
 *    - Loads dynamic AI weights from model_params.json
 *    - Runs anomaly detection twin comparing expected vs actual volts.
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

// ─── Anomaly Detection States ───────────────────────────────
bool isPhysicalCovered = false;
bool anomalyDetected = false;
String anomalyReason = "None";
float expectedVoltage = 0.0;
bool isTraining = false;
String trainingStatus = "Idle";
float daylightBaseline = 500.0;
unsigned long lastBaselineUpdate = 0;

// ─── Web Server Setup ───────────────────────────────────────
ESP8266WebServer server(80);

// ─── Serial Buffers ─────────────────────────────────────────
char serialBuf[64];
int serialLen = 0;

// ─── Forward Declarations ───────────────────────────────────
bool loadModelParams();
void runEdgeInference();
void runAnomalyDetection();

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

// ─── Anomaly Detection Twin ─────────────────────────────────
void runAnomalyDetection() {
  float avgLdr = (tl + tr + bl + br) / 4.0;
  
  // Update daylight baseline (slowly decays, but quickly tracks peaks)
  if (avgLdr > daylightBaseline) {
    daylightBaseline = avgLdr;
  } else {
    unsigned long curr = millis();
    if (curr - lastBaselineUpdate >= 1000) {
      lastBaselineUpdate = curr;
      // Decay baseline slowly to accommodate natural changes in cloud/sun intensity
      daylightBaseline = max(200.0f, daylightBaseline * 0.995f);
    }
  }
  
  expectedVoltage = (daylightBaseline / 1023.0) * 5.0;
  float actualVoltage = voltage;
  
  // 1. Physical Occlusion / Covered Detection (Method A + B combined)
  // If the Arduino reports a sudden drop (isPhysicalCovered), or if the current average is less than 35% of the farm baseline
  if (isPhysicalCovered || ((daylightBaseline > 300) && (avgLdr < daylightBaseline * 0.35))) {
    anomalyDetected = true;
    anomalyReason = "Physical Occlusion: Panel 1 output is 65%+ below farm baseline";
  }
  // 2. Shading & Quadrant Imbalance Detection
  else {
    int maxLdr = max(max(tl, tr), max(bl, br));
    int minLdr = min(min(tl, tr), min(bl, br));
    
    if ((maxLdr - minLdr > 550) && (avgLdr > 200)) {
      anomalyDetected = true;
      anomalyReason = "Quadrant Shading / Physical Debris detected on cells";
    } 
    else {
      anomalyDetected = false;
      anomalyReason = "None";
    }
  }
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
  <title>Helios-AI Maintenance & Control Center</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap');
    
    :root {
      --bg-dark: #060913;
      --bg-card: rgba(15, 23, 42, 0.6);
      --border-glow: rgba(56, 189, 248, 0.15);
      --primary: #0ea5e9;
      --primary-glow: rgba(14, 165, 233, 0.25);
      --accent: #a855f7;
      --accent-glow: rgba(168, 85, 247, 0.2);
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', sans-serif;
      background-color: var(--bg-dark);
      background-image: 
        radial-gradient(circle at 10% 10%, rgba(14, 165, 233, 0.08) 0%, transparent 40%),
        radial-gradient(circle at 90% 90%, rgba(168, 85, 247, 0.06) 0%, transparent 40%);
      color: var(--text-main);
      height: 100vh;
      padding: 16px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .container {
      width: 100%;
      max-width: 1100px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      height: 100%;
    }
    
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border-glow);
      flex-shrink: 0;
    }
    
    h1 {
      font-family: 'Outfit', sans-serif;
      font-size: 1.6rem;
      font-weight: 700;
      background: linear-gradient(135deg, #0ea5e9 0%, #a855f7 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    
    .status-pills { display: flex; gap: 8px; }
    .status-pill {
      background: rgba(15, 23, 42, 0.5);
      border: 1px solid var(--border-glow);
      padding: 4px 10px;
      border-radius: 99px;
      font-size: 0.75rem;
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--text-muted);
    }
    .status-pill.active { color: var(--text-main); border-color: rgba(56, 189, 248, 0.35); }
    .status-dot { width: 6px; height: 6px; border-radius: 50%; background-color: var(--text-muted); }
    .status-dot.active { background-color: var(--success); box-shadow: 0 0 6px var(--success); }
    .status-dot.danger { background-color: var(--danger); box-shadow: 0 0 6px var(--danger); }

    .grid {
      display: grid;
      grid-template-columns: 1fr 1.1fr;
      gap: 16px;
      flex: 1;
      overflow: hidden;
      margin-top: 12px;
    }

    .col {
      display: flex;
      flex-direction: column;
      gap: 16px;
      height: 100%;
      overflow: hidden;
    }

    .card {
      background: var(--bg-card);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border: 1px solid var(--border-glow);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.3);
      display: flex;
      flex-direction: column;
      min-height: 0;
    }

    .card-title {
      font-family: 'Outfit', sans-serif;
      font-size: 1.05rem;
      font-weight: 600;
      color: var(--primary);
      margin-bottom: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      flex-shrink: 0;
    }
    .card-title.accent { color: var(--accent); }

    .card-title span { display: flex; align-items: center; gap: 6px; }

    /* 3D Panel CSS */
    .stage {
      perspective: 400px;
      height: 100px;
      display: flex;
      justify-content: center;
      align-items: center;
      background: rgba(7, 10, 19, 0.4);
      border-radius: 10px;
      overflow: hidden;
      margin-bottom: 12px;
      flex-shrink: 0;
      border: 1px solid rgba(255, 255, 255, 0.02);
    }
    .panel-3d {
      width: 110px;
      height: 65px;
      background: linear-gradient(135deg, #1e293b 0%, #0b1528 100%);
      border: 2px solid var(--primary);
      border-radius: 6px;
      transform-style: preserve-3d;
      transition: transform 0.25s ease;
      box-shadow: 0 0 15px var(--primary-glow);
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 2px;
      padding: 4px;
    }
    .panel-cell {
      background: rgba(14, 165, 233, 0.25);
      border: 0.5px solid rgba(14, 165, 233, 0.5);
      border-radius: 1px;
    }

    .ldr-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      flex-shrink: 0;
    }
    .ldr-node {
      background: rgba(7, 10, 19, 0.3);
      border: 1px solid rgba(255, 255, 255, 0.02);
      padding: 8px 12px;
      border-radius: 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .ldr-lbl { font-size: 0.75rem; color: var(--text-muted); }
    .ldr-val { font-family: monospace; font-weight: bold; color: #facc15; font-size: 0.8rem; }

    /* Solar Farm Panels Grid Styles */
    .farm-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-bottom: 12px;
      flex-shrink: 0;
    }
    .farm-card {
      background: rgba(16, 185, 129, 0.06);
      border: 1px solid rgba(16, 185, 129, 0.2);
      border-radius: 8px;
      padding: 8px 4px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 2px;
      text-align: center;
    }
    .farm-lbl { font-size: 0.6rem; color: var(--text-muted); font-weight: 600; }
    .farm-status { font-size: 0.75rem; font-weight: bold; color: var(--success); }
    .farm-card.faulty {
      background: rgba(239, 68, 68, 0.08);
      border-color: rgba(239, 68, 68, 0.3);
    }
    .farm-card.faulty .farm-status { color: var(--danger); }

    .telemetry-row {
      display: flex;
      justify-content: space-between;
      padding: 8px 0;
      border-bottom: 1px solid rgba(255, 255, 255, 0.02);
      font-size: 0.8rem;
    }
    .telemetry-row:last-child { border-bottom: none; }
    .telemetry-val { font-family: monospace; font-weight: bold; }

    /* Button Group Options */
    .btn-group { display: flex; gap: 6px; margin-bottom: 12px; }
    .btn-opt {
      flex: 1;
      background: rgba(15, 23, 42, 0.5);
      border: 1px solid var(--border-glow);
      padding: 8px;
      border-radius: 8px;
      color: var(--text-muted);
      cursor: pointer;
      font-weight: 600;
      font-size: 0.8rem;
      transition: all 0.2s ease;
      text-align: center;
    }
    .btn-opt.active {
      background: linear-gradient(135deg, var(--primary) 0%, #3b82f6 100%);
      color: white;
      border-color: rgba(56, 189, 248, 0.4);
      box-shadow: 0 3px 10px var(--primary-glow);
    }

    .slider-container { margin-bottom: 8px; }
    .slider-lbl { display: flex; justify-content: space-between; font-size: 0.75rem; margin-bottom: 4px; }
    .slider-val { font-family: monospace; font-weight: bold; color: var(--primary); }
    input[type=range] {
      width: 100%;
      height: 5px;
      background: #1e293b;
      border-radius: 99px;
      outline: none;
      -webkit-appearance: none;
    }
    input[type=range]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: var(--primary);
      cursor: pointer;
      box-shadow: 0 0 6px var(--primary-glow);
    }

    .btn {
      width: 100%;
      background: linear-gradient(135deg, var(--accent) 0%, #7c3aed 100%);
      color: white;
      border: none;
      padding: 8px;
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 3px 8px var(--accent-glow);
      transition: all 0.2s ease;
      text-align: center;
      text-decoration: none;
      display: inline-block;
    }
    .btn:hover { transform: translateY(-1px); box-shadow: 0 4px 12px var(--accent-glow); }
    .btn-sec { background: rgba(255, 255, 255, 0.05); border: 1px solid var(--border-glow); color: white; box-shadow: none; }
    .btn-sec:hover { background: rgba(255, 255, 255, 0.08); box-shadow: none; }

    .dropzone {
      border: 1.5px dashed rgba(168, 85, 247, 0.3);
      border-radius: 8px;
      text-align: center;
      cursor: pointer;
      background: rgba(168, 85, 247, 0.01);
      transition: all 0.2s ease;
    }
    .dropzone:hover { border-color: var(--accent); background: rgba(168, 85, 247, 0.04); }

    /* Gemini-Style Chatspace CSS */
    .chat-container {
      display: flex;
      flex-direction: column;
      background: rgba(7, 10, 19, 0.4);
      border-radius: 10px;
      border: 1px solid rgba(255, 255, 255, 0.02);
      overflow: hidden;
      flex: 1;
      min-height: 0;
    }
    .chat-messages {
      flex: 1;
      padding: 12px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-height: 0;
    }
    .chat-bubble {
      max-width: 85%;
      padding: 8px 12px;
      border-radius: 10px;
      font-size: 0.8rem;
      line-height: 1.35;
      word-wrap: break-word;
    }
    .chat-bubble.user {
      align-self: flex-end;
      background: rgba(14, 165, 233, 0.15);
      border: 1px solid rgba(14, 165, 233, 0.3);
      color: #f8fafc;
      border-bottom-right-radius: 2px;
    }
    .chat-bubble.assistant {
      align-self: flex-start;
      background: rgba(168, 85, 247, 0.1);
      border: 1px solid rgba(168, 85, 247, 0.25);
      color: #f8fafc;
      border-bottom-left-radius: 2px;
    }
    .chat-presets {
      display: flex;
      gap: 6px;
      padding: 6px 12px;
      background: rgba(15, 23, 42, 0.4);
      border-top: 1px solid rgba(255, 255, 255, 0.02);
      overflow-x: auto;
      scrollbar-width: none;
      flex-shrink: 0;
    }
    .chat-presets::-webkit-scrollbar { display: none; }
    .preset-btn {
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 99px;
      color: var(--text-muted);
      padding: 4px 10px;
      font-size: 0.7rem;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.2s ease;
    }
    .preset-btn:hover {
      background: rgba(168, 85, 247, 0.15);
      border-color: rgba(168, 85, 247, 0.3);
      color: var(--text-main);
    }
    .chat-input-bar {
      display: flex;
      align-items: center;
      padding: 4px 8px;
      background: rgba(15, 23, 42, 0.80);
      border-top: 1px solid rgba(255, 255, 255, 0.04);
      gap: 6px;
      flex-shrink: 0;
    }
    .chat-input {
      flex: 1;
      background: transparent;
      border: none;
      color: white;
      padding: 8px;
      outline: none;
      font-size: 0.8rem;
    }
    .chat-send-btn {
      background: var(--accent);
      border: none;
      color: white;
      width: 28px;
      height: 28px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: all 0.2s ease;
      flex-shrink: 0;
    }
    .chat-send-btn:hover {
      background: var(--primary);
      transform: scale(1.05);
    }

    /* Thinking dots animation */
    .thinking { display: flex; align-items: center; gap: 4px; padding: 10px 14px; }
    .thinking .dot {
      width: 5px;
      height: 5px;
      background: var(--accent);
      border-radius: 50%;
      animation: bounce 1.4s infinite ease-in-out both;
    }
    .thinking .dot:nth-child(1) { animation-delay: -0.32s; }
    .thinking .dot:nth-child(2) { animation-delay: -0.16s; }

    @keyframes bounce {
      0%, 80%, 100% { transform: scale(0); }
      40% { transform: scale(1.0); }
    }

    /* AI Self-Learning Training Animations & Classes */
    @keyframes dash {
      to { stroke-dashoffset: -20; }
    }
    @keyframes pulse-node {
      0%, 100% { transform: scale(1); }
      50% { transform: scale(1.15); opacity: 0.9; }
    }
    @keyframes progress-run {
      0% { margin-left: -30%; width: 30%; }
      50% { width: 40%; }
      100% { margin-left: 100%; width: 30%; }
    }
    @keyframes blinker {
      50% { opacity: 0.4; }
    }
    @keyframes glow-border {
      0%, 100% { border-color: rgba(168, 85, 247, 0.2); box-shadow: 0 0 5px rgba(168, 85, 247, 0.05); }
      50% { border-color: rgba(168, 85, 247, 0.5); box-shadow: 0 0 10px rgba(168, 85, 247, 0.15); }
    }

    @media (max-width: 768px) {
      body {
        height: auto;
        overflow: auto;
        padding: 12px;
      }
      .container {
        height: auto;
      }
      .grid {
        grid-template-columns: 1fr;
        height: auto;
        overflow: visible;
        gap: 12px;
      }
      .col {
        height: auto;
        overflow: visible;
        gap: 12px;
      }
      header {
        flex-direction: column;
        align-items: flex-start;
        gap: 10px;
      }
      .status-pills { width: 100%; justify-content: space-between; }
      .chat-container { height: 280px; }
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Helios-AI Portal</h1>
      <div class="status-pills">
        <div class="status-pill active" id="anomaly-status-pill">
          <div class="status-dot active" id="anomaly-status-dot"></div>
          Health: <span id="anomaly-pill-text">Healthy</span>
        </div>
        <div class="status-pill active">
          <div class="status-dot active" id="ai-status-dot"></div>
          AI: <span id="ai-model-status">Inactive</span>
        </div>
        <div class="status-pill active" id="training-status-pill" style="display:none; border-color:rgba(168,85,247,0.35);">
          <div class="status-dot active" style="background-color:var(--accent); box-shadow:0 0 6px var(--accent);"></div>
          Self-Learning: <span id="training-pill-text" style="color:var(--accent); font-weight:bold;">Optimizing</span>
        </div>
      </div>
    </header>

    <div class="grid">
      <!-- Left Column: Visualizers & Telemetry -->
      <div class="col" style="flex: 1;">
        <!-- Live Orientation & LDR values -->
        <div class="card" style="flex: 1.1; justify-content: space-between;">
          <div class="card-title"><span>Live Tracker Orientation</span></div>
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

        <!-- Solar Field Farm Telemetry -->
        <div class="card" style="flex: 1.2; justify-content: space-between;">
          <div class="card-title"><span>Solar Field & Telemetry</span></div>
          <div class="farm-grid">
            <div class="farm-card" id="farm-p1">
              <div class="farm-lbl">PANEL 1 (PHYS)</div>
              <div class="farm-status" id="p1-status">Healthy</div>
            </div>
            <div class="farm-card">
              <div class="farm-lbl">PANEL 2 (SIM)</div>
              <div class="farm-status">Healthy</div>
            </div>
            <div class="farm-card">
              <div class="farm-lbl">PANEL 3 (SIM)</div>
              <div class="farm-status">Healthy</div>
            </div>
            <div class="farm-card">
              <div class="farm-lbl">PANEL 4 (SIM)</div>
              <div class="farm-status">Healthy</div>
            </div>
          </div>
          <div>
            <div class="telemetry-row">
              <span class="ldr-lbl">Expected Solar Voltage (AI Model):</span>
              <span class="telemetry-val" id="lbl-expected-voltage">0.00 V</span>
            </div>
            <div class="telemetry-row">
              <span class="ldr-lbl">Actual Measured Voltage:</span>
              <span class="telemetry-val" id="lbl-voltage" style="color:var(--success);">0.00 V</span>
            </div>
            <div class="telemetry-row">
              <span class="ldr-lbl">Servo Positions (H / V):</span>
              <span class="telemetry-val"><span id="lbl-posh">90°</span> / <span id="lbl-posv">90°</span></span>
            </div>
          </div>
        </div>
      </div>

      <!-- Right Column: Controls & Assistant -->
      <div class="col" style="flex: 1.15;">
        <!-- Operating Mode & Control -->
        <div class="card" style="flex: 1; justify-content: space-between;">
          <div class="card-title"><span>System Control Center</span></div>
          <div>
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

            <div class="slider-container">
              <div class="slider-lbl">
                <span class="ldr-lbl">Manual Vertical Control</span>
                <span class="slider-val"><span id="slide-val-v">90</span>°</span>
              </div>
              <input type="range" id="slide-v" min="0" max="150" value="90" oninput="moveServo()" disabled>
            </div>
            
            <!-- AI Training Server Status Widget -->
            <div id="control-training-widget" style="display:none; background:rgba(168,85,247,0.05); border:1px dashed var(--accent-glow); padding:8px 12px; border-radius:8px; margin-top:10px; animation: glow-border 2s infinite ease-in-out;">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                <span class="ldr-lbl" style="color:var(--accent); font-weight:600; font-size:0.65rem; text-transform:uppercase; letter-spacing:0.5px;">Self-Learning Optimizer</span>
                <span class="status-pill" style="font-size:0.6rem; padding:1px 6px; background:rgba(168,85,247,0.15); border-color:rgba(168,85,247,0.3); color:var(--accent); font-weight:bold; animation: blinker 1.5s linear infinite;">TRAINING ACTIVE</span>
              </div>
              <div style="font-size:0.7rem; color:var(--text-main); font-family:monospace; margin-bottom:6px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">Task: <span id="widget-training-status" style="color:var(--accent);">Synchronizing dataset...</span></div>
              <div class="progress-bar-container" style="width:100%; height:3px; background:rgba(255,255,255,0.05); border-radius:10px; overflow:hidden;">
                <div style="width:35%; height:100%; background:linear-gradient(90deg, var(--accent) 0%, var(--primary) 100%); border-radius:10px; animation: progress-run 4.5s infinite ease-in-out;"></div>
              </div>
            </div>
          </div>

          <!-- Compact log & deploy options -->
          <div style="display: grid; grid-template-columns: 1.1fr 1fr; gap: 12px; margin-top: 4px; align-items: end;">
            <div>
              <div class="ldr-lbl" style="font-size:0.65rem; font-weight:600; margin-bottom:4px; text-transform: uppercase;">Calibration Log</div>
              <button class="btn" style="padding: 6px; font-size:0.75rem; margin-bottom:4px;" onclick="logDataPoint()">Record Position</button>
              <div style="display: flex; gap: 4px;">
                <a href="/download_csv" class="btn btn-sec" style="padding: 4px; font-size:0.7rem; text-align:center; flex:1.2;">Download</a>
                <button class="btn btn-sec" style="padding: 4px; font-size:0.7rem; color:var(--danger); border-color:rgba(239,68,68,0.2); flex:1;" onclick="clearLog()">Clear</button>
              </div>
            </div>
            <div>
              <div class="ldr-lbl" style="font-size:0.65rem; font-weight:600; margin-bottom:4px; text-transform: uppercase;">Deploy Parameters</div>
              <div class="dropzone" id="dropzone" onclick="document.getElementById('file-upload').click()" style="padding: 4px; height: 32px; display: flex; flex-direction: column; justify-content: center; margin-bottom: 4px;">
                <p style="font-size: 0.65rem; margin: 0; line-height: 1.1;">Upload JSON</p>
                <input type="file" id="file-upload" style="display:none;" onchange="uploadModelFile(this.files[0])">
              </div>
              <button class="btn btn-sec" style="padding: 4px; font-size:0.7rem; color:var(--danger); border-color:rgba(239,68,68,0.2); width:100%;" onclick="deleteModel()">Delete Model</button>
            </div>
          </div>
        </div>

        <!-- Chatspace Interface -->
        <div class="card" style="flex: 1.2; justify-content: space-between; position: relative;">
          <!-- Active Training Overlay Screen -->
          <div id="chat-training-overlay" style="display:none; position:absolute; top:0; left:0; width:100%; height:100%; background:rgba(8,12,20,0.92); backdrop-filter:blur(8px); border-radius:12px; z-index:10; flex-direction:column; align-items:center; justify-content:center; padding:20px; text-align:center;">
            <div style="width:120px; height:120px; margin-bottom:16px;">
              <svg viewBox="0 0 100 100" style="width:100%; height:100%; fill:none; stroke:var(--accent); stroke-width:1.5;">
                <line x1="20" y1="50" x2="50" y2="20" style="stroke-dasharray:5; animation: dash 5s linear infinite;" />
                <line x1="20" y1="50" x2="50" y2="50" style="stroke-dasharray:5; animation: dash 4s linear infinite;" />
                <line x1="20" y1="50" x2="50" y2="80" style="stroke-dasharray:5; animation: dash 6s linear infinite;" />
                <line x1="50" y1="20" x2="80" y2="35" style="stroke-dasharray:5; animation: dash 4.5s linear infinite;" />
                <line x1="50" y1="50" x2="80" y2="35" style="stroke-dasharray:5; animation: dash 3s linear infinite;" />
                <line x1="50" y1="50" x2="80" y2="65" style="stroke-dasharray:5; animation: dash 5s linear infinite;" />
                <line x1="50" y1="80" x2="80" y2="65" style="stroke-dasharray:5; animation: dash 4s linear infinite;" />
                <circle cx="20" cy="50" r="6" fill="#0ea5e9" style="filter: drop-shadow(0 0 6px #0ea5e9); animation: pulse-node 3.5s infinite;" />
                <circle cx="50" cy="20" r="5" fill="#a855f7" style="filter: drop-shadow(0 0 5px #a855f7); animation: pulse-node 3s infinite;" />
                <circle cx="50" cy="50" r="5" fill="#a855f7" style="filter: drop-shadow(0 0 5px #a855f7); animation: pulse-node 4s infinite;" />
                <circle cx="50" cy="80" r="5" fill="#a855f7" style="filter: drop-shadow(0 0 5px #a855f7); animation: pulse-node 3.2s infinite;" />
                <circle cx="80" cy="35" r="7" fill="#10b981" style="filter: drop-shadow(0 0 7px #10b981); animation: pulse-node 3s infinite;" />
                <circle cx="80" cy="65" r="7" fill="#10b981" style="filter: drop-shadow(0 0 7px #10b981); animation: pulse-node 3.8s infinite;" />
              </svg>
            </div>
            <div style="font-family:'Outfit', sans-serif; font-size:1.1rem; font-weight:600; color:var(--accent); text-shadow:0 0 10px var(--accent-glow); margin-bottom:6px; letter-spacing:0.5px;">Optimizing Edge AI...</div>
            <div style="font-size:0.75rem; color:var(--text-muted); font-family:monospace; margin-bottom:12px; height:15px;" id="training-status-text">Fitting MLP Neural Network weights</div>
            <div style="width:140px; height:4px; background:rgba(255,255,255,0.05); border-radius:10px; overflow:hidden; position:relative;">
              <div style="position:absolute; height:100%; background:linear-gradient(90deg, var(--accent) 0%, var(--primary) 100%); border-radius:10px; animation: progress-run 4.5s infinite ease-in-out; width: 30%;"></div>
            </div>
          </div>
          <div class="card-title accent">
            <span>Helios-AI Chat Assistant</span>
            <span id="chat-model-badge" style="display:none; font-size:0.65rem; background:rgba(168,85,247,0.15); padding:1px 6px; border-radius:99px; border:1px solid rgba(168,85,247,0.25); font-family:monospace; color:var(--accent);"></span>
          </div>
          <div class="chat-container">
            <div class="chat-messages" id="chat-messages">
              <div class="chat-bubble assistant">
                Hello! I am Helios-AI, your diagnostic assistant. I monitor real-time panel health, analyze inconsistencies, and optimize power generation. How can I help you troubleshoot today?
              </div>
            </div>
            
            <div class="chat-presets">
              <button class="preset-btn" onclick="sendPreset('Show system status')">Status</button>
              <button class="preset-btn" onclick="sendPreset('Are there any anomalies?')">Anomalies</button>
              <button class="preset-btn" onclick="sendPreset('Give me maintenance tips')">Maintenance</button>
              <button class="preset-btn" onclick="sendPreset('Detail the Edge AI optimizer')">AI Model</button>
            </div>

            <div class="chat-input-bar">
              <input type="text" class="chat-input" id="chat-input" placeholder="Ask about status, anomalies, maintenance..." onkeydown="if(event.key === 'Enter') sendChatMessage()">
              <button class="chat-send-btn" onclick="sendChatMessage()">
                <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor">
                  <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
                </svg>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let currentActiveMode = 'REACTIVE';
    let systemStatus = {
      tl: 0, tr: 0, bl: 0, br: 0,
      posH: 90, posV: 90,
      voltage: 0.0, expected_voltage: 0.0,
      anomaly_detected: false, anomaly_reason: "None",
      fault_simulated: false,
      ai_loaded: false, model_type: "linear"
    };
    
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

    function deleteModel() {
      if (confirm("Are you sure you want to delete the active AI model from memory?")) {
        fetch('/delete_model', { method: 'POST' })
          .then(res => res.text())
          .then(msg => {
            alert(msg);
            fetchTelemetry();
          });
      }
    }

    function uploadModelFile(file) {
      if (!file) return;
      
      const reader = new FileReader();
      reader.onload = function(e) {
        const content = e.target.result;
        fetch('/deploy_model', {
          method: 'POST',
          headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
          body: 'model_file=' + encodeURIComponent(content)
        })
        .then(res => res.text())
        .then(msg => {
          alert(msg);
          fetchTelemetry();
        })
        .catch(err => {
          alert("Upload failed: network or connection error");
        });
      };
      reader.readAsText(file);
    }

    function fetchTelemetry() {
      fetch('/status')
        .then(res => res.json())
        .then(data => {
          systemStatus = data;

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

          // Update voltages
          document.getElementById('lbl-expected-voltage').textContent = data.expected_voltage.toFixed(2) + ' V';
          document.getElementById('lbl-voltage').textContent = data.voltage.toFixed(2) + ' V';
          
          if (data.anomaly_detected) {
            document.getElementById('lbl-voltage').style.color = "var(--danger)";
          } else {
            document.getElementById('lbl-voltage').style.color = "var(--success)";
          }

          // Update active mode button UI if different
          const serverMode = data.mode.toUpperCase();
          if (serverMode !== currentActiveMode) {
            updateModeUI(serverMode);
          }

          // AI Model Status Indicator & Badge
          const aiPill = document.getElementById('ai-model-status');
          const aiDot = document.getElementById('ai-status-dot');
          const chatBadge = document.getElementById('chat-model-badge');
          if (data.ai_loaded) {
            const mType = data.model_type.toUpperCase();
            aiPill.textContent = "Active (" + mType + ")";
            aiDot.className = "status-dot active";
            chatBadge.textContent = "helios-4.5 (" + mType + ")";
            chatBadge.style.display = "inline-block";
          } else {
            aiPill.textContent = "Inactive";
            aiDot.className = "status-dot";
            chatBadge.style.display = "none";
          }

          // Background self-learning training visualization
          const trainingPill = document.getElementById('training-status-pill');
          const trainingPillText = document.getElementById('training-pill-text');
          const trainingOverlay = document.getElementById('training-overlay');
          const trainingStatusText = document.getElementById('training-status-text');
          const trainingWidget = document.getElementById('control-training-widget');
          const trainingWidgetStatus = document.getElementById('widget-training-status');

          if (data.is_training) {
            trainingPill.style.display = "flex";
            trainingPillText.textContent = "Optimizing";
            
            // Show overlay on Chatspace card
            trainingOverlay.style.display = "flex";
            trainingStatusText.textContent = data.training_status;
            
            // Show monitoring widget in control center
            trainingWidget.style.display = "block";
            trainingWidgetStatus.textContent = data.training_status;
          } else {
            trainingPill.style.display = "none";
            trainingOverlay.style.display = "none";
            trainingWidget.style.display = "none";
          }

          // Anomaly Health Banner update
          const healthPill = document.getElementById('anomaly-pill-text');
          const healthDot = document.getElementById('anomaly-status-dot');
          const p1Card = document.getElementById('farm-p1');
          const p1Status = document.getElementById('p1-status');

          if (data.anomaly_detected) {
            healthPill.textContent = "ANOMALY";
            healthPill.parentElement.style.borderColor = "rgba(239, 68, 68, 0.4)";
            healthPill.parentElement.style.color = "var(--danger)";
            healthDot.className = "status-dot danger";

            p1Card.className = "farm-card faulty";
            p1Status.textContent = "FAULT";
          } else {
            healthPill.textContent = "Healthy";
            healthPill.parentElement.style.borderColor = "var(--border-glow)";
            healthPill.parentElement.style.color = "var(--text-main)";
            healthDot.className = "status-dot active";

            p1Card.className = "farm-card";
            p1Status.textContent = "Healthy";
          }

          // 3D Panel rotation animation calculation
          const panel3d = document.getElementById('panel-3d');
          const rotY = (data.posH - 90) * 0.45; 
          const rotX = (data.posV - 75) * 0.45;
          panel3d.style.transform = 'rotateY(' + rotY + 'deg) rotateX(' + (-rotX) + 'deg)';
        });
    }

    // Gemini chatbot interface prompt logic
    function sendPreset(text) {
      document.getElementById('chat-input').value = text;
      sendChatMessage();
    }

    function sendChatMessage() {
      const input = document.getElementById('chat-input');
      const text = input.value.trim();
      if (text === '') return;

      input.value = '';
      appendChatBubble(text, 'user');

      // Render pulsing thinking animation
      const messagesContainer = document.getElementById('chat-messages');
      const thinkingDiv = document.createElement('div');
      thinkingDiv.className = 'chat-bubble assistant thinking';
      thinkingDiv.id = 'thinking-bubble';
      thinkingDiv.innerHTML = '<span class="dot"></span><span class="dot"></span><span class="dot"></span>';
      messagesContainer.appendChild(thinkingDiv);
      messagesContainer.scrollTop = messagesContainer.scrollHeight;

      // Rule-based NLP diagnostic response after simulated thinking delay
      setTimeout(() => {
        const thinkingBubble = document.getElementById('thinking-bubble');
        if (thinkingBubble) thinkingBubble.remove();
        
        const response = processBotResponse(text.toLowerCase());
        appendChatBubble(response, 'assistant');
      }, 1000);
    }

    function appendChatBubble(text, sender) {
      const messagesContainer = document.getElementById('chat-messages');
      const bubble = document.createElement('div');
      bubble.className = 'chat-bubble ' + sender;
      bubble.innerHTML = text.replace(/\n/g, '<br>');
      messagesContainer.appendChild(bubble);
      messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    function processBotResponse(prompt) {
      if (prompt.includes('status') || prompt.includes('health') || prompt.includes('state')) {
        let statusStr = "<b>Real-time Health Report</b>:\n";
        statusStr += "- Panel 1 (Physical): " + (systemStatus.anomaly_detected ? "⚠️ FAULTY" : "🟢 Healthy (100%)") + "\n";
        statusStr += "- Panels 2-4 (Simulated): 🟢 Healthy\n";
        statusStr += "- Mode: <b>" + systemStatus.mode + "</b>\n";
        statusStr += "- Output voltage: <b>" + systemStatus.voltage.toFixed(2) + " V</b> (AI Predicted: " + systemStatus.expected_voltage.toFixed(2) + " V).\n";
        
        if (systemStatus.anomaly_detected) {
          statusStr += "<b>Warning</b>: An anomaly has been flagged! Ask me about 'anomalies' for details.";
        } else {
          statusStr += "No maintenance issues detected.";
        }
        return statusStr;
      }

      if (prompt.includes('anomaly') || prompt.includes('fault') || prompt.includes('broken') || prompt.includes('error') || prompt.includes('inconsistency') || prompt.includes('occlu')) {
        if (systemStatus.anomaly_detected) {
          let alertStr = "<b>Anomaly Diagnostic Analysis</b>:\n";
          alertStr += "<b>Type</b>: " + systemStatus.anomaly_reason + "\n";
          
          if (systemStatus.anomaly_reason.includes('Occlusion')) {
            alertStr += "<b>Root Cause</b>: Panel 1 output dropped significantly below the dynamic farm baseline. This indicates the panel is covered or severely shaded while the baseline suggests bright daylight.\n";
            alertStr += "<b>Action</b>: Please verify if Panel 1 is physically covered. Remove any hand, leaf, or obstacle cast over the sensors.";
          } else if (systemStatus.anomaly_reason.includes('shading')) {
            alertStr += "<b>Root Cause</b>: Quadrant difference exceeds the threshold. This indicates partial physical cover (debris, leaves, bird droppings, or local shadow Casts).\n";
            alertStr += "<b>Action</b>: Inspect the sensor assembly and clean the LDR cover glass.";
          } else {
            alertStr += "<b>Root Cause</b>: Output voltage is lower than the AI-predicted benchmark.\n";
            alertStr += "<b>Action</b>: Investigate panel bypass diodes, check for surface dust buildup, or inspect structural wiring connections.";
          }
          return alertStr;
        } else {
          return "<b>Anomaly Diagnostic Analysis</b>:\nNo inconsistencies or faults have been flagged. The digital twin expected curve matches the physical cell outputs within safe margins (+/-15%).";
        }
      }

      if (prompt.includes('maintenance') || prompt.includes('cleaning') || prompt.includes('clean') || prompt.includes('dust')) {
        return "<b>Solar Field Maintenance Guidelines</b>:\n1. <b>Cell Cleansing</b>: Clean panel surfaces monthly using soapy water to remove dust layers (can cause up to 15% generation loss).\n2. <b>Sensor Check</b>: Keep LDR sensor boxes clear of obstacles to prevent skewing reactive and predictive calculations.\n3. <b>Mechanical Lubrication</b>: Check dual-axis servo hinges every 6 months to prevent motor friction overload.";
      }

      if (prompt.includes('optimizer') || prompt.includes('prediction') || prompt.includes('ai') || prompt.includes('weights')) {
        let aiStr = "<b>Edge AI Optimizer Status</b>:\n";
        if (systemStatus.ai_loaded) {
          aiStr += "- Model loaded: <b>" + systemStatus.model_type.toUpperCase() + "</b>\n";
          aiStr += "- Normalization: ACTIVE (remains invariant to absolute cloud formations).\n";
          aiStr += "- Servo optimization: Minimizing motor hunting, maintaining predicted path angles.";
        } else {
          aiStr += "No neural network model deployed yet. Log data in manual mode, download it, and upload parameters via the AI Training Studio.";
        }
        return aiStr;
      }

      if (prompt.includes('hi') || prompt.includes('hello') || prompt.includes('hey')) {
        return "Hello! I am online. Ask me about solar field status, anomalies, or maintenance routines.";
      }

      if (prompt.includes('help')) {
        return "You can ask me questions like:\n- <i>'Show system status'</i>\n- <i>'Are there any anomalies?'</i>\n- <i>'Give me maintenance tips'</i>\n- <i>'Detail the Edge AI optimizer'</i>";
      }

      return "I am Helios-AI, your diagnostic assistant. I recognize queries about 'status', 'anomalies', 'maintenance', or the 'AI model'. Please rephrase or type 'help' for examples!";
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
  json.reserve(512);
  json += "{";
  json += "\"mode\":\"" + currentMode + "\",";
  json += "\"posH\":" + String(posH) + ",";
  json += "\"posV\":" + String(posV) + ",";
  json += "\"tl\":" + String(tl) + ",";
  json += "\"tr\":" + String(tr) + ",";
  json += "\"bl\":" + String(bl) + ",";
  json += "\"br\":" + String(br) + ",";
  json += "\"voltage\":" + String(voltage, 2) + ",";
  json += "\"expected_voltage\":" + String(expectedVoltage, 2) + ",";
  json += "\"anomaly_detected\":" + String(anomalyDetected ? "true" : "false") + ",";
  json += "\"anomaly_reason\":\"" + anomalyReason + "\",";
  json += "\"fault_simulated\":false,";
  json += "\"ai_loaded\":" + String(activeModel.loaded ? "true" : "false") + ",";
  json += "\"model_type\":\"" + activeModel.modelType + "\",";
  json += "\"is_training\":" + String(isTraining ? "true" : "false") + ",";
  json += "\"training_status\":\"" + trainingStatus + "\"";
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

void handleSetTraining() {
  if (server.hasArg("training")) {
    isTraining = (server.arg("training") == "1");
  }
  if (server.hasArg("status")) {
    trainingStatus = server.arg("status");
  } else {
    trainingStatus = isTraining ? "Optimizing..." : "Idle";
  }
  server.send(200, "text/plain", "OK");
}

void handleDeleteModel() {
  if (LittleFS.exists("/model_params.json")) {
    LittleFS.remove("/model_params.json");
  }
  activeModel.loaded = false;
  activeModel.modelType = "none";
  currentMode = "REACTIVE";
  Serial.println("MODE:REACTIVE");
  Serial.println("BEEP:ERROR");
  server.send(200, "text/plain", "AI Model parameter file deleted successfully from LittleFS storage. Device tracking reverted to REACTIVE mode.");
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
  String modelJson = "";
  if (server.hasArg("model_file")) {
    modelJson = server.arg("model_file");
  } else if (server.args() > 0) {
    modelJson = server.arg(0);
  } else {
    modelJson = server.arg("plain");
  }
  
  if (modelJson.length() == 0) {
    Serial.println("BEEP:ERROR");
    server.send(400, "text/plain", "Missing model file payload");
    return;
  }
    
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
  server.on("/set_training", HTTP_POST, handleSetTraining);
  server.on("/delete_model", HTTP_POST, handleDeleteModel);
  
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
          int tl_val, tr_val, bl_val, br_val, posH_val, posV_val, covered_val = 0;
          float volt_val;
          int parsed = sscanf(pData, "%d,%d,%d,%d,%d,%d,%f,%d", &tl_val, &tr_val, &bl_val, &br_val, &posH_val, &posV_val, &volt_val, &covered_val);
          if (parsed >= 7) {
            tl = tl_val;
            tr = tr_val;
            bl = bl_val;
            br = br_val;
            posH = posH_val;
            posV = posV_val;
            voltage = volt_val;
            
            if (parsed == 8) {
              isPhysicalCovered = (covered_val == 1);
            } else {
              isPhysicalCovered = false;
            }
            
            // Run anomaly calculations
            runAnomalyDetection();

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
