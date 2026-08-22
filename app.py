import os
import cv2
import time
import threading
from flask import Flask, Response, render_template_string, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from supabase import create_client, Client

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;3000000"

# ================= USER CONFIGURATION =================
# Set this to the exact IP shown on your phone's IP Webcam screen
PHONE_IP = "172.22.219.118" 
STREAM_URL = f"http://172.22.219.118:8081/video"
MODEL_PATH = "runs/detect/agri_leaf_model/weights/best.pt"

# Supabase Settings (Insert your project credentials)
SUPABASE_URL = "https://bhyevyehspyzsfhgabyw.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImJoeWV2eWVoc3B5enNmaGdhYnl3Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODc0MDk1NDMsImV4cCI6MjEwMjk4NTU0M30._MkWoU2LbWbWWWxOL0DaZi9Hwmh7jnjFpAEFkbc5zWw"

# Starting Field GPS Origin (Bhopal / Central Agricultural Test Plot)
BASE_LAT = 23.259933
BASE_LNG = 77.412621
# ======================================================

# 1. Initialize Supabase
try:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    print("[SUPABASE] Cloud client active.")
except Exception as e:
    print(f"[SUPABASE WARN] Running in local cache mode: {e}")
    supabase = None

app = Flask(__name__)
CORS(app)

frame_buffer = None
current_gps = {"lat": BASE_LAT, "lng": BASE_LNG}
latest_telemetry = {
    "status": "Rover Navigating Row 1",
    "detections": [],
    "last_seen": "None",
    "fps": 0,
    "current_gps": current_gps,
    "timestamp": 0
}
data_lock = threading.Lock()

# ----------------- FULL RESPONSIVE MISSION CONTROL UI -----------------
HTML_DASHBOARD = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AgriSight Rover - Field Mission Control</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <!-- Leaflet GIS Engine -->
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    .pulse-marker {
      background: rgba(239, 68, 68, 0.9);
      border-radius: 50%;
      box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.8);
      animation: pulse-ring 1.4s infinite cubic-bezier(0.45, 0, 0.2, 1);
    }
    @keyframes pulse-ring {
      0% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.8); }
      70% { transform: scale(1.15); box-shadow: 0 0 0 12px rgba(239, 68, 68, 0); }
      100% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    .custom-scrollbar::-webkit-scrollbar { width: 4px; }
    .custom-scrollbar::-webkit-scrollbar-track { background: #020617; }
    .custom-scrollbar::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
  </style>
</head>
<body class="bg-slate-950 text-slate-100 font-sans min-h-screen p-4 md:p-6 antialiased">
  <div class="max-w-7xl mx-auto space-y-5">
    
    <!-- Top Nav Header -->
    <header class="flex flex-wrap justify-between items-center bg-slate-900/90 backdrop-blur border border-slate-800 p-4 rounded-xl shadow-lg gap-4">
      <div class="flex items-center gap-3">
        <div class="p-2.5 bg-emerald-500/10 border border-emerald-500/30 rounded-lg text-emerald-400 text-xl font-mono">🌾</div>
        <div>
          <h1 class="text-xl font-bold text-white tracking-wide">AgriSight Ground Rover</h1>
          <p class="text-xs text-slate-400">Autonomous Edge Vision & Geospatial Blight Mapping</p>
        </div>
      </div>
      <div class="flex items-center gap-3">
        <div class="flex items-center gap-2 bg-slate-950 border border-slate-800 px-3 py-1.5 rounded-lg text-xs font-mono">
          <span class="w-2.5 h-2.5 rounded-full bg-emerald-400 animate-pulse"></span>
          <span class="text-emerald-400 font-semibold" id="rover-mode">ROVER ACTIVE</span>
        </div>
      </div>
    </header>

    <!-- Top Two Columns: Vision Feed + Satellite Geospatial Mapper -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
      
      <!-- Ground-Mounted Rover Camera -->
      <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-2xl flex flex-col">
        <div class="p-3 bg-slate-950/80 border-b border-slate-800 flex justify-between items-center text-xs font-mono text-slate-400">
          <span class="flex items-center gap-1.5"><span class="w-2 h-2 rounded-full bg-emerald-500"></span> CAM-01: GROUND ROW INSPECTOR</span>
          <span id="fps-counter" class="text-emerald-400 font-bold">-- FPS</span>
        </div>
        <div class="relative w-full aspect-video bg-black flex items-center justify-center">
          <img src="/video_feed" alt="Rover Live Stream" class="w-full h-full object-contain">
        </div>
      </div>

      <!-- Live GPS Field Map -->
      <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-2xl flex flex-col">
        <div class="p-3 bg-slate-950/80 border-b border-slate-800 flex justify-between items-center text-xs font-mono text-slate-400">
          <span>SPATIAL FIELD PLOT (ROW MAPPING)</span>
          <span id="gps-coords" class="text-emerald-400 font-semibold">GPS: --</span>
        </div>
        <div id="map" class="w-full aspect-video z-0"></div>
      </div>

    </div>

    <!-- Bottom Readout Grid: Telemetry Cards & Live Tagged Detections -->
    <div class="grid grid-cols-1 lg:grid-cols-3 gap-5">
      
      <!-- Navigation & Edge Status -->
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-xl flex flex-col justify-between space-y-3">
        <h2 class="text-xs font-semibold uppercase tracking-wider text-slate-400">Edge System Readouts</h2>
        <div class="grid grid-cols-2 gap-2">
          <div class="bg-slate-950 p-3 rounded-lg border border-slate-800">
            <span class="text-[10px] uppercase text-slate-500 block">Row Traverse</span>
            <span class="text-xs font-bold text-emerald-400">Scanning Row 1</span>
          </div>
          <div class="bg-slate-950 p-3 rounded-lg border border-slate-800">
            <span class="text-[10px] uppercase text-slate-500 block">Blight Zones Logged</span>
            <span id="hotspot-count" class="text-xs font-bold text-red-400">0 Hotspots</span>
          </div>
        </div>
        <div class="bg-slate-950 p-3 rounded-lg border border-slate-800">
          <span class="text-[10px] uppercase text-slate-500 block">Last Active Detection</span>
          <span id="last-classification" class="text-sm font-semibold text-white truncate block">None</span>
        </div>
      </div>

      <!-- Live Geo-Tagged Event Log Stream -->
      <div class="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-xl flex flex-col">
        <div class="flex justify-between items-center mb-3">
          <h2 class="text-xs font-semibold uppercase tracking-wider text-slate-400">Real-Time Field Detections</h2>
          <span class="text-[10px] font-mono text-slate-500">Auto-logging to Cloud</span>
        </div>
        <ul id="log-list" class="space-y-2 text-xs font-mono max-h-36 overflow-y-auto pr-1 custom-scrollbar">
          <li class="text-slate-500 default-msg p-2 text-center">Awaiting disease detections along current field line...</li>
        </ul>
      </div>

    </div>

  </div>

  <script>
    // Initialize Satellite / Field Map
    const map = L.map('map', { attributionControl: false }).setView([23.259933, 77.412621], 19);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 22 }).addTo(map);

    // Rover Marker & Breadcrumb Line
    const roverIcon = L.divIcon({
      className: 'bg-emerald-400 w-3.5 h-3.5 rounded-full border-2 border-slate-950 shadow-md',
      iconSize: [14, 14]
    });
    const roverMarker = L.marker([23.259933, 77.412621], {icon: roverIcon}).addTo(map);
    const breadcrumbPath = L.polyline([], { color: '#10b981', weight: 2.5, opacity: 0.8 }).addTo(map);

    const loggedHotspots = new Set();
    let totalHotspots = 0;

    async function syncMissionControl() {
      try {
        const response = await fetch('/telemetry');
        const data = await response.json();
        
        document.getElementById('fps-counter').textContent = `${data.fps} FPS`;
        document.getElementById('gps-coords').textContent = `${data.current_gps.lat.toFixed(6)}, ${data.current_gps.lng.toFixed(6)}`;
        document.getElementById('last-classification').textContent = data.last_seen;

        // Trace Rover Path
        const currentCoord = [data.current_gps.lat, data.current_gps.lng];
        roverMarker.setLatLng(currentCoord);
        breadcrumbPath.addLatLng(currentCoord);

        // Process Blight Pins
        if (data.detections.length > 0) {
          data.detections.forEach(item => {
            const markerKey = `${item.lat}_${item.lng}_${item.label}`;
            if (!loggedHotspots.has(markerKey)) {
              loggedHotspots.add(markerKey);
              totalHotspots++;
              document.getElementById('hotspot-count').textContent = `${totalHotspots} Hotspots`;

              // Drop Pulsing Pin on Satellite Map
              const blightPin = L.divIcon({
                className: 'pulse-marker w-4 h-4 border border-white',
                iconSize: [14, 14]
              });
              L.marker([item.lat, item.lng], { icon: blightPin })
                .addTo(map)
                .bindPopup(`<b>⚠️ Blight Detected</b><br>Class: ${item.label}<br>Confidence: ${item.confidence}%<br>Row GPS: ${item.lat}, ${item.lng}`);

              // Append to UI Event Log
              const list = document.getElementById('log-list');
              const defaultMsg = list.querySelector('.default-msg');
              if (defaultMsg) defaultMsg.remove();

              const li = document.createElement('li');
              li.className = 'p-2 rounded bg-slate-950 border border-red-500/40 text-red-300 flex justify-between items-center';
              const timeStr = new Date().toLocaleTimeString();
              li.innerHTML = `<span>⚠️ <b>${item.label.toUpperCase()}</b></span><span class="text-slate-400">[${item.lat}, ${item.lng}]</span><span class="font-bold text-red-400">${item.confidence}% (${timeStr})</span>`;
              list.prepend(li);
              if (list.children.length > 10) list.removeChild(list.lastChild);
            }
          });
        }
      } catch (err) {
        console.error("Telemetry sync error:", err);
      }
    }
    setInterval(syncMissionControl, 1000);
  </script>
</body>
</html>
"""

# ----------------- FLASK ENDPOINTS -----------------
@app.route('/')
def index():
    return render_template_string(HTML_DASHBOARD)

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            with data_lock:
                frame = frame_buffer
            if frame is None:
                time.sleep(0.01)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/telemetry')
def telemetry():
    with data_lock:
        return jsonify(dict(latest_telemetry))

def run_flask():
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

# ----------------- INFERENCE & ROVER SIMULATION LOOP -----------------
def main():
    global frame_buffer, latest_telemetry, current_gps

    threading.Thread(target=run_flask, daemon=True).start()

    print("[INIT] Loading YOLO Model...")
    try:
        model = YOLO(MODEL_PATH)
        print(f"[MODEL SUCCESS] Loaded weights from {MODEL_PATH}")
    except Exception:
        print(f"[WARN] Custom model '{MODEL_PATH}' not found. Defaulting to standard yolov8n.pt...")
        model = YOLO("yolov8n.pt")

    print(f"[CAMERA] Connecting to phone stream at: {STREAM_URL}")
    cap = cv2.VideoCapture(STREAM_URL)

    if not cap.isOpened():
        print("[WARN] Phone stream unreachable. Falling back to PC Webcam (Index 0)...")
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[FATAL] Could not connect to any camera.")
        return

    print("\n=======================================================")
    print(" ✅ AGRI-ROVER FIELD MAPPING ACTIVE")
    print(" 👉 Dashboard: http://localhost:5000")
    print("=======================================================\n")

    prev_time = time.time()
    last_db_push = 0
    step_counter = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Stream disconnected. Retrying...")
            time.sleep(0.5)
            continue

        curr_time = time.time()
        fps = int(1 / (curr_time - prev_time + 1e-6))
        prev_time = curr_time

        # Traverse along crop row coordinate simulation
        step_counter += 0.005
        sim_lat = round(BASE_LAT + (0.00006 * (step_counter % 25)), 6)
        sim_lng = round(BASE_LNG + (0.00003 * (step_counter % 25)), 6)
        current_gps = {"lat": sim_lat, "lng": sim_lng}

        # Run model inference on ground-camera perspective
        results = model(frame, conf=0.45, verbose=False)
        annotated_frame = results[0].plot()

        _, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        
        detected_items = []
        boxes = results[0].boxes
        if len(boxes) > 0:
            for box in boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = model.names[cls_id]

                detected_items.append({
                    "label": label,
                    "confidence": round(conf * 100, 1),
                    "lat": sim_lat,
                    "lng": sim_lng
                })

            # Sync to Supabase
            if supabase and (curr_time - last_db_push) > 1.0:
                try:
                    payload = {
                        "crop_type": detected_items[0]["label"],
                        "confidence": detected_items[0]["confidence"],
                        "latitude": sim_lat,
                        "longitude": sim_lng,
                        "timestamp": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                    }
                    supabase.table("detections").insert(payload).execute()
                    print(f"[CLOUD SYNC] Blight Pin Saved @ [{sim_lat}, {sim_lng}]")
                    last_db_push = curr_time
                except Exception as err:
                    print(f"[CLOUD ERROR] {err}")

        # Update real-time state
        with data_lock:
            frame_buffer = buffer.tobytes()
            latest_telemetry["fps"] = fps
            latest_telemetry["current_gps"] = current_gps
            latest_telemetry["detections"] = detected_items
            if detected_items:
                latest_telemetry["last_seen"] = f"{detected_items[0]['label']} ({detected_items[0]['confidence']}%)"
                latest_telemetry["timestamp"] = int(curr_time)

        time.sleep(0.01)

    cap.release()

if __name__ == "__main__":
    main()