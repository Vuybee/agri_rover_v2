import os
import cv2
import time
import threading
from flask import Flask, Response, render_template_string, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from supabase import create_client, Client

# Set socket timeout for OpenCV network capture (3 seconds)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;3000000"

# ================= CONFIGURATION =================
# Set this to your phone's IP from the IP Webcam app
PHONE_IP = "172.22.219.118"
STREAM_URL = f"http://172.22.219.118:8081/video"
MODEL_PATH = "runs/detect/agri_leaf_model/weights/best.pt"

# Supabase Credentials (replace with your exact values)
SUPABASE_URL = "https://bhyevyehspyzsfhgabyw.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImJoeWV2eWVoc3B5enNmaGdhYnl3Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODc0MDk1NDMsImV4cCI6MjEwMjk4NTU0M30._MkWoU2LbWbWWWxOL0DaZi9Hwmh7jnjFpAEFkbc5zWw"
# =================================================

# 1. Initialize Supabase Client
try:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    print("[SUPABASE] Cloud client initialized successfully.")
except Exception as e:
    print(f"[SUPABASE WARN] Could not initialize client: {e}")
    supabase = None

# 2. Flask Streaming & API Server Setup
app = Flask(__name__)
CORS(app)

frame_buffer = None
latest_telemetry = {
    "status": "Scanning Rows...",
    "detections": [],
    "last_seen": "None",
    "fps": 0,
    "cloud_synced": False,
    "timestamp": 0
}
data_lock = threading.Lock()

# ----------------- EMBEDDED DASHBOARD UI -----------------
HTML_DASHBOARD = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AgriSight Rover - Mission Control</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 font-sans min-h-screen p-6">
  <div class="max-w-6xl mx-auto space-y-6">
    
    <header class="flex justify-between items-center border-b border-slate-800 pb-4">
      <div>
        <h1 class="text-2xl font-bold text-emerald-400 tracking-wide">🌾 AgriSight Rover Vision</h1>
        <p class="text-xs text-slate-400">Edge AI Blight Inspector & Cloud Telemetry Pipeline</p>
      </div>
      <div class="flex items-center gap-3">
        <span class="flex h-3 w-3 relative">
          <span class="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
          <span class="relative inline-flex rounded-full h-3 w-3 bg-emerald-500"></span>
        </span>
        <span class="text-xs font-mono bg-slate-900 border border-slate-700 px-3 py-1.5 rounded-md text-emerald-300">CLOUD SYNC LIVE</span>
      </div>
    </header>

    <main class="grid grid-cols-1 lg:grid-cols-3 gap-6">
      
      <div class="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-2xl">
        <div class="p-3 border-b border-slate-800 flex justify-between items-center text-xs font-mono text-slate-400">
          <span>SOURCE: CAM-01 (ACTIVE FEED)</span>
          <span id="fps-badge">FPS: --</span>
        </div>
        <div class="relative w-full aspect-video bg-black flex items-center justify-center">
          <img src="/video_feed" alt="Live Camera Feed" class="w-full h-full object-contain">
        </div>
      </div>

      <div class="space-y-6">
        <div class="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl">
          <h2 class="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-4">Edge Telemetry</h2>
          <div class="space-y-3">
            <div class="bg-slate-950 p-3 rounded-lg border border-slate-800">
              <span class="text-xs text-slate-500 block">Current Status</span>
              <span id="status-label" class="text-base font-semibold text-emerald-400">Scanning Rows...</span>
            </div>
            <div class="bg-slate-950 p-3 rounded-lg border border-slate-800">
              <span class="text-xs text-slate-500 block">Last Classification</span>
              <span id="last-seen" class="text-base font-semibold text-white">None</span>
            </div>
          </div>
        </div>

        <div class="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl">
          <h2 class="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-3">Live Log Stream (Cloud Synced)</h2>
          <ul id="log-list" class="space-y-2 text-xs font-mono max-h-48 overflow-y-auto pr-1">
            <li class="text-slate-500 default-msg">Awaiting detection events...</li>
          </ul>
        </div>
      </div>

    </main>
  </div>

  <script>
    let lastProcessedTimestamp = 0;

    async function updateTelemetry() {
      try {
        const res = await fetch('/telemetry');
        const data = await res.json();
        
        document.getElementById('fps-badge').textContent = `FPS: ${data.fps}`;
        document.getElementById('last-seen').textContent = data.last_seen;
        
        if (data.detections.length > 0 && data.timestamp !== lastProcessedTimestamp) {
          lastProcessedTimestamp = data.timestamp;
          const list = document.getElementById('log-list');
          
          const defaultMsg = list.querySelector('.default-msg');
          if (defaultMsg) defaultMsg.remove();

          data.detections.forEach(item => {
            const li = document.createElement('li');
            li.className = 'p-2 rounded bg-slate-950 border border-emerald-500/30 text-emerald-300 flex justify-between';
            const timeStr = new Date().toLocaleTimeString();
            li.innerHTML = `<span>☁️ ${item.label}</span><span class="font-bold">${item.confidence}% (${timeStr})</span>`;
            list.prepend(li);
            if (list.children.length > 7) list.removeChild(list.lastChild);
          });
        }
      } catch (e) {
        console.error(e);
      }
    }
    setInterval(updateTelemetry, 1000);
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
                encoded = frame_buffer
            if encoded is None:
                time.sleep(0.01)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + encoded + b'\r\n')
            time.sleep(0.03)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/telemetry')
def telemetry():
    with data_lock:
        return jsonify(dict(latest_telemetry))

def run_flask():
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

# ----------------- MAIN INFERENCE LOOP -----------------
def main():
    global frame_buffer, latest_telemetry

    # Start Flask server thread
    threading.Thread(target=run_flask, daemon=True).start()

    # Load YOLO Model
    print("[INIT] Loading YOLO Model...")
    try:
        model = YOLO(MODEL_PATH)
        print(f"[MODEL SUCCESS] Loaded {MODEL_PATH}")
    except Exception:
        print(f"[WARN] Custom model '{MODEL_PATH}' not found. Defaulting to yolov8n.pt...")
        model = YOLO("yolov8n.pt")

    # Connect to Video Source
    print(f"[CAMERA] Attempting stream at: {STREAM_URL}")
    cap = cv2.VideoCapture(STREAM_URL)

    if not cap.isOpened():
        print("[WARN] Phone stream unreachable. Falling back to Local PC Webcam (Index 0)...")
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[FATAL] Could not connect to any camera.")
        return

    print("\n=======================================================")
    print(" ✅ AGRI-ROVER SERVER LIVE")
    print(" 👉 Dashboard URL: http://localhost:5000")
    print("=======================================================\n")

    prev_time = time.time()
    last_db_push = 0
    DB_COOLDOWN = 1.0  # Minimum seconds between cloud writes

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame drop/reconnecting...")
            time.sleep(0.5)
            continue

        curr_time = time.time()
        fps = int(1 / (curr_time - prev_time + 1e-6))
        prev_time = curr_time

        # Run inference
        results = model(frame, conf=0.45, verbose=False)
        annotated_frame = results[0].plot()

        # JPEG encode for web streaming
        _, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        
        # Parse detections
        detected_items = []
        boxes = results[0].boxes
        if len(boxes) > 0:
            for box in boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                detected_items.append({
                    "label": label,
                    "confidence": round(conf * 100, 1)
                })

            # Cloud write to Supabase (Rate-Limited)
            if supabase and (curr_time - last_db_push) > DB_COOLDOWN:
                try:
                    payload = {
                        "crop_type": detected_items[0]["label"],
                        "confidence": detected_items[0]["confidence"],
                        "latitude": round(23.2599 + (0.0001 * (curr_time % 10)), 6),
                        "longitude": round(77.4126 + (0.0001 * (curr_time % 10)), 6),
                        "timestamp": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                    }
                    supabase.table("detections").insert(payload).execute()
                    print(f"[CLOUD SYNC] {payload['crop_type']} ({payload['confidence']}%) @ Lat: {payload['latitude']}")
                    last_db_push = curr_time
                except Exception as db_err:
                    print(f"[CLOUD ERROR] {db_err}")

        # Atomic state update
        with data_lock:
            frame_buffer = buffer.tobytes()
            latest_telemetry["fps"] = fps
            latest_telemetry["detections"] = detected_items
            if detected_items:
                latest_telemetry["last_seen"] = f"{detected_items[0]['label']} ({detected_items[0]['confidence']}%)"
                latest_telemetry["timestamp"] = int(curr_time)

        time.sleep(0.01)

    cap.release()

if __name__ == "__main__":
    main()