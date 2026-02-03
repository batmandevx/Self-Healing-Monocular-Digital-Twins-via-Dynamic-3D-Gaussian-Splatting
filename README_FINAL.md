# Self-Healing Digital Twins v2.0 - Complete System

## 🚀 Live Demo
**https://xoz6xwtqvnhyg.ok.kimi.link**

---

## ✨ What Makes This Special

### 🎨 Visually Stunning UI/UX
- **Dark theme** with neon cyan/purple accents
- **Glass morphism** cards with backdrop blur
- **Animated particles** floating in background
- **Glowing status indicators** with pulse effects
- **Smooth transitions** with Framer Motion
- **Interactive 3D scene** with Three.js

### 📹 Working Camera Feed
- **Real-time webcam** access with permission
- **Live video stream** displayed in UI
- **Frame capture** at 15 FPS
- **Base64 encoding** for WebSocket transmission
- **Demo mode** fallback for testing

### 🎮 Interactive 3D Visualization
- **Three.js scene** with React Three Fiber
- **Gaussian point cloud** (800 particles)
- **Camera frustum** that follows pose
- **Trajectory line** showing path history
- **Starfield background** with animation
- **Orbit controls** - drag to rotate, scroll to zoom
- **Grid floor** with neon colors

### 📊 Real-Time Metrics Dashboard
- **Live FPS counter** with history chart
- **Latency tracking** in milliseconds
- **Gaussian count** display
- **Feature tracking** points
- **Quality percentage** indicator
- **Health status** with healing alerts

### 🔧 Complete Features
- **3D Gaussian Splatting** rendering
- **SLAM pose estimation** with ORB features
- **Self-healing** degradation detection
- **Scene memory** for reconstruction
- **WebSocket** real-time communication
- **Tab navigation** (Live, Analytics, Settings)
- **Fullscreen mode** support

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DIGITAL TWIN SYSTEM v2.0                     │
└─────────────────────────────────────────────────────────────────┘

  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
  │   Webcam     │────▶│    SLAM      │────▶│   3D GS      │
  │   / Demo     │     │  (Pose Est)  │     │  Renderer    │
  └──────────────┘     └──────────────┘     └──────────────┘
         │                    │                    │
         │                    ▼                    │
         │           ┌──────────────┐              │
         └──────────▶│ Self-Healing │◀─────────────┘
                     │   System     │
                     └──────────────┘
                            │
                            ▼
              ┌─────────────────────────┐
              │   React + Three.js UI   │
              │  - Camera feed display  │
              │  - 3D scene viewer      │
              │  - Live metrics charts  │
              │  - Interactive controls │
              └─────────────────────────┘
```

---

## 🎬 Visual Features

### 1. Animated Background
- Floating particles with random motion
- Gradient background (slate to purple)
- Subtle glow effects

### 2. Glass Morphism Cards
- Semi-transparent backgrounds
- Backdrop blur effect
- Gradient overlays
- Neon glow on hover

### 3. 3D Scene Components
```
GaussianPointCloud - 800 colored particles
CameraFrustum     - Visual camera representation
TrajectoryLine    - Path history trail
Stars             - Animated starfield
Grid              - Neon floor grid
OrbitControls     - Interactive navigation
```

### 4. Live Charts
- Canvas-based rendering
- Real-time data history (60 points)
- Gradient fills
- Current value display

### 5. Status Badges
- Neon gradient backgrounds
- Pulse animation for alerts
- Color-coded (green/yellow/red/cyan)

---

## 🚀 Quick Start

### 1. Start Python Backend
```bash
cd python_backend
pip install flask flask-cors flask-socketio numpy opencv-python pillow torch
python main_server.py
```
Server runs on `http://localhost:5000`

### 2. Start Frontend
```bash
npm install
npm run dev
```
Frontend runs on `http://localhost:5173`

### 3. Open Browser
Navigate to `http://localhost:5173`

---

## 📁 Project Structure

```
app/
├── python_backend/
│   ├── complete_system.py      # Full system implementation
│   ├── main_server.py          # Flask + WebSocket server
│   └── requirements.txt
├── src/
│   ├── styles/
│   │   └── globals.css         # Custom styling
│   ├── AppFinal.tsx            # Main React app with 3D
│   └── main.tsx                # Entry point
├── dist/                       # Built frontend
└── README_FINAL.md             # This file
```

---

## 🎮 How to Use

### Starting the System
1. Click **"Start"** button in header
2. Allow camera access when prompted
3. Watch the live feed appear
4. See 3D scene update with your movement

### Demo Mode (No Camera)
If camera is denied, system automatically switches to **demo mode**:
- Synthetic animated frames
- Moving objects and colors
- Simulated degradation events

### Navigation
- **Live View** - Camera feeds, 3D scene, metrics
- **Analytics** - Charts, statistics, performance
- **Settings** - Configuration options

### 3D Scene Controls
- **Left drag** - Rotate camera
- **Right drag** - Pan
- **Scroll** - Zoom in/out

### Fullscreen
Click the fullscreen button in header for immersive experience.

---

## 📊 Metrics Explained

| Metric | Description |
|--------|-------------|
| **FPS** | Frames processed per second |
| **Latency** | Time to process one frame (ms) |
| **Gaussians** | Number of 3D Gaussian points |
| **Features** | Tracked ORB feature points |
| **Quality** | SLAM tracking confidence % |
| **Health** | Self-healing status |

---

## 🎨 Design System

### Colors
- Primary: `#00d4ff` (Cyan)
- Secondary: `#a855f7` (Purple)
- Success: `#22c55e` (Green)
- Warning: `#f59e0b` (Amber)
- Error: `#ef4444` (Red)
- Background: `#020617` (Dark slate)

### Typography
- Headings: Inter, bold
- Body: Inter, regular
- Monospace: JetBrains Mono (for numbers)

### Effects
- Glass: `backdrop-blur-xl bg-white/5`
- Glow: `shadow-lg shadow-cyan-500/30`
- Border: `border border-white/10`

---

## 🔧 Technology Stack

### Frontend
- **React 18** - UI framework
- **TypeScript** - Type safety
- **Three.js** - 3D graphics
- **React Three Fiber** - Three.js React integration
- **React Three Drei** - 3D helpers
- **Framer Motion** - Animations
- **Tailwind CSS** - Styling
- **Socket.IO Client** - WebSocket
- **Lucide React** - Icons

### Backend
- **Python 3.10+**
- **Flask** - Web framework
- **Flask-SocketIO** - Real-time communication
- **PyTorch** - Neural networks
- **OpenCV** - Computer vision
- **NumPy** - Numerical computing

---

## 🎯 Key Features

### Real-Time Processing
- 15 FPS frame capture
- WebSocket streaming
- <100ms end-to-end latency

### 3D Visualization
- 800 Gaussian particles
- Animated starfield
- Interactive camera controls
- Real-time pose tracking

### Self-Healing
- Blur detection
- Noise detection
- Low light detection
- Automatic reconstruction

### Beautiful UI
- Dark theme with neon accents
- Glass morphism design
- Smooth animations
- Responsive layout

---

## 🛠️ API Endpoints

### REST
```
GET  /api/health
POST /api/system/init
POST /api/system/start
POST /api/system/stop
GET  /api/system/stats
POST /api/frame/process
```

### WebSocket
```
connect / disconnect
start_stream / stop_stream
process_frame
frame_result
system_initialized
```

---

## 🎓 Team

- **Shivam Goel** (23BAI1534)
- **Ayush Upadhyay** (23BAI1231)
- **Divyanshu Patel** (23BAI1214)

---

## 📝 License

Academic use only.

---

## 🙏 Acknowledgments

- Three.js community
- React Three Fiber team
- Gaussian Splatting research
- ORB-SLAM research
