# 🚦 Smart Traffic Control System Using YOLOv5

A Computer Vision-based Smart Traffic Control System that dynamically adjusts traffic signal timings based on real-time vehicle density and vehicle class (cars, heavy vehicles, two-wheelers/auto-rickshaws, and emergency vehicles) in each lane.

---

## 🧠 Features

* 🔍 **YOLOv5 Vehicle Detection** (supports both COCO and custom IDD/IDK20K weights)
* 🚗 **Multi-Class Counting**: Cars, Heavy Vehicles (`bus`/`truck`), Small Vehicles (`Small_Vehicles`/`motorcycle`/`bicycle`), and Emergency Vehicles
* ⚡ **Priority-Based Scheduling**: Serves the highest-density or emergency lane first, with a configurable yellow transition phase
* 📊 **CSV Export & Annotated Outputs**: Exports lane-wise timings to `signal_output.csv`
* 🎥 **Image & Video Support**: Uniformly processes `.jpg`/`.png` images and `.mp4`/`.avi` video feeds
* 🌐 **Interactive Streamlit Dashboard**: Run detection directly from the UI, upload custom lane media, or simulate from `signal_output.csv`

---

## 📁 Project Structure

```text
Smart-Traffic-Control/
├── data/
│   ├── images/            # Sample lane images (lane1.jpg - lane4.jpg)
│   └── videos/            # Sample lane videos (lane1.mp4, lane2.mp4)
├── Demo.mp4               # Demo video
├── app.py                 # Streamlit interactive dashboard
├── main.py                # CLI detection + timing pipeline
├── detect.py              # YOLOv5 model loading & vehicle counting
├── traffic_logic.py       # Dynamic signal timing & priority scheduler
├── media_utils.py         # Unified image/video loading & preprocessing
├── train.py               # YOLOv5 fine-tuning script
├── requirements.txt       # Python dependencies
├── signal_output.csv      # Generated lane timing output
├── PROJECT_REPORT.md      # Detailed architecture & research report
├── LICENSE
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/piyushnitkkr/Smart-Traffic-Control.git
cd Smart-Traffic-Control
pip install -r requirements.txt
git clone https://github.com/ultralytics/yolov5
```

---

## 🚀 Usage

### ▶️ Run Detection + Signal Logic (CLI)

```bash
python main.py
```

Optional flags:

```bash
python main.py --sources data/images/lane1.jpg data/images/lane2.jpg --save-annotated outputs --conf 0.4
python main.py --sources data/videos/lane1.mp4 data/videos/lane2.mp4 --no-prioritize
```

### 🌐 Run Streamlit Dashboard

```bash
streamlit run app.py
```

### 🏋️ Fine-Tune YOLOv5 on IDD / IDK20K

```bash
python train.py --data idd_dataset/data.yaml --weights yolov5s.pt --epochs 50
```

---

## 🧠 Signal Timing Formula

$$\text{Duration} = \min\big(10 + 2 \cdot N_{\text{cars}} + 4 \cdot N_{\text{big}} + 1 \cdot N_{\text{small}},\ 80\big)$$

* **Max Cap (`80s`)** prevents starvation on other lanes.
* **Priority Score** serves higher-density lanes (and emergency vehicles) first.

---

## 📜 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
