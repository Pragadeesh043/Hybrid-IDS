# 🛡️ Hybrid IDS Pro: AI-Powered Intrusion Detection System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)

**Hybrid IDS Pro** is a real-time network Intrusion Detection System (IDS) that combines supervised and unsupervised machine learning to identify both known attacks and zero-day threats. 

The system uses a **Hybrid ML Pipeline**:
1.  **Isolation Forest (Unsupervised):** Flags anomalous behavior (weirdness score).
2.  **Random Forest (Supervised):** Classifies specific attack types based on behavioral features and the anomaly score.

---

## ✨ Key Features

- **Real-time Traffic Sniffing:** Powered by Scapy to capture live packets from WiFi or Ethernet.
- **Glassmorphism Dashboard:** Modern, responsive UI using HTML5, CSS3 (Tailwind), and Chart.js.
- **Explainable AI (XAI):** Integrated SHAP analysis to show *why* a specific packet was flagged.
- **Behavioral Analysis:** Uses a 20-feature schema derived from the CIC-IDS-2017 dataset.
- **Threat Intelligence:** Tracks repeated offenders and persistent attack patterns in real-time.

---

## 🏗️ Architecture

```text
├── app.py                # FastAPI Backend & Live Sniffer
├── simulator.py          # Mock Traffic Generator
├── ModelTraining/        # ML Research & Training
│   ├── train_ids_ultra.py # Pipeline (SMOTE + Hybrid Model)
│   └── Evaluation.py     # Metrics & Performance Validation
├── UI/                   # Frontend Assets (HTML/CSS/JS)
├── hybrid_ids_model_ULTRA.pkl # Pre-trained Hybrid Model
└── requirements.txt      # Dependency Management
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.12+**
- **Npcap** (Windows only - required for Live Capture mode. Install in "WinPcap API-compatible mode").
- **Admin/Root Privileges** (Required to run the sniffer on raw sockets).

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Pragadeesh043/Hybrid-IDS.git
    cd Hybrid-IDS
    ```

2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Linux/Mac
    source .venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Running the System

1.  **Start the IDS Backend (Admin Required):**
    ```bash
    # Windows (Run as Administrator)
    python app.py
    ```

2.  **Access the Dashboard:**
    Open **`http://localhost:8000`** in your browser.

3.  **(Optional) Run the Traffic Simulator:**
    If you aren't on a live network with high traffic, use the simulator to test detections:
    ```bash
    python simulator.py
    ```

---

## 📊 Model Performance

Trained on the **CIC-IDS-2017** dataset with **SMOTE** for handling class imbalance.
- **Supervised Model:** Random Forest
- **Unsupervised Model:** Isolation Forest
- **Optimization:** AUPRC (Area Under Precision-Recall Curve)

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 🤝 Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📧 Contact

Pragadeesh - [pragadeesh043@gmail.com](mailto:pragadeesh043@gmail.com)

Project Link: [https://github.com/Pragadeesh043/Hybrid-IDS](https://github.com/Pragadeesh043/Hybrid-IDS)
