# ESP32-Spectral-Trainer ⚡🔬

**ESP32-Spectral-Trainer** is a comprehensive Python desktop application designed for spectral data visualization, preprocessing, machine learning model training, and direct C/C++ header export for deployment on **ESP32** microcontrollers.

---

## ✨ Features

- **📊 Spectral Visualization & Processing:**
  - Interactive GUI built with Tkinter and Matplotlib.
  - Multi-file loading (`.csv`, `.asc`, `.txt`, `.dat`, `.prn`) with automatic group detection.
  - Preprocessing pipeline: Savitzky-Golay filtering, normalization (Min-Max, Standard, Area, Vector), baseline correction, and noise clipping.

- **🤖 Machine Learning Suite:**
  - Train classification models on spectral datasets.
  - Principal Component Analysis (PCA) for dimensionality reduction.
  - Model evaluation with confusion matrices and performance metrics.

- **🚀 ESP32 Edge Deployment:**
  - Export trained ML models directly to C/C++ header files (`.h`) optimized for ESP32/embedded execution.
  - Export PCA transformation matrices (`weights`, `means`, `explained variance`) for on-device inference without heavy dependencies.

- **📄 Automated Reporting:**
  - Generate detailed PDF/HTML analysis and training reports.

---

## 📁 Project Structure

```
├── main.py            # Main application controller & GUI entry point
├── gui.py             # Tkinter user interface definitions & layouts
├── ml.py              # Machine Learning training, evaluation & ESP32 exporters
├── plotting.py        # Matplotlib plot manager & preprocessing manager
├── utils.py           # Logging, validation, file loading & auto-grouping utilities
├── requirements.txt   # Python dependencies
└── verify_install.py  # Environment & dependency check script
```

---

## 🛠️ Installation & Usage

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Setup Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python main.py
```

---

## 🔌 ESP32 Export Workflow
1. Load your raw spectral files in the application.
2. Apply necessary preprocessing (e.g., Savitzky-Golay smoothing, normalization).
3. Train your ML model / compute PCA.
4. Use the **Export for ESP32** option to generate the standalone `.h` header files.
5. Include the generated header files directly in your ESP32 Arduino/ESP-IDF firmware project!

---

## 📜 License
This project is open-source and available under the MIT License.
