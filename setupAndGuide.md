
# Setup & Run Guide — Interactive 5×3 BAM OCR & Noise-Recovery Simulator

This guide provides step-by-step instructions to configure your Python environment, verify the core Bidirectional Associative Memory (BAM) math engine, and launch the interactive Streamlit web application.

---

## 1. Prerequisites

* **Python 3.8 or higher** installed on your system.
* **pip** (Python package manager).
* A terminal or command prompt (Command Prompt, PowerShell, Bash, Zsh, or VS Code Integrated Terminal).

---

## 2. Project Directory Structure

Ensure all project files are saved inside the **same directory** (`bam_ocr_project/`) so that relative imports (`from dataset import ...` and `from bam_core import ...`) work properly:

```text
bam_ocr_project/
├── dataset.py          # 5x3 bipolar character vectors (A–Z) & orthogonal target codes
├── bam_core.py         # Hebbian learning, activation functions, recall loop & energy math
├── test_notes.py       # Automated verification suite (P/R, A/C, X/O & 4-letter cases)
├── app.py              # Interactive Streamlit web dashboard
├── README.md           # Project overview and mathematical reference
└── SETUP_AND_RUN.md    # Step-by-step installation and execution guide
```

---

## 3. Step-by-Step Environment Setup

### Step 1: Navigate to the Project Folder

Open your terminal and change to the project directory:

```bash
cd path/to/bam_ocr_project
```

### Step 2: Create a Virtual Environment (`venv`)

Creating an isolated virtual environment prevents package version conflicts:

* **Windows:**
  ```cmd
  python -m venv venv
  ```
* **Linux / macOS:**
  ```bash
  python3 -m venv venv
  ```

### Step 3: Activate the Virtual Environment

Activate `venv` before installing dependencies or running scripts:

* **Windows (Command Prompt):**
  ```cmd
  venv\Scripts\activate
  ```
* **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```

  > **Note:** If PowerShell restricts script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, then re-run `.\venv\Scripts\Activate.ps1`.
  >
* **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

Once activated, `(venv)` will appear at the beginning of your terminal prompt.

### Step 4: Install Required Dependencies

With `(venv)` active, install **NumPy**, **Pandas**, and **Streamlit**:

```bash
pip install numpy pandas streamlit
```

*(Optional)* Save the installed package list to a `requirements.txt` file:

```bash
pip freeze > requirements.txt
```

---

## 4. Running & Verifying the Files

### Step 1: Run the Core Engine Sanity Check (`bam_core.py`)

Verify quick training and recall on the `'P'` vs. `'R'` pair:

```bash
python bam_core.py
```

**Expected Output:**

```text
Weight matrix shape: (15, 2)
Recalled Y for 'P': [-1, 1]
Final Lyapunov Energy: -30
```

### Step 2: Run the Full Verification Suite (`test_notes.py`)

Validate all reference cases (`P` vs. `R` clean recall and confusion cases, `A` vs. `C` noise recovery, `X` vs. `O`, and 4-letter Walsh/Hadamard storage):

```bash
python test_notes.py
```

**Expected Output:**

```text
[PASS] Exam Q.3 ('P' vs 'R') clean recall, energy (-30), and confusion cases verified!
[PASS] Notebook ('A' vs 'C') orthogonality, recall, and noise recovery verified!
[PASS] Notebook Page 4 ('X' vs 'O') clean recall and reconstruction verified!
[PASS] 4-letter Walsh/Hadamard capacity test ('C', 'I', 'L', 'X') verified!

All verification tests passed successfully!
```

### Step 3: Launch the Interactive Web App (`app.py`)

Start the Streamlit dashboard using the `streamlit run` command (**do not** run `python app.py` directly):

```bash
streamlit run app.py
```

1. The terminal will display a local server URL, typically **`http://localhost:8501`**.
2. Your browser will open automatically. If not, copy and paste **`http://localhost:8501`** into your browser address bar.
3. To stop the server when finished, return to the terminal and press **`Ctrl + C`**.

---

## 5. Interactive Usage Guide (Inside `app.py`)

| Panel / Section                            | What You Can Do                                                                                                                                                                                                                                                      |
| :----------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Sidebar (Training Setup)**      | Switch between **2-Letter Mode** (2-bit orthogonal targets) and **4-Letter Mode** (4-bit Walsh targets). Select presets (`P vs R`, `A vs C`, `X vs O`) or any custom letters from **A–Z**, and inspect pairwise Hamming distance ($d_H$). |
| **2. Left Column (Input Grid)**      | Click **Load Template** to load a clean character, toggle any of the **15 pixel buttons** (`+1` / `-1`), or use the **Random Noise** slider + **Inject Noise** button to flip $k$ pixels.                                              |
| **3. Middle Column (Prediction)**    | View the detected character, recalled target code ($Y$), final **Lyapunov Energy ($E = -X \cdot W \cdot Y^T$)**, convergence iterations, and corrupted pixel count.                                                                                        |
| **4. Right Column (Reconstruction)** | Inspect the denoised $5 \times 3$ grid reconstructed via the backward pass ($Y \cdot W^T$).                                                                                                                                                                      |
| **5. Bottom Analytics Tabs**         | Explore the **Step-by-Step Resonance Trace**, full **$W$ and $W^T$ matrices**, and the **$5 \times 3$ Distinguishing-Pixel Heatmap**.                                                                                                        |

---

## 6. Troubleshooting

* **`ModuleNotFoundError: No module named 'dataset'`:** Confirm your terminal's working directory is `bam_ocr_project/` where `dataset.py`, `bam_core.py`, and `app.py` reside.
* **`streamlit: command not found`:** Ensure your virtual environment `(venv)` is activated before running `streamlit run app.py`.
* **Port `8501` already in use:** Launch on an alternate port:
  ```bash
  streamlit run app.py --server.port 8502
  ```
* **Restarting the app later:** Navigate to `bam_ocr_project/`, activate `(venv)`, and run `streamlit run app.py` directly (no need to recreate `venv` or reinstall libraries).
