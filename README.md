
# 🧠 Interactive 5×3 BAM OCR & Noise-Recovery Simulator

An interactive Python and **Streamlit** application implementing a **Bidirectional Associative Memory (BAM)** neural network (Kosko, 1988) for Optical Character Recognition (OCR) and noisy character reconstruction on $5 \times 3$ bipolar pixel grids.

---

## 📌 Project Overview

**Bidirectional Associative Memory (BAM)** is a two-layer heteroassociative recurrent neural network that learns associations between pairs of patterns $(X \leftrightarrow Y)$ and recalls them in both directions:

* **Forward Pass ($X \to Y$):** Maps a $1 \times 15$ flattened character pixel vector ($X$) to a compact bipolar class code ($Y$) using the Hebbian weight matrix $W$ ($15 \times m$).
* **Backward Pass ($Y \to X$):** Reconstructs the clean $1 \times 15$ character grid ($X$) from the recalled class code ($Y$) using the transpose matrix $W^T$ ($m \times 15$).
* **Energy Minimization:** Alternates forward and backward passes until equilibrium is reached, minimizing the Lyapunov energy function:
  $$
  E = -X \cdot W \cdot Y^T
  $$

---

## ✨ Key Features

* **Complete A–Z $5 \times 3$ Bipolar Dataset:** Pre-encoded $1 \times 15$ bipolar vectors (`+1` for shaded pixels, `-1` for blank pixels) for all 26 uppercase English letters, alongside orthogonal 2-bit and 4-bit Walsh/Hadamard target vectors.
* **Preset & Custom Training Modes:**
  * **2-Letter Mode:** Includes built-in presets (`P` vs. `R`, `A` vs. `C`, `X` vs. `O`) as well as custom pair selection from A–Z.
  * **4-Letter Mode:** Stores up to 4 characters simultaneously using 4-bit orthogonal Walsh/Hadamard target vectors.
* **Interactive $5 \times 3$ Pixel Editor & Noise Injector:** Click individual pixels to toggle `+1 / -1` states or inject random bit-flip noise ($k$ corrupted pixels) to observe real-time denoising, ambiguity (`0` net input), and misclassification boundaries.
* **Live Mathematical Trace & Visual Analytics:**
  * Step-by-step forward/backward resonance log with Lyapunov energy ($E$) tracking.
  * Full inspection of the Hebbian weight matrix $W$ and its transpose $W^T$.
  * **$5 \times 3$ Distinguishing-Pixel Heatmap:** Highlights non-zero separating weights versus shared zero weights.

---

## 📁 Folder Structure

```text
bam_ocr_project/
├── dataset.py      # 5x3 bipolar character grids (A-Z) & orthogonal target vectors
├── bam_core.py     # Hebbian training, bipolar activation, recall loop & energy math
├── test_notes.py   # Automated verification tests (P/R, A/C, X/O & 4-letter cases)
├── app.py          # Interactive Streamlit web dashboard
└── README.md       # Project documentation
```
App deployed on- [https://ocrbam.streamlit.app/](https://ocrbam.streamlit.app/)
