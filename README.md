# Aspect Extraction Using Transformer Model (AETM)

A **Multi-Task DistilBERT** NLP framework that jointly extracts **product aspects** and classifies whether each review expresses sentiment **explicitly or implicitly** across **57,000 electronic product reviews**.

- **Dataset (Kaggle):** [Electronic Product Reviews Dataset](https://www.kaggle.com/datasets/hiteshpatil/electronicreview)
- **Repository:** https://github.com/Hitehpatil/Aspeect-Extraction-
- **Capstone Project:** B.Tech IT, SVKM's NMIMS (MPSTME, Shirpur) — Academic Year 2025–26

---

## Problem Statement
Standard sentiment analysis only scores overall polarity (positive/negative) and misses **which specific feature** customers are praising or criticizing—especially **implicit** references (e.g., *"speed charging and long lasting"* → `Battery`, `Implicit`). AETM solves both tasks simultaneously with a lightweight Transformer architecture suitable for real-time review analysis.

---

## Architecture: Multi-Task DistilBERT
Uses a shared pre-trained **`distilbert-base-uncased`** encoder (40% fewer parameters and ~60% faster inference than BERT while retaining over 97% of BERT's performance) with **two parallel classification heads** attached to the `[CLS]` token representation:

1. **Aspect Category Head** — predicts the product feature (e.g., `Battery`, `Display`, `Quality`, `Performance`, `General`).
2. **Type Classification Head** — predicts whether the aspect is **`Explicit`** or **`Implicit`**.

```text
Kaggle Electronics Reviews (~57,000)
        │
        ▼
Data Cleaning, Label Encoding & Train/Val/Test Split
        │
        ▼
DistilBERT Tokenizer (base-uncased, max_len=128) → input_ids, attention_mask
        │
        ▼
Shared DistilBERT Encoder ([CLS] embedding)
   ├──► FC Classifier Head 1: Aspect Category
   └──► FC Classifier Head 2: Type (Explicit / Implicit)
        │
        ▼
Joint Training (AdamW + Combined CrossEntropyLoss + Linear Warmup/Decay)
        │
        ▼
Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix) & Inference UI
```

---

## Dataset
- **Source:** [Kaggle — Electronic Product Reviews](https://www.kaggle.com/datasets/hiteshpatil/electronicreview)
- **Size:** ~57,000 customer reviews across categories including smartphones, Smart TVs, and laptops.
- **Columns:** `Unique_ID`, `Category`, `Review text`, `Aspect`, `Implicit / Explicit`.

---

## Training Configuration
| Parameter | Value |
|---|---|
| **Base Model** | `distilbert-base-uncased` (Hugging Face Transformers) |
| **Framework** | PyTorch |
| **Max Sequence Length** | 128 tokens |
| **Optimizer** | AdamW |
| **Loss Function** | Combined `CrossEntropyLoss` (both heads) |
| **LR Scheduler** | Linear warmup & decay |
| **Epochs** | 3 |
| **Checkpointing** | Automatically saves best-performing validation model |

---

## Results
### Type Classification Report (`Explicit` vs. `Implicit`) — 7,011 Held-Out Samples
| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Explicit** | 98.76% | 98.55% | 98.65% | 4,578 |
| **Implicit** | 99.12% | 99.08% | 99.10% | 2,433 |
| **Accuracy** | — | — | **99.05%** | **7,011** |
| **Macro Avg** | 98.94% | 98.82% | **98.87%** | 7,011 |
| **Weighted Avg** | 98.95% | 98.83% | **98.88%** | 7,011 |

*(Add the Aspect Category classification report here if available in your notebook.)*

---

## Demo Output
Interactive **Review Aspect Analyzer** interface accepting live review text and returning predicted aspect category and type.
- Example input: *"Compare to the Brice this phone is best phone. And it's battery is speed charging and long lasting."*
- Output: **Aspect:** `battery` | **Type:** `implicit`

<!-- Optional: add your Slide 17 screenshot as screenshots/demo.png -->
<!-- ![Review Aspect Analyzer](screenshots/demo.png) -->

---

## Tech Stack
- **Language:** Python
- **Deep Learning & NLP:** PyTorch, Hugging Face Transformers (`DistilBERT`)
- **Evaluation & Data:** scikit-learn, Pandas, NumPy

---

## Getting Started (Local Setup)
```bash
git clone [ADD-YOUR-GITHUB-REPO-URL]
cd [ADD-YOUR-REPO-FOLDER]

python -m venv .venv
# Windows PowerShell
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```
Run the training notebook or script inside this repository to reproduce fine-tuning and evaluation using the Kaggle dataset above.

---

## Future Scope
- Experiment with **DeBERTa-v3** / **XLNet** for deeper contextual representation and **XLM-R** for multilingual reviews.
- Add aspect-level sentiment polarity (positive / neutral / negative) and summarization dashboards.
- Package inference behind a lightweight REST API for real-time e-commerce review monitoring.

---

## Team & Guidance
- **Hitesh Patil** — [GitHub](https://github.com/Hitehpatil) | [LinkedIn](https://www.linkedin.com/in/hitesh-patil-49aa13265/)
- **Vivek Suryawanshi**
- **Chandrakant Mali**
- **Guided by:** Prof. Sonia Relan, IT Department, MPSTME (NMIMS Shirpur)
