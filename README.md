# fine-tuned-MBerT-for-automated-detection-of-bilingual-fake-news-
MBerT fine tuning and optimization for bilingual fake news detection using sequential ablation
# Optimasi Model mBERT Berbasis Fine-Tuning untuk Deteksi Otomatis Berita Hoax Politik DwiBahasa

**"Optimasi Model mBERT Berbasis Fine-Tuning untuk Deteksi Otomatis Berita Hoax Politik DwiBahasa"** — Bilingual Indonesian–English Political Hoax News Detection (Group 4, IS794-E).

---

## 📋 Overview

Political disinformation increasingly circulates across both Indonesian and English media ecosystems, yet most hoax detection systems are trained on a single language or suffer from dataset shortcuts (such as publisher watermarks, metadata leakage, or extreme length imbalances between fake and legitimate news).

This project develops and optimizes a unified bilingual political hoax classifier using **Multilingual BERT (`bert-base-multilingual-cased`, mBERT)**. We construct a balanced, leak-free **v2 bilingual Indonesian–English political news dataset** (8,000 pre-merge articles; 7,947 deduplicated articles across locked train/val/test splits), benchmark mBERT against monolingual transformers (**BERT** for English, **IndoBERT** for Indonesian) and linear **TF-IDF + Logistic Regression** baselines, and systematically optimize mBERT through a **controlled sequential ablation study (Stages A–D)** followed by **3-seed statistical testing (Stage E)** and **out-of-distribution generalization stress tests (Stage F)**.

### Key Features

- **Unified Bilingual Political Hoax Detection (ID–EN):** Single `bert-base-multilingual-cased` classifier achieving **0.9818 ± 0.0038** 3-seed Test Macro F1 (**0.9933** Indonesian, **0.9705** English), closely matching dedicated monolingual BERT and IndoBERT models.
- **Leak-Free Balanced v2 Corpus:** Eliminates boilerplate datelines, fact-check tags (`[SALAH]`, `[arsip]`), non-political contamination, and within-language length shortcuts, verified with zero URL/title overlap across splits.
- **Controlled Sequential Fine-Tuning Ablation (Stages A–D):** Evaluates input length & truncation (`128`, `256 head`, `256 head+tail`, `512 head`), learning rate, warmup × weight decay interaction, and layer-wise strategies (`Full FT`, `LLRD`, `Gradual Unfreezing`) strictly on validation data under single-GPU academic compute budgets.
- **Statistical & Generalization Rigor (Stages E–F):** Validates gains across 3 random seeds (`42, 123, 2026`) with paired exact McNemar's tests, unseen-publisher held-out evaluations (unseen Reuters & unseen Antara), and zero-shot cross-lingual transfer (`ID → EN` and `EN → ID`).

---

## 🎯 Key Contributions

1. **Clean Bilingual Political News Benchmark (v2):** Curated and audited 7,947 balanced ID–EN political news articles combining Indonesian national news portals and TurnBackHoax/MAFINDO claims with English WELFake political news, reducing length+style linear probe accuracy on Indonesian from 95.1% (v1) to 73.9% (v2).
2. **Truncation-Aware Bilingual Optimization:** Demonstrated that **`max_length = 256` with `head_tail` truncation** (50% opening + 50% closing body tokens) outperforms `512 head` (`0.9824` vs. `0.9799` Val Macro F1) while reducing the train–validation overfitting gap (`0.0201 → 0.0166`) and avoiding mid-article attention dilution on long English articles (97.8%–98.7% exceed 256 tokens).
3. **Hyperparameter Synergy Finding:** Identified that pairing **`10%` linear warmup** with **`weight_decay = 0.0`** at **`lr = 2e-5`** yields peak validation Macro F1 (**0.9832**), whereas stacking warmup + `0.01` weight decay over-regularizes English classification.
4. **Verified Source-Independent & Cross-Lingual Generalization:** Proved that tuned mBERT retains **0.9655 Macro F1** on completely unseen Reuters articles and **0.9560** on unseen Antara articles, while outperforming TF-IDF by **+0.3186 Macro F1** in zero-shot `EN → ID` transfer (`0.7313` vs. `0.4127`).

---

## Project Architecture / Research Workflow

```mermaid
flowchart TD
    A["Phase 1: Data Collection & Audit<br/>4 v2 CSVs (8,000 balanced ID-EN articles)"] --> B["EDA, Cleaning & Deduplication<br/>hoax_detection_eda_v2.ipynb"]
    B --> C["Locked Stratified Split (70/15/15)<br/>Train: 5,562 | Val: 1,192 | Test: 1,193<br/>(0 URL/Title Overlap)"]
    C --> D1["Phase 2: Monolingual Baselines<br/>BERT (EN) & IndoBERT (ID) + TF-IDF+LR"]
    C --> D2["Phase 2: Bilingual Baseline<br/>mBERT (ID+EN) + TF-IDF+LR"]
    D2 --> E["Phase 3: Sequential Ablation (Val Only)<br/>Stage A: Length/Truncation → Stage B: LR<br/>Stage C: Warmup×WD → Stage D: Layer Strategy"]
    E --> F["Stage E: 3-Seed Test Evaluation<br/>Seeds 42, 123, 2026 + Paired McNemar's Test"]
    F --> G["Stage F: Generalization Stress Tests<br/>Zero-Shot (ID→EN, EN→ID) & Held-Out Publishers"]
```

### Pipeline Summary

| Phase | Notebook | Input | Output / Key Deliverable |
|---|---|---|---|
| **Phase 1: EDA & Split** | `notebooks/hoax_detection_eda_v2.ipynb` | 4 pre-merge v2 CSVs (8,000 rows) | Metadata/length/token/shortcut audit, cleaning verification, stratified 70/15/15 split check |
| **Phase 2: Baselines** | `notebooks/hoax_detection_baseline_bert.ipynb`<br/>`notebooks/hoax_detection_baseline_indobert.ipynb`<br/>`notebooks/hoax_detection_baseline_mbert.ipynb` | `datasets/splits/*.csv` (7,947 rows) | Monolingual & bilingual transformer baselines vs. TF-IDF+LR, subgroup publisher audits |
| **Phase 3: Optimization & Stress Tests** | `notebooks/hoax_detection_mbert_finetuning.ipynb` | `datasets/splits/*.csv` (7,947 rows) | Stages A–D ablation winners, Stage E 3-seed test & McNemar's test, Stage F zero-shot & held-out publisher stress tests |

---

## 🚀 Installation

### Requirements

- Python 3.10+
- PyTorch 2.0+ with CUDA support (recommended: Google Colab NVIDIA T4 16GB or L4 24GB GPU)
- `transformers` (Hugging Face)
- `scikit-learn`, `scipy`, `pandas`, `numpy`
- `matplotlib`, `seaborn`

### Setup

1. Clone the repository:
```bash
git clone https://github.com/darrelltrio/fine-tuned-MBerT-for-automated-detection-of-bilingual-fake-news.git
cd fine-tuned-MBerT-for-automated-detection-of-bilingual-fake-news
```

2. Create a virtual environment (optional for local runs):
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install torch transformers scikit-learn scipy pandas numpy matplotlib seaborn
```

> **Google Colab Note:** All notebooks are designed to run out-of-the-box on Google Colab (GPU runtime for Phases 2–3; CPU is sufficient for Phase 1 EDA). Update the working directory / Google Drive mount path in cell 1 if running locally.

---

## 📊 Dataset Preparation

### Bilingual Indonesian–English Political News Dataset (v2)

Our dataset combines primary scraped Indonesian political news and fact-checked political hoax claims with curated English political news from WELFake (Verma et al., 2021). All 8,000 pre-merge records are strictly filtered to the `politik` domain and balanced equally across language and label (2,000 per group). After deduplication and quality filtering, the locked modeling split contains **7,947 articles** stratified by `grup` (`bahasa × label`) with **0 URL and 0 title overlap** across train, validation, and test sets.

| Group (`grup`) | Language | Label | Sources | Pre-Merge (`raw/`) | Train (70%) | Val (15%) | Test (15%) |
|---|---|---|---|---:|---:|---:|---:|
| `ID-valid` | Indonesian (`id`) | Valid (`0`) | 11 national portals (Antara 34.5%, CNN ID, JPNN, Republika, Detik, Kompas, etc.) | 2,000 | 1,369 | 294 | 294 |
| `ID-hoaks` | Indonesian (`id`) | Hoax (`1`) | TurnBackHoax / MAFINDO (`TurnBackHoax-claim`) | 2,000 | 1,400 | 300 | 300 |
| `EN-valid` | English (`en`) | Valid (`0`) | WELFake (`Mainstream` 41.4%, `Reuters`, `NYT`) | 2,000 | 1,393 | 298 | 299 |
| `EN-hoaks` | English (`en`) | Hoax (`1`) | WELFake (`WELFake-Fake`) | 2,000 | 1,400 | 300 | 300 |
| **Total** | **ID + EN** | **50/50** | **16 sources** | **8,000** | **5,562** | **1,192** | **1,193** |

### Data Schema (Final Splits)

Format: UTF-8 CSV (`utf-8-sig`) with 8 columns:
- `judul`: Cleaned article/claim headline
- `isi`: Cleaned article/claim body text
- `label`: Binary target (`0` = valid news, `1` = hoax news)
- `bahasa`: Language code (`id` or `en`)
- `grup`: Combined stratification key (`ID-valid`, `ID-hoaks`, `EN-valid`, `EN-hoaks`)
- `source`: Publisher/corpus identifier (used for subgroup & held-out publisher audits only; never fed to the model)
- `kategori`: Domain category (`politik` for 100% of records)
- `url`: Original article URL (used for deduplication and leakage checks)

### Directory Organization

All dataset CSV files are included directly in this repository under `datasets/`:

```text
datasets/
├── raw/                                  # 4 pre-merge v2 source files (8,000 rows, for EDA notebook)
│   ├── valid_id_dataset_cleaned.csv
│   ├── valid_en_dataset_cleaned.csv
│   ├── turnbackhoax_dataset.csv
│   └── hoax_en_dataset.csv
└── splits/                               # Locked v2 splits (7,947 rows, for Phase 2 & Phase 3 notebooks)
    ├── bilingual_political_news_train.csv
    ├── bilingual_political_news_val.csv
    └── bilingual_political_news_test.csv
```

---

## 🏋️ Training

Run the notebooks in order (recommended on Google Colab with a T4 or L4 GPU):

1. **Phase 1 (EDA & Audit):** `notebooks/hoax_detection_eda_v2.ipynb` (CPU, ~1–2 min)
2. **Phase 2 (Baselines):**
   - `notebooks/hoax_detection_baseline_bert.ipynb` (`bert-base-uncased`, EN only)
   - `notebooks/hoax_detection_baseline_indobert.ipynb` (`indobenchmark/indobert-base-p1`, ID only)
   - `notebooks/hoax_detection_baseline_mbert.ipynb` (`bert-base-multilingual-cased`, ID + EN)
3. **Phase 3 (mBERT Fine-Tuning & Stress Tests):** `notebooks/hoax_detection_mbert_finetuning.ipynb` (~55s/epoch on NVIDIA L4 or ~113s/epoch on NVIDIA T4 using `fp16` + dynamic length-grouped padding)

### Optimal mBERT Hyperparameter Configuration

```python
OPTIMAL_MBERT_CONFIG = {
    "model_name": "bert-base-multilingual-cased",
    "max_length": 256,
    "trunc_mode": "head_tail",     # 50% opening + 50% closing body tokens
    "batch_size": 8,
    "grad_accum": 2,               # effective batch size = 16
    "lr": 2e-5,
    "lr_scheduler": "linear",
    "warmup_ratio": 0.10,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "strategy": "full_ft",         # or "llrd_0.95" for tightest train-val gap (0.0138)
    "max_epochs": 4,               # early stopping patience=1; restores best val F1 epoch (typically ep 3)
    "fp16": True,
}
```

---

## 📊 Results

### 1. Phase 2 — Baseline Scorecard (v2 Locked Test Split)

| Model (Test Scope) | Test Macro F1 | TF-IDF + LR F1 | Transformer − TF-IDF | Overfitting Verdict |
|---|---:|---:|---:|---|
| **BERT** (EN, `n = 599`) | **0.9800** | 0.8780 | **+0.1019** | `BORDERLINE` (`+0.0345`, val loss min ep 3) |
| **IndoBERT** (ID, `n = 594`) | **0.9949** | 0.9596 | **+0.0354** | `NO CLEAR SIGN` (`+0.0057`, val loss min ep 3) |
| **mBERT** (ID slice, `n = 594`) | **0.9916** | 0.9596 | **+0.0320** | — |
| **mBERT** (EN slice, `n = 599`) | **0.9633** | 0.8797 | **+0.0836** | — |
| **mBERT (ALL, `n = 1,193`)** | **0.9774** | 0.9195 | **+0.0579** | `BORDERLINE` (`+0.0201`, val loss min ep 3) |

### 2. Phase 3 — Sequential Ablation Progression (Validation Macro F1)

| Stage | Winning Configuration | Val Macro F1 | Val ID F1 | Val EN F1 | Train–Val Gap |
|---|---|---:|---:|---:|---:|
| Baseline (v2 vanilla) | `256 head`, `lr=2e-5`, `wu=0%`, `wd=0.01`, 3 ep | 0.9799 | — | — | 0.0201 |
| Stage A (Length/Trunc) | `256 head_tail`, `lr=2e-5`, `wu=0%`, `wd=0.01`, `full_ft` | 0.9824 | 0.9882 | 0.9766 | 0.0166 |
| Stage B (Learning Rate) | `256 head_tail`, `lr=2e-5` (best ID–EN Pareto balance) | 0.9824 | 0.9882 | 0.9766 | 0.0166 |
| Stage C (Warmup × WD) | `256 head_tail`, `lr=2e-5`, `wu=10%`, `wd=0.0`, `full_ft` | **0.9832** | **0.9899** | **0.9766** | 0.0168 |
| Stage D (Layer Strategy) | `full_ft` (tied with `LLRD 0.95` at 0.9832; `LLRD 0.95` gap = `0.0138`) | **0.9832** | **0.9899** | **0.9766** | 0.0168 |

### 3. Stage E — 3-Seed Test Evaluation (Seeds 42, 123, 2026)

| Metric | Baseline Mean ± Std | Tuned mBERT Mean ± Std | Delta (Tuned − Base) |
|---|---:|---:|---:|
| **Overall Test Macro F1** | 0.9782 ± 0.0034 | **0.9818 ± 0.0038** | **+0.0036** |
| **Indonesian Macro F1** | 0.9888 ± 0.0035 | **0.9933 ± 0.0029** | **+0.0045** |
| **English Macro F1** | 0.9677 ± 0.0035 | **0.9705 ± 0.0079** | **+0.0028** |
| ID-hoaks Recall | 0.9800 ± 0.0067 | **0.9900 ± 0.0033** | **+0.0100** |
| EN-valid Recall | 0.9788 ± 0.0039 | **0.9822 ± 0.0077** | **+0.0033** |
| EN-hoaks Recall | 0.9567 ± 0.0088 | **0.9589 ± 0.0217** | **+0.0022** |
| Subgroup: EN non-Reuters | 0.9708 ± 0.0053 | **0.9754 ± 0.0106** | **+0.0046** |

*Paired exact McNemar's test:* Significant on Seed 42 (`21` tuned wins vs. `8` baseline wins, `p = 0.0241`); across the 3-seed majority vote, tuned mBERT leads `13 vs. 7` discordant cases (`p = 0.2632`), reflecting the high-accuracy ceiling (~98.2%).

### 4. Stage F — Generalization Stress Tests

| Stress Test | Test Samples (`n`) | Tuned mBERT Macro F1 | TF-IDF + LR Macro F1 | mBERT − TF-IDF |
|---|---:|---:|---:|---:|
| **Zero-Shot: `ID → EN`** | 599 | **0.5451** | 0.3337 | **+0.2114** |
| **Zero-Shot: `EN → ID`** | 594 | **0.7313** | 0.4127 | **+0.3186** |
| **Held-Out Publisher: Unseen EN Reuters** | 382 | **0.9655** | 0.8828 | **+0.0827** |
| **Held-Out Publisher: Unseen ID Antara** | 391 | **0.9560** | 0.9394 | **+0.0166** |

---

## 🏗️ Project Structure

```text
bilingual-political-hoax-mbert/
├── datasets/
│   ├── raw/
│   │   ├── valid_id_dataset_cleaned.csv          # 2,000 Indonesian valid news articles
│   │   ├── valid_en_dataset_cleaned.csv          # 2,000 English valid news articles
│   │   ├── turnbackhoax_dataset.csv              # 2,000 Indonesian political hoax claims
│   │   └── hoax_en_dataset.csv                   # 2,000 English political hoax articles
│   └── splits/
│       ├── bilingual_political_news_train.csv    # 5,562 rows (70%, stratified by grup)
│       ├── bilingual_political_news_val.csv      # 1,192 rows (15%, stratified by grup)
│       └── bilingual_political_news_test.csv     # 1,193 rows (15%, stratified by grup)
├── notebooks/
│   ├── hoax_detection_eda_v2.ipynb               # Phase 1: EDA, audit, cleaning & split verification
│   ├── hoax_detection_baseline_bert.ipynb        # Phase 2: Monolingual BERT baseline (EN)
│   ├── hoax_detection_baseline_indobert.ipynb    # Phase 2: Monolingual IndoBERT baseline (ID)
│   ├── hoax_detection_baseline_mbert.ipynb       # Phase 2: Bilingual mBERT baseline (ID + EN)
│   └── hoax_detection_mbert_finetuning.ipynb     # Phase 3: Stages A–D ablation, Stage E 3-seed & Stage F stress tests
└── README.md
```

---

## 📝 Citation

If you find this repository or dataset useful for your work, please cite:

```bibtex
@misc{group4_2026_mbert_bilingual_hoax,
  title={Optimasi Model mBERT Berbasis Fine-Tuning untuk Deteksi Otomatis Berita Hoax Politik DwiBahasa},
  author={{Group 4, IS794-E Deep Learning}},
  institution={Information Systems Study Program, Universitas Multimedia Nusantara},
  year={2026}
}
```

Key referenced works used in our corpus and methodology:
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019*.
- Verma, P. K., Agrawal, P., Amorim, I., & Prodan, R. (2021). WELFake: Word Embedding Over Linguistic Features for Fake News Detection. *IEEE Transactions on Computational Social Systems*, 8(4), 1038–1048.
- Mosbach, M., Andriushchenko, M., & Klakow, D. (2021). On the Stability of Fine-Tuning BERT: Misconceptions, Explanations, and Strong Baselines. *ICLR 2021*.
- Fiok, K., et al. (2021). Revisiting Text Guide, a Truncation Method for Long Text Classification. *Applied Sciences*, 11(18), 8554.

---

## 🙏 Acknowledgments

- **Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN).**
- **IS794-E Deep Learning Course (Group 4)** for collaborative research, data curation, and experimentation.
- **TurnBackHoax / MAFINDO** and **WELFake** authors for public fact-checking and benchmark resources, and **Hugging Face** for pretrained transformer checkpoints (`bert-base-multilingual-cased`, `bert-base-uncased`, `indobenchmark/indobert-base-p1`).

---

## 📧 Contact

For questions or issues, please:
- Open an issue on this GitHub repository
- Contact: `<darrell@student.umn.ac.id>`

---

## 📜 License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
