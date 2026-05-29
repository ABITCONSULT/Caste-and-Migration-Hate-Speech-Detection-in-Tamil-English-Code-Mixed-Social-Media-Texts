# EM-26@LT-EDI 2025: Caste and Migration Hate Speech Detection in Tamil-English Code-Mixed Social Media Texts

This repository contains the official system description code and experimental pipeline implemented by team **EM-26** for the **Shared Task on Caste and Migration Hate Speech Detection at LT-EDI@LDK 2025**.

The project implements an advanced transformer-based classification network designed to detect both explicit and implicit forms of caste-based and migration-related hate speech embedded within highly unstructured, conversational Tamil-English code-mixed social media streams.

---

##  Abstract

In this paper, we describe the system developed by Team EM-26 for the Shared Task on Caste and Migration Hate Speech Detection at LT-EDI@LDK 2025. The task addresses the challenge of recognizing caste-based and migration-related hate speech in Tamil social media text, a language that is both nuanced and under-resourced for machine learning. To tackle this, we fine-tuned the multilingual transformer XLM-RoBERTa-Large on the provided training data, leveraging its cross-lingual strengths to detect both explicit and implicit hate speech. To improve performance, we applied social media–focused preprocessing techniques, including Tamil text normalization and noise removal. Our model achieved a macro F1-score of $0.6567$ on the test set, highlighting the effectiveness of multilingual transformers for low-resource hate speech detection. Additionally, we discuss key challenges and errors in Tamil hate speech classification, which may guide future work toward building more ethical and inclusive AI systems. The source code is available on GitHub.

---

##  Specialized Linguistic Preprocessing

Code-mixed social media streams containing Tamil script or Romanized Tamil phrases require explicit data cleaning before being fed into deep networks. Our framework implements localized, social-media-focused modules to standardize input tensors:

* **Tamil Text Normalization:** Cleans phonetic variations, dialectal slang, and compound word structures native to conversational Tamil.
* **Noise and Artifact Removal:** Strips out erratic social punctuation, excessive emoji clusters, and usernames that distract from core semantic intents.
* **Base Architecture:** Fine-tunes **XLM-RoBERTa-Large** (`xlm-roberta-large`), exploiting its deep cross-lingual vocabulary to natively bridge contextual shifts between Latin-script English and agglutinative Tamil structures.

---

##  Shared Task Evaluation Results

Evaluated on the official tournament test sets provided by the LT-EDI@LDK 2025 task organizers, our fine-tuned configuration established a strong, generalized performance metric:

* **Official Test Set Multi-Class Macro F1-Score:** **0.6567**

The project codebase also contains an internal error analysis module tracking common model failure states, providing an open roadmap for improving model fairness and boundary accuracy in low-resource toxic content moderation.

---

##  Getting Started

### Prerequisites

* Python 3.9+
* PyTorch
* Transformers (Hugging Face)
* Scikit-Learn
* Pandas, NumPy

### Installation

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/REPO_NAME.git
cd REPO_NAME
pip install -r requirements.txt

```

### Usage

1. **Preprocess and Normalize Tamil-English Text Arrays:**
```bash
python src/clean_tamil_mix.py --data_path ./data/caste_migration_task

```



```
2. **Execute Fine-Tuning Sequence on XLM-RoBERTa-Large:**
   ```bash
   python src/train_hate_detector.py --model xlm-roberta-large --epochs 4 --batch_size 8 --lr 1e-5

```

3. **Run Error Diagnostic & Evaluation Suite:**
```bash
python src/evaluate_diagnostics.py --preds ./results/test_outputs.json

```


##  Citation
If you implement this code-mixed toxicity detection pipeline or contrast against the EM-26 task results, please cite our official workshop paper:

```bibtex
@inproceedings{abiola-etal-2025-caste-hate,
    title = "{EM}-26@{LT}-{EDI} 2025: Caste and Migration Hate Speech Detection in Tamil-English Code-Mixed Social Media Texts",
    author = "Abiola, Tolulope Olalekan and Ojo, Olumide Ebenezer and Sidorov, Grigori",
    booktitle = "Proceedings of the Fourth Workshop on Language Technology for Equality, Diversity, and Inclusion (LT-EDI 2025)",
    month = june,
    year = "2025",
    address = "Torino, Italy",
    publisher = "Association for Computational Linguistics",
    pages = "191--197"
}

```

---
