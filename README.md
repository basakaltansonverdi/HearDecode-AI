
# HearDecode AI

### Turkish NLP | Machine Learning | Deep Learning | Information Extraction

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask)

## Project Overview

HearDecode AI is an end-to-end Turkish Natural Language Processing system designed to transform unstructured descriptions of auditory experiences into structured, domain-specific information.

The project combines traditional machine learning, transformer-based models, semantic embeddings, and information extraction techniques within a modular NLP pipeline.

Developed as a graduate-level NLP research project at Yildiz Technical University, Department of Computer Engineering.

## Project Objectives

- Develop a domain-specific Turkish NLP dataset.
- Compare traditional and transformer-based classification models.
- Identify auditory metaphors and semantic categories.
- Extract relevant evidence spans and assertion information.
- Map textual expressions to structured domain concepts.
- Integrate NLP inference into an interactive application and REST API.

## Dataset

The project uses a synthetic Turkish dataset consisting of 5,000 annotated samples across eight target categories.

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 3,500 | 70% |
| Validation | 750 | 15% |
| Test | 750 | 15% |
| Total | 5,000 | 100% |

The dataset was generated using AI-assisted synthetic data generation. Expert validation remains pending.

## NLP Architecture

```mermaid
flowchart TD
    A[Turkish Text Input] --> B[Text Preprocessing]
    B --> C[Modular NLP Analysis]
    C --> D[Category Classification]
    C --> E[Metaphor Detection]
    C --> F[Evidence Extraction]
    C --> G[Assertion Analysis]
    C --> H[Semantic Concept Mapping]
    D --> I[Structured Output]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J[Flask REST API]
    J --> K[Streamlit Interface]
```

## Methodology

- Text preprocessing and normalization
- TF-IDF feature extraction
- Traditional machine learning baselines
- Sentence Transformers and semantic embeddings
- BERTurk-based multi-label classification
- Threshold optimization
- Model selection and comparative evaluation
- Evidence extraction and semantic concept mapping
- Error analysis and end-to-end evaluation

## Model Performance

### Multi-label Classification

Final test set results:

| Model | Micro F1 | Macro F1 | Exact Match |
|---|---:|---:|---:|
| Traditional ML | 73.29% | 72.88% | 59.47% |
| Sentence Transformers | 72.75% | 72.70% | 58.80% |
| **BERTurk** | **91.66%** | **91.66%** | **87.73%** |

BERTurk was selected based on comparative model evaluation and threshold optimization.

### End-to-End Information Extraction

| Task | F1 Score |
|---|---:|
| Evidence Span | 98.07% |
| Evidence + Assertion | 96.20% |
| Evidence + Category | 65.84% |
| Evidence + Concept | 42.19% |
| Full Joint Extraction | 41.82% |

These results highlight the difference between individual classification performance and the complexity of joint information extraction.

## Application & Demo

The project includes:

- Interactive Streamlit interface
- Flask REST API
- Modular inference pipeline
- Structured JSON outputs
- Reference predictions
- Model evaluation reports

### Video Demonstration

[Watch the project presentation and application demo on YouTube](https://www.youtube.com/watch?v=ntcbLSa-n9k)

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, TF-IDF |
| Deep Learning | PyTorch, BERTurk |
| NLP | Hugging Face Transformers, Sentence Transformers |
| Development | Google Colab, Jupyter Notebook |
| Backend | Flask REST API |
| Frontend | Streamlit |
| Version Control | GitHub |

## Repository Structure

```text
HearDecode-AI/
├── dataset/
├── notebooks/
├── models/
├── evaluation/
├── demo/
├── screenshots/
├── api.py
├── app.py
├── inference.py
├── smoke_test.py
├── requirements.txt
├── requirements-mac-arm64-lock.txt
├── Start_HearDecode.command
└── README.md
```

## Installation & Usage

Clone the repository:

```bash
git clone https://github.com/basakaltansonverdi/HearDecode-AI.git
cd HearDecode-AI
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the smoke test:

```bash
python smoke_test.py
```

Start the Flask API:

```bash
python api.py
```

Open a second terminal, activate the virtual environment, and launch the Streamlit application:

```bash
source .venv/bin/activate
streamlit run app.py
```

---

## Application Screenshots

HearDecode AI provides an interactive Streamlit interface that transforms unstructured Turkish auditory complaints into structured audiological information.

### 1. Interactive Application Interface

Users can enter free-text auditory complaints or select predefined synthetic examples for analysis.

![Application Interface](screenshots/01_application_interface.png)

### 2. NLP Category Classification

The classification module identifies relevant auditory complaint categories and provides model prediction scores.

![Category Classification](screenshots/02_category_classification.png)

### 3. Semantic Concept Mapping

The system maps everyday auditory expressions to domain-specific audiological concepts using semantic similarity.

![Semantic Concept Mapping](screenshots/03_semantic_concept_mapping.png)

### 4. Evidence Extraction

The evidence extraction module identifies relevant text spans and their corresponding character positions, supporting interpretable NLP predictions.

![Evidence Extraction](screenshots/04_evidence_extraction.png)

### 5. Structured JSON Output

Analysis results are represented in a machine-readable JSON format, supporting potential API integration and downstream data processing.

![Structured JSON Output](screenshots/05_structured_json_output.png)

![JSON Evidence Details](screenshots/06_json_evidence_details.png)

> HearDecode AI is an academic research prototype developed using synthetic data. Model scores do not represent clinical certainty, and the system is not intended for clinical diagnosis or treatment.

---

## Limitations & Future Work

- The dataset consists of synthetic samples.
- Expert annotation validation is pending.
- Generalization to real-world clinical narratives has not been established.
- Joint concept extraction requires further improvement.
- Future work includes expert-reviewed datasets, external validation, and inference optimization.

This project is an academic research prototype and is not intended for clinical diagnosis or treatment.

## Project Contributors

- Başak Nisa Altan Sonverdi
- Sevil Nurseli Tok

**Yildiz Technical University**

Department of Computer Engineering

MSc in Information Technology

Introduction to Natural Language Processing — 2026
## Model Availability

Trained model weights (1.81 GB) are not included in this repository due to file size limitations.

The source code, training notebook, synthetic dataset, evaluation results, and application demo are provided for review. Running the full application requires the trained model files.
