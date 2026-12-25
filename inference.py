
from __future__ import annotations

import os
import json
import importlib
import cloudpickle
import numpy as np
import pandas as pd
import torch
import re
import unicodedata

from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models"

device = torch.device("cpu")

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)


import pickle
from scipy.special import expit as scipy_expit

class PortableUnpickler(pickle.Unpickler):

    def find_class(self, module, name):

        if name.rsplit(".", 1)[-1] == "expit":
            return scipy_expit

        return super().find_class(module, name)


def load_pickle(filename):

    with open(MODEL_PATH / filename, "rb") as file:

        return PortableUnpickler(file).load()


runtime_modules = json.loads(
    (MODEL_PATH / "runtime_modules.json")
    .read_text(encoding="utf-8")
)

for name, module_name in runtime_modules.items():

    globals()[name] = importlib.import_module(
        module_name
    )

globals().update(
    load_pickle("runtime_constants.pkl")
)

config = json.loads(
    (MODEL_PATH / "deployment_config.json")
    .read_text(encoding="utf-8")
)

selected_model_name = config["selected_model_name"]
selected_threshold = config["selected_threshold"]

status_model = load_pickle("status_model.pkl")

embedding_model = SentenceTransformer(
    str(MODEL_PATH / "embedding_model"),
    device="cpu",
    local_files_only=True
)

concept_bank_embeddings = np.load(
    MODEL_PATH / "concept_bank_embeddings.npy"
)

metaphor_tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH / "metaphor_model",
    local_files_only=True
)

metaphor_model = (
    AutoModelForTokenClassification.from_pretrained(
        MODEL_PATH / "metaphor_model",
        local_files_only=True
    )
    .to(device)
    .eval()
)

evidence_tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH / "evidence_model",
    local_files_only=True
)

evidence_model = (
    AutoModelForTokenClassification.from_pretrained(
        MODEL_PATH / "evidence_model",
        local_files_only=True
    )
    .to(device)
    .eval()
)

bert_model = None
bert_tokenizer = None
best_classical_model = None
embedding_classifier = None

if selected_model_name == "BERTurk":

    bert_tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH / "category_berturk",
        local_files_only=True
    )

    bert_model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_PATH / "category_berturk",
            local_files_only=True
        )
        .to(device)
        .eval()
    )

elif selected_model_name == "Sentence Transformers":

    embedding_classifier = load_pickle(
        "embedding_classifier.pkl"
    )

elif selected_model_name == "Geleneksel Model":

    best_classical_model = load_pickle(
        "classical_model.pkl"
    )


def get_model_scores(model, X):

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)

    return expit(model.decision_function(X))


def normalize_text(text):

    text = unicodedata.normalize("NFC", str(text))

    text = text.replace("I", "ı").replace("İ", "i")
    text = text.lower()

    text = re.sub(r"\s+", " ", text).strip()

    return text


def classify_complaints(text):

    if selected_model_name == "Geleneksel Model":

        scores = get_model_scores(
            best_classical_model,
            [normalize_text(text)]
        )[0]

    elif selected_model_name == "Sentence Transformers":

        embedding = embedding_model.encode(
            [text],
            normalize_embeddings=True
        )

        scores = embedding_classifier.predict_proba(
            embedding
        )[0]

    elif selected_model_name == "BERTurk":

        inputs = bert_tokenizer(
            text,
            truncation=True,
            max_length=96,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = bert_model(**inputs)

        scores = torch.sigmoid(
            outputs.logits
        )[0].cpu().numpy()

    else:

        raise ValueError("Bilinmeyen model.")

    return [

        {
            "category": category,

            "category_name": category_names[category],

            "score": round(float(score), 4)
        }

        for category, score in zip(categories, scores)

        if score >= selected_threshold
    ]


def normalize_context_text(text):

    translation = str.maketrans(
        "çğıöşüÇĞİÖŞÜ",
        "cgiosuCGIOSU"
    )

    return text.translate(translation).lower()


def get_contexts(text, offset=0):

    normalized = normalize_context_text(text)

    contexts = []

    for code, pattern in context_rules.items():

        match = re.search(pattern, normalized)

        if match:

            contexts.append({

                "environment": code,

                "environment_evidence": {

                    "start": offset + match.start(),

                    "end": offset + match.end(),

                    "text": text[
                        match.start():match.end()
                    ]
                }
            })

    return contexts


def calculate_concept_scores(query_embeddings):

    similarity_matrix = (
        query_embeddings @ concept_bank_embeddings.T
    )

    concept_scores = np.column_stack([

        similarity_matrix[
            :, concept_bank_indices[code]
        ].max(axis=1)

        for code in concept_codes
    ])

    return concept_scores


def match_concepts(text, category=None, top_k=3):

    query_embedding = embedding_model.encode(
        [text],
        normalize_embeddings=True
    )

    scores = calculate_concept_scores(
        query_embedding
    )[0]

    results = concept_metadata.copy()

    results["similarity"] = scores

    if category is not None:

        results = results[
            results["category"] == category
        ]

    return results.sort_values(
        "similarity",
        ascending=False
    ).head(top_k).reset_index(drop=True)


def decode_evidence_spans(predicted_ids, offsets):

    spans = []
    current = None

    for label_id, (start, end) in zip(
        predicted_ids, offsets
    ):

        start = int(start)
        end = int(end)

        if end <= start:
            continue

        label = evidence_id2label[int(label_id)]

        if label == "O":

            if current is not None:
                spans.append(tuple(current))

            current = None
            continue

        prefix, assertion = label.split("-", 1)

        if (
            prefix == "B"
            or current is None
            or current[0] != assertion
        ):

            if current is not None:
                spans.append(tuple(current))

            current = [assertion, start, end]

        else:

            current[2] = max(current[2], end)

    if current is not None:
        spans.append(tuple(current))

    return spans


def extract_contexts(text):

    normalized = normalize_context_text(text)

    contexts = []

    for context, pattern in context_patterns.items():

        match = re.search(pattern, normalized)

        if match:

            contexts.append({

                "baglam": context,

                "kanit": text[
                    match.start():match.end()
                ],

                "baslangic": match.start(),

                "bitis": match.end()
            })

    return contexts


def predict_evidence(text):

    evidence_model.eval()

    inputs = evidence_tokenizer(
        text,
        truncation=True,
        max_length=128,
        return_offsets_mapping=True,
        return_tensors="pt"
    )

    offsets = inputs.pop(
        "offset_mapping"
    )[0].tolist()

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = evidence_model(**inputs)

    predictions = outputs.logits.argmax(
        dim=-1
    )[0].cpu().tolist()

    spans = decode_evidence_spans(
        predictions,
        offsets
    )

    return [

        {
            "kanit": text[start:end],
            "durum": assertion,
            "baslangic": start,
            "bitis": end,
            "baglamlar": extract_contexts(
                text[start:end]
            )
        }

        for assertion, start, end in spans
    ]


def decode_metaphor_spans(predicted_ids, offsets):

    spans = []
    current = None

    for label_id, (start, end) in zip(
        predicted_ids, offsets
    ):

        start = int(start)
        end = int(end)

        if end <= start:
            continue

        label = metaphor_id2label[int(label_id)]

        if label == "O":

            if current is not None:
                spans.append(tuple(current))

            current = None
            continue

        prefix, kind = label.split("-")

        if (
            prefix == "B"
            or current is None
            or current[0] != kind
        ):

            if current is not None:
                spans.append(tuple(current))

            current = [kind, start, end]

        else:
            current[2] = max(current[2], end)

    if current is not None:
        spans.append(tuple(current))

    return spans


def predict_metaphors(text):

    metaphor_model.eval()

    inputs = metaphor_tokenizer(
        text,
        truncation=True,
        max_length=128,
        return_offsets_mapping=True,
        return_tensors="pt"
    )

    offsets = inputs.pop(
        "offset_mapping"
    )[0].tolist()

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = metaphor_model(**inputs)

    predictions = outputs.logits.argmax(
        dim=-1
    )[0].cpu().tolist()

    spans = decode_metaphor_spans(
        predictions,
        offsets
    )

    return [
        {
            "ifade": text[start:end],
            "tur": (
                "Metafor"
                if kind == "MET"
                else "Benzetme"
            ),
            "baslangic": start,
            "bitis": end
        }
        for kind, start, end in spans
    ]


def heardecode_analyze(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Geçerli bir metin giriniz.")

    max_length = (
        96 if selected_model_name == "BERTurk" else 128
    )

    token_length = len(
        evidence_tokenizer.encode(
            text,
            add_special_tokens=True
        )
    )

    if token_length > max_length:

        raise ValueError(
            "Metin çok uzun. Lütfen daha kısa bölümlere ayırınız."
        )

    category_predictions = classify_complaints(text)

    status_prediction = status_model.predict(
        [normalize_text(text)]
    )[0]

    metaphor_predictions = predict_metaphors(text)

    evidence_predictions = predict_evidence(text)

    active_categories = {
        item["category"]
        for item in category_predictions
    }

    annotations = []

    matched_metaphors = set()

    for evidence in evidence_predictions:

        start = evidence["baslangic"]
        end = evidence["bitis"]

        evidence_text = evidence["kanit"]
        assertion = evidence["durum"]

        concepts = match_concepts(
            evidence_text,
            top_k=3
        )

        best_concept = concepts.iloc[0]

        related_metaphors = []

        for i, metaphor in enumerate(
            metaphor_predictions
        ):

            if (
                metaphor["baslangic"] >= start
                and metaphor["bitis"] <= end
            ):

                related_metaphors.append({

                    "start": metaphor["baslangic"],

                    "end": metaphor["bitis"],

                    "text": metaphor["ifade"],

                    "expression_type": (
                        "simile"
                        if metaphor["tur"] == "Benzetme"
                        else "metaphorical"
                    )
                })

                matched_metaphors.add(i)

        primary_metaphor = (
            related_metaphors[0]
            if related_metaphors
            else None
        )

        contexts = get_contexts(
            evidence_text,
            offset=start
        )

        primary_context = (
            contexts[0] if contexts else None
        )

        category = str(best_concept["category"])

        annotations.append({

            "category": category,

            "category_name": category_names[category],

            "concept_code": str(
                best_concept["concept_code"]
            ),

            "concept": str(best_concept["concept"]),

            "concept_similarity": float(
                round(best_concept["similarity"], 4)
            ),

            "assertion": assertion,

            "evidence_span": {
                "start": start,
                "end": end,
                "text": evidence_text
            },

            "expression_type": (
                primary_metaphor["expression_type"]
                if primary_metaphor
                else "direct"
            ),

            "metaphor_span": primary_metaphor,

            "metaphor_spans": related_metaphors,

            "environment": (
                primary_context["environment"]
                if primary_context
                else None
            ),

            "environment_evidence": (
                primary_context["environment_evidence"]
                if primary_context
                else None
            ),

            "contexts": contexts,

            "category_supported_by_classifier": (
                category in active_categories
                if assertion == "present"
                else None
            )
        })

    evidence_active_categories = sorted({

        annotation["category"]

        for annotation in annotations

        if annotation["assertion"] == "present"
    })

    return {

        "text": text,

        "record_status": str(status_prediction),

        "active_labels": sorted(active_categories),

        "evidence_active_labels":
            evidence_active_categories,

        "category_predictions":
            category_predictions,

        "annotations": annotations,

        "unmatched_metaphors": [

            metaphor

            for i, metaphor in enumerate(
                metaphor_predictions
            )

            if i not in matched_metaphors
        ],

        "modules_agree": (
            active_categories ==
            set(evidence_active_categories)
        ),

        "disclaimer":
            "Bu çıktı dilsel analizdir; klinik tanı değildir."
    }
