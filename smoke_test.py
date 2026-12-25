
import json

from pathlib import Path
from inference import heardecode_analyze

ROOT = Path(__file__).resolve().parent

reference_results = json.loads(
    (ROOT / "demo" / "reference_predictions.json")
    .read_text(encoding="utf-8")
)

def signature(result):

    assert "annotations" in result
    assert "record_status" in result
    assert "active_labels" in result

    annotations = []

    for item in result["annotations"]:

        span = item["evidence_span"]

        annotations.append((
            item["category"],
            item["concept_code"],
            item["assertion"],
            span["start"],
            span["end"]
        ))

    return {
        "status": result["record_status"],
        "active_labels": sorted(
            result["active_labels"]
        ),
        "annotations": sorted(annotations)
    }

successful = 0

for i, example in enumerate(reference_results, 1):

    prediction = heardecode_analyze(
        example["input"]
    )

    expected = signature(example["output"])
    observed = signature(prediction)

    if expected == observed:

        successful += 1

        print(f"Test {i}: BAŞARILI")

    else:

        print(f"Test {i}: FARKLI SONUÇ")
        print("Referans:", expected)
        print("Yeni tahmin:", observed)

print(
    f"Başarılı test: "
    f"{successful}/{len(reference_results)}"
)

if successful != len(reference_results):

    raise SystemExit(1)
