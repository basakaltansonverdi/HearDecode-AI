
import json
import numpy as np

from flask import Flask, request, jsonify

from inference import (
    heardecode_analyze,
    selected_model_name
)

heardecode_api = Flask("HearDecode_API")

heardecode_api.config["MAX_CONTENT_LENGTH"] = 32768


@heardecode_api.get("/health")
def health():

    return jsonify({
        "status": "ready",
        "model": str(selected_model_name)
    })


@heardecode_api.post("/analyze")
def analyze():

    data = request.get_json(silent=True) or {}

    if not isinstance(data, dict):

        return jsonify({
            "error": "Geçersiz istek."
        }), 400

    text = data.get("text", "")

    if not isinstance(text, str) or not text.strip():

        return jsonify({
            "error": "Geçerli bir metin giriniz."
        }), 400

    if len(text) > 2000:

        return jsonify({
            "error": "Metin uzunluğu sınırı aşıldı."
        }), 400

    try:

        result = heardecode_analyze(text)

        result = json.loads(
            json.dumps(
                result,
                ensure_ascii=False,
                default=lambda x: (
                    x.item()
                    if isinstance(x, np.generic)
                    else x.tolist()
                    if isinstance(x, np.ndarray)
                    else str(x)
                )
            )
        )

        if "error" in result:

            return jsonify(result), 400

        return jsonify(result)

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception:

        heardecode_api.logger.exception(
            "Analiz hatası"
        )

        return jsonify({
            "error": "Analiz sırasında hata oluştu."
        }), 500


if __name__ == "__main__":

    heardecode_api.run(
        host="127.0.0.1",
        port=7861,
        debug=False,
        use_reloader=False
    )
