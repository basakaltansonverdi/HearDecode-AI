#!/bin/bash

set -e

cd "$(dirname "$0")"

PYTHON=".venv/bin/python"

if [ ! -x "$PYTHON" ]; then
    echo "Python sanal ortamı bulunamadı."
    exit 1
fi

for PORT in 7861 8501; do
    if lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
        echo "$PORT portu kullanımda."
        echo "Önce mevcut uygulamayı durdurunuz."
        exit 1
    fi
done

mkdir -p logs

API_PID=""
UI_PID=""

cleanup() {
    if [ -n "$UI_PID" ]; then
        kill "$UI_PID" 2>/dev/null || true
    fi

    if [ -n "$API_PID" ]; then
        kill "$API_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT
trap 'exit 130' INT TERM

wait_for_url() {
    local URL="$1"
    local PID="$2"
    local LOG="$3"

    for ((i=0; i<120; i++)); do

        if curl -fsS --max-time 2 "$URL" >/dev/null 2>&1; then
            return 0
        fi

        if ! kill -0 "$PID" 2>/dev/null; then
            tail -n 30 "$LOG"
            return 1
        fi

        sleep 1

    done

    tail -n 30 "$LOG"
    return 1
}

echo "HearDecode AI başlatılıyor..."
echo "NLP modelleri yükleniyor..."

"$PYTHON" api.py > logs/api.log 2>&1 &
API_PID=$!

wait_for_url \
    "http://127.0.0.1:7861/health" \
    "$API_PID" \
    "logs/api.log"

echo "Analiz motoru hazır."

"$PYTHON" -m streamlit run app.py \
    --server.address=127.0.0.1 \
    --server.port=8501 \
    --server.headless=true \
    > logs/streamlit.log 2>&1 &

UI_PID=$!

wait_for_url \
    "http://127.0.0.1:8501/_stcore/health" \
    "$UI_PID" \
    "logs/streamlit.log"

echo "HearDecode AI hazır."

open http://127.0.0.1:8501

echo "Uygulamayı kapatmak için Control+C."

wait "$UI_PID"
