#!/bin/sh
# Runs on every `docker run`: wait for Ollama, pull the models, build the index once, start the app.
set -e
OLLAMA_HOST="${OLLAMA_HOST:-http://host.docker.internal:11434}"
export OLLAMA_HOST
GEN="${CHATRECAP_GEN_MODEL:-llama3.2:3b}"
EMB="${CHATRECAP_EMB_MODEL:-nomic-embed-text}"

echo "Waiting for Ollama at $OLLAMA_HOST ..."
until python -c "import requests,sys; requests.get('$OLLAMA_HOST/api/version', timeout=3)" 2>/dev/null; do sleep 2; done

for m in "$GEN" "$EMB"; do
  echo "Ensuring model $m is available ..."
  python -c "import requests; requests.post('$OLLAMA_HOST/api/pull', json={'model': '$m', 'stream': False}, timeout=3600).raise_for_status()"
done

if [ ! -f data/corpus.sqlite ] || [ ! -f data/embeddings.npy ]; then
  echo "Building the index (downloads SAMSum + DialogSum, ~10-15 min the first time) ..."
  python scripts/build_index.py
fi

exec streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true \
     --browser.gatherUsageStats=false
