FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3 curl && rm -rf /var/lib/apt/lists/*
COPY bin/ /app/
COPY draft-vocab-muse.txt /app/draft-vocab-muse.txt
ENV LD_LIBRARY_PATH=/app LLAMA_SPEC_DRAFT_VOCAB_FILE=/app/draft-vocab-muse.txt LLAMA_SPEC_DRAFT_VOCAB=65536
WORKDIR /app
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s --retries=3 CMD curl -sf http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/app/llama-server"]
