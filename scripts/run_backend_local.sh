#!/usr/bin/env bash
set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NO_PROXY=localhost,127.0.0.1,::1
export no_proxy=localhost,127.0.0.1,::1

uvicorn comm_graphrag.main:app --host 0.0.0.0 --port 8000
