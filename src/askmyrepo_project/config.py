"""Settings every file shares: the key, the model, the prices and the folders."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Read the .env file into the environment.
load_dotenv()

# A missing key no longer stops the import: the command line checks
# it and says so. Demos that need no model run without it.
API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = "gemini-3.5-flash-lite"

# The embedding model, called with the same key: nothing to download and
# nothing to run on the laptop. It returns 3,072 numbers unless asked for
# fewer; 768 keeps the index small, and at that size the vectors come back
# with length 1. The Pinecone index's dimension must match
# EMBEDDING_DIMENSIONS.
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768

# NEW: the reranker. Pinecone hosts bge-reranker-v2-m3 and runs it with
# the same PINECONE_API_KEY: no model to download and no laptop compute.
# It reads the question and each passage together.
RERANK_MODEL = "bge-reranker-v2-m3"

# NEW: when a model call fails. Only 408 (timeout) and 5xx
# (server trouble) are tried again. 400 and 429 are not listed.
RETRY_STATUS_CODES = [408, 500, 502, 503, 504]
RETRY_ATTEMPTS = 3  # including the first call
REQUEST_TIMEOUT_S = 60  # for each attempt
MAX_RATE_LIMIT_WAIT_S = 60  # longest wait we accept on a 429
MAX_OUTPUT_TOKENS = 4096  # hard cap on one answer

# Dollars per 1M tokens, from
# https://ai.google.dev/gemini-api/docs/pricing (checked
# 2026-11-13). Output prices include thinking tokens.
PRICES_USD_PER_MILLION = {
    # CHANGED: "cached" is input the provider can reuse.
    "gemini-3.5-flash-lite": {"input": 0.30, "cached": 0.03, "output": 2.50},
    # until 2026-12-31
    "gemini-3.6-flash": {"input": 0.75, "cached": 0.075, "output": 3.75},
}

# CHANGED: the project folder is the one that holds pyproject.toml.
# The deployed app has no shoplite/ folder, so we no longer look for it.
PROJECT_ROOT = next(
    folder
    for folder in Path(__file__).resolve().parents
    if (folder / "pyproject.toml").is_file()
)

# The repository to document, where each run's copy is made
# (never the original), and where run records are saved.
SHOPLITE_REPO = PROJECT_ROOT / "shoplite"
# CHANGED: the deployed app can move the work folder.
WORK_ROOT = Path(os.environ.get("AUTODOCS_WORK_DIR", PROJECT_ROOT / ".work"))
RUNS_DIR = PROJECT_ROOT / "runs"
# NEW: where uploads land, and where local copies are made.
UPLOADS_DIR = WORK_ROOT / "uploads"
REPOS_DIR = WORK_ROOT / "repos"
