# embedder.py
"""Turn text into vectors (lists of 768 numbers) with Gemini Embedding 2."""

import time
from functools import lru_cache

from google import genai
from google.genai import errors, types

from askmyrepo_project.config import (
    API_KEY,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
)

MODEL_NAME = EMBEDDING_MODEL
# numbers per vector; the Pinecone index must match
DIMENSIONS = EMBEDDING_DIMENSIONS
# the model's input limit per text; every ShopLite file is well under it
MAX_TOKENS = 8192
BATCH_SIZE = 100  # texts per embed_content call (the API's batch limit)

# The free tier allows 30,000 embedding tokens a minute; the corpus is
# about 46,600, so it goes in batches of about 10,000 tokens, 30 s apart:
# at most 20,000 tokens in any minute.
BATCH_TOKENS = 10_000
BATCH_DELAY_SECONDS = 30
# on a 429 (quota used up), wait a full minute, then try again
RETRY_DELAY_SECONDS = 60
MAX_RETRIES = 3


# Guess a text's token count from its length (no API call).
def estimate_tokens(text: str) -> int:
    """A cautious token count without an API call: about 3 characters a token (code is dense)."""
    return len(text) // 3 + 1


# Group texts into batches of about 10,000 tokens (at most 100 texts).
def make_batches(texts: list[str]) -> list[list[str]]:
    """Consecutive texts grouped into batches of at most BATCH_TOKENS and BATCH_SIZE texts."""
    batches, batch, tokens = [], [], 0
    for text in texts:
        size = estimate_tokens(text)
        if batch and (
            tokens + size > BATCH_TOKENS or len(batch) == BATCH_SIZE
        ):
            batches.append(batch)
            batch, tokens = [], 0
        batch.append(text)
        tokens += size
    if batch:
        batches.append(batch)
    return batches


# Send one batch to Gemini; on a 429 rate limit, wait and retry.
def embed_batch(client, contents, config):
    """One embed_content call, retried after a pause when Gemini answers 429."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.models.embed_content(
                model=MODEL_NAME, contents=contents, config=config
            )
        except errors.ClientError as error:
            if error.code != 429 or attempt == MAX_RETRIES:
                raise
            print(
                f"Gemini rate limit (429); retrying in"
                f" {RETRY_DELAY_SECONDS} s ({attempt + 1}/{MAX_RETRIES})",
                flush=True,
            )
            time.sleep(RETRY_DELAY_SECONDS)


# Make the Gemini client once and reuse it.
@lru_cache(maxsize=1)
def load_model() -> genai.Client:
    """The Gemini client, made once. Nothing to download: the model runs at Google."""
    return genai.Client(api_key=API_KEY)


# Embed texts batch by batch, pausing between batches.
def embed_texts(texts: list[str], model=None) -> list[list[float]]:
    """Vectors for texts already in the model's task format, one batch per call, in order."""
    client = model or load_model()
    config = types.EmbedContentConfig(output_dimensionality=DIMENSIONS)
    vectors = []
    for number, batch in enumerate(make_batches(texts)):
        if number:
            # keep under the tokens-per-minute limit
            time.sleep(BATCH_DELAY_SECONDS)
        # One Content per text: a list of plain strings would be merged
        # into a single vector.
        contents = [
            types.Content(parts=[types.Part(text=text)]) for text in batch
        ]
        result = embed_batch(client, contents, config)
        vectors.extend(embedding.values for embedding in result.embeddings)
    return vectors


# Embed passages to store (adds the document task format).
def embed_documents(texts: list[str], model=None) -> list[list[float]]:
    """Vectors for passages to store. This model has no task_type: the task goes in the text."""
    return embed_texts(
        [f"title: none | text: {text}" for text in texts], model
    )


# Embed one question (adds the search-query task format).
def embed_question(question: str, model=None) -> list[float]:
    """The vector for a question, in the model's "search result" query format."""
    return embed_texts(
        [f"task: search result | query: {question}"], model
    )[0]
