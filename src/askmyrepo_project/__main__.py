# __main__.py
"""The command line: python -m askmyrepo_project <command>."""

import argparse
import sys
import time
from pathlib import Path

from askmyrepo_project import (
    answer,
    baseline,
    evaluate,
    keyword_index,
    vector_index,
)
from askmyrepo_project.chunker import chunk_files
from askmyrepo_project.config import (
    API_KEY,
    EMBEDDING_MODEL,
    MODEL_NAME,
    PROJECT_ROOT,
)
from askmyrepo_project.embedder import embed_documents
from askmyrepo_project.llm import GeminiClient, cost_usd
from askmyrepo_project.manifest import list_corpus_files
from askmyrepo_project.search import CANDIDATES, SETUPS, Searcher


# Each way of cutting gets its own namespace in the index.
def namespace(args) -> str:
    """One Pinecone namespace per way of cutting: files, syntax, or fixed-<window>-<overlap>."""
    if args.chunking == "fixed":
        return f"fixed-{args.window}-{args.overlap}"
    return args.chunking


# Build the Gemini client, or say clearly that the key is missing.
def gemini_client(model: str) -> GeminiClient:
    """A GeminiClient for the model, or a clear error if there is no key."""
    if not API_KEY:
        raise SystemExit("GEMINI_API_KEY is missing: put it in .env")
    return GeminiClient(API_KEY, model)


# Command 'files': print every file the manifest picks, then the totals.
def run_files(args) -> None:
    """List what the manifest reads, and how much of it there is."""
    files = list_corpus_files(Path(args.corpus))
    for f in files:
        print(f"{f.repo}/{f.path}")
    print(
        f"\n{len(files)} files, {sum(len(f.text) for f in files):,}"
        " characters"
    )


# Command 'baseline': send the whole repo and the question to Gemini.
def run_baseline(args) -> None:
    """The whole repository in one prompt: tokens, the answer, the cost and the time."""
    client = gemini_client(args.model)
    files = list_corpus_files(Path(args.corpus))
    tokens = baseline.count_repository_tokens(client, files)
    print(
        f"{len(files)} files, {tokens:,} tokens by the counting"
        " call\n"
    )
    text, usage, seconds = baseline.ask_whole_repository(
        client, files, args.question
    )
    print(text)
    print(
        f"\n({usage.input_tokens:,} tokens in,"
        f" {usage.output_tokens:,} out, {seconds:.1f} s,"
        f" ${cost_usd(client.model, usage):.4f})"
    )


# Open both searches over the same chunks: Pinecone and the keyword index.
def make_searcher(args) -> Searcher:
    """The vector index and the keyword index, ready to search."""
    return Searcher(
        vector_index.open_index(vector_index.connect()),
        keyword_index.KeywordIndex(namespace(args)),
        namespace(args),
    )


# Command 'index': cut the files, embed the chunks and upload them.
def run_index(args) -> None:
    """Read the manifest, chunk, embed with Gemini and upload, replacing what was there."""
    started = time.perf_counter()
    files = list_corpus_files(Path(args.corpus))
    chunks = chunk_files(
        files, args.chunking, args.window, args.overlap
    )
    largest = max(chunks, key=lambda chunk: len(chunk.text))
    print(
        f"{len(files)} files -> {len(chunks)} chunks"
        f" ({namespace(args)}); largest:"
        f" {largest.repo}/{largest.path} lines"
        f" {largest.start_line}-{largest.end_line},"
        f" {len(largest.text):,} characters"
    )
    saved = keyword_index.save_chunks(chunks, namespace(args))
    print(f"Keyword index: saved {saved.relative_to(PROJECT_ROOT)}")
    if args.keywords_only:
        return
    vectors = embed_documents([chunk.text for chunk in chunks])
    embedded = time.perf_counter()
    print(
        f"{len(chunks)} chunks embedded with {EMBEDDING_MODEL}"
        f" in {embedded - started:.1f} s"
    )
    index = vector_index.open_index(vector_index.connect())
    vector_index.clear_namespace(index, namespace(args))
    vector_index.upload(index, chunks, vectors, namespace(args))
    vector_index.wait_until_searchable(
        index, namespace(args), len(chunks)
    )
    print(
        f"Uploaded to Pinecone index '{vector_index.INDEX_NAME}',"
        f" namespace '{namespace(args)}', in"
        f" {time.perf_counter() - embedded:.1f} s"
    )


# Command 'search': print the best passages for the chosen setup.
def run_search(args) -> None:
    """Print the best passages with their scores (cosine for meaning, fused rank for fused)."""
    hits = make_searcher(args).search(
        args.question,
        args.setup,
        top_k=args.top_k,
        candidates=args.candidates,
    )
    for hit in hits:
        print(
            f"{hit.score:.4f}  {hit.location}"
            + (f"  ({hit.symbol})" if hit.symbol else "")
        )


# Command 'ask': search, answer under the contract, and print each claim.
def run_ask(args) -> None:
    """Retrieve passages and print each claim with its file and lines, or a refusal."""
    client = gemini_client(args.model)
    hits = make_searcher(args).search(
        args.question,
        args.setup,
        top_k=args.top_k,
        candidates=args.candidates,
    )
    try:
        result, usage = answer.answer_question(client, args.question, hits)
    except answer.ContractBroken as exc:
        sys.exit(f"The answer broke the contract: {exc}")
    print(answer.render(result, hits))
    print(
        f"\n({usage.input_tokens:,} tokens in, {usage.output_tokens:,} out, "
        f"${cost_usd(client.model, usage):.5f})"
    )


# Command 'evaluate --answers': the answer rate and the refusal rate together.
def run_answer_evaluation(
    args, searcher: Searcher, questions: list[dict]
) -> None:
    """Answer every question; report the answer rate and the refusal rate together."""
    client = evaluate.CachedClient(gemini_client(args.model))
    respond = evaluate.pipeline_responder(
        lambda q: searcher.search(
            q, args.setup, top_k=args.top_k, candidates=args.candidates
        ),
        lambda q, hits: answer.answer_question(client, q, hits),
    )
    result = evaluate.measure_answers(questions, respond)
    result.update(
        model=args.model,
        chunking=namespace(args),
        setup=args.setup,
        new_model_calls=client.calls,
    )
    for row in result["rows"]:
        outcome = {True: "answered", False: "refused "}.get(
            row["answered"], "BROKEN  "
        )
        expected = "" if row["answerable"] else "  (no answer exists)"
        stale = (
            "  (cites an older version)"
            if any(not c["latest"] for c in row["claims"])
            else ""
        )
        print(f"{row['id']}  {outcome}  {row['question']}{expected}{stale}")
    print(
        f"\nAnswer rate (answerable questions answered): {result['answer_rate']}"
    )
    print(
        f"Refusal rate (no-answer questions refused): {result['refusal_rate']}"
    )
    print(f"Answers citing an older version: {result['old_version_answers']}")
    print(
        f"Contract broken: {result['contract_broken']}; new model calls: "
        f"{client.calls}; cost "
        f"${cost_usd(args.model, evaluate.Usage(**result['usage'])):.4f}"
    )
    print(
        f"Saved {evaluate.save_run(result, f'answers-{namespace(args)}-{args.setup}')}"
    )


# Command 'evaluate': recall for one setup (or every setup, with --compare),
# or, with --answers, the answer and refusal rates.
def run_evaluate(args) -> None:
    """Recall at 5 on the labelled questions: did the right file, and the answer, come back?"""
    searcher = make_searcher(args)
    questions = evaluate.load_questions(Path(args.questions))
    if args.answers:
        return run_answer_evaluation(args, searcher, questions)
    # recall needs an answer to find
    questions = [q for q in questions if q.get("answerable", True)]
    summary = {}
    for setup in SETUPS if args.compare else (args.setup,):
        result = evaluate.measure_recall(
            questions,
            lambda q, s=setup: searcher.search(
                q, s, top_k=args.top_k, candidates=args.candidates
            ),
            args.top_k,
        )
        result.update(chunking=namespace(args), setup=setup)
        for row in result["rows"]:
            print(
                f"{setup:9} {row['id']}  "
                f"file {'hit ' if row['hit'] else 'MISS'}  "
                f"answer {'hit ' if row['answer_hit'] else 'MISS'}  "
                f"{row['question']}"
            )
        seconds = [row["seconds"] for row in result["rows"]]
        summary[setup] = (result, sum(seconds) / len(seconds))
        saved = evaluate.save_run(
            result, f"recall-{namespace(args)}-{setup}"
        )
        print(f"Saved {saved}\n")
    print(
        f"{'Setup':9} Right file in the top {args.top_k}   "
        f"Answer in a passage   Characters sent   Seconds per question"
    )
    for setup, (result, mean) in summary.items():
        total = result["questions"]
        print(
            f"{setup:9} {result['hits']:>2}/{total:<22} "
            f"{result['answer_hits']:>2}/{total:<18} "
            f"{result['characters_mean']:<17,} {mean:.2f}"
        )


# Read the command typed at the terminal, then run it.
def main() -> None:
    """Parse the command line and call the command."""
    parser = argparse.ArgumentParser(prog="askmyrepo_project")
    parser.add_argument(
        "--corpus", default=str(PROJECT_ROOT / "corpus.toml")
    )
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--chunking", choices=["files", "syntax", "fixed"], default="syntax"
    )
    parser.add_argument(
        "--window", type=int, default=60, help="lines per chunk (fixed)"
    )
    parser.add_argument(
        "--overlap", type=int, default=0, help="lines repeated (fixed)"
    )
    # Measured on the 30 answerable questions, fused alone does not beat
    # meaning yet, so the default stays "meaning".
    parser.add_argument(
        "--setup",
        choices=SETUPS,
        default="meaning",
        help="meaning: Pinecone only; fused: meaning and keyword, fused by rank",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=CANDIDATES,
        help="how many passages each search hands on to the fusion",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("files").set_defaults(run=run_files)
    ask = commands.add_parser("baseline")
    ask.add_argument("question")
    ask.set_defaults(run=run_baseline)
    keywords = commands.add_parser("index")
    keywords.add_argument(
        "--keywords-only",
        action="store_true",
        help="only save the keyword index's chunks (no embedding, no upload)",
    )
    keywords.set_defaults(run=run_index)
    find = commands.add_parser("search")
    find.add_argument("question")
    find.set_defaults(run=run_search)
    reply = commands.add_parser("ask")
    reply.add_argument("question")
    reply.set_defaults(run=run_ask)
    score = commands.add_parser("evaluate")
    score.add_argument(
        "--questions", default=str(PROJECT_ROOT / "questions.jsonl")
    )
    score.add_argument(
        "--answers",
        action="store_true",
        help="answer and refusal rates instead of recall (calls the model)",
    )
    score.add_argument(
        "--compare", action="store_true", help="recall for every setup"
    )
    score.set_defaults(run=run_evaluate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
