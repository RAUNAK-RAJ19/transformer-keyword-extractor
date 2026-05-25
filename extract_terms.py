from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:  # pragma: no cover - import guard for runtime clarity
    SentenceTransformer = None  # type: ignore[assignment]
    _SENTENCE_TRANSFORMERS_IMPORT_ERROR = exc
else:
    _SENTENCE_TRANSFORMERS_IMPORT_ERROR = None


DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
MODEL_PRESETS = {
    "mpnet": DEFAULT_MODEL,
}
MAX_CANDIDATES = 250
DEFAULT_TOP_K = 10

STOPWORDS = {
    "a",
    "about",
    "after",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "him",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "may",
    "me",
    "more",
    "most",
    "my",
    "no",
    "not",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "out",
    "over",
    "own",
    "s",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "t",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "you",
    "your",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-'/]*")
SENTENCE_RE = re.compile(r"[.!?\n\r]+")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class RankedTerm:
    term: str
    score: float


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".rst", ".csv", ".log", ".json", ".yaml", ".yml", ".xml"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as as_error:
            try:
                from PyPDF2 import PdfReader  # type: ignore[no-redef]
            except ImportError:
                raise RuntimeError(
                    "Reading PDF files requires either 'pypdf' or 'PyPDF2'."
                ) from as_error

        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as as_error:
            raise RuntimeError("Reading DOCX files requires the optional dependency 'python-docx'.") from as_error

        document = Document(str(path))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    return path.read_text(encoding="utf-8", errors="ignore")


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def split_content_chunks(tokens: Sequence[str]) -> List[List[str]]:
    chunks: List[List[str]] = []
    current: List[str] = []
    for token in tokens:
        if token in STOPWORDS or len(token) <= 1:
            if current:
                chunks.append(current)
                current = []
            continue
        current.append(token)
    if current:
        chunks.append(current)
    return chunks


def generate_candidates(text: str, max_candidates: int = MAX_CANDIDATES) -> List[str]:
    candidates: List[str] = []
    seen = set()
    for sentence in filter(None, (part.strip() for part in SENTENCE_RE.split(text))):
        tokens = tokenize(sentence)
        for chunk in split_content_chunks(tokens):
            chunk_length = len(chunk)
            upper = min(3, chunk_length)
            for size in range(1, upper + 1):
                for start in range(0, chunk_length - size + 1):
                    candidate = " ".join(chunk[start : start + size])
                    if candidate not in seen and len(candidate) > 1:
                        seen.add(candidate)
                        candidates.append(candidate)
                        if len(candidates) >= max_candidates:
                            return candidates
    return candidates


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def rank_candidates(
    document_embedding: np.ndarray,
    candidate_embeddings: np.ndarray,
    candidates: Sequence[str],
    top_k: int,
) -> List[RankedTerm]:
    if not candidates:
        return []

    similarities = candidate_embeddings @ document_embedding
    candidate_order = np.argsort(-similarities)

    selected: List[int] = []
    selected_terms: List[RankedTerm] = []
    for index in candidate_order:
        if len(selected_terms) >= top_k:
            break

        candidate_vector = candidate_embeddings[index]
        if not selected:
            score = float(similarities[index])
        else:
            redundancy = max(cosine_similarity(candidate_vector, candidate_embeddings[chosen]) for chosen in selected)
            score = float(0.8 * similarities[index] - 0.2 * redundancy)

        selected.append(int(index))
        selected_terms.append(RankedTerm(term=candidates[int(index)], score=score))

    selected_terms.sort(key=lambda item: item.score, reverse=True)
    return selected_terms[:top_k]


def extract_terms(
    document_text: str,
    model_name: str = DEFAULT_MODEL,
    top_k: int = DEFAULT_TOP_K,
    max_candidates: int = MAX_CANDIDATES,
) -> List[RankedTerm]:
    if SentenceTransformer is None:
        raise RuntimeError(
            "sentence-transformers is not installed. Install dependencies from requirements.txt first."
        ) from _SENTENCE_TRANSFORMERS_IMPORT_ERROR

    normalized = normalize_text(document_text)
    candidates = generate_candidates(normalized, max_candidates=max_candidates)
    if not candidates:
        return []

    model = SentenceTransformer(model_name)
    document_embedding = np.asarray(model.encode(normalized, normalize_embeddings=True))
    candidate_embeddings = np.asarray(model.encode(candidates, normalize_embeddings=True))
    return rank_candidates(document_embedding, candidate_embeddings, candidates, top_k)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract the most relevant terms from a document using transformer embeddings."
    )
    parser.add_argument("document", type=Path, help="Path to the document to analyze.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of terms to return.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Sentence-transformer model name or path.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS),
        help="Shortcut for a known transformer model.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=MAX_CANDIDATES,
        help="Maximum candidate phrases to score.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of plain text.",
    )
    parser.add_argument(
        "--show-model",
        action="store_true",
        help="Print the active model before the extracted terms.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    model_name = MODEL_PRESETS.get(args.preset, args.model)

    document_text = read_document(args.document)
    ranked_terms = extract_terms(
        document_text=document_text,
        model_name=model_name,
        top_k=args.top_k,
        max_candidates=args.max_candidates,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "model": model_name,
                    "terms": [term.__dict__ for term in ranked_terms],
                },
                indent=2,
            )
        )
        return 0

    if args.show_model:
        print(f"model\t{model_name}")

    for term in ranked_terms:
        print(f"{term.term}\t{term.score:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
