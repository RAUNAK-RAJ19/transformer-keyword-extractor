# Transformer Term Extractor Docs

This folder documents the CLI in [extract_terms.py](../extract_terms.py) and the product intent behind it.

## What It Does

The tool reads a document, generates candidate phrases, scores them with a sentence-transformer model, and prints the top-ranked terms.

```mermaid
flowchart TD
    A[Input document] --> B[Read text / PDF / DOCX]
    B --> C[Normalize whitespace]
    C --> D[Tokenize and split on stopwords]
    D --> E[Generate candidate phrases]
    E --> F[Encode document and candidates]
    F --> G[Rank by cosine similarity]
    G --> H[Return top-k terms]
```

## Supported Inputs

- Plain text files such as `.txt`, `.md`, `.rst`, `.csv`, `.log`
- Structured text files such as `.json`, `.yaml`, `.yml`, `.xml`
- PDF files through `pypdf` or `PyPDF2`
- DOCX files through `python-docx`

## Key Options

- `--top-k`: number of terms to return
- `--model`: model name or local path
- `--preset mpnet`: shortcut for `sentence-transformers/all-mpnet-base-v2`
- `--max-candidates`: cap on phrases scored per document
- `--json`: emit machine-readable output
- `--show-model`: print the active model before terms

## Example Runs

```bash
python extract_terms.py path/to/document.txt
python extract_terms.py path/to/document.pdf --top-k 15 --json
python extract_terms.py path/to/document.txt --preset mpnet --show-model
```

## Output Shape

Plain text output is a tab-separated list of term and score. JSON output looks like this:

```json
{
  "model": "sentence-transformers/all-mpnet-base-v2",
  "terms": [
    { "term": "example phrase", "score": 0.8123 }
  ]
}
```

## Runtime Requirements

- `numpy`
- `sentence-transformers`
- Optional PDF support: `pypdf` or `PyPDF2`
- Optional DOCX support: `python-docx`

## Behavior Notes

- Stopwords are used to split candidate phrase chunks.
- Candidate phrases are built from 1 to 3 token windows.
- The final list is sorted by score after redundancy-aware selection.
