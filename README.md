# Transformer Term Extractor

A small command-line tool that extracts the most relevant terms from a document by scoring candidate phrases with transformer-based embeddings.

## Install

```bash
pip install -r requirements.txt
```

## Use

```bash
python extract_terms.py path/to/document.txt
```

Optional flags:

```bash
python extract_terms.py path/to/document.pdf --top-k 15 --model sentence-transformers/all-mpnet-base-v2 --json
```

Shortcut for the bundled transformer:

```bash
python extract_terms.py path/to/document.txt --preset mpnet --show-model
```

## Notes

- The default model is `sentence-transformers/all-mpnet-base-v2`.
- JSON output now includes both the active model and the ranked terms.
- PDF support works with `pypdf` or the fallback `PyPDF2`; DOCX support uses `python-docx`.
- If you want a different transformer, pass `--model` or tell me the model name and I can wire it in directly.
