# Mn Paper Batch Ingestion

## Source

```text
archive: /root/Mn.zip
sha256: 807560fa0b6e56799881841f2ea6baea8e70dea8c0690aff3c0edf8050a15692
extracted: data/paper_batches/mn_20261211/
```

The ZIP passed `unzip -t`. The extracted batch contains 260 source files,
about 894 MiB:

```text
234 PDF
9 DOCX
2 DOC
1 DOT
1 DOTX
11 TIF
1 JPG
1 PNG
```

## Manifest and anomaly validation

Builder:

```text
scripts/build_document_batch_manifest.py
```

Output:

```text
data/paper_batches/mn_20261211/batch_manifest.json
```

Detected:

```text
2 duplicate-content groups
11 anomaly records
1 low-text/scanned PDF
6 administrative or non-paper documents
```

The non-paper negatives include a ride receipt PDF, cover letter, response to
reviewers, table-of-contents entry and manuscript templates. These are useful
for testing document routing and false-positive rejection.

Routing:

```text
pdf_text_and_layout  230
office_conversion      8
image_inspection      13
quarantine             6
duplicate_skip         2
pdf_ocr                1
manual_review          1
```

## Text ingestion

Ingestor:

```text
scripts/ingest_document_batch.py
```

Output:

```text
data/literature/paper_batches/mn_20261211/
```

Results:

```text
230 indexed
1 OCR-required
29 deferred to image/Office/quarantine handling
```

Every extracted markdown file retains source path, SHA-256, page count, route,
character count and truncation state.

The BM25 index was rebuilt after ingestion:

```text
14,866 chunks
109,585 vocabulary terms
47.2 MB data/index.json
```

The Qwen3 dense index was rebuilt to the same 14,866 chunks.

## Images and Office documents

The 13 TIF/JPG/PNG files are routed to `image_inspection`. They are not forced
through the PDF curve pipeline. This batch can validate:

- image decode and dimension checks;
- figure-vs-document routing;
- duplicate and near-template detection;
- document parser abstention on unsupported Office formats.

Office conversion is intentionally deferred until the final document
converter is selected.

Image quality audit:

```text
scripts/audit_batch_images.py
data/paper_batches/mn_20261211/image_audit.json
```

All 13 images decoded successfully. Dimensions range from 1,145x554 to
1,960x1,214. There were no low-resolution, near-blank, low-contrast,
low-sharpness or duplicate flags under the initial thresholds. They can serve
as clean controls, while the receipt/template DOC/DOCX files provide negative
format-routing cases.
