# Provenance of assessment inputs

## Supplied by Talent Nation (unchanged)

| File | Source | SHA-256 |
|---|---|---|
| `policies/*.md` (10 files) | `Policies.zip` from the project brief (Google Drive file `1h8g6z5Mooa8q5p4c6DAw_zakHRiu-Ni0`, owner talentnation@future.africa). Extracted without changes. | see `transfer-manifest.sha256` |
| `eval/test_questions.csv` | The brief's "Test_questions.csv" link is a native Google Sheet, not a CSV file (Drive file `1Jde53CUuBLKsGhVNUgWxdfw-p7omAxThbZQpk5Lo5cY`, owner talentnation@future.africa, created 2026-11-11, last modified 2026-11-11). No standalone CSV is distributed. This file is Google's own CSV export of that sheet, byte for byte, verified on 2026-12-14 against a fresh export. The CRLF line endings come from Google's export. | `bd1ad1676c02dae5b3185dbd0befab3f86104f76204c36cad59fb1975cb3826f` |

`API_CONTRACT.md` and the candidate-pack `README.md` are Google Docs in the brief; they are not copied into this repository.

## Written by the candidate (not official)

| File | What it is |
|---|---|
| `eval/expected_sections.csv` | Hand labels: which policy sections a correct answer needs, and which questions should be refused. |
| `eval/reference_answers.json` | Hand-written reference answers and key-fact checks used to suggest outcomes. Suggested outcomes are reviewed by hand before `results.csv` is submitted. |
