# CampusDesk AI — Capstone Submission

**Student:** Olutimayin Adeola Bukky  
**Submission date:** 7 December 2026

## Project overview
CampusDesk AI is a bilingual (English/Nigerian Pidgin) helpdesk for a fictional campus bursary. It retrieves evidence from eight fictional notices, applies the dated amendment, cites source IDs and identifies information the notices do not provide.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open the local Gradio URL printed in the terminal.

## Rebuild the document index
The app reads Markdown notices in `notices/` and the CSV fee register, then rebuilds its TF-IDF passage index when it starts. Keep document IDs stable when editing the notices.

## Train and compare classifiers
```bash
python train_models.py
```
The script trains the TF-IDF + Logistic Regression baseline and attempts to fine-tune `distilbert/distilbert-base-uncased`. It uses the provided family-grouped train/validation/test split. Run in an internet-enabled environment; a GPU is recommended for the encoder. The encoder checkpoint and measured scores are generated only after this script completes successfully.

**Important evaluation note:** the included data is a compact starter corpus for demonstrating the required workflow. The brief requires at least 120 labelled requests; this pack contains 120 (30 per intent, English and Nigerian Pidgin). Before final submission, inspect split counts and ensure family IDs do not cross splits. The family-level split is 80 training, 20 validation and 20 test requests (40/10/10 bilingual family groups). Each intent is represented in every split.

## Sample input
English: `Can I still apply on 12 June? Which papers do I need?`  
Pidgin: `I fit still apply on 12 June? Which paper I need carry?`

Expected key facts from the fictional notices: the amended deadline is 10 June 2026 (N002 replaces only the date in N001); N001's other requirements remain. The full document checklist is in N004.

## Architecture
Student typed question → intent classifier → intent-informed retriever (top 3 passages) → grounded answer composer → cited answer + source passages.
Voice extension: voice note → speech-to-text → editable transcript → same question pipeline. The current starter UI implements typed enquiries; the README describes the voice extension honestly rather than claiming it is already active.

## Privacy
All names, student records and bursary notices in this pack are fictional. Do not upload real student IDs, fee receipts or private voice recordings. If voice transcription is enabled, disclose the speech service/model, retention and processing location, and obtain permission. Allow the student to edit the transcript before sending.

## Evaluation files
- `tests/gold_bilingual_24.csv`: 12 bilingual pairs (24 prompts), expected answers and required passages.
- `data/intent_dataset.csv`: 120 labelled requests with language, family ID and split.
- `data/source_manifest.csv`: document IDs, dates, versions, formats and usage permission.
- `train_models.py`: reproducible training and evaluation script.

## Known limitations / work still required for full rubric evidence
1. Run the training script and save actual baseline and encoder macro-F1, confusion matrix, seed and model revision.
2. Run all 24 prompts through the final application and record actual outputs and per-case scores.
3. Record four permitted voice tests (two per language), intended wording, raw transcript, corrections and final answer. Voice input is not yet wired into the starter UI.
4. The app uses a deterministic evidence-based answer composer, not an external generative model. Integrate a generative model only with strict evidence grounding and citation checks.
5. Confirm family-level split counts and ensure all four labels occur in each split.

## Suggested live defence
Show the architecture and classifier comparison; ask the unseen question about applying on 12 June; open N002 and N001; then ask about a late appeal and demonstrate that the assistant does not invent an answer.
