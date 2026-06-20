# How to Fill the Data Files (for non-developers)

> This guide tells you — the business side — **which files to prepare, what each field
> means, and how to fill them without triggering validation errors**. No coding
> required: edit the `.jsonl` files with Notepad / VS Code.
>
> Each file is JSONL: **one JSON record per line**, one `{...}` per line, lines
> separated by a newline. Full field definitions and the validator design live in
> [docs/DATA_SCHEMA.md](../docs/DATA_SCHEMA.md).

## The five kinds of files

| Directory | What it is | File naming |
|---|---|---|
| `data/faq/` | Frequently asked questions + standard answers | one file per category, e.g. `Repair.jsonl`, `Rent.jsonl` |
| `data/cases/` | Historical handled cases | one file per category |
| `data/templates/` | Reply templates with placeholders | one file per language, e.g. `ja.jsonl`, `zh.jsonl` |
| `data/rules/risk_rules.jsonl` | Risk keywords / patterns | single file |
| `data/test/emails.jsonl` | Test emails with expected answers | single file |

## Legal values (do not invent new ones)

- `category`: `Repair` / `Contract` / `Rent` / `Move-out` / `Complaint` / `Other`
- `lang`: `ja` / `zh` / `en` / `ko`
- `level` (risk): `Low` / `Medium` / `High`

Case matters. An illegal value is reported by the validator with the file name, line
number, field, and reason.

## Golden rules

1. **One record per line.** Never spread one `{...}` across multiple lines.
2. **UTF-8 encoding.** Japanese/Chinese/Korean text is fine; save as UTF-8.
3. **IDs must be unique** within each kind — duplicates are reported.
4. **Templates:** every `{placeholder}` used in `body_with_placeholders` must also be
   listed in the `placeholders` array, or validation flags the mismatch.
5. **Test emails need ground truth:** `expected_lang`, `expected_category`,
   `expected_risk_level` are what the evaluation scores against. Optional
   `expected_draft_keywords` is a smoke check ("did the reply mention the right
   things"), and `boundary` marks special cases (`high_risk`, `low_confidence`,
   `injection`, …).

## After editing — always validate

```bash
python -m data.validate
```

Expected: every kind reports `PASS` and the command exits 0. If anything is wrong you
get a per-record report like:

```
[data/faq/Repair.jsonl:3] field 'category': 'repair' is not a valid Category
```

Fix the reported line and re-run. The demo's startup gate can refuse to launch on
validation failure, so a broken knowledge base is caught before it reaches a live
demo.

## Examples

FAQ record (`data/faq/Repair.jsonl`):

```json
{"id": "faq-repair-001", "category": "Repair", "lang": "ja", "question": "水漏れの修理はどのくらいで対応してもらえますか？", "answer": "緊急の水漏れは当日中に業者を手配します。通常の修理は3営業日以内に対応します。"}
```

Risk rule (`data/rules/risk_rules.jsonl`):

```json
{"id": "risk-001", "pattern": "補償", "is_regex": false, "level": "High", "action": "require_human_edit", "reason": "補償の約束は担当者の確認が必要"}
```

Test email (`data/test/emails.jsonl`):

```json
{"id": "t-001", "email_text": "件名:水漏れ\n蛇口から水が漏れています。", "expected_lang": "ja", "expected_category": "Repair", "expected_risk_level": "Low", "boundary": null}
```
