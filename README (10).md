# Thread — Fragment Reconstructor

**Point it at a messy folder. Get back what you were actually working on.**

Thread reads a folder of notes, documents, screenshots, and PDFs, groups the files
by what they are *about* (not by type or date), and writes one plain-language
brief per group with a next-action checklist.

![version](https://img.shields.io/badge/version-0.2.0-C2364B)
![python](https://img.shields.io/badge/python-3.9%2B-2E6E73)
![access](https://img.shields.io/badge/access-read--only-16262B)

**Website:** https://avijit303.github.io/thread-fragment-reconstructor/

---

## Why

Everyone has a Downloads folder where a half-finished project went to sleep:
a screenshot of a listing, a PDF from a client, three notes that never became a
plan. Thread answers the question *"wait, what was I even doing here?"*

## Example

Input folder:

```
landlord-notes.md   apartment-listing.txt   lease-terms.docx
pitch-notes.txt     pitch-deck.pptx         standup-call.md
budget.xlsx         empty.txt
```

Output (`thread_report.md`, trimmed):

```markdown
# Thread -- Reconstructed Project Briefs
_Scanned 6 fragments and grouped them into 3 apparent threads._
_Skipped 2 files: 1 no readable text (empty.txt); 1 unsupported file type (budget.xlsx)._

## Thread 1: Rent, Landlord, Lease
**Likely about:** rent, landlord, lease, month, pays, parking
**Last touched:** 2026-09-14 (90 days ago) -- looks dormant
**Dates mentioned:** March 1, 2026-03-01
**Fragments involved (3):**
- `landlord-notes.md` (note)
- `lease-terms.docx` (document)
- `apartment-listing.txt` (note)

**Loose ends found in the files:**
- ask landlord about move-in date

**Open questions found in the files:**
- Landlord says the lease starts March 1. Is parking included in the rent?

**Suggested next actions:**
- [ ] Put the listings/lease terms side by side and note the open questions.
- [ ] Set a decision deadline so this doesn't stall.
```

*(Illustrative. Titles and actions depend on your files' text.)*

## When to use it

- **Make sense of a messy folder.** A Downloads directory or project workspace with no structure.
- **Recover context.** You set something aside and came back with no memory of where you stopped.
- **Turn scattered files into one brief.** Screenshots, notes, and PDFs become a document you can act on.
- **Find out what it was for.** Decide what to finish and what to archive.

## How it works

1. **Scan.** Walks the folder recursively and reads every supported file.
2. **Extract.** Pulls text from each file: direct read, Office XML, OCR, or PDF text layer.
3. **Cluster.** Builds TF-IDF vectors, then groups them with agglomerative
   clustering (average linkage, cosine distance, `--threshold` default `0.9`).
4. **Brief.** Writes a markdown report with keywords, member files, last-touched
   time, dates, loose ends, open questions, related threads, and suggested next actions.
5. **Synthesize.** When used as a Claude skill, Claude reads the report and the
   original fragments, then sharpens titles and actions with real names, dates,
   and decisions.

## What's new in 0.2.0

- Reads Word (`.docx`) and PowerPoint (`.pptx`) files with no extra packages.
- `--threshold` controls how loosely files are grouped.
- `--json` saves the threads for other tools.
- Each thread shows when it was last touched and flags dormant ones (60+ days).
- Dates, `TODO` lines, unchecked boxes, and open questions are pulled into the brief.
- Threads that may belong together get a "May also belong with" line.
- The report lists skipped files and why.

See [CHANGELOG.md](CHANGELOG.md) for fixes.

## Supported files

| Type | Extensions | Method |
| --- | --- | --- |
| Notes | `.txt`, `.md` | Read directly |
| Word files | `.docx` | Built-in Office XML reader |
| Slides | `.pptx` | Built-in Office XML reader |
| Screenshots | `.png`, `.jpg`, `.jpeg` | OCR with `pytesseract` |
| PDFs | `.pdf` | Text extraction with `pdfplumber` |

Other file types are skipped and listed in the report. Files with fewer than 5
characters of extracted text are ignored. Hidden files and folders such as
`.git` and `node_modules` are not scanned.

## Install

### As a Claude skill

Copy `skills/reconstruct-fragments` into your skills folder
(`~/.claude/skills/` on macOS/Linux, `%USERPROFILE%\.claude\skills\` on
Windows), then say:

- "Reconstruct this folder for me."
- "What was I working on in here?"
- "Pull these scattered files into a project brief."

### As a standalone script

```bash
git clone https://github.com/Avijit303/thread-fragment-reconstructor.git
cd thread-fragment-reconstructor

pip install scikit-learn pytesseract pdfplumber pillow numpy

python3 skills/reconstruct-fragments/scripts/thread.py "/path/to/folder" --out thread_report.md
```

Screenshot OCR also needs the `tesseract-ocr` system binary. Without it,
screenshots return empty text and are skipped; everything else still works.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--out PATH` | `thread_report.md` | Where to write the markdown report |
| `--json PATH` | off | Also write the threads as JSON |
| `--threshold N` | `0.9` | How loosely files are grouped, from 0 to 1. Lower gives more, tighter threads. Higher gives fewer, broader ones |
| `--related N` | `0.2` | Minimum similarity for a "May also belong with" hint |
| `--version` | | Print the version |

If the report or JSON file is saved inside the scanned folder, Thread skips it on
the next run instead of reading it as a fragment.

## Project layout

```
.claude-plugin/plugin.json          Plugin metadata
skills/reconstruct-fragments/
  SKILL.md                          Instructions Claude follows
  scripts/thread.py                 Extraction + clustering
docs/index.html                     Project website
CHANGELOG.md                        Version history
```

## Privacy

Thread only reads files in the folder you point it at. It never modifies,
moves, or deletes anything, and the script makes no network calls.

## Limitations

- Suggested next actions come from keyword rules (proposals, leases, meetings,
  budgets, plans), so they are a first draft, not a verdict.
- Clustering is based on word overlap. Fragments that share a project but not
  vocabulary can land in separate threads.
- Dates, loose ends, and questions are found with simple text patterns, so they
  can miss some and over-match others.
- Spreadsheets and older `.doc` and `.ppt` files are not read.
- OCR quality depends on the screenshot and on Tesseract.

## FAQ

**Does my data leave my computer?**
The script runs locally and makes no network calls. If you use Thread as a Claude
skill, Claude also reads the report and your original fragments to write the final
briefs, so that text is shared with Claude in that conversation.

**Why did two related files land in different threads?**
Grouping follows shared words. Files from one project that use different
vocabulary can be split. Thread flags likely matches with a "May also belong
with" line, and you can loosen the grouping with `--threshold`. As a Claude
skill, it is also set up to spot one thread that is really two.

**Can I scan a huge folder?**
It reads every supported file in the folder and its subfolders. For a large
folder, start with a subfolder or a narrower set of files.

**Does it read Word files or spreadsheets?**
Word (`.docx`) and PowerPoint (`.pptx`) yes. Spreadsheets and older `.doc` and
`.ppt` files are skipped for now.

## Roadmap ideas

These are ideas, not promises.

- [x] Read Word documents and other common file types (`.docx`, `.pptx`)
- [x] Let users choose how strictly files are grouped (`--threshold`)
- [x] Mark threads that look related so they can be merged
- [ ] Write thread titles and next actions from the content instead of keyword rules
- [ ] Read spreadsheets and older `.doc` and `.ppt` files
- [ ] Compare two scans of the same folder to show what changed

## Author

Built by **Avijit** ([@Avijit303](https://github.com/Avijit303)).
