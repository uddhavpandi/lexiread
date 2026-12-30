# LexiAssist — Dyslexia-Friendly Learning Support

A learning-support web app for dyslexic learners. It does **not** diagnose
dyslexia — it helps students read and write more comfortably.

## Features

### 📝 Notes Converter (reading support)
- **One reading view for every input.** Type text, upload a document
  (PDF / DOCX / TXT) or upload a handwritten photo — each tab holds only its
  input control, and the converted text always appears in the single reading
  view below. Document text is extracted locally (PyMuPDF for PDF,
  standard-library XML parsing for DOCX); handwritten photos use the fully
  local ONNX handwriting pipeline (DBNet detection → fast CTC recogniser →
  TrOCR fallback → local spelling, grammar and semantic correction), with no
  API key or network at runtime.
- **Style Customizer (live preview):** font size, weight, letter/word/line
  spacing, text colour and paper colour.
- **Syllable Mode** toggle, **Reading Ruler**, click-any-word read-aloud, and
  full-text read-aloud with **real-time word highlighting** (Web Speech API).
  Each spoken word is highlighted as it is read using a calm BDA-style marker
  (navy background, white text, no movement or scaling); the highlight clears
  when reading finishes or stops.
- **Downloads sit under Voice Settings** (below Play / Pause / Stop):
  - **Save as PDF** exports what the reading view shows: the displayed text
    (including Syllable Mode), paper and text colours, font size, normal or
    bold OpenDyslexic face, letter/word/line spacing and paragraph gaps, with
    automatic A4 pagination. There is no fixed header or hard-coded styling —
    only your text in the style you chose. OpenDyslexic Regular and Bold are
    embedded from local TTFs (`Frontend/fonts/`), so the font travels with the
    PDF and the text stays selectable. Logged-in users also get the PDF saved
    in Conversion History.
  - **Download .txt** exports the displayed reading-view text with paragraph
    breaks (Syllable Mode included). Plain `.txt` files cannot embed fonts, so
    use **Save as PDF** when the document must keep the OpenDyslexic typeface.
- **Conversion History** on Home keeps the latest 5 outputs per logged-in user
  (a 6th permanently deletes the oldest record and its saved PDF, if any).

### 🔍 Identify & Correct Errors (Error Detection)
- Upload a photo of handwriting → shows **what you wrote**, the **corrected text**
  in an easy-reading view, and a gentle **words-to-practise list** (found →
  corrected, with the kind of mistake, e.g. letter reversal)
- Handwriting is read fully locally by bundled ONNX models (PP-OCRv4 DBNet
  detection → fast CTC recogniser → TrOCR fallback on low-confidence lines);
  results are then corrected by the local language pipeline:
  - **Spelling** — the dataset-trained correction model
    (`Backend/correction_model.py`: synthetic reversal/missing-letter/swap
    corruptions + curated common misspellings and missing apostrophes, ranked
    over a ~47k frequency-ordered lexicon) guarded by a ~360k-word dictionary.
  - **Grammar & syntax** — deterministic rules (`Backend/grammar_model.py`) for
    subject–verb agreement, do-support/modals, verb forms, a/an, confusables
    (their/there/they're, your/you're, its/it's, to/too, then/than, …),
    plurals/number agreement, comparatives, capitalisation and spacing, plus a
    local T5-efficient-mini GEC model whose rewrites are accepted only through a
    conservative diff filter.
  - **Semantic guard** — a local MiniLM sentence-embedding model
    (`Backend/semantic_model.py`) checks that rewrites keep the original
    meaning and reports a meaning-preservation score/coherence.
- Corrected text supports **read-aloud with real-time word highlighting**,
  click-a-word read-aloud, and **Syllable Mode**
- **Download Report (.txt)** → a plain-text correction report (what you wrote,
  corrected text, words to practise). There is **no PDF download** on this page.

### ✍️ Writing Practice (training mode)
- Animated stroke-by-stroke letter/word tracing guides (A–Z, a–z) with GSAP,
  letter-by-letter or whole-word granularity, Train mode (guided) and Test mode
  (blank canvas), selected-letter sound, stroke weight & animation speed controls
- Three animation modes (switching updates the current guide immediately):
  - **Reveal** — solid navy stroke draws on along the path.
  - **Ghost** — a faint dashed guide (`26 22` dash) is shown, while a red dot
    travels along each stroke and leaves a faint navy ghost trail. The dot
    follows the true path geometry and hides when the animation finishes.
  - **Glow** — strokes are drawn in a warm golden colour (`#f59e0b`) with a
    pulsing CSS glow (`drop-shadow`) so the stroke appears to shine as it draws.
- **Analyze My Writing** → server scores smoothness, hesitations, speed and
  stroke direction (SQLite); **Heatmap** colours strokes by speed
- **Downloads:** my writing as PNG (`Download My Writing`) and session JSON

### BDA (British Dyslexia Association) styling — applied to every output
OpenDyslexic font, left-aligned text only (never justified), line spacing ≥ 1.5
(default 2.5), generous letter/word spacing, sentence-case headings, cream
(non-glare) paper `#fdfbf7` by default, dark text (`#222222` default, navy
`#000080` for headings) on a light background, **bold** for emphasis (never
underline/italics), and no red/green colour coding for mistakes.

## Tech stack
- **Backend:** Python · FastAPI · Uvicorn · SQLite · PyMuPDF · pyphen · Pillow
- **Local handwriting OCR:** ONNX Runtime · OpenCV · tokenizers
  (PP-OCRv4 DBNet + fast CTC recogniser, TrOCR-base handwritten fallback)
- **Local language correction:** ONNX Runtime · tokenizers
  (T5-efficient-mini grammar correction + all-MiniLM-L6-v2 sentence embeddings,
  int8 quantized; rule engine for syntax)
- **Frontend:** HTML/CSS/JS · Bootstrap 5 · GSAP · jsPDF 2.5.1 (CDN) · Web Speech API
- **Fonts:** OpenDyslexic Regular & Bold, bundled locally in `Frontend/fonts/`

## Run it (one server serves API + frontend)

```powershell
# from the project root — using the bundled virtualenv
venv\Scripts\activate
python -m uvicorn main:app --app-dir Backend --port 8000
```

Then open **http://127.0.0.1:8000**

Fresh setup instead of the bundled venv:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py   # one-time: fetch bundled ONNX models (~660 MB) + dictionaries
python -m uvicorn main:app --app-dir Backend --port 8000
```

The downloaded model files live in `resources/models/handwriting/` (OCR) and
`resources/models/language/` (T5 grammar + MiniLM embeddings) and are loaded
from disk at runtime; the app never downloads models or calls any external API.
The large `.onnx` files are git-ignored, so the setup script rebuilds them (and
both dictionary files) on a fresh checkout/deployment (the repo is already
populated locally).

## Accounts (optional, self-hosted)
Sign up with name, username, email, country code + mobile number, date of birth,
gender and password. The sign-up form shows a country-code selector and a
numeric mobile field limited to **exactly 10 local digits**; the same rule is
validated on the backend (`COUNTRY_CODES` in `Backend/auth_backend.py`). The
mobile number is stored in display form (`+91 9876543210`) plus a normalized
form (`countrycode + 10 digits`).

**Uniqueness rules:** username, email, mobile number (normalized) and password
must each be unique across accounts. Name, gender and date of birth may repeat.
If a password matches another account's password, the API returns HTTP 409 with
a clear message. The password-reuse check uses a keyed HMAC-SHA256 fingerprint
(`password_fp`, derived from `SECRET_KEY`), never the plaintext; passwords are
stored as PBKDF2-HMAC-SHA256 hashes with a per-user salt.

Login accepts **username, email or mobile number** + password. A full number
with country code (e.g. `+91 9876543210`) or the bare 10-digit number works; if
the same 10-digit number exists under more than one country code, include the
country code. Sessions are HS256-signed HttpOnly cookies with a 7-day expiry;
5 failed logins lock an identifier for 5 minutes. **Forgot password** is
verified with the account's date of birth, rejects password reuse, and
invalidates all old sessions.

Logged-in pages show a face icon next to the user's first name; clicking it
opens a dropdown with **Logout**.

Set a strong `SECRET_KEY` locally (`.env`) and in your hosting provider's
environment (e.g. Render) before any public deployment (see Configuration and
Deploying on Render below; a development fallback is used when it is unset,
which also changes the password fingerprint key).

## Where data is stored
- **SQLite database:** `Backend/lexassist.db`
  - `users` — accounts (hashed passwords, normalized contact fields, uniqueness)
  - `writing_data` — raw writing stroke points
  - `writing_analysis` — writing analysis scores
- **Conversion History:** `Backend/data/history.json` (latest 5 records per user)
- **Exported PDFs saved to history:** `Backend/data/pdfs/`
- **Handwriting OCR cache:** `Backend/data/ocr_cache.sqlite` (latest 200 image hashes)
- **Bundled local models:** `resources/models/handwriting/` (OCR) and
  `resources/models/language/` (T5 GEC + MiniLM embeddings)
- **English dictionaries:** `resources/dictionaries/english_words.txt`
  (~46.7k frequency-ordered English words; top ~13.6k common words trusted as
  valid short words) and `resources/dictionaries/english_dictionary.txt`
  (~360k standard English words, length ≥ 5, guard for longer/technical words)
- Guest tools work without an account; guest results are not saved to Conversion History.

## Configuration
Copy `.env.example` to `.env` in the project root for local development; the
backend loads it automatically for every service (including authentication
secrets at import time). Real environment variables still take precedence.

- `SECRET_KEY` — signs session cookies and keys the password-uniqueness
  fingerprints. Set a long random value before any public deployment, e.g.
  `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
  `AUTH_SECRET` is accepted as an alias; if neither is set, a development
  fallback is used (changing the key resets all logged-in sessions).
- **Local handwriting OCR needs no API key.** Both **Identify & Correct
  Errors** and **Notes Converter → Handwritten Photo** use bundled ONNX models
  from `resources/models/handwriting/` via `Backend/handwriting_local.py`.
  Optional tuning (all optional; defaults are good):
  - `HW_MODELS_DIR` — override the bundled model folder.
  - `HW_FALLBACK_MODE=auto` — `auto` routes low-confidence lines to TrOCR
    (real human handwriting normally lands here because the printed-text fast
    recogniser scores 0.5–0.86 on IAM handwriting), `always` sends every line
    to TrOCR (maximum accuracy), `never` uses only the fast recogniser.
  - `HW_FAST_CONFIDENCE=0.90` — confidence below which a line goes to TrOCR.
  - `HW_CACHE=1` — SQLite hash cache (`Backend/data/ocr_cache.sqlite`); set `0`
    to disable.
  - `HW_PROVIDERS=CPUExecutionProvider` — ONNX Runtime execution provider(s)
    (CPU is the default and fastest here; e.g. `CUDAExecutionProvider` on NVIDIA).
- **Local language correction needs no API key.** Spelling, grammar and
  semantic checking use bundled models/data from `resources/models/language/`
  and `resources/dictionaries/`. Optional tuning:
  - `LEXI_LANGUAGE_MODEL_DIR` — override the language model folder.
  - `LEXI_GRAMMAR_MODEL=auto` — `auto` uses the rule engine plus the local T5
    grammar model; `off` uses deterministic rules only.
  - `LEXI_WORDLIST` / `LEXI_DICTIONARY` — override dictionary file paths.
  - `LEXI_ORT_THREADS=4` — CPU threads for the language ONNX models.

## Local handwriting OCR pipeline
No external API calls or runtime downloads. Models are loaded lazily from disk:

1. **Preprocess** — EXIF orientation, projection-profile deskew, CLAHE contrast,
   resize (max side 1600 px).
2. **Detect** — `hw-det.onnx` (PP-OCRv4 DBNet) → boxes are merged into full
   text-line rows (cursive handwriting often produces several word fragments
   per baseline), tiny speckle boxes are dropped, and each line is cropped in
   reading order.
3. **Fast recognise** — `hw-rec-fast.onnx` (PP-OCRv4 rec, CTC) batched over all
   lines in one inference call; very neat/print-like pages take ≈ 0.15–0.3 s on
   CPU. Measurements on 30 real IAM handwriting lines show why this is only a
   fast path: it scores ≈ 41% CER (printed-text model), confidence 0.53–0.86.
4. **Fallback (used for real handwriting)** — lines below
   `HW_FAST_CONFIDENCE` (or with non-English script leaks/punctuation junk) go
   to `hw-rec-trocr-encoder/decoder.onnx`: `microsoft/trocr-base-handwritten`
   with an **fp32 encoder** + merged quantized decoder. Measured on 30 IAM
   validation lines: **≈ 3.3% CER, 18/30 exact, ≈ 0.36 s/line** on CPU;
   a full 10-line handwritten page runs in ≈ 4.4 s. (The quantized encoder
   was tested and rejected — it gave 35–100% CER hallucinations.)
5. **Post-process** — fast-engine lines get OCR-glued spaces restored
   (`overthe` → `over the`); then the local language pipeline checks spelling,
   grammar and meaning (see below) using the ~47k frequency lexicon and the
   ~360k-word guard dictionary.
6. **Cache** — results are stored by image SHA-256 in SQLite; repeat uploads
   return in a few milliseconds.

Bundled model files: `hw-det.onnx` (~4.5 MB), `hw-rec-fast.onnx` (~11 MB),
`hw-rec-trocr-encoder.onnx` (~329 MB fp32), `hw-rec-trocr-decoder.onnx`
(~238 MB quantized), `tokenizer.json`, `dictionary.txt`. Fetch/re-fetch with
`python scripts/download_models.py` (or `--force`). Use `HW_FALLBACK_MODE=always`
if you want TrOCR to read every line regardless of the fast-path score.

## Local spelling, grammar & semantic correction
No external API calls or runtime downloads; all stages run offline in
`Backend/language_checker.py`:

1. **Spelling** (`correction_model.py`) — curated common misspellings and
   missing-apostrophe contractions first, then the trained confusion/edit
   model (letter reversal, missing/extra letter, adjacent swap, edit distance 2
   fallback). Valid words are protected by `english_words.txt` (top ~13.6k
   frequency rank + inflection guard) and `english_dictionary.txt` (all words
   length ≥ 5), so names/technical terms/long words are left untouched while
   learner errors like `lik`→`like`, `rad`→`read`, `hols`→`holds` are fixed.
2. **Grammar & syntax** (`grammar_model.py`) — deterministic rules for
   subject–verb agreement (`He go`→`He goes`), do-support and modals
   (`didn't went`→`didn't go`, `can goes`→`can go`), `have` + past participle,
   missing `be` (`He playing`→`He is playing`), `a/an`, confusables
   (`their/there/they're`, `your/you're`, `its/it's`, `to/too`, `then/than`,
   `could of`, …), plural/number agreement, double comparatives, repeated
   words, capitalisation and punctuation spacing.
3. **Neural grammar model** (`gec_model.py`) — `visheratin/t5-efficient-mini-grammar-correction`
   exported to int8 ONNX (encoder ~19 MB, decoder ~34 MB; ~10 ms/sentence on
   CPU). Its proposals are only accepted through a conservative word-level diff
   filter: verb-inflection/confusable/article/auxiliary edits are allowed,
   content-word additions or sentence rewrites are rejected.
4. **Semantic guard** (`semantic_model.py`) — `Xenova/all-MiniLM-L6-v2` int8
   ONNX (~22 MB) computes 384-d sentence embeddings (mean-pooled, L2-normalised).
   Model rewrites must keep cosine similarity ≥ 0.62 to the original, and the
   response reports a meaning-preservation score and page coherence.

Both `/reversals/detect-errors` and `/notes/trocr` run this pipeline while
keeping their existing response fields (they also add `language_meta` with
spelling/grammar counts, model timing and semantic scores; each mistake keeps
`found`/`corrected`/`explanation` and may include `type`/`category`).

## Deploying on Render

`.env` is git-ignored and is **not** uploaded to GitHub or Render, so a local
`.env` alone is not enough for the live site. On Render, open the Web Service →
**Settings / Environment** and configure:

| Setting | Value |
|---|---|
| Build Command | `pip install -r requirements.txt && python scripts/download_models.py` |
| Start Command | `uvicorn main:app --app-dir Backend --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/api/health` |

Add these environment variables (exact names, case-sensitive):

- `SECRET_KEY` — a long random value, kept stable across deploys so sessions
  and password-reuse fingerprints stay valid.
- No handwriting API key is needed. The build command above fetches the
  bundled ONNX models into `resources/models/handwriting/` and
  `resources/models/language/` (plus both dictionary files) so photo uploads
  on **Identify & Correct Errors** and **Notes Converter → Handwritten Photo**
  work entirely on the server with no outbound calls at runtime. (Only set
  `HW_PROVIDERS` if you deliberately want a different execution provider.)

After saving the environment variables, Render redeploys automatically; wait
until the deploy is **Live**, then hard-refresh the page and upload a photo
again. Never commit `.env` or paste secrets into source files.

Notes for the free tier:
- Render restarts/rebuilds wipe the local filesystem, so accounts, Conversion
  History and saved PDFs created on Render are not permanent and are not shared
  with your laptop's `Backend/lexassist.db` / `Backend/data/`. Attach a Render
  persistent disk or use an external database/storage if you need them to
  persist.
- A service showing "This service has been suspended by its owner" (HTTP 503)
  must be resumed from the Render dashboard before the URL will open.

## Project structure
```
Backend/
  main.py              # app entrypoint: mounts API routers + serves Frontend/
  auth_backend.py      # /api/auth/* signup, login, logout, me, forgot-password, SQLite users table
  notes_backend.py     # /notes/*  syllabify, extract PDF/DOCX/TXT, local OCR, save/list PDFs, history
  reversals_backend.py # /reversals/* handwriting error detection + corrections (local OCR)
  handwriting_local.py # local ONNX OCR: preprocess, DBNet, fast CTC, TrOCR fallback, SQLite cache
  correction_model.py  # dataset-trained spelling/reversal correction model + space restoration
  grammar_model.py     # rule-based syntax/grammar engine + conservative neural-edit filter
  gec_model.py         # local T5-efficient-mini ONNX grammar-correction model
  semantic_model.py    # local MiniLM ONNX sentence embeddings, similarity guard, coherence
  language_checker.py  # end-to-end spelling -> grammar -> semantic orchestration
  writing_backend.py   # /writing/* stroke save/analyze/analytics (SQLite)
  lexassist.db         # SQLite database (auto-created, git-ignored)
  data/
    history.json       # Conversion History store (auto-created, git-ignored)
    pdfs/              # exported PDFs saved to history (auto-created, git-ignored)
Frontend/
  index.html           # home + Conversion History (latest 5 outputs)
  about.html
  notes_convertor.html # reading support UI
  reversed_letters.html # identify & correct errors UI (TXT report only)
  writing_practice.html # guided writing with Reveal / Ghost / Glow modes
  login.html · signup.html · forgot-password.html
  favicon.svg
  fonts/               # OpenDyslexic-Regular.ttf · OpenDyslexic-Bold.ttf
  script/
    auth.js            # login state, face-icon account menu + Logout
    notes_converter.js # single reading view, voice + highlight, WYSIWYG PDF export
    reversed_letters.js # error detection view, voice + highlight, TXT report
    writing_logic.js   # stroke path data + GSAP tracing engine (Ghost/Glow/Reveal)
```

## API
| Method | Route | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/notes/syllabify` | `{text}` → words + syllables |
| POST | `/notes/extract-document` | Upload `.pdf`/`.docx`/`.txt` → extracted text + syllables |
| POST | `/notes/trocr` | Upload handwriting photo → text (local ONNX OCR + language correction) |
| POST | `/notes/save-pdf` | Save exported reading-view PDF |
| POST | `/notes/record-conversion` · `/notes/history/attach-pdf` | Add output to Conversion History (max 5 per user) |
| GET | `/notes/history` | Latest 5 conversion outputs for the logged-in user |
| GET | `/notes/get-notes` · `/notes/pdf/{name}` | List / download saved PDFs |
| POST | `/api/auth/signup` | Register (name, username, email, `country_code`, 10-digit `contact`, DOB, gender, password) |
| POST | `/api/auth/login` | Login with username, email or mobile + password |
| POST | `/api/auth/logout` | Logout (clears session cookie) |
| GET | `/api/auth/me` | Current logged-in user (401 for guests) |
| POST | `/api/auth/forgot-password` | Reset password after verifying date of birth |
| POST | `/reversals/detect-errors` | Upload handwriting photo → original + corrected text + mistakes (spelling + grammar) |
| POST | `/writing/save-writing` | Save raw stroke points |
| POST | `/writing/analyze` | Stroke points → smoothness/hesitation/speed feedback |
| GET | `/writing/analytics` | Past analysis results |
| GET | `/writing/guide/{letter}` | Reference stroke guide for a letter |
