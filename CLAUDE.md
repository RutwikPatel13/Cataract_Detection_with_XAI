# CLAUDE.md

## Project

A Streamlit web app for cataract screening on fundus (retina) photographs. The user
uploads a photo or picks one of the bundled samples. A Keras VGG-19 classifier returns
a cataract likelihood (a sigmoid score; above 0.5 reads as cataract). Grad-CAM and
Grad-CAM++ heatmaps are shown next to the score. Other pages explain the project, the
model, explainability and the dataset. It's a research and teaching demo, not a
medical device, and the UI copy says so. Runs as a Docker container on the home
server (`macmini`, `~/stacks/cataract`); `.github/workflows/image.yml` builds
`ghcr.io/rutwikpatel13/cataract` on every push to main. The `Dockerfile` bakes in both
networks' weights, so the container never needs Google Drive.

## Stack

- Python (the local `venv/` is 3.13), Streamlit >= 1.50 (`st.navigation(position="top")`,
  `width="stretch"`, theme font URLs in config all need a recent version)
- TensorFlow/Keras (`tensorflow-cpu`) for the classifier. PyTorch + torchvision for the heatmaps.
- OpenCV (headless), Pillow, NumPy. `gdown` fetches the model from Google Drive.
- Package manager: pip with `requirements.txt`. No lockfile.

## Layout

```
.
├── .streamlit/config.toml     theme (colours, font), client and upload settings
├── multipage/                 the app; everything the app runs lives here
│   ├── 1_Home.py              entry point: page config, theme, st.navigation
│   ├── analysis.py            starts worker.py and talks to it, result cache, overlay
│   ├── worker.py              helper process: model loading, prediction, Grad-CAM/Grad-CAM++
│   ├── ui.py                  light/dark tokens, CSS overrides, HTML fragments
│   ├── logo.svg               brand mark for st.logo (follows the system colour scheme)
│   ├── views/                 one script per page (screening, about, model, explainability, dataset)
│   └── pages/                 model files only (see "Things that will bite you")
├── test_images/               the 8 sample fundus photos shown on the screening page
├── vgg19.jpg                  architecture figure used by views/model.py
├── requirements.txt
├── Dockerfile  .dockerignore  .github/workflows/image.yml
├── DEPLOYMENT_GUIDE.md        out of date, see below
├── gradcam.py utils.py models.py tf.py picklefile.py tempCodeRunnerFile.py
├── outputs/  Cataract.jpg  _96_*.jpg _97_*.jpg _99_*.jpg
│                              legacy files from the original version; not used by the app
└── venv/                      local virtualenv (git-ignored)
```

## Commands

```bash
setup:   python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
run:     streamlit run multipage/1_Home.py        # from the repo root
docker:  docker build -t cataract . && docker run --rm -p 8501:8501 cataract
```

`.dockerignore` is an allowlist: a new top-level file the app reads must be added there
and to the `COPY` lines in the `Dockerfile`.

There is no test suite, linter, formatter or type checker configured. To check a change,
run the app and go through the flow you touched: pick a sample, check the result card,
switch heatmap method and strength, open the compare panel. The first analysis
downloads the model (about 110 MB), so it's slow once.

---

## Conventions

- Each page is a plain script in `multipage/views/`, registered in `1_Home.py` with
  `st.Page`. A new page goes in `views/` and in that list. Nothing is auto-discovered.
- Views import the shared modules as top-level names (`import ui`, `import analysis`).
  Streamlit puts the entry script's directory on `sys.path`.
- Styling follows the suite's phi-ui system (Solvang stone-grey palette, Geist, hairline
  borders, 7-12px radii), as on drive.rutwik.dev. Base colours for light and dark live in
  `.streamlit/config.toml` (`[theme.light]`, `[theme.dark]`). `ui.py` only covers what the
  theme can't express: `apply_theme()` writes the `LIGHT` or `DARK` tokens as CSS
  variables (`var(--border)`, `var(--warn)`...) from `st.context.theme.type`. Use those
  variables, not new hex values. To style a block, give it `st.container(key="...")` and
  target `.st-key-<key>` in `ui._CSS`. Streamlit's own buttons have no test ids, so match
  them by attributes (`data-variant`, `aria-checked`) and check against the installed version.
- TensorFlow and PyTorch are only imported in `worker.py`, never in the app's own process.
  Loaded, they and the models hold over 1 GB. `analysis.py` starts the helper for the first
  photo, and it quits after `IDLE_SECONDS` (10 minutes) without a new one, which is what
  frees the memory.
- Per-image results are kept in `analysis._results`, keyed on a hash of the image bytes, so
  moving a slider doesn't re-run the networks.
- The live step list on the screening page comes from `worker.py` calling `begin("<step>")`.
  Labels and order are in `analysis.STEPS`; a new stage needs an entry there.
- State changes go through button/uploader callbacks (`on_click`, `on_change`) that write
  `st.session_state`. No `st.rerun()`.
- File paths come from `Path(__file__)`, not the working directory.
- UI copy is plain, British-spelt ("Analyse", "analysed") and careful about claims:
  results say "likelihood", heatmaps "show where the network looked", and each result
  carries "a research demo, not a diagnosis". Keep that tone in any new copy.

## Things that will bite you

- The heatmaps do not come from the classifier. The classifier is the Keras VGG-19 in
  `multipage/pages/cataract_vgg19_model.h5`. Grad-CAM runs on an ImageNet-trained
  torchvision VGG-16 (`features[29]`) as a stand-in. The screening page says this.
  Don't write copy or code that claims the heatmaps explain the classifier's decision.
- `multipage/pages/` is named for the old Streamlit pages layout but now only holds
  model files. `MODEL_PATH` points there, and `*.h5` is git-ignored, so the model
  downloads from Google Drive (`MODEL_DRIVE_ID` in `worker.py`) on first use.
  `st.navigation` ignores this folder, so a `.py` file here will not become a page.
- `predict()` resizes with nearest-neighbour and uses `vgg19.preprocess_input` to match
  how the model was trained (`keras load_img`). Changing the resize or normalisation
  silently changes scores.
- One helper serves every session, one photo at a time, under `analysis._lock`. The Grad-CAM
  objects keep gradients on themselves, so don't run two photos at once in it.
- Replies from `worker.py` are pickled on its stdout. `main()` points normal prints at stderr
  so they can't corrupt them.
- The sample grid shows every image in `test_images/` in sorted order, four per row.
  Adding or renaming files there changes the grid and the "Sample N" labels.
- `THRESHOLD = 0.5` lives in `analysis.py` and feeds both the verdict and the scale on
  the result card. Change it there only.
- The About page lists real contributor names under Credits.
- `DEPLOYMENT_GUIDE.md` and the README's Setup section predate the redesign (hard-coded
  local paths, manual `.h5` download, Heroku). Trust this file and the code over them.
- `brag-output/` is git-ignored local output from making the launch video.

---

## How I want you to work

- Ask before adding a dependency. `requirements.txt` already pulls in both TensorFlow
  and PyTorch, and each new package slows the Streamlit Cloud build.
- Make the smallest change that solves the problem. Don't refactor adjacent code you
  weren't asked about, and leave the legacy root scripts alone unless asked.
- If you're guessing about a Streamlit API, check the installed version under
  `venv/lib/python3.13/site-packages/streamlit` or an existing usage. Don't invent
  parameters. The API has changed a lot between versions.
- If a task needs more than about three files changed, outline the plan first and wait.
- Don't add comments that restate the code. Comment the why, not the what.
- Don't add defensive try/except around things that can't fail. The existing handlers
  in `views/screening.py` (unreadable image, failed analysis) are the pattern for real failures.

## Don't

- Don't commit, push, or open PRs unless I ask.
- Don't commit the model files (`*.h5`, `*.pkl`) or anything in `venv/`.
- Don't modify `.streamlit/secrets.toml` (git-ignored) without asking.
- Don't present outputs as a diagnosis, or drop the "not a medical device" wording.
