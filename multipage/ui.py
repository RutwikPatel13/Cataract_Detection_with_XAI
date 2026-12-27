"""Shared look and feel: colour tokens, CSS overrides and small HTML fragments.

Base colours and the font live in .streamlit/config.toml. This module only
covers what the theme config can't express.
"""
import html
import time

import streamlit as st

# Solvang stone-grey palette with phi-ui geometry, as in the suite apps
# (drive.rutwik.dev). The theme's base colours in config.toml use the same values.
LIGHT = {
    "surface": "#ffffff", "surface-2": "#f5f4f1", "side": "#f7f6f3",
    "border": "#ebe8e2", "border-strong": "#dcd8d0",
    "text": "#1a1917", "muted": "#5f5950", "faint": "#767068",
    "accent": "#1a1917", "accent-contrast": "#ffffff",
    "ok": "#11704f", "ok-soft": "#e7f4ee", "warn": "#8f5d09", "warn-soft": "#f8f0e1",
    "ember": "#ee7e24", "shadow": "rgba(26, 25, 23, 0.06)", "shadow-lg": "rgba(26, 25, 23, 0.12)",
    "focus-soft": "rgba(26, 25, 23, 0.14)", "hover": "rgba(26, 25, 23, 0.04)",
}
DARK = {
    "surface": "#1c1b19", "surface-2": "#252320", "side": "#191816",
    "border": "#2e2c28", "border-strong": "#3b3833",
    "text": "#eceae5", "muted": "#aaa49a", "faint": "#8c867c",
    "accent": "#eceae5", "accent-contrast": "#161513",
    "ok": "#6fcfa5", "ok-soft": "rgba(17, 112, 79, 0.22)", "warn": "#e3ae5b", "warn-soft": "rgba(143, 93, 9, 0.25)",
    "ember": "#ee7e24", "shadow": "rgba(0, 0, 0, 0.30)", "shadow-lg": "rgba(0, 0, 0, 0.50)",
    "focus-soft": "rgba(236, 234, 229, 0.18)", "hover": "rgba(236, 234, 229, 0.045)",
}

_CSS = """
<style>
[data-testid="stMainBlockContainer"] {
  max-width: 1120px;
  padding-top: 4.25rem;
  padding-bottom: 4rem;
}

h1 { font-size: 2rem !important; font-weight: 600 !important; letter-spacing: -0.025em; line-height: 1.15 !important; }
h2 { font-size: 1.35rem !important; font-weight: 600 !important; letter-spacing: -0.015em; }
h3 { font-size: 0.8rem !important; font-weight: 500 !important; letter-spacing: 0.06em; text-transform: uppercase;
     color: var(--faint); font-family: "Geist Mono", ui-monospace, monospace !important; padding-bottom: 0.4rem !important; }
[class*="st-key-prose"] h3 { font-size: 1.05rem !important; letter-spacing: -0.01em; text-transform: none;
     color: var(--text); font-family: inherit !important; font-weight: 600 !important; padding-top: 1.25rem !important; }

.lede { font-size: 1.08rem; color: var(--muted); max-width: 40rem; margin: 0 0 1.75rem; line-height: 1.55; }
.fineprint { font-size: 0.82rem; color: var(--faint); max-width: 42rem; line-height: 1.55; margin-top: 1.5rem; }
[data-testid="stCaptionContainer"] { color: var(--faint); }

/* Long-form pages read at a comfortable measure. */
[class*="st-key-prose"] { max-width: 42rem; }
[class*="st-key-prose"] p, [class*="st-key-prose"] li { line-height: 1.7; color: var(--text); }
[class*="st-key-prose"] p.lede { color: var(--muted); line-height: 1.55; margin-bottom: 0.75rem; }

/* Figures sit on a white card so light diagrams stay legible in dark mode. */
.st-key-figure { max-width: 46rem; background: #ffffff; border: 1px solid var(--border); border-radius: 12px; padding: 1rem 1.25rem 0.5rem; }
.st-key-figure [data-testid="stCaptionContainer"] { color: #767068; }

/* Top bar: hairline under it, like the suite apps. */
header[data-testid="stHeader"] { border-bottom: 1px solid var(--border); background: var(--surface); }

/* phi buttons: inset hairline plus a soft shadow; primary is solid ink. */
[data-testid^="stBaseButton-secondary"], [data-testid="stPageLink-NavLink"] {
  border: 0 !important;
  border-radius: 7px !important;
  background: var(--surface) !important;
  box-shadow: inset 0 0 0 1px var(--border-strong), 0 1px 2px var(--shadow);
  font-weight: 500;
  transition: background-color 0.12s;
}
[data-testid^="stBaseButton-secondary"]:hover, [data-testid="stPageLink-NavLink"]:hover { background: var(--surface-2) !important; color: var(--text) !important; }
[data-testid="stPageLink-NavLink"] { display: inline-flex; padding: 0.35rem 0.85rem; margin-top: 1.25rem; }
[data-testid="stBaseButton-primary"] { border-radius: 7px !important; font-weight: 500; box-shadow: 0 1px 2px var(--shadow); }
button:focus-visible { box-shadow: 0 0 0 1px var(--text), 0 0 0 3px var(--focus-soft) !important; }

/* phi segmented control: tinted track, the active item lifts out of it. */
[data-testid="stButtonGroup"] > div { background: var(--surface-2); border-radius: 8px; padding: 3px; gap: 2px; width: fit-content; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
  border: 0 !important; border-radius: 6px !important; background: transparent !important;
  min-height: 1.85rem; padding: 0 0.8rem; color: var(--muted) !important; font-weight: 500;
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover { color: var(--text) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] {
  background: var(--surface) !important; color: var(--text) !important;
  box-shadow: 0 0 0 1px var(--border), 0 1px 2px var(--shadow-lg);
}

[data-testid="stFileUploaderDropzone"] {
  min-height: 11rem;
  border: 1px dashed var(--border-strong);
  border-radius: 10px;
  background: var(--surface-2);
  flex-direction: column;
  justify-content: center;
  align-items: center;
  gap: 0.75rem;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--faint); }
[data-testid="stFileUploaderDropzone"] > * { margin: 0 !important; text-align: center; }
[data-testid="stFileUploaderDropzoneInstructions"] { flex: 0 0 auto; height: auto; }

[data-testid="stExpander"] details { border: 1px solid var(--border); border-radius: 10px; background: var(--surface); }
[data-testid="stExpander"] summary { font-weight: 500; }
[data-testid="stExpander"] summary:hover { background: var(--hover); }
hr { border-color: var(--border) !important; }
[data-testid="stImage"] img { border-radius: 8px; }

/* Keep the sample grid four across on phones instead of stacking. */
.st-key-samples [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; }
.st-key-samples [data-testid="stColumn"] { min-width: 0 !important; flex: 1 1 0 !important; width: auto !important; }

/* The image viewport mimics a fundus camera display: pure black, so the
   black corners of a fundus photo disappear into it. */
.st-key-viewport {
  background: #000;
  border-radius: 12px;
  padding: 1.25rem;
  box-shadow: 0 0 0 1px var(--border), 0 1px 2px var(--shadow);
}
.st-key-viewport img { max-height: 520px; object-fit: contain; margin: 0 auto; border-radius: 0; }

/* Sample thumbnails are phi cards; the whole tile is the button. */
[class*="st-key-sample-"] {
  position: relative;
  background: #000;
  border-radius: 10px;
  padding: 0.4rem;
  gap: 0;
  box-shadow: 0 0 0 1px var(--border);
  transition: box-shadow 0.12s, transform 0.12s;
}
[class*="st-key-sample-"]:hover { box-shadow: 0 0 0 1px var(--border-strong), 0 4px 12px var(--shadow-lg); transform: translateY(-1px); }
[class*="st-key-sample-"] img { border-radius: 50%; }
[class*="st-key-sample-"] [data-testid="stElementToolbar"] { display: none; }
[class*="st-key-pick-"] { position: absolute; inset: 0; z-index: 1; }
[class*="st-key-pick-"] .stButton,
[class*="st-key-pick-"] [data-testid="stTooltipHoverTarget"] { width: 100%; height: 100%; }
[class*="st-key-sample-"] .stButton button {
  width: 100%;
  height: 100%;
  background: transparent !important;
  box-shadow: none;
  border: 2px solid transparent !important;
  border-radius: 10px !important;
  color: transparent !important;
}
[class*="st-key-sample-"] .stButton button:hover { border-color: var(--ember) !important; }
[class*="st-key-sample-"] .stButton button:focus-visible { border-color: var(--ember) !important; box-shadow: 0 0 0 3px var(--focus-soft) !important; }

/* On phones the verdict comes before the image. */
@media (max-width: 640px) {
  .st-key-result [data-testid="stColumn"]:last-child { order: -1; }
  h1 { font-size: 1.65rem !important; }
}

/* Result panel: a phi card with a tone-coloured badge. */
.reading {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.25rem 1.35rem 1.15rem;
  box-shadow: 0 1px 2px var(--shadow);
}
.reading--positive { --tone: var(--warn); --tone-soft: var(--warn-soft); }
.reading--negative { --tone: var(--ok); --tone-soft: var(--ok-soft); }
.reading h2.badge {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.2rem 0.65rem 0.2rem 0.55rem; border-radius: 99px;
  background: var(--tone-soft); color: var(--tone);
  font-size: 0.85rem !important; font-weight: 600 !important; letter-spacing: 0; line-height: 1.4 !important; margin: 0 0 1rem;
}
.reading h2.badge::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--tone); }
.reading-figure { display: flex; align-items: baseline; gap: 0.6rem; margin: 0 0 1rem; }
.reading-figure strong { font-size: 3.1rem; line-height: 1; font-weight: 600; letter-spacing: -0.035em; color: var(--text); font-variant-numeric: tabular-nums; }
.reading-figure span { color: var(--muted); font-size: 0.95rem; }
.scale { position: relative; height: 6px; border-radius: 99px; background: var(--surface-2); box-shadow: inset 0 0 0 1px var(--border); }
.scale-fill { position: absolute; inset: 0 auto 0 0; border-radius: 99px; background: var(--tone); }
.scale-threshold { position: absolute; top: -5px; bottom: -5px; width: 2px; border-radius: 1px; background: var(--text); }
.scale-labels { display: flex; justify-content: space-between; font: 500 0.72rem/1 "Geist Mono", ui-monospace, monospace;
                color: var(--faint); margin: 0.6rem 0 1.15rem; font-variant-numeric: tabular-nums; }
.reading p.body { margin: 0 0 0.85rem; line-height: 1.55; color: var(--text); }
.reading p.note { margin: 0; padding-top: 0.85rem; border-top: 1px solid var(--border); font-size: 0.85rem; color: var(--faint); line-height: 1.5; }
.reading p.note code { font-family: "Geist Mono", ui-monospace, monospace; font-size: 0.8rem; background: none; padding: 0; color: var(--muted); }
.reading p.uncertain { background: var(--warn-soft); color: var(--text); border-radius: 8px; padding: 0.6rem 0.75rem; font-size: 0.92rem; }

/* Live list of analysis stages: done with their times, running, still to come. */
.steps { max-width: 34rem; background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
         padding: 1.25rem 1.35rem 1.15rem; box-shadow: 0 1px 2px var(--shadow); }
.steps p { margin: 0; }
.steps p.steps-title { font-size: 1.05rem; font-weight: 600; letter-spacing: -0.01em; color: var(--text); margin-bottom: 0.85rem; }
.steps ol { list-style: none; margin: 0; padding: 0; }
.steps li { display: flex; align-items: center; gap: 0.7rem; margin: 0; padding: 0.4rem 0; font-size: 0.95rem; line-height: 1.4; color: var(--faint); }
.steps li.is-done { color: var(--muted); }
.steps li.is-running { color: var(--text); font-weight: 500; }
.steps-mark { flex: none; width: 16px; height: 16px; border-radius: 50%; box-shadow: inset 0 0 0 1.5px var(--border-strong); }
.is-done .steps-mark { display: grid; place-items: center; box-shadow: none; background: var(--ok-soft); }
.is-done .steps-mark::before { content: ""; width: 4px; height: 7px; margin-top: -2px; border: solid var(--ok); border-width: 0 1.5px 1.5px 0; transform: rotate(45deg); }
.is-running .steps-mark { box-shadow: none; border: 2px solid var(--border-strong); border-top-color: var(--ember); animation: steps-spin 0.8s linear infinite; }
.steps-time { margin-left: auto; font: 500 0.78rem/1 "Geist Mono", ui-monospace, monospace; color: var(--faint); font-variant-numeric: tabular-nums; }
.steps p.steps-note { margin-top: 0.85rem; padding-top: 0.85rem; border-top: 1px solid var(--border); font-size: 0.85rem; color: var(--faint); line-height: 1.5; }
@keyframes steps-spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .is-running .steps-mark { animation: none; } }

.legend { display: flex; align-items: center; gap: 0.6rem; font-size: 0.8rem; color: var(--faint); margin-top: 0.25rem; }
.legend-ramp { flex: 1; max-width: 16rem; height: 6px; border-radius: 99px; }
</style>
"""


def apply_theme():
    tokens = DARK if st.context.theme.type == "dark" else LIGHT
    variables = "".join(f"--{name}: {value};" for name, value in tokens.items())
    st.html(f"<style>:root {{ {variables} }}</style>{_CSS}")


def lede(text):
    st.html(f'<p class="lede">{html.escape(text)}</p>')


def reading_card(score, threshold=0.5):
    """The prediction panel: verdict, likelihood figure and threshold scale."""
    positive = score > threshold
    pct = score * 100
    if positive:
        tone, verdict = "positive", "Signs of cataract"
        body = ("The model found patterns it associates with a clouded lens. "
                "Show this photo to an eye-care professional for an examination.")
    else:
        tone, verdict = "negative", "No signs of cataract"
        body = ("The model didn't find patterns it associates with a clouded lens. "
                "This doesn't rule out other eye conditions.")

    uncertain = ""
    if abs(score - threshold) < 0.15:
        uncertain = ('<p class="body uncertain">This score is close to the decision '
                     'threshold, so treat the result as uncertain.</p>')

    st.html(f"""
    <div class="reading reading--{tone}">
      <h2 class="badge">{verdict}</h2>
      <p class="reading-figure"><strong>{pct:.0f}%</strong><span>cataract likelihood</span></p>
      <div class="scale" role="img"
           aria-label="Likelihood {pct:.0f} percent. Scores above {threshold * 100:.0f} percent are read as cataract.">
        <div class="scale-fill" style="width:{pct:.1f}%"></div>
        <div class="scale-threshold" style="left:{threshold * 100:.0f}%"></div>
      </div>
      <div class="scale-labels"><span>0%</span><span>Threshold {threshold * 100:.0f}%</span><span>100%</span></div>
      <p class="body">{body}</p>
      {uncertain}
      <p class="note">Raw model score <code>{score:.4f}</code>. This is a research demo, not a diagnosis.</p>
    </div>
    """)


class StepList:
    """What an analysis is doing right now, redrawn in place as each stage begins."""

    def __init__(self, labels):
        self._labels = labels
        self._slot = st.empty()
        self._current = None
        self._since = None
        self._took = {}

    def update(self, steps, current):
        now = time.monotonic()
        if self._current is not None:
            self._took[self._current] = now - self._since
        self._current, self._since = current, now

        rows = ""
        for step in steps:
            label = html.escape(self._labels[step])
            if step == current:
                rows += f'<li class="is-running" aria-current="step"><span class="steps-mark"></span>{label}</li>'
            elif step in self._took:
                rows += (f'<li class="is-done"><span class="steps-mark"></span>{label}'
                         f'<span class="steps-time">{self._took[step]:.1f} s</span></li>')
            else:
                rows += f'<li><span class="steps-mark"></span>{label}</li>'

        note = ""
        if "start" in steps:
            note = ('<p class="steps-note">The models are only kept loaded while people are using them, '
                    'so this analysis takes longer. The next one will be quicker.</p>')
        self._slot.html(f"""
        <div class="steps" role="status">
          <p class="steps-title">Analysing the photo</p>
          <ol>{rows}</ol>
          {note}
        </div>
        """)

    def clear(self):
        self._slot.empty()


def legend(stops):
    """Colour ramp for the heatmap, built from the same colormap as the overlay."""
    gradient = ", ".join(stops)
    st.html(f"""
    <div class="legend" aria-hidden="true">
      <span>Less attention</span>
      <span class="legend-ramp" style="background: linear-gradient(90deg, {gradient});"></span>
      <span>More</span>
    </div>
    """)
