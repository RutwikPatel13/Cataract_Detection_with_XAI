"""Shared look and feel: colour tokens, CSS overrides and small HTML fragments.

Base colours and the font live in .streamlit/config.toml. This module only
covers what the theme config can't express.
"""
import html

import streamlit as st

INK = "#10242A"
MUTED = "#56696E"
LINE = "#D3DDDC"
TEAL = "#0B6E69"
AMBER = "#A34E0B"
SURFACE = "#FFFFFF"

_CSS = f"""
<style>
:root {{
  --ink: {INK};
  --muted: {MUTED};
  --line: {LINE};
  --teal: {TEAL};
  --amber: {AMBER};
  --surface: {SURFACE};
}}

[data-testid="stMainBlockContainer"] {{
  max-width: 1180px;
  padding-top: 4.5rem;
  padding-bottom: 4rem;
}}

h1 {{ font-size: 2.35rem !important; font-weight: 700 !important; letter-spacing: -0.01em; line-height: 1.15 !important; }}
h2 {{ font-size: 1.5rem !important; font-weight: 700 !important; }}
h3 {{ font-size: 1.15rem !important; font-weight: 600 !important; }}

.lede {{ font-size: 1.15rem; color: var(--muted); max-width: 40rem; margin: 0 0 1.5rem; line-height: 1.5; }}

/* Long-form pages read at a comfortable measure. */
[class*="st-key-prose"] {{ max-width: 42rem; }}
[class*="st-key-prose"] p, [class*="st-key-prose"] li {{ line-height: 1.65; }}

[data-testid="stFileUploaderDropzone"] {{
  min-height: 11rem;
  border: 2px dashed var(--line);
  background: var(--surface);
  flex-direction: column;
  justify-content: center;
  align-items: center;
  gap: 0.75rem;
}}
[data-testid="stFileUploaderDropzone"] > * {{ margin: 0 !important; text-align: center; }}
[data-testid="stFileUploaderDropzoneInstructions"] {{ flex: 0 0 auto; height: auto; }}

/* Keep the sample grid four across on phones instead of stacking. */
.st-key-samples [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; }}
.st-key-samples [data-testid="stColumn"] {{ min-width: 0 !important; flex: 1 1 0 !important; width: auto !important; }}

/* The image viewport mimics a fundus camera display: pure black, so the
   black corners of a fundus photo disappear into it. */
.st-key-viewport {{
  background: #000;
  border-radius: 1rem;
  padding: 1.25rem;
}}
.st-key-viewport img {{
  max-height: 520px;
  object-fit: contain;
  margin: 0 auto;
}}

/* Sample thumbnails: the whole tile is the button. */
[class*="st-key-sample-"] {{
  position: relative;
  background: #000;
  border-radius: 0.75rem;
  padding: 0.4rem;
  gap: 0;
}}
[class*="st-key-sample-"] img {{ border-radius: 50%; }}
[class*="st-key-sample-"] [data-testid="stElementToolbar"] {{ display: none; }}
[class*="st-key-pick-"] {{
  position: absolute;
  inset: 0;
  z-index: 1;
}}
[class*="st-key-pick-"] .stButton,
[class*="st-key-pick-"] [data-testid="stTooltipHoverTarget"] {{ width: 100%; height: 100%; }}
[class*="st-key-sample-"] .stButton button {{
  width: 100%;
  height: 100%;
  background: transparent;
  border: 2px solid transparent;
  border-radius: 0.75rem;
  color: transparent;
}}
[class*="st-key-sample-"] .stButton button:hover {{ border-color: var(--teal); background: rgba(11, 110, 105, 0.12); }}
[class*="st-key-sample-"] .stButton button:focus-visible {{ border-color: var(--teal); outline: 3px solid rgba(11, 110, 105, 0.45); outline-offset: 2px; }}

/* On phones the verdict comes before the image. */
@media (max-width: 640px) {{
  .st-key-result [data-testid="stColumn"]:last-child {{ order: -1; }}
}}

/* Result panel */
.reading {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-top: 6px solid var(--tone);
  border-radius: 1rem;
  padding: 1.5rem 1.5rem 1.25rem;
}}
.reading--positive {{ --tone: var(--amber); }}
.reading--negative {{ --tone: var(--teal); }}
.reading h2 {{ color: var(--tone); margin: 0 0 1rem; padding: 0; font-size: 1.6rem !important; }}
.reading-figure {{ display: flex; align-items: baseline; gap: 0.6rem; margin: 0 0 0.9rem; }}
.reading-figure strong {{ font-size: 3.25rem; line-height: 1; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }}
.reading-figure span {{ color: var(--muted); font-size: 1rem; }}
.scale {{ position: relative; height: 0.7rem; border-radius: 1rem; background: #E3EBEA; overflow: visible; }}
.scale-fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 1rem; background: var(--tone); }}
.scale-threshold {{ position: absolute; top: -0.35rem; bottom: -0.35rem; width: 2px; background: var(--ink); }}
.scale-labels {{ display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); margin: 0.45rem 0 1.1rem; font-variant-numeric: tabular-nums; }}
.reading p.body {{ margin: 0 0 0.75rem; line-height: 1.55; }}
.reading p.note {{ margin: 0.25rem 0 0; font-size: 0.9rem; color: var(--muted); line-height: 1.5; }}
.reading p.uncertain {{ background: #FBF1E6; border-radius: 0.5rem; padding: 0.6rem 0.75rem; font-size: 0.95rem; }}

.legend {{ display: flex; align-items: center; gap: 0.6rem; font-size: 0.85rem; color: var(--muted); margin-top: 0.25rem; }}
.legend-ramp {{ flex: 1; max-width: 16rem; height: 0.6rem; border-radius: 1rem; }}

.fineprint {{ font-size: 0.85rem; color: var(--muted); max-width: 42rem; line-height: 1.5; }}
</style>
"""


def apply_theme():
    st.html(_CSS)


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
      <h2>{verdict}</h2>
      <p class="reading-figure"><strong>{pct:.0f}%</strong><span>cataract likelihood</span></p>
      <div class="scale" role="img"
           aria-label="Likelihood {pct:.0f} percent. Scores above {threshold * 100:.0f} percent are read as cataract.">
        <div class="scale-fill" style="width:{pct:.1f}%"></div>
        <div class="scale-threshold" style="left:{threshold * 100:.0f}%"></div>
      </div>
      <div class="scale-labels"><span>0%</span><span>Threshold {threshold * 100:.0f}%</span><span>100%</span></div>
      <p class="body">{body}</p>
      {uncertain}
      <p class="note">Raw model score {score:.4f}. This is a research demo, not a diagnosis.</p>
    </div>
    """)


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
