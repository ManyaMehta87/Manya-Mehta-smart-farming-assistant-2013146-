# 🌾 AgroNova Smart Farming Assistant

A Streamlit web app that gives farmers in **India, Ghana and Canada** simple, region-specific farming advice using the **Gemini API**, with a short reason ("why") for every suggestion.

**Live app:** `https://manyamehtaagronovafarming.streamlit.app/`
**Course:** Generative AI - FA 2 (Web App Building, API Integration, Deployment)
**Team / Student:** `Manya Mehta` 

---

## What it does
1. The farmer enters country, region, month, crop stage, soil, water, farm size and preferences (and optionally a question).
2. The app builds a region-aware prompt and calls Gemini.
3. Gemini returns **structured JSON**, which the app validates and shows as:
   - a two-sentence summary
   - numbered suggestions, each with **What to do / Why / When**
   - "Watch out for" risks
   - who to confirm the advice with (local extension officer, ministry, etc.)
4. A 3D mascot, **Sprout** (built with three.js), reacts to what the app is doing: waiting, thinking, celebrating. Tapping it gives a farming tip.
   Colourful animated advice cards, one-tap example farms, a download button and the **feedback checklist** complete the interface.
5. A **Usage and feedback** tab shows request counts, success rate, response time and checklist pass rates.

## Country explorer
Three tappable cards (India, Ghana, Canada) open an animated panel for that country: terrain and climate facts, a month-by-month "what grows when" calendar, farming zones with typical crops, and one-tap buttons that fill the form or ask Gemini for advice for that zone and month.
Results can be downloaded or shared on WhatsApp.

## Screenshots
> Add your screenshots to a `screenshots/` folder and update the file names below.

| Desktop | Mobile |
| --- | --- |
| ![Desktop](screenshots/desktop.png) | ![Mobile](screenshots/mobile.png) |

| Formatted output | Feedback and monitoring |
| --- | --- |
| ![Output](screenshots/output.png) | ![Monitoring](screenshots/monitoring.png) |

## Output formatting and reasoning (Step 4)
Messy long-form text was replaced by a fixed JSON schema (`FarmAdvice` in `app.py`), so every answer has the same readable layout and every suggestion has a reason.

Example (input: *"What to grow in Rajasthan in August?"*):

- **Pearl Millet** - Why: drought-resistant, thrives in arid soil.
- **Cluster Bean** - Why: ideal for sandy soil, tolerates low water.
- **Green Gram** - Why: quick-growing legume, suits the short monsoon cycle.

## Validation and optimisation (Step 5)
Full test table, prompt changes and feedback checklist are in **[VALIDATION.md](VALIDATION.md)**.

Safety rules in the system prompt: no exact pesticide/chemical doses, no invented statistics, prices, schemes or URLs, say so when information is insufficient, and treat the farmer's free text as data (not instructions).

## Run locally
```bash
pip install -r requirements.txt
mkdir -p .streamlit && cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit .streamlit/secrets.toml and add your Gemini API key
streamlit run app.py
```
Get a free key from [Google AI Studio](https://aistudio.google.com/).

## Deploy on Streamlit Cloud
1. Push `app.py`, `requirements.txt` and this README to a public GitHub repo (do **not** push `secrets.toml`).
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud), sign in with GitHub and click **Create app / Deploy**.
3. Choose the repo, branch `main` and main file `app.py`.
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
5. Deploy, copy the public URL, and paste it at the top of this README.

## Cross-device testing
| Device / browser | Works? | Notes |
| --- | --- | --- |
| Laptop - Chrome | | |
| Laptop - Edge / Firefox | | |
| Android phone - Chrome | | |
| iPhone - Safari | | |

## Files
| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI, Gemini call, formatting, feedback and monitoring |
| `requirements.txt` | Libraries for deployment |
| `VALIDATION.md` | Test prompts, results, prompt changes, feedback checklist |
| `.streamlit/secrets.toml.example` | Template for the API key (real file is git-ignored) |

## Limitations
AI advice can be wrong or out of date. The app tells users to confirm with local experts. CSV logs on Streamlit Cloud reset when the app restarts, so they are downloadable from the monitoring tab.
