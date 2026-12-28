# Intraspection · Visual identity and verification

| Original | Redesign |
|---|---|
| [![Original home](before-home.png)](before-home.png) | [![New home](landing-desktop.png)](landing-desktop.png) |

## Design direction

Anxiety prediction is the main workflow. The homepage compares the five regressors using saved test metrics. Each model link opens prediction with that model selected. Disparity and profiling sit in a separate Assessments menu. Each of 560 elliptical sections is projected from a twisted ring onto Canvas 2D. Transparent ink accumulates where the contours overlap. The artwork is conceptual and encodes no measurements.

An orthographic view tilts with the pointer and with natural scrolling. Slow changes of twist and elevation run at up to about 20 updates per second. The loop stops offscreen and in hidden tabs. Reduced motion starts paused. A smaller mobile canvas sits below the introduction. The image fallback works without Canvas or JavaScript. Prediction and both assessments require JavaScript.

- [Transparent sculpture, 2520 × 2160](reflection.png) and [web fallback](../../static/reflection.webp)
- [Rosette mark](mark.svg), [prediction wave](predict.svg), [paired disparity contours](disparity.svg) and [temperament study](profiling.svg)
- [Color swatches](palette.svg) and [editable workflow diagram](workflow.svg)
- The wordmark uses Newsreader 500 at 30 px alongside the 42 px rosette. Display sizes range from 52 to 105 px with a clay italic second line. Section headings use Newsreader at 36–52 px. Body copy uses DM Sans 16 px with 1.55 line height. Labels use 12–15 px medium or bold. [Local font files and licenses](../../static/fonts/)
- Paper #FAF8F3, ink #282421 and clay #A7482C anchor the light palette. Blush #F6E5DB, sage #E4EEE9 and sand #F4ECD9 distinguish exercises. Dark mode pairs #211F20 with #FCF7EE and #FFA58B. Color is supplementary to numeric and text labels.

## Screenshot manifest

These are local Chromium captures. Baselines show the original ea08ba9 templates and assets at 1440 × 960 after entrance animations settled, with outbound font requests blocked. The redesign uses local fonts. Desktop captures use 1440 × 960 and mobile captures use 390 × 844, both at 2× pixel density. New captures show full pages unless marked viewport. The hero is paused at its initial reduced-motion frame.

| State | Original viewport | Desktop | Mobile |
|---|---|---|---|
| Home viewport | [Before](before-home.png) | [After](landing-desktop.png) | [After](landing-mobile.png) |
| Home, full page | | [Light](home-desktop.png) · [Dark](dark-desktop.png) | [Light](home-mobile.png) |
| Choose model | [Before](before-predict.png) | [After](predict-desktop.png) | [After](predict-mobile.png) |
| Daily habits | | [Step 3](predict-step-desktop.png) | [Step 3](predict-step-mobile.png) |
| Random Forest estimate | | [Result](predict-results-desktop.png) | [Result](predict-results-mobile.png) |
| Current ratings | [Before](before-disparity.png) | [After](disparity-desktop.png) | [After](disparity-mobile.png) |
| Final current ratings | | [Step 3](disparity-step-desktop.png) | [Step 3](disparity-step-mobile.png) |
| Signed differences | | [Result](disparity-results-desktop.png) | [Result](disparity-results-mobile.png) |
| Profile introduction and ratings | [Before](before-profiling.png) | [After](profiling-desktop.png) | [After](profiling-mobile.png) |
| Trait sets 5 and 6 | | [Step 3](profiling-step-desktop.png) | [Step 3](profiling-step-mobile.png) |
| Profile and balance | | [Result](profiling-results-desktop.png) | [Result](profiling-results-mobile.png) |

All result images show real server calculations on synthetic inputs. Prediction uses the form defaults, including Student encoded as 11. Disparity uses 4 for all current ratings and 5 for desired ratings except Intelligence at 7. The profile increases the first slider on each step from 5 to 6. No user records or individual dataset rows appear.

## Functional inventory and changes

| Path | Original function retained | Changes |
|---|---|---|
| / | Access to all three tools and project information | New identity, responsive navigation, theme switch, interactive sculpture and methodology disclosures |
| /predict | Five model choices, statistics, 18 inputs and POST /api/predict | Five steps, native radios, metric definitions, corrected occupation mapping, score range explanation and retry |
| /disparity | Two phases, 14 paired ratings on 1–7, POST /api/disparity, averages, priorities and recommendations | Three steps per phase, prior-rating hints, average bars, signed table and cancellation caveat |
| /profiling | 20 sets of three ratings on 1–9, Google trait lookups, POST /api/profiling, balance, interpretation, strengths, growth areas and advice | Two sets per step, labeled controls, share bars, explicit tie handling and historical context |

Shared Jinja layouts live in base.html and assessment.html. The four route templates supply the content. style.css defines layout and motion. site.js handles navigation and theme, form.js projects the sculpture and predict.js handles prediction and both assessments. The original app had no accounts, database, downloads or external inference providers. Flask routes, response contracts, training code, data and trained binaries are unchanged. The old occupation menu sent Student as 0, which the training encoder reserves for Artist. Corrected values can change estimates.

## Verification

- Local Chromium completed each exercise twice per device, including back, review, resubmission and reset. It checked invalid age handling, a simulated 503 and successful retry, menu Escape, theme changes, play/pause, no-Canvas fallback and the occupation ordering against the CSV. No uncaught page exceptions were recorded.
- All five models returned predictions for the same synthetic form. Random Forest and Gradient Boosting returned 2.87, XGBoost 2.80, SVR 2.66 and Neural Network 2.67. These are smoke checks of the shipped models. They do not establish predictive accuracy or clinical validity.
- The disparity example yielded 1.14 with 14 table rows. Profile totals included 110 points for the first group. The app retains the server’s ordering for ties and explains shared scores.
- Axe found no violations in the 23 captured redesigned states. Keyboard tests covered sliders and Escape. All four routes passed horizontal overflow checks at 320, 375, 390, 768, 821, 1024, 1280 and 1440 CSS pixels. Desktop and mobile layouts and results were visually reviewed. No physical-device, screen-reader or other browser engine testing was performed.
- Python compilation, pip check, Ruff on tests, Node syntax checks, Prettier checks and git diff --check passed. There was no existing build, lint, type-check or test configuration. The frontend ships directly from Flask.

### Historical local measurements

These measurements predate the machine learning homepage and navigation update.

Median navigation load event in milliseconds over five repeat loads after a warmup, using the same local threaded server, Chromium desktop viewport, normal motion, Playwright routing with cache disabled and outbound HTTPS blocked. Heights are initial document heights in CSS pixels. The redesigned forms show one step at a time. These measurements exclude hosting cold start and are sensitive to local disk and process scheduling.

| Page | Original ms | New ms | Original height | New height |
|---|---:|---:|---:|---:|
| Home | 188 | 215 | 1954 | 1878 |
| Prediction | 416 | 101 | 2449 | 1206 |
| Disparity | 311 | 124 | 5598 | 1202 |
| Profiling | 428 | 148 | 15602 | 1423 |

The landing page added 27 ms in this sample, including self-hosted fonts and procedural drawing. The static fallback only loads if needed. The three form pages loaded faster in this run. No production performance claim follows from these timings.

### Reproduction and release

Use Python 3.12 in a project venv. Follow the [setup instructions](../../README.md) and install Playwright in that same environment. Set CHROMIUM to a local Chromium executable or use a matching Playwright browser. Install axe-core with `npm install --prefix venv axe-core` for accessibility scans. Run `python tests/browser.py` from the root with the venv active. It binds loopback port 5127 and refreshes the new screenshots, transparent render and fallback. The original baseline images remain unchanged.

The original Procfile still launches `gunicorn app:app`. No npm packages are needed at runtime. Requirements pin scikit-learn 1.7.2 and XGBoost 3.0.5 to the serialized models. The latter removed a cross-version model warning. Scikit-learn still warns about unnamed prediction arrays because the original API passes ordered lists. Model calls succeeded. The live site was inaccessible through the web inspection tool. Linux Gunicorn startup, hosting dependencies, memory limits and public HTTPS behavior remain staging checks. No deployment was made.
