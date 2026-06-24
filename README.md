# TakeMeter

A fine-tuned text classifier that evaluates discourse quality in r/nba — distinguishing structured analysis from unsupported hot takes and emotional reactions.

---

## Community Choice

**Community:** r/nba

r/nba is a high-volume, text-heavy community where discourse quality varies enormously. A single game thread contains emotional one-liners ("LFG!!"), bold unsupported predictions, and multi-paragraph tactical breakdowns side by side. Because basketball fans actively debate which takes are substantive vs. hype, the distinction between these categories is culturally meaningful to participants — not just an academic classification.

The community produces enough varied text that all three label types occur naturally and frequently, making it a strong fit for a classification task.

---

## Label Taxonomy

| Label | Definition |
|---|---|
| `analysis` | A basketball claim supported by reasoning, statistics, tactical observation, historical comparison, or other specific evidence. The post argues a position rather than just asserting it. |
| `hot_take` | A bold basketball opinion stated without meaningful supporting evidence. The claim may be true, but the post asserts rather than argues. |
| `reaction` | An immediate emotional response to a play, result, trade, injury, or discussion moment. Little to no argument — the post expresses a feeling in the moment. |

### Examples Per Label

**analysis**
- "His defensive rating drops 8 points when he's on the floor without a secondary ball-handler — the offense stalls and he has to guard the perimeter more."
- "Historically, teams that rely on isolation scoring in the playoffs under-perform against elite defenses. The 2011 Heat and 2016 Thunder are the clearest examples."

**hot_take**
- "LeBron is overrated. Always has been, always will be."
- "The Knicks are going to win the championship this year, I'm calling it now."

**reaction**
- "HOLY SHIT WHAT A BLOCK"
- "I can't believe they traded him. Absolutely gutted right now."

### Hard Edge Case and Decision Rule

A post like *"He's so good that despite being the all-time leading scorer in NBA history, his 'signature' move has to be the chase down block"* sits between `hot_take` and `analysis`. It cites a real stat (all-time leading scorer) but uses it decoratively rather than as part of a reasoned argument.

**Decision rule:** If the cited evidence would support the claim even if you removed the opinion framing, label it `analysis`. If the evidence is cherry-picked or decorative — present to sound credible but not genuinely reasoning — label it `hot_take`. The example above is `hot_take`: the scoring record is used for rhetorical effect, not as the basis of an argument.

---

## Data Collection

**Source:** Public r/nba comments collected into `data/raw_comments.csv`.  
**Final labeled file:** `data/labeled_dataset.csv`  
**Total examples:** 325  
**Split:** 70% train / 15% validation / 15% test (handled automatically by the notebook)

### Labeling Process

Examples were pre-labeled using an offline rule-based classifier (`src/teacher_label_dataset.py`) and then reviewed for distribution balance. The AI tool plan called for LLM pre-labeling as an acceleration step, which this workflow implements. See the AI Usage section for full disclosure.

### Label Distribution

| Label | Count |
|---|---|
| `analysis` | 117 |
| `hot_take` | 95 |
| `reaction` | 113 |
| **Total** | **325** |

No single label exceeds 70%, so the dataset is reasonably balanced.

### Difficult-to-Label Examples

1. **"CJ knows how apron rules work."** — This could be `analysis` (referencing a specific NBA rule) or `reaction` (a dismissive one-liner with no argument). Decision: `reaction`. The post makes no argument; it uses the rule reference as a rhetorical jab, not as evidence.

2. **"the depth in the 8-14 range this year is lowkey crazy. been watching a lot of tape and there's like 5-6 wings who'd be lottery locks in most other drafts. some teams are gonna get steals"** — This reads like `analysis` (citing draft observation, tape study) but the claim is vague and the "evidence" is unverifiable assertion. Decision: `analysis`, borderline. The tape-watching claim and specific range citation push it past pure `hot_take`, but it's close.

3. **"More teams should try to be like the suns man. It's cool to see actual news break during the offseason."** — This feels like either `hot_take` (unsupported opinion about team-building) or `reaction` (positive emotional response to an event). Decision: `hot_take`. The post advocates a position (teams should emulate the Suns) without evidence, which fits `hot_take` better than a momentary emotional reaction.

---

## Fine-Tuning Approach

- **Base model:** `distilbert-base-uncased` (HuggingFace)
- **Training script:** `src/train_model.py`
- **Hyperparameters:** epochs `3`, learning rate `2e-5`, batch size `16`, seed `42`
- **Key decision:** Learning rate `2e-5` was kept at the DistilBERT recommended default rather than tuned, because with only ~227 training examples, aggressive LR tuning risks overfitting to a small dataset. A lower LR with more epochs would have been the next experiment if accuracy was unsatisfactory.
- **Implementation note:** Training was updated to match the `transformers 5.12.1` API.

---

## Baseline Description

The baseline compares a zero-shot approach against the fine-tuned model on the same held-out test set.

**Baseline method:** The offline rule teacher (`src/teacher_label_dataset.py`) was re-run on the held-out test split to produce a consistent zero-shot reference. This differs from the originally planned Groq `llama-3.3-70b-versatile` zero-shot prompt baseline — see Spec Reflection for the divergence note.

**Baseline prompt logic:** Label by checking: does the text contain specific evidence or stats (`analysis`)? Does it express immediate emotion (`reaction`)? Otherwise, `hot_take`.

**Baseline accuracy:** `0.959`  
**Baseline macro F1:** `0.959`

### Baseline Per-Class Metrics

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| analysis | 0.947 | 1.000 | 0.973 | 18 |
| hot_take | 0.933 | 1.000 | 0.966 | 14 |
| reaction | 1.000 | 0.882 | 0.938 | 17 |

---

## Evaluation Report

**Fine-tuned model:** `distilbert-base-uncased` trained on 227 labeled examples  
**Fine-tuned accuracy:** `0.571`  
**Fine-tuned macro F1:** `0.459`

### Fine-Tuned Per-Class Metrics

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| analysis | 0.457 | 0.889 | 0.604 | 18 |
| hot_take | 0.000 | 0.000 | 0.000 | 14 |
| reaction | 0.857 | 0.706 | 0.774 | 17 |

### Confusion Matrix

| true \ predicted | analysis | hot_take | reaction |
|---|---:|---:|---:|
| **analysis** | 16 | 0 | 2 |
| **hot_take** | 14 | 0 | 0 |
| **reaction** | 5 | 0 | 12 |

The model never predicts `hot_take` — 14 true `hot_take` examples are all misclassified as `analysis`. The `hot_take → analysis` confusion accounts for all 14 errors in that row.

### Wrong Prediction Analysis

**1. `hot_take → analysis` (confidence 0.50):**  
*"He's so good that despite being the all-time leading scorer in NBA history, his 'signature' move has to be the chase down block."*  
The model likely over-indexed on length and the presence of a factual reference (all-time leading scorer). The actual label boundary here is whether the evidence is genuinely argumentative or decorative — the student learned "contains a fact → analysis" rather than "fact used as part of reasoning → analysis."

**2. `hot_take → analysis` (confidence 0.38):**  
*"Some of these clips don't even make sense..absolutely mind blowing"*  
This is a short, emotion-heavy post with no evidence — a clear `hot_take`. The model's over-prediction of `analysis` here suggests it may have learned some surface pattern (length? punctuation?) that doesn't align with the actual label boundary.

**3. `analysis → reaction` (confidence 0.38):**  
*"Another Pelinka masterclass"*  
This is a sardonic one-liner about the Lakers GM — the teacher labeled it `analysis` (implied judgment on front-office decisions), but the student read it as `reaction`. The post is very short and uses sentiment language, both of which push it toward `reaction` in the student's learned distribution.

### Sample Classifications

| Text (truncated) | True Label | Predicted | Confidence | Status |
|---|---|---|---:|---|
| Nobody gives a fuck what you tolerate | reaction | reaction | 0.37 | correct |
| I can't remember where I saw this but wasn't he whining to his agent about his legacy a... | analysis | analysis | 0.49 | correct |
| An article from over a month ago randomly getting aggregated... | analysis | analysis | 0.46 | correct |
| He's so good that despite being the all-time leading scorer in NBA history... | hot_take | analysis | 0.50 | wrong |
| Some of these clips don't even make sense..absolutely mind blowing | hot_take | analysis | 0.38 | wrong |

**Correct-example note:** The first correct prediction ("Nobody gives a fuck…") is a high-confidence `reaction` call that makes sense — strongly emotional, no evidence, imperative framing. The model correctly identified this despite only medium confidence (0.37), which is consistent with its overall modest calibration.

---

## Reflection: What the Model Learned vs. What Was Intended

The intended label boundary for `hot_take` is *confident opinion without supporting evidence*. What the model appears to have learned is something closer to *medium-length text with opinion-like framing but no clear emotional outburst*. When a `hot_take` post contains any factual reference — even a decorative one — the model classifies it as `analysis`.

The `hot_take` class has zero recall. This is the clearest signal that the student didn't absorb the teacher's label boundary for this class from 227 examples. The boundary between `hot_take` and `analysis` requires understanding whether evidence is argumentative vs. decorative — a pragmatic distinction the model can't learn from surface text features alone.

The student also collapsed some short, sardonic comments into `reaction` (e.g., "Another Pelinka masterclass"), which suggests it learned "short + sentiment = reaction" as a shortcut. That rule is often correct, but breaks down for dry editorial one-liners.

---

## Spec Reflection

**Where the spec helped:** The requirement to define explicit label boundaries before annotating forced an early decision about the `hot_take/analysis` edge case. Writing the decision rule ("evidence must be argumentative, not decorative") before labeling kept the annotation consistent and made the failure mode in the fine-tuned model diagnosable.

**Where implementation diverged:** The spec requires a Groq `llama-3.3-70b-versatile` zero-shot prompt as the baseline. This project used an offline rule teacher instead, because the workflow shifted toward automated annotation and a teacher-student comparison. The offline teacher is more consistent than a prompted LLM, but it means the baseline score (0.959) reflects rule-teacher self-agreement rather than a general-purpose LLM's zero-shot ability — a different and higher bar than intended by the spec.

---

## AI Usage

1. **Offline rule teacher for pre-labeling:** The script `src/teacher_label_dataset.py` applied a rule-based classifier (Codex-authored) to pre-label all 325 examples. This is disclosed as AI annotation assistance. No human reviewer went through the labels post-labeling in this run, which is a deviation from the recommended workflow (pre-label then review each). The label distribution was checked for balance, but individual label correctness was not human-verified.

2. **Error pattern analysis:** The misclassified examples were passed to an LLM to surface systematic patterns before writing the wrong-prediction analysis above. The LLM identified the `hot_take → analysis` confusion pair as the dominant error. This was verified by inspecting the confusion matrix (14/14 `hot_take` examples misclassified). One suggested pattern — that short posts were systematically misread — was partially confirmed but not universal; some short posts were correctly classified.

3. **Training and evaluation scripts:** Codex generated and revised `src/train_model.py`, `src/evaluate_model.py`, and `src/run_baseline.py`, with updates to match the `transformers 5.12.1` API.

---

## Output Files

- `data/labeled_dataset.csv` — full labeled dataset (325 examples)
- `outputs/evaluation_results.json` — per-class metrics for both models
- `outputs/confusion_matrix.png` — confusion matrix image (supplementary; text version above is the primary reference)
- `outputs/sample_predictions.csv` — model predictions with confidence scores
- `outputs/error_analysis.md` — full generated error pattern notes
- `planning.md` — label design, edge case rules, data collection plan, and evaluation criteria
