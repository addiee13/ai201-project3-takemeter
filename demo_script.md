# TakeMeter Demo Script

**Target length:** 3–5 minutes  
**What to have open:** Streamlit app at localhost:8501, README open in a second tab for the evaluation table

---

## Opening (0:00–0:30)

Hey, so this is TakeMeter — a fine-tuned DistilBERT classifier that reads r/nba comments and labels them as one of three things: analysis, hot take, or reaction.

r/nba is a good community for this because you get all three types back to back in any thread — a tactical breakdown, an emotional one-liner, and someone saying "LeBron is overrated" with zero explanation sitting right next to each other. TakeMeter tries to tell those apart.

---

## Live Classifications — 5 Posts (0:30–2:15)

*[Open the Streamlit app. Type or paste each post into the text area, hit Classify, read the label and confidence out loud.]*

---

**Post 1 — reaction (correct, high confidence)**

> "WHAT A PERFECT ENDING"

Classify.

**Reaction**, confidence 0.71. That's the highest confidence call in the whole test set, and it makes sense — all caps, pure excitement, no content. This is exactly what the reaction label is for. Clean call, no ambiguity.

---

**Post 2 — hot_take (correct)**

> "Crazy that CJ probably has more value than Lillard at this point in time"

Classify.

**Hot take**, confidence 0.49. Correct. This is a bold opinion — it's not saying CJ is *better* because of his stats or his contract or his playoff record, it's just asserting it. The model correctly picks up that there's no supporting evidence and calls it a hot take. This is actually one of the biggest improvements in this version of the model — previously hot take recall was zero. Every single hot take got misclassified as analysis. Now the model actually predicts this label.

---

**Post 3 — hot_take (correct, a trickier one)**

> "The people who thought Russ didn't deserve MVP this year have an IQ similar to a rock"

Classify.

**Hot take**, confidence 0.46. Correct. This one is interesting because it sounds like it's defending a statistical argument — Russ won MVP, it's a fact — but the post itself makes no argument. It just insults people who disagree. The model correctly identifies that as hot take territory, not analysis.

---

**Post 4 — analysis (correct, long-form post)**

> "I think you don't get to the level of guys like Pop and Jordan by being reasonable about things. Without some sort of addiction or obsession with the game and winning, stuff like countless hours of film study or thousands of workouts would get incredibly tedious. It's certainly not for normal people. Makes sense that guys like this just can't turn it off when it's time to hang it up."

Classify.

**Analysis**, confidence 0.56. Correct. This one has structure — it makes a claim, explains the mechanism behind it, gives examples, and follows a reasoning chain. The model handles longer posts like this well.

---

**Post 5 — wrong prediction (honest failure)**

> "Man shut up KD. You know exactly what you did"

Classify.

**Reaction** — but the true label is hot_take. That's a miss. The model sees a short, aggressive statement directed at a person and reads it as an emotional reaction rather than an unsupported opinion. The boundary here is genuinely blurry: is "shut up, you know what you did" expressing a feeling or making a claim? I labeled it hot take, the model saw reaction. That's a real edge case, not a bad model.

---

## One Wrong Prediction — Analysis (2:15–3:00)

The main remaining failure mode is analysis. F1 on analysis is 0.53, the lowest of the three classes. The issue is data: after re-labeling, analysis only has 46 examples in the full dataset, which means the test set has just 7. The model has seen very few examples of what real r/nba analysis looks like, so its analysis boundary is less sharp than reaction and hot take.

What it's getting wrong specifically: posts that contain reasoning but don't use strong signal words like "because," "percent," or "compared to" — things like tactical observations, or casual multi-step arguments. Those get tagged hot take because they're opinions that don't look evidential on the surface.

If I were extending this, the fix is targeted: collect 50 more analysis examples specifically in that style — opinion-with-structure rather than stat-heavy — and retrain.

---

## Evaluation Report Walkthrough (3:00–3:45)

*[Show the evaluation table in the README.]*

Here's the before and after:

| Metric | Original model | This model |
|---|---|---|
| Accuracy | 57.1% | **75.5%** |
| Macro F1 | 0.46 | **0.71** |
| hot_take F1 | 0.00 | **0.75** |
| reaction F1 | 0.77 | **0.86** |
| analysis F1 | 0.60 | 0.53 |

The original model had zero recall on hot take — it never predicted that label once. That came down to label noise: the rule-based teacher I used to annotate the dataset was incorrectly labeling many hot takes as analysis. So the model trained on corrupted data and learned that "medium-length NBA text with no emotion = analysis," which was wrong.

The fix was three things: tighten the teacher's labeling rules so hot take gets labeled correctly, add class weights that penalize misses on minority classes, and switch the best-model selection metric from accuracy to macro F1 so the model doesn't just optimize for the majority class. The model went from completely ignoring hot take to getting 75% F1 on it.

---

## Closing (3:45–4:00)

That's TakeMeter. The label design and data quality were the hardest parts — fixing the teacher labels had more impact than any hyperparameter change. The model now handles all three classes and is actually useful for what it was designed to do. Thanks.

---

*[End recording.]*
