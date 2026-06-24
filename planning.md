# TakeMeter Planning

## Project Scope
This is the planning document for the TakeMeter assignment. It covers community choice, label taxonomy, edge case handling, data collection, evaluation strategy, and AI tool usage.

## Community
The project uses `r/nba` as the source community. It is active, text-heavy, and produces a wide range of discourse styles, from emotional game reactions to unsupported claims to longer basketball reasoning.

## Labels

### `analysis`
A comment belongs in `analysis` when it makes a basketball claim and supports it with reasoning, statistics, tactical observation, historical comparison, or another specific piece of evidence.

Examples:
- "The Celtics switch everything because weak-side help rotations recover faster than most teams, which is why they survive mismatches better than teams with smaller guards."
- "Ant Edwards is scoring more efficiently this postseason because he is getting downhill earlier in the shot clock instead of settling for late pull-ups."

### `hot_take`
A comment belongs in `hot_take` when it makes a bold or confident basketball judgment without meaningful support, even if the claim could still be true.

Examples:
- "This version of the Lakers is never winning anything serious as long as they keep pretending the roster is fine."
- "Ja is already better than every point guard in the league except Steph."

### `reaction`
A comment belongs in `reaction` when it is mainly an immediate emotional response to a game, play, trade, injury, or discussion moment and contains little or no argument.

Examples:
- "No way he hit that. What a ridiculous shot."
- "I cannot believe they traded him for that package."

## Hard Edge Cases

### `analysis` vs `hot_take`
If a comment includes specific evidence that would still support the claim after removing emotional framing, it should count as `analysis`. If the evidence is decorative, cherry-picked, or mostly there to intensify the claim, it should count as `hot_take`.

### `hot_take` vs `reaction`
If a comment is mainly emotional and tied to the immediate moment, it should count as `reaction`. If it turns that moment into a broader unsupported judgment about a player, team, or coach, it should count as `hot_take`.

### `analysis` vs `reaction`
If a comment tries to explain why something happened, it should count as `analysis`. If it mainly expresses shock, anger, praise, or disappointment, it should count as `reaction`.

## Data Collection Plan
The raw pool comes from public `r/nba` comments collected manually from the subreddit.

Workflow:
- Collect at least 200 public comments and save them to `data/raw_comments.csv`
- Read each example and apply the label definitions above — do not skim
- Save labeled examples to `data/labeled_dataset.csv` with `text`, `label`, and an optional `notes` column for difficult cases
- After labeling, check label distribution: if any single label exceeds 70% of the dataset, collect more examples from the underrepresented labels before moving on
- Document at least 3 specific examples that were genuinely difficult to label, what the competing labels were, and what was decided

## Evaluation Metrics
Evaluation uses overall accuracy, per-class precision, recall, and F1, plus a confusion matrix. These metrics are computed against human-annotated ground truth labels on the held-out test set, and are reported for both the fine-tuned model and the zero-shot Groq baseline.

Accuracy alone is not enough because a model could perform well overall while failing badly on one discourse type. Per-class F1 and the confusion matrix reveal which label boundaries the model has not learned and in which direction errors are made.

## Definition of Success
The classifier should be genuinely useful for evaluating discourse quality in `r/nba`. Success means:
- Fine-tuned model meaningfully outperforms the zero-shot Groq baseline on the test set
- Per-class F1 is above 0.60 for all three labels — no single label should be systematically missed
- The evaluation report can name specific failure modes and explain what would need to change to fix them

## AI Tool Plan
AI tools are used in three bounded ways:

**Label stress-testing:** Provide the label definitions and edge case description to an LLM and ask it to generate 5–10 posts that sit at the boundary between two labels. If those posts can't be classified cleanly, tighten the definitions before annotating 200 examples.

**Annotation assistance:** Optionally use an LLM to pre-label a batch of examples by providing it the label definitions and unlabeled posts. Every pre-assigned label must be reviewed and corrected before going into the dataset — skimming without genuine review produces noisy training data. Any use of pre-labeling will be disclosed in the README AI usage section.

**Failure analysis:** After evaluation, paste the misclassified examples into an LLM and ask it to identify common patterns (post length, sarcasm, specific label pairs). Verify any patterns by re-reading the examples and include findings in the evaluation report.

