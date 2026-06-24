# Error Analysis

## Most Common Confusion Pair
- `hot_take -> analysis` occurred 14 times.

## Shortest Wrong Examples
- `analysis -> reaction` at confidence 0.38: Another Pelinka masterclass
- `reaction -> analysis` at confidence 0.35: CJ knows how apron rules work.
- `reaction -> analysis` at confidence 0.36: Give the 5th pick to the Lakers
- `hot_take -> analysis` at confidence 0.38: Man shut up KD. You know exactly what you did
- `analysis -> reaction` at confidence 0.35: Hey look two of the biggest liars in the league

## Low Confidence Wrong Examples
- `reaction -> analysis` at confidence 0.34: Are NBA front offices enabling this addictive behavior?
- `reaction -> analysis` at confidence 0.35: CJ knows how apron rules work.
- `analysis -> reaction` at confidence 0.35: Hey look two of the biggest liars in the league
- `reaction -> analysis` at confidence 0.36: Give the 5th pick to the Lakers
- `hot_take -> analysis` at confidence 0.36: That is also an incredible catch and finish. Making it look so easy.

## High Confidence Wrong Examples
- `hot_take -> analysis` at confidence 0.50: He's so good that despite being the all-time leading scorer in NBA history, his 'signature' move has to be the chase down block.
- `reaction -> analysis` at confidence 0.49: the depth in the 8-14 range this year is lowkey crazy. been watching a lot of tape and there's like 5-6 wings who'd be lottery locks in most other drafts. some teams are gonna get steals
- `hot_take -> analysis` at confidence 0.48: More teams should try to be like the suns man. It’s cool to see actual news break during the offseason. Never thought I’d see the day. Good job suns
- `hot_take -> analysis` at confidence 0.46: "I dont give a fuck" \-man who famously made multiple burner accounts to argue with fans on and call his teammates retar ded
- `hot_take -> analysis` at confidence 0.46: legit would float yet still body people regularly, i wish i was into basketball heavy during this time smh

## Human Interpretation TODO
- Review whether the most common confusion pair reflects ambiguous label boundaries, inconsistent labeling, or missing examples.
- Verify whether short comments are being misread because they lack context.
- Confirm whether any high-confidence mistakes expose systematic overfitting.