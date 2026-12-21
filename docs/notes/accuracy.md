# Accuracy measures

The `Experiment.accuracy` method measures agreement between two sets of
choices for each participant over the selected run or runs.

## Random choices in Workstream 1

When no cue in a fast-and-frugal tree (FFT) selects a side, the FFT chooses
left or right with equal probability. The simulation records the chosen side
and marks the fallback by setting `cues_used` to the number of cues plus one.
Workstream 1 gives that trial **half credit** because a fair draw has a 50%
chance of matching either side. The score is the same whichever side the
simulation happened to draw.

| Comparison on a trial | Credit $m_i$ |
|---|---:|
| Two deterministic choices agree | 1 |
| Two deterministic choices disagree | 0 |
| Either strategy falls back to a fair draw, or both draw independently | 0.5 |
| Either choice is missing | Excluded |

Comparing an FFT with itself means asking how often it would repeat its
choice on the same trial. A deterministic decision earns 1. A random
fallback earns 0.5 because two independent fair draws agree half the time.

Recorded human responses are treated as observed choices. A missed response
is excluded from the comparison that needs it, including its denominator.
For example, if an FFT falls back on 20 of 100 answered trials and agrees
with the participant on 60 of the other 80, its accuracy is
$(60 + 20 \times 0.5)/100 = 70\%$.

- **Figure 3 (accuracy table).** The same rule applies to agreement with
  participants and to both ordinary and importance-weighted agreement with
  the growth-rate-maximising strategy. A fallback by the growth-rate
  reference also earns half credit.
- **Figure 4 (scatter plots).** Each point shows one participant's trials.
  The x-axis measures agreement with the participant and the y-axis measures
  agreement with the growth-rate reference. A missed human response removes
  the trial from the x-axis calculation only.
- **Figure 4 (eta curves).** At each $\eta$, the expected utility theory
  (EUT) agent selects the gamble with higher expected utility. An exact tie
  earns half credit, as does an FFT fallback. If both occur on the same
  trial, the score is still 0.5. The line and shaded band show the mean
  and the 25th to 75th percentiles of participant agreement.

Workstream 1 enables this scoring with `half_credit_for_random=True`.
The default for direct calls to `Experiment.accuracy()` is `False`, which
scores the actual sides drawn.

## Accuracy

Ordinary accuracy gives every valid trial equal importance. For $N$ valid
trials with credits $m_i$, the participant's accuracy is

$$
A = \frac{\sum_i m_i}{N}.
$$

An accuracy of 1 means that every choice agrees, 0 means that every choice
disagrees, and 0.5 is the expected value for random binary choices.

```python
experiment.accuracy("fft", "reference_fft", half_credit_for_random=True)
```

## Importance-weighted accuracy

Importance-weighted accuracy gives more influence to gamble pairs whose two
options have substantially different expected gamma values. For a gamble with
equally likely up and down outcomes, the expected gammas are

$$
\bar{\gamma}_{L,i}
= \frac{\gamma_{L,i}^{up} + \gamma_{L,i}^{down}}{2},
\qquad
\bar{\gamma}_{R,i}
= \frac{\gamma_{R,i}^{up} + \gamma_{R,i}^{down}}{2}.
$$

The trial's importance weight is

$$
w_i = |\bar{\gamma}_{L,i} - \bar{\gamma}_{R,i}|.
$$

The weighted accuracy uses the same trial credits, so a random fallback
contributes $0.5w_i$ to the numerator and $w_i$ to the denominator.

$$
A_w = \frac{\sum_i m_i w_i}{\sum_i w_i}.
$$

The weighted result can be
higher or lower than ordinary accuracy depending on whether agreement is
better on high-importance trials. If all valid trials have zero weight,
the method returns 0.5. With no valid trials,
both accuracy measures return `NaN` for that participant.

```python
experiment.accuracy(
    "fft",
    "reference_fft",
    importance_weighted=True,
    half_credit_for_random=True,
)
```
