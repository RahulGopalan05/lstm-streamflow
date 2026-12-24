# Test plan: GR4J as a teacher
Written 23 Dec 2026, BEFORE any test-year score of a teacher model was computed.

**Background.** Test-year (2010-2020) results showed that GR4J as an LSTM input, or as a first guess, does not help. The teacher idea came after that. It was developed on validation years (2005-2009) only, seeds 91-93 (`docs/prototypes/`). An upstream-gauge input was also tried: it helped the 34 gauges with upstream data when recent flow was unknown (+0.034) and is not taken further here.

**Method.** 15 practice epochs on GR4J's simulated flow for 1981-2004, then the usual training. No tuning beyond this first choice of 15.

**Primary comparisons** (median change in NSE, basin sign-flip test, Holm over 7), teacher vs plain LSTM, 5 seeds each:
1-6. 2, 6 and 24 training years, each without and with recent flow. 7. Unseen river basins.

**Secondary** (reported in full, not used to claim success): teacher vs GR4J inputs; vs GR4J error model; vs shuffled teacher; vs longer training on observations; fixed stopping points (3, 10, 20 epochs) with 2 years.

**Rules.** Test years are scored once, after all runs finish. Every comparison is reported whatever its sign. No changes to the method afterwards. Any later analysis is labelled as added afterwards.

**Known limits.** The test years were already used for the earlier models. Early stopping uses 2005-2009 flow even in the short-record cases; the fixed stopping points check this. The three validation seeds are not a test.

**What validation showed** (teacher vs LSTM): 2 years +0.066 / +0.066 (without / with recent flow), 6 years +0.031 / +0.011, 24 years +0.014 / +0.006. The shuffled teacher was nearly as good.
