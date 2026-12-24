# Test plan: untuned physics teachers, Brazil
Written 24 Dec 2026, BEFORE any model was trained or scored on Brazil. India 2005-2009 was the only development data. The training lengths are added by the rule below.

**Claim to test.** Practising on a physics model with randomly drawn parameters, which needs no flow data, improves an LSTM trained on a short flow record.

**Data.** CAMELS-BR v1.2: BR-DWGD rain and temperature, GLEAM potential evaporation. Same quality limits as India, plus flow on at least 60% of days in the last 1, 2 and 6 training years. 717 gauges, 64 two-digit ANA sub-basins, split at random into 7 groups of 102-103 (the size of the Indian set). One LSTM per group.

**Short record.** Only flow from the last N years before 2005 is used for training, scaling, calibration and the recent-flow input before 2005. No early stopping. Weather for 1981-2004 is used for the practice stage. Test: one-day-ahead forecasts, 2010-2020. During the test, models with recent flow receive the observed flow up to the previous day.

**Training length rule.** For each record length and flow setting, the number of epochs with the highest median NSE on India 2005-2009, chosen separately for the LSTM without a teacher and for the teachers (mean of GR4J and HBV). Learning rates 1e-3 (no teacher) and 3e-4 (after a teacher) were chosen on India earlier.

**Primary comparisons** (8; median change in NSE; sign-flip test by sub-basin; Holm): random GR4J and random HBV vs no teacher, 2 and 6 years, without and with recent flow. 5 seeds, averaged.

**What counts.** *Confirmed*: all four 2-year comparisons positive and significant after Holm. *Partly confirmed*: some but not all. *Not confirmed*: none. The 6-year results are reported on their own.

**Secondary** (all reported): 1, 12 and 24 years; GR4J calibrated on the same short record; a crude linear-reservoir teacher, to see how much hydrology is needed; half and double training length; the no-teacher model at whichever of the three lengths is best for each gauge on the test years (deliberately unfair to the teacher).

**Rules.** Brazil is scored once, after all runs finish. No changes afterwards. Later analyses are labelled as added afterwards.
