# Reproducing the paper's numbers

Every number in the paper comes from one entry point:

    python -m coldtrace.reproduce --out results/paper_numbers.json

This takes about two hours for the full population and writes a JSON carrying
the seed, population size, horizon and timestep beside every value. Individual
stages can be run alone:

    python -m coldtrace.reproduce --stages fleet,guardian
    python -m coldtrace.reproduce --stages observer --quick   # plumbing check only

| stage | paper section | what it produces |
|---|---|---|
| `sweep` | 8 | the single-day population, the attack/defence grid, A4 medians |
| `door` | 8 | one-at-a-time sensitivity to the assumed door heat load |
| `fleet` | 9 | breach counts and the precondition funnel at each threshold |
| `thresholds` | 10.1 | 34 threshold configurations, the attacker re-tuning against each |
| `detectors` | 10.2 | what the CUSUM detectors see, and what a response is worth |
| `observer` | 10.4 | Proposition 1 against a fitted single-gain observer |
| `reserve` | 10.5, 10.6 | air and food time constants, the point of no return |
| `guardian` | 10 | the guardian on appliances meeting every operating condition |
| `design` | 10.7 | the four accumulator and defrost-policy variants, against no defence |
| `repeat` | 10.9 | attacks repeated on consecutive nights, latching against windowed |
| `adaptive` | 10.9 | a guardian-aware adversary pacing exposure beneath the budget |
| `baseline` | 7 | the single illustrative appliance of the baseline evaluation |
| `accumulator` | 10.7 | the binned exposure ledger against an exact trailing-window integral |
| `sensitivity` | 8 | which sampled parameters drive exposure, unattacked and guarded |
| `dichotomy` | 10.8 | exposure committed from one core state as the air state varies |
| `trip` | 10.6, 10.7 | the plant state at the first intervention, and what each accumulator costs with no adversary |
| `validation` | 4 | the warm-up law against the measured NISTIR 7656 power-off trials |
| `measured` | 4, 9 | the breach figure recomputed on logged household refrigerator traces |

Section numbers are those of the submitted manuscript; the names in each
module's docstring are the durable anchor if the sections are renumbered.

## Thresholds

The food-safety limit is a jurisdictional choice, not a constant, so `fleet`
reports every result at three: 4.44 C (USDA, 40 F; the paper's primary),
5.00 C (FSANZ and common European practice) and 8.00 C (the English statutory
chilled-holding figure for food businesses, which attack A4 commands exactly).

## Tests

    python -m pytest

The guardian tests check the paper's claims rather than that the code runs:
one-sidedness of the observer at two bracket widths, that a fitted observer
*does* read low so the property cannot become vacuous, dominance of the worst
parameter corner against full enumeration of all 64, that scheduled defrost
passes through while commanded defrost is refused, and that the reserve lookup
never falls below the true re-chill cost at any point between its knots.

## Measured data

The `measured` stage reads the SafeConsume time-temperature profiles, which are
not redistributed here. Fetch them from Mendeley Data, 10.17632/bcthw2mktz.3,
and unpack the per-country folders into `data/safeconsume`. Without them the
stage reports that the data are absent and every other stage is unaffected.

Those profiles are by Dumitrascu et al. and are licensed CC BY 4.0. This
repository neither copies nor alters them: the loader reads each spreadsheet
and trims it to the in-cabinet window the original authors marked, falling back
to trimming the leading room-temperature block where they marked none, and the
statistics it reports are derived values, not a modified dataset.

The five national teams used different logging hardware, so the loader locates
each file's temperature and time columns rather than assuming a layout, and
prints every workbook it rejects with the reason. Of the 62 workbooks it accepts
57: two are microbiology records that share the temperature logs' naming, two
are too short to carry a 24 h window, and one has a time axis it could not read.
A trace whose derived sampling interval is not physically plausible is rejected
rather than integrated, because a misread time axis yields a confident wrong
answer rather than an obvious failure.

The `validation` stage needs no download. Its measured figures are the
power-off trials tabulated in NISTIR 7656, quoted in `coldtrace/reproduce.py`.

## The pinned results

`results/paper_numbers.json` is the output of a full run, kept so that a reader
can check their own run against it without waiting two hours first. It records the
seed, population size, horizon and timestep beside every value.

Three files ship, and no others. Beside `paper_numbers.json`,
`results/measured_per_appliance.json` and `results/trip_per_run.json` hold the
per-item rows that two of the figures read, which would otherwise cost a full
run to redraw. Per-stage outputs are regenerated by running the stage.

If a number in the paper cannot be regenerated by the stage listed above, that
is a defect in this release rather than a detail.
