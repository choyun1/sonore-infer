# sonore-infer as a model-building library, with experiments as recipes — design

<!-- nav: Experiments as recipes; group: Model and testing -->

Open work on this design is tracked in GitHub issue [#220](https://github.com/choyun1/sonore-infer/issues/220).

Status: **accepted by Cho**: K1 to K10 on 2026-12-05 (K10 as option (A),
one model with switches; K1 to K9 as recommended, option (A) each), and K11
to K14 on 2026-12-11 (§14 and §15; K14 replaced part of K12). K15 to
K19 (§16, `verify`'s tolerances across machines) accepted as recommended
on 2026-12-20. Built in steps
1 to 6 of §3 between 2026-12-05 and 2026-12-11 (§5 to §15); step 7 (K9) and
the full runs of the reference tests on Cho's PC are still to do. Written at
Cho's request: "is there anything stopping this repo from becoming a model
building library the same way sonore is a sound or stimuli building
library, with each expt basically being a recipe? if we do that, we should
be including code to reproduce exactly". AI-assisted (Claude); §1 describes
the code as of `1e87667`.

This is the document rewritten on 2026-12-12 to the
[writing rule](../README.md#writing-rule-every-claim-says-what-it-means):
an "In short" summary, the terms gathered in one place, and a "What came of
it" column in the table of decisions. No decision, option, or number
changed. The text before this rewrite is kept at
[commit ddb7d07](https://github.com/choyun1/sonore-infer/blob/ddb7d07/docs/design/model-library.md).

## In short

**The problem.** In December 2026 an experiment was a command line for one
of 49 scripts in `tools/`, with its conditions written inside the script and
its model set by whatever the package's defaults were on the day it ran.
The defaults had changed four times since October, so rerunning a results
page's Reproduce commands on later code could run a different model, and no
raw output recorded the commit, package versions, or machine that made it.
The project's own rules ([model-testing](model-testing.md) G2 and G12) need
the nine reference tests to be rerun, exactly and on a stated model, after
every change to the model.

**What was decided.** Each experiment becomes a recipe: a value in the
package (`sonore_infer.recipes`) that names its stimuli, hypotheses, model,
inference settings, and seeds, run and checked with one command (K1, K7,
K8). Every switch of the model is gathered into one `Model` value, grouped
by what it acts on (K2, K10). "Exactly" means bit-identical on the same
machine and within a measured tolerance across machines (K4). Every raw
output records what made it (K5), and the environment is fixed by a lock
file (K6). Later, every recipe was split into four functions a notebook
can call (K11), and each results page is built from one runnable script
that also becomes its notebook (K14, with K13's CI check).

**What came of it.** All nine reference tests are recipes: A08, B04, C02,
O01 (two tests), O03, P01, P12, and N03, each with `run`, `verify` and an
`analyze` that prints its page's table and pass or miss. The same job
gives bit-identical numbers twice on one machine, but never across Cho's
PC and the cloud, with or without PyTorch's determinism settings, which
were dropped (§5). CI verifies every recipe at a short budget against
stored references. Five results pages (mistuned harmonic, two notes, ABA,
both Shepard pages) are built from code, with the online and starling
pages next. The full runs of the reference tests on today's default model,
and moving the analysis scripts kept outside the repository (K9), are
still to do.

**How sources are marked.** [measured]: from a script, results page or
raw output in this repository, named next to it. [inference]: my
reasoning, with its basis. [untested]: a property of a library (PyTorch,
Intel MKL) that I have not checked on our code.

## Terms

- **Recipe**: everything needed to run one experiment and turn its raw
  output into the numbers on its results page: the stimuli, the
  hypotheses compared, the model configuration, the inference settings,
  the seeds, and the analysis. In sonore, a recipe is a function that
  analyzes a sound, changes the analysis and synthesizes the result
  (`time_stretch`, `channel_vocode`; sonore docs/design/philosophy.md,
  "Synthesis lives in `to_sound`"). Here it is the same idea one level
  up: a recipe combines the library's parts (stimuli, model, inference)
  into one experiment and holds no model code of its own.
- **Model configuration**: the value of every part of the generative
  model and the observer: each row of methods.md's tables "Every quantity
  in the default model" and "Options", including the numbers of the
  priors (Table A.1 and A.2 of the paper).
- **Job**: one unit of a run, as `tools/run_seeds.py` defines it today:
  one stimulus, one hypothesis (or both), one seed.
- **Raw output**: what a job writes, before any analysis: log evidence
  of each hypothesis by each estimator, effective sample sizes, fitted
  parameters, timings.
- **Bit-identical**: two runs give the same floating-point numbers in
  every raw output, to the last bit.
- **Log odds**: the natural log of how much more probable the model finds
  one hypothesis than another, given the sound (for example two streams
  over one).
- **Environment**: the Python version and the exact version of every
  installed package (torch, numpy, scipy, sonore, and their own
  dependencies).

## Decisions at a glance

| Decision | Accepted | What came of it |
|---|---|---|
| K10. A base model with parts swapped in, or one model with switches | 2026-12-05: (A), one model with switches, gathered into one `Model` value and grouped by what they act on. (B), parts with interfaces, was recommended first and set aside for its cost to free exploration | `Model` with groups `ear`, `noise`, `harmonic`, `whistle` (§6); methods.md rewritten as the default model first, then one section per option (§8) |
| K1. What a recipe is in code | 2026-12-05: (A), a frozen dataclass in `sonore_infer.recipes`, one per experiment ID, built from the library's parts | Recipes for all nine reference tests (§9 to §12) |
| K2. How the model is configured | 2026-12-05: (A), one `Model` value passed to every function that needs it, the prior's numbers included; `Model.default()` is G12's default; a test checks that every field has a row in methods.md's Options table | `Model` (§6) and `Priors`, the prior's numbers as one named value (§7); 22 short jobs gave byte-identical outputs before and after |
| K3. Which experiments become recipes | 2026-12-05: (A), the nine reference tests first, then any page when it is next rerun; older pages stay as records of their commit | The nine are recipes, each on today's default model, not on the model of its original run (§9, following Cho's 2026-12-04 decision that past experiments need no reruns) |
| K4. What "reproduce exactly" means | 2026-12-05: (A), bit-identical on the same machine and environment; across machines within a tolerance measured per quantity, after measuring whether determinism settings remove the difference | Same machine: bit-identical. Across machines: never bit-identical, with or without the settings, so the settings were dropped; differences start near 1e-12 relative and grow where a Hessian eigenvalue is floored or the importance sample's effective size is small (§5) |
| K5. What every raw output records | 2026-12-05: (A), a header with the configuration, git commit, environment, machine, and threads | `# run:` and `# end:` records in every experiment tool (`provenance.py`), and a `# values:` line with full-precision numbers in recipe outputs |
| K6. How the environment is fixed | 2026-12-05: (A), a lock file for Linux and Windows | `uv.lock`; `uv sync --frozen --extra dev` |
| K7. How a stored result is checked | 2026-12-05: (A), a `verify` command; a small set in CI, the full set on Cho's PC when asked | `python -m sonore_infer verify <ID> [--quick]`; CI verifies all eight recipes at the quick budget against stored references: identical numbers on the machine that made them; elsewhere, since 2026-12-20, the same conclusions and log odds within measured tolerances (§16) |
| K8. How a recipe is run | 2026-12-05: (A), `python -m sonore_infer run <ID>`, resumable, one job per thread, progress, and errors on the console | `list`, `show`, `run`, `job`, `verify`, and `analyze` (§13), which prints the page's table and each reference test's pass, miss or "not judged" |
| K9. What cannot be reproduced from the repository | 2026-12-05: (A), listed on each page and in each recipe (BASS's own code, restricted recordings); analysis scripts kept in the project files move into the repository | Not yet done (§3, step 7) |
| K11. How a notebook user builds and runs a model | 2026-12-11: (A), every recipe module gives four functions, `stimulus`, `hypotheses`, `fit` and `compare`, returning Python objects; the text a job writes is a separate formatter | All eight recipe modules split into the four steps, each checked to leave `run`'s outputs identical (§15, Rollout) |
| K12. What notebook code comes with each result | 2026-12-11: (A), one notebook per results page, paired with a plain-text copy | Its pairing was replaced by K14 the same day; its content (stored outputs redrawn, one job at the quick budget, one cell to change the model) is what K14's scripts hold |
| K13. How the notebooks are kept working | 2026-12-11: (A), CI runs every notebook at the quick budget on each pull request | CI runs `pytest --nbmake` on every notebook, with a 30-minute limit each |
| K14. How a results page shows its code | 2026-12-11: (A), as sonore's gallery: the page's source is one runnable script, `notebooks/<page>.py`, from which `tools/pages.py` writes the page and its notebook | Built: mistuned harmonic, two notes, ABA, both Shepard pages, online and starlings, every page holding a reference test (§15) |
| K15. When numbers must be identical | 2026-12-20: accepted as recommended, (A), today's rule (every `MACHINE_FIELDS` entry matches) | Built in #187 (§16, "Built") |
| K16. What counts as a conclusion (tier 2) | 2026-12-20: accepted as recommended, (A), each recipe's analysis names its conclusions (verdicts, signs, winners, threshold brackets), compared exactly unless too close to call | Built in #187 (§16, "Built") |
| K17. Which numbers tier 3 judges | 2026-12-20: accepted as recommended, (B), the scored log odds, with a looser tolerance where ESS is under 10; different floored counts reported as unstable | Built in #187 (§16, "Built") |
| K18. How large the tolerances are | 2026-12-20: accepted as recommended, (A), twice the largest measured difference, per budget and ESS group, in one table in the package | Built in #187 (§16, "Built") |
| K19. What `verify` does with each outcome | 2026-12-20: accepted as recommended, (A), fail on any judged difference; unstable and too-close lines do not fail | Built in #187 (§16, "Built") |

## 1. What stands in the way today

Nothing in the design of the package rules it out: stimuli are already
functions in `sonore_infer.stimuli`, a hypothesis is already a value
(`Scene`, a frozen dataclass of sources), and inference is already a
small set of functions (`fit`, `log_evidence`, `variational_evidence`,
`run_online`). What stands in the way is how experiments are defined and
recorded. Each item below names what was checked.

1. **The model's settings are in five different places.** The numbers of
   the priors are module constants in `priors.py` (for example
   `SPECTRUM_SIGMA_DB = 11.8`, `TIMING_NORMAL_GAMMA`); three options are
   fields of each source (`Harmonic.infer_kernel`, `sparse_spectrum`,
   `frequency_floor_hz`); the likelihood's SD is an argument of
   `scene.evaluate` (`sigma=10.0`); the cochleagram is chosen by class
   (`Cochleagram` or `FFTCochleagram`, with `bass_gain`); the correlogram
   is a wrapper (`WithCorrelogram`). A prior measured from recordings
   (G4 to G11) could only be tried today by editing a module constant,
   which changes every experiment at once. [measured: `src/sonore_infer/`]
2. **Some model variants exist only inside scripts.** Milestone (a)'s
   steps A01 to A04 (constant trajectories, given harmonic timing) are
   flags of `tools/bass/compare_mistuned_harmonic.py`, not parts of the
   package. [measured: `tools/README.md`]
3. **An experiment is a command line, not a value.** The conditions of
   C02 (5 gaps × 6 intervals) are lists inside `tools/run_seeds.py`
   (`ABA_SEMITONES`, `ABA_INTERVALS`); C02's Reproduce block is five
   commands in a set order, the third of which merges the outputs of the
   first two. [measured: `results/scene-grammar.md`, C02, "Reproduce"]
4. **Old Reproduce blocks run a different model on today's code.** C02
   ran with the f0 floor at 87.5 Hz (its Model section says so), but the
   default became 30 Hz on 2026-11-06 and `compare_aba.py` has no
   `--paper-floor` flag, so C02 cannot be rerun as it was on today's
   main. P13 says the same of its ABA runs. Runs before 2026-10-11 also
   predate the n! labeling term in the structure prior (decision C6,
   +0.69 to two sources' log odds). [measured: C02's "Model" list in
   `results/scene-grammar.md`; P13's in `results/relative-pitch-options.md`;
   `tools/grammar/compare_aba.py`]
5. **Raw outputs do not say what made them.** A raw output opens with a
   line of prose listing the settings (for example T01's "6000 Adam steps
   at most, … frequency floor 30 Hz, autocorrelation correlogram term,
   sigma_r 4"), but no commit, no package versions, no machine, and no
   thread count. Two of 35 results pages name the commit a run was made at (A07 and
   B02: `c3a2968`). All 31 raw outputs of T01 were transcribed from runs on
   Cho's PC ("transcribed from the PC run timing/step3"). [measured:
   `results/data/T01/`, `grep` over `results/`]
6. **The environment is not fixed.** `pyproject.toml` gives lower bounds
   only (`torch>=2.4`, `numpy>=1.26`); sonore is pinned (`==0.10.0`).
   There is no lock file, so two installs a month apart can get
   different torch versions. [measured: `pyproject.toml`]
7. **The same job gives different numbers on different machines.**
   Same code, same seed, Cho's PC against the cloud container: the
   fitted modes are the same, but the Hessian of the log posterior at the
   mode comes out differently, and so do the Laplace estimate and the
   variational estimate (which starts from coordinates whitened by that
   Hessian). Most log odds agree within about 1; the fifth at 0 ms
   differs by 10 (56.0 against 66.1) and the octave at 0 ms by 5; in
   milestone (a), three cells move by 1 to 7. Results from the two
   machines are therefore not pooled. [measured:
   B04's "Open" in `results/two-notes.md`; A08's in
   `results/mistuned-harmonic.md`] Same-machine reruns of a whole job have not been compared
   bit by bit; the one bit-level check on record is that every stimulus
   was bit-identical across sonore 0.8.0 and 0.10.0
   (`tools/measurements/sonore_stimuli.py`, PR #89).
8. **Some pieces are outside the repository.** BASS's code has no
   license, so A06 (BASS's own code) and the BASS-rule column of A07,
   A08, and C01 come from local scripts in the project files. The
   averages of A08 and B04 and the P14 aggregate also come from scripts
   kept only in the project files. Run outputs on Cho's PC stay
   untracked in his checkout until copied into a PR. [measured: results
   pages A06, A07, A08, B04, C01]
9. **Full reruns are long.** One hypothesis of one ABA stimulus takes
   about 1 to 1.5 h on one thread of Cho's PC (C02's 30 stimuli × 2
   hypotheses); one T01 job takes about 6300 to 6700 s. Long runs on the
   PC die when started from a Remote Control session, so Cho starts them
   in his own PowerShell. [measured: C02 "Reproduce";
   `results/data/T01/heldout/`] So the nine reference tests are a job of
   many hours on the PC, not something to rerun in CI.

Items 1 to 6 and 8 are work, not obstacles. Item 7 limits what "exactly"
can mean across machines (K4). Item 9 decides where full reruns happen
(K7).

## 2. Decisions

### K10. A base model with parts swapped in, or one model with switches

Cho's question (2026-12-05), from reading methods.md: should each
experiment be a variation on a base model, or should there be one full
model, as now, in which each piece is switched on or off? Decided first,
because K1, K2, and the layout of methods.md follow from it. Either way
the numbers computed are the same; this is a choice of how the model is
built in code and described on paper.

**What it is now.** One model with switches. The default model is the
table "Every quantity in the default model" in methods.md; the nine
rows of its "Options" table are switches scattered through the code
(§1 item 1), and the text of §1.3, §1.4, §1.6, and §1.7 describes each
switch inside the formula it changes. A reader of §1.6 (the likelihood)
has to keep in mind the threshold floor, dominance, and the correlogram
term at once, although no experiment uses all three together. That is
the complication Cho found in methods.md.

**What the parts would be.** A *part* is a piece of the model with its
own mathematics that fills one role and can be replaced as a whole; a
number inside a part (the f0 floor, $\sigma_y$) is a *parameter* of
that part, not a part. The roles, and what fills each today:

| Role | Base (G12's default) | Alternatives that exist today |
|---|---|---|
| Structure prior: how many sources, of which kinds, with how many events | Poisson, uniform kinds, geometric events, with the n! labeling term (§1.1) | none |
| Event timing prior: onsets, durations, rests | BASS's normal-gamma (§1.2) | a prior measured from recordings (G4 to G11, coming) |
| Harmonic source: f0 and level trajectories, spectrum | GPs with fixed $\sigma, \ell$; GP spectrum (§1.3, §1.4); f0 floor 30 Hz as a parameter | GPs with inferred $\sigma, \ell$ (`infer_kernel`); sparse spectrum |
| Whistle source | GPs with fixed $\sigma, \ell$ | inferred $\sigma, \ell$ |
| Ear (front end) | FFT cochleagram with BASS's gain (§1.7) | gammatone cochleagram; calibrated FFT; threshold-of-hearing floor |
| Observation noise | Gaussian, $\sigma_y = 10$ dB in every cell (§1.6) | $\sigma_y$ per channel (dominance); a second observation, the correlogram |
| Observer: from posterior to response | posterior odds, thresholds by Eqn 2 (§3) | decision noise and lapse (P15 to P18); noise on the heard interval (P24); reset after silence (E12) |

Inference settings (Adam steps, evidence estimator, online window, and
lag) are not parts of the model; they stay in the recipe's `inference`
field (K1).

- **(A) One model with switches, as now**, with the switches gathered
  into one `Model` value (K2) and each page's Model section listing the
  switches that differ from the default. Least change. methods.md stays
  as it is: every formula carries every switch that touches it.
- **(B) A base model built from parts.** Each role in the table above
  is a slot in `Model`, and each part is a class with its own
  mathematics, docstring and tests (for example `NormalGammaTiming`,
  `GammatoneCochleagram`, `CorrelogramTerm(sigma_r=4)`,
  `SparseSpectrum()`). `Model.default()` is the base; an experiment's
  model is the base with some parts replaced
  (`base.replace(ear=GammatoneCochleagram())`) or added
  (`base.add(observation=CorrelogramTerm(sigma_r=4))`). methods.md is
  rewritten in the same shape: the base model once, with one diagram,
  and then one short section per alternative part, each with a small
  diagram of the base with the added or replaced nodes marked, in the
  way of the three side-by-side plate diagrams Cho sent (each a
  variation of the one before it). An experiment page's Model section
  then reads "base, with the gammatone ear and the correlogram term",
  each linked to its section. `Model.bass()` is also an assembly (BASS's
  87.5 Hz floor, inferred $\sigma, \ell$), so "BASS plus a listed set of
  additions" (G12) is the list of parts in which the default differs
  from it.
- **(C) A separate model per experiment** (copy the model and change
  it). Each page would be easy to read on its own, but the experiments
  would no longer share one model, which G12 rules out ("no single
  model is being tested").

**Recommendation: (B).** It gives the shorter methods.md Cho asked for:
the base model is described without any switch, and an alternative is
read only by someone who needs it. It also matches how the work is now
run under G1: a change to the model is one part replaced, judged on the
nine reference tests, and a part that passes becomes the base's part in
its role. Two costs. (1) Each role needs a written interface (what a
part takes and returns; for example an ear takes a waveform and returns
a cochleagram), and parts that today reach into each other must be
separated: dominance changes $\sigma_y$ by channel, so it needs the
ear's channel frequencies; the threshold floor acts on both the
observed and the predicted cochleagram. (2) It is more work than (A):
the switches in `scene.py`, `cochleagram.py`, `hearing.py` and
`correlogram.py` become classes, and methods.md is rewritten. Every
step is checked as in K2: outputs bit-identical to before, on the same
machine.

**Downsides of (B), and how exploration stays free** (Cho asked,
2026-12-05).

1. *An idea that crosses roles is harder to try.* The roles are BASS's
   architecture: sources make a waveform, an ear turns it into a
   cochleagram, noise relates it to what is observed, an observer turns
   the posterior into a response. An idea that does not fit that chain
   (feedback from the observer to the ear, as attention would be; a
   likelihood on a learned representation; state carried from one
   trial to the next, which E12's reset rule already needs across the
   observer and the online inference) needs a new or changed interface
   before it can be tried as a part.
2. *The interfaces fix assumptions early.* With about ten alternative
   parts today, and none for the structure prior, some roles may be
   drawn in the wrong place, and moving one later means changing every
   part in it.
3. *It costs time before any new result.* The restructuring and the
   methods.md rewrite produce no new science, and each step must be
   checked bit-identical (K4).
4. *The source-and-room model (R01, R02) does not fit these roles.* It
   would be a second base model with its own roles, or stay outside.

What keeps exploration free: the discipline applies only to what is
reported. A part can be any class that fills a role's interface,
written in a notebook or a `tools/` script, with no tests or methods.md
section, and a recipe can use it for a trial run. An idea that fits no
role can be tried with the current functions directly, as now. Only a
result that goes on a results page must come from a recipe whose parts
are in the package, tested and described in methods.md. That is where
the discipline helps: a reported model differs from the base by a list
of named parts, so a change made after a miss is visible as one part
replaced, and G1's rule about which changes are allowed can be checked
from the recipe alone.

**Cho's answer (2026-12-05): (A).** The loss of flexibility in point 1
above, and the interactions between parts that interfaces would have to
settle in advance, weigh more than a shorter methods.md, which (A) also
gives by rewriting the text alone. Adding an option under (A) is a new
field in `Model` whose default keeps today's behavior, so every
existing recipe runs unchanged, plus the code that reads it where it
acts, as now. Exploration needs no change to `Model`: a notebook can
subclass it with an extra field or call the current functions directly.
A field goes into the package when its result goes on a results page.
The rest of this section records what (B) would have changed.

**What would have changed in K1 to K9 under (B).** K2: `Model` is an assembly of
parts, one slot per role, instead of a flat list of fields; `Priors`
splits into the parameters of the timing part and of each source part.
K1: a recipe's `model` is such an assembly, and the page's Model section
is printed from the parts that differ from the base. K5: the output
header names each part and its parameters. §3: step 3 builds the parts
one role at a time (ear first, since gammatone and FFT are already two
classes), and the methods.md rewrite goes with it. K3, K4 and K6 to K9
do not change.

### K1. What a recipe is in code

- **(A) A frozen dataclass in the package**, `sonore_infer.recipes`, one
  value per experiment ID. Its fields: `id` ("C02"), `stimuli` (a
  stimulus function from `sonore_infer.stimuli` and the grid of its
  arguments), `hypotheses` (the scenes compared), `model` (a `Model`,
  K2), `inference` (optimizer steps, stopping tolerance, starting points,
  evidence estimators, samples, variational steps, and online settings
  such as window and lag), `seeds`, and `analysis` (a function from raw
  outputs to the page's table). A reference test also carries its
  listener data and pass rule from G2. A variant is a new value
  (`dataclasses.replace(C02, model=...)`), never an edit of the old one.
  Sketch:

  ```python
  from sonore_infer import Model, recipes

  recipe = recipes.C02  # a value; nothing runs yet
  print(recipe.model.differences())  # the page's Model section, from Model.default()
  runs = recipe.run(jobs=6, out="runs/C02")  # resumable (K8)
  table = recipe.analyze(runs)  # the page's results table
  ```

  Because the page's Model section and Reproduce block are printed from
  the recipe, a test can check that each page still matches its recipe,
  which keeps PR #125's convention (every page lists how its model
  differs from the default) true without checking by hand.
- **(B) A configuration file per experiment** (YAML or TOML) read by one
  general runner. Easy to read, but the analysis and the stimulus grids
  are code, so they would be split between the file and the runner, and
  mypy cannot check a file.
- **(C) Keep the scripts and add a manifest** listing each page's
  commands and commit. Least work, but an experiment stays a command
  line, and items 1 to 4 of §1 remain.

**Recommendation: (A).** It follows sonore's own rules (philosophy.md:
"build a thing with its class", "a sound is a value", options
keyword-only), mypy checks it, and a recipe can be written to JSON for
the output header (K5).

### K2. How the model is configured

- **(A) One `Model` value with every part of the model.** A frozen
  dataclass whose fields are the rows of methods.md's two tables: the
  cochleagram (gammatone or FFT, BASS's gain or calibrated), the
  likelihood's SD, threshold floor, dominance, correlogram term (none,
  or its kind and $\sigma_r$), the f0 floor, inferred GP kernels, sparse
  spectra, the reset rule, and `priors`, a `Priors` value holding the
  numbers that are now module constants in `priors.py`.
  `Model.default()` is G12's default at the current commit;
  `Model.bass()` is the paper's model as far as we implement it (87.5 Hz
  floor, FFT cochleagram with BASS's gain, kernels inferred).
  `Model.differences(other)` lists the fields that differ, each with its
  methods.md row. A prior measured from recordings (G4 to G11) is a new
  `Priors` value with a name and the recipe that measured it, swapped
  into one `Model` without touching any other experiment. Functions that
  now read module constants take the `Model` (or its `Priors`) as an
  argument.
- **(B) Keep module constants, override them in a context** (for
  example `with priors.override(...)`). Less code to change, but a
  setting can then come from outside the arguments, which sonore's
  philosophy rules out ("no global side effects") and which makes a
  run's model hard to record.

Under K10 (A), accepted: the switches are grouped by what they act on,
as plain groups of settings (for example `model.ear` holds the
cochleagram kind, BASS's gain and the threshold floor; `model.noise`
holds $\sigma_y$, dominance, and the correlogram term; `model.harmonic`
holds the f0 floor, inferred kernels and sparse spectra), so the value
does not become one flat list of twenty fields. A new field's default
keeps today's behavior, so existing recipes are unchanged. A test
checks that every field has a row in methods.md's Options table.

**Recommendation: (A).** This is the largest piece of work in this
design: every function that reads a prior constant gains an argument. It
can be checked step by step: after each step, every stimulus and every
log evidence on a fixed set of jobs must be bit-identical to before on
the same machine (K4).

### K3. Which experiments become recipes

- **(A) The nine reference tests of G2 first** (A08, C02, O01, O03, the
  0 st ABA test, P12, B04, P01, N03), each written against today's
  default model and run once to give its "Today" column (model-testing
  §4, step 1, already asks for that rerun). Any other page becomes a
  recipe when someone next reruns it. A page that is not a recipe stays
  as a record of a past run, with its commit added where it can be found
  from git history.
- **(B) Every page now**, 35 pages. Pages A01 to A04 need model variants
  that exist only in scripts (§1 item 2), and A06 cannot be a recipe
  (K9), so this is much more work for results that are steps toward A05.
- **(C) New experiments only.** The reference tests, which G2 says are
  rerun after every change, would stay command lines.

**Recommendation: (A).** The reference tests are the results that must
be rerun, so they gain most.

### K4. What "reproduce exactly" means

- **(A) Two levels, with a measurement first.** (1) Same machine, same
  environment (K6), same commit, same thread count: raw outputs are
  bit-identical, and `verify` (K7) fails on any difference. That this
  holds for our jobs is expected (each job is one thread, seeded with an
  explicit `torch.Generator`) but is checked in step 1 of §3, not
  assumed. [inference] (2) Another
  machine: each reported quantity has a tolerance, measured by running
  the same jobs on Cho's PC and in the cloud container and written in
  the recipe (for example "log odds within 1, except where the effective
  sample size is under 10"). Before fixing those tolerances, measure
  whether the following make the two machines bit-identical, and at what
  cost in speed: the same torch version on both, one thread per job,
  `torch.use_deterministic_algorithms(True)`, `MKL_CBWR=COMPATIBLE`
  (Intel MKL's setting for the same results across processors), and
  `ATEN_CPU_CAPABILITY=default` (PyTorch without its AVX2 and AVX-512
  code paths). [untested: whether these remove the Hessian difference of
  §1 item 7 on our code. The PC has an AMD Ryzen 5 7600X3D and ran torch
  2.14.1 under Windows when last recorded (2026-10-05); the cloud
  container's processor and torch version at the time of the B04 runs
  were not recorded, which is itself an instance of §1 item 5.]
- **(B) Bit-identical everywhere**, whatever it costs in speed. May not
  be reachable: the PC runs Windows and the cloud Linux, and the torch
  builds differ. [inference]
- **(C) Tolerances only**, no bit-identical check. Simpler, but a
  same-machine difference, which should never happen, would then pass
  unnoticed.

**Recommendation: (A).** Level (1) catches any change to the code or
environment; level (2) states honestly what another machine gives.

**Measured (§5, 2026-12-05):** level (1) holds on both machines; the
strict settings do not make the PC and the cloud agree and are dropped;
across machines the differences start at rounding size and grow only
where the Hessian's floored eigenvalues or a small effective sample
size amplify them.

### K5. What every raw output records

- **(A) A header written by the runner**, in JSON, at the top of each
  raw output: the recipe ID and its full configuration (model,
  inference, seed, the job's stimulus), the git commit and whether the
  working tree had uncommitted changes, the environment (Python and
  every package version, from the lock file), the machine (processor,
  operating system) and the number of threads, and start and end times.
  The rest of the file is as now. No raw output is transcribed by hand:
  if a run happens on the PC, its files are copied unchanged.
- **(B) As now**, a line of prose with the settings.

**Recommendation: (A).** Without the commit and environment, a stored
result cannot be checked (K7).

### K6. How the environment is fixed

- **(A) A lock file committed in the repository**, `uv.lock` (uv's lock
  file, which covers several operating systems in one file), resolved
  for Linux and Windows. `pyproject.toml` keeps its ranges for people
  who install the library for their own use; recipes are run in the
  locked environment, and the header (K5) records it. In the cloud,
  torch comes from PyPI (download.pytorch.org is refused by the cloud
  proxy [measured, sonore 0.10.0 upgrade thread]).
- **(B) No lock**; record versions only (K5). A result could be
  checked, but not rerun in the same environment once versions move.

**Recommendation: (A).**

### K7. How a stored result is checked

- **(A) A `verify` command**: `python -m sonore_infer verify <ID>
  [--jobs ...]` reruns the chosen jobs and compares each raw output with
  the stored one, by K4's level (1) if the machine and environment match
  the header, else by level (2). CI runs a small set on every pull
  request: one short job per reference test (a few minutes each), chosen
  so that the whole set stays under about 30 minutes [inference: today's
  CI runs the tests only]. The full set runs on Cho's PC when a change to
  the model is proposed (G1, G3), started by Cho in his own PowerShell,
  since runs started from Remote Control die when the session idles.
- **(B) Full rerun on every pull request.** Many hours of computing per
  pull request (§1 item 9).

**Recommendation: (A).**

### K8. How a recipe is run

- **(A) `python -m sonore_infer run <ID>`**, which replaces
  `tools/run_seeds.py`'s job runner (resumable: each finished job is a
  file; one CPU thread per job; Ctrl+C to stop) and prints each job's
  start, end, and any error to the console, as Cho asked on 2026-12-02.
  A launcher script for the PC calls `.venv\Scripts\python.exe`
  explicitly. Scripts in `tools/` stay for measurements and one-off
  checks; the experiment runners move into recipes as each experiment
  does (K3).
- **(B) Keep `tools/run_seeds.py`** and add each recipe to its job
  lists.

**Recommendation: (A).**

### K9. What cannot be reproduced from the repository

- **(A) Listed, never hidden.** Each recipe and page names any input
  that is not in the repository:
  - **BASS's own code** (A06, and the BASS-rule column of A07, A08, and
    C01): BASS has no license, so its code, and our local fixes and
    re-implementations of its analysis rule, stay out of the repository
    (decision D7). These stay pages, not recipes; the Eqn 2 values on the
    same pages are reproducible.
  - **Recordings that may not be redistributed** (the corpus pilot, G4
    to G11; for example HomeBank and Ego4D need an access agreement): the
    recipe that measures a prior is committed, with each corpus's name,
    version, and a list of the files used with their checksums, and the
    resulting numbers are committed (Cho agreed to publishing numbers
    from non-commercial corpora on 2026-12-04). Anyone with access can
    rerun it; anyone without can still rerun every experiment that uses
    the prior.
  - **Analysis scripts now kept only in the project files** (A08 and B04
    averages, P14 aggregate): moved into the repository, since they hold
    no BASS code.
- **(B) Leave these as now**, mentioned in page text.

**Recommendation: (A).**

## 3. Order of work

Each step is its own pull request; each is checked by K4 level (1) on a
fixed set of jobs, before and after, on the same machine.

1. Measure K4: the same three jobs (one from B04, one from A08, one from
   C02), each run twice on the PC and twice in the cloud, with and
   without the determinism settings; report whether the two runs on one
   machine are bit-identical, how far the two machines differ, and the
   cost in speed.
2. Lock file (K6) and output header (K5) for the existing scripts.
3. `Model` (K2), with outputs bit-identical to before.
4. methods.md rewritten as the base model first, then one section per
   option (K10 (A)). Text only, so it can also be done before step 3.
5. `Recipe`, `run` and `verify` (K1, K7, K8) with one reference test
   (B04, the shortest). Done in §9.
6. The other eight reference tests, and their "Today" column on the
   default model (model-testing §4, step 1).
7. Move the project-files analysis scripts in (K9).

## 4. Cho's answers

- 2026-12-05: K10 accepted as option (A), one model with switches,
  after discussing the downsides of (B) (loss of flexibility for ideas
  that cross roles, and interactions between parts). K1 to K9 still
  open.
- 2026-12-05: K1 to K9 accepted as recommended (option (A) each).
- 2026-12-20: K15 to K19 accepted as recommended (K15 (A), K16 (A),
  K17 (B), K18 (A), K19 (A)).

## 5. Measurement for K4 (step 1 of §3), 2026-12-05

**Question.** Does the same job give bit-identical numbers when it is
run twice on one machine, and when it is run on Cho's PC and in the
cloud? And do the determinism settings of K4 (A) make the two machines
agree?

**How.** `tools/measurements/determinism.py` (commit `a53d46e`) runs
three existing jobs with their tools' own command lines, at shorter
budgets so that each takes minutes (100 Adam steps, 200 variational
steps, 32 importance samples, seed 0): B04's just fifth at 0 ms
(`compare_two_notes.py`, 5 hypotheses), A08's 400 Hz, harmonic 3, 5%
mistuning (`scene_mistuned_harmonic.py`, one source against two), and
C02's ABA at 1 semitone, 67 ms, with GP kernels inferred
(`compare_aba.py`). Each job ran under two settings: *plain* (one
thread, as `run_seeds.py` runs jobs) and *strict* (plain, plus
`torch.use_deterministic_algorithms(True)`, `MKL_CBWR=COMPATIBLE` and
`ATEN_CPU_CAPABILITY=default`). The script records every value that
`fit`, `log_evidence` and `variational_evidence` return as exact
hexadecimal floats and hashes of their tensors, so "bit-identical" is
checked on every value, not on the printed tables (one decimal place).

| | Cloud container | Cho's PC |
|---|---|---|
| Processor | Intel Xeon, 2.1 GHz | AMD Ryzen 5 7600X3D (family 25, model 97) |
| Operating system | Linux | Windows 11 |
| Python, torch, numpy | 3.13.18, 2.15.0, 2.5.5 | 3.14.7, 2.15.0 (CPU build), 2.5.4 |
| PyTorch's vector code path | AVX-512 | AVX-512 |

Raw outputs: `determinism/det_cloud/` and `determinism/det_pc/` in the
project files (JSON, 1.4 to 4.6 MB per run; not committed).

**Result 1: on one machine, a rerun is bit-identical.** Cloud: all six
pairs (3 jobs × 2 settings) bit-identical in every recorded value. PC:
the three plain pairs (B04, A08, C02) bit-identical; the C02 repeat ran
a day later (2026-12-06), from a newer commit of this branch with the
same package code. The PC's strict repeats did not run: on 2026-12-05
from 9:13 AM, under 3 minutes after the start, the runs still queued
failed with "can't open file … determinism.py", because another
experiment's run switched the checkout to its own branch. They were not
redone, since the strict settings are dropped (Result 3). So K4 level (1) holds for these jobs, on both machines.

**Result 2: across machines, no run is bit-identical, with or without
the strict settings.** In all six job-and-setting pairs, 87 to 88% of
recorded values differ. The difference starts at rounding size: the
objective at the end of the first fit differs by 3.6 × 10⁻¹² to
2.3 × 10⁻⁸, on values of 10⁴ to 6 × 10⁴ in size, so beyond the 12th
significant digit. It then
grows only where the computation is sensitive to small changes:

| Job (plain setting) | Printed log odds, cloud | Printed log odds, PC | Where the difference comes from |
|---|---|---|---|
| B04, two notes vs best one note | Laplace 27.5, variational 61.8 | Laplace 27.5, variational 61.7 | rounding only |
| B04, whistles vs best one note | Laplace −20.8, variational 11.1 | Laplace −30.8, variational 10.5 | the whistles fit ends 0.17 apart in log joint, and its Hessian has 3 eigenvalues floored on the cloud and 2 on the PC, which moves its Laplace estimate by 10.0 |
| A08, two sources vs one | Laplace 89.6, variational −22.2 | the same | the second of three fits differs by 2.5 in log joint, but it is not the best mode, so no estimate changes |
| C02, two streams vs one | variational −19.2, importance −14.7, ELBO −18.3 | −17.8, −14.8, −18.0 | the variational estimate of one stream rests on an effective sample size of 3 to 5 of 32 draws, and differs by 1.4 |

(*Laplace*: the estimate of the log evidence from a Gaussian fitted at
the posterior mode; eigenvalues of its Hessian below a floor are raised
to it, and how many are raised can differ between machines.
*Variational*: the importance estimate from the variational fit;
*effective sample size*: how many of the importance draws carry the
weight.) Under the strict settings the same places differ, by 6.1
(B04 whistles Laplace, 6 floored eigenvalues on the cloud against 4),
5.3 (B04 whistles variational) and 0.5 (C02 variational).

**Result 3: the strict settings cost time and change the numbers.**
Strict runs took 1.3 to 2.2 times as long in the cloud (A08 90 → 121 s,
B04 295 → 402 s, C02 662 → 1458 s) and 1.1 to 1.7 times on the PC.
On one machine, strict and plain differ by as much as two machines do
(for example B04's whistles importance estimate by 88 in the cloud).

**What this means for K4.** Level (1) stands: `verify` (K7) can require
bit-identical outputs when the machine and environment in the header
(K5) match. The strict settings are dropped: they do not make the PC
and the cloud agree, and they make runs slower. Across machines, level
(2) applies, with two concrete rules for the tolerances, both visible
in the recorded values: (a) a Laplace estimate is compared only when
both machines floored the same number of Hessian eigenvalues; otherwise
it is reported as differing for that reason; (b) an importance or
variational estimate whose effective sample size is below 10 of its
draws is not compared to better than a few units of log odds. The size
of the tolerance for each kept quantity is set when the reference tests
are rerun (§3, step 6), from those runs, not from these short ones.
This confirms the explanation B04 and A08 already gave for the 5 to 10
differences between machines, now traced to the specific calls.

## 6. Step 3, first part: the `Model` value, 2026-12-07

**What changed.** `src/sonore_infer/model.py` holds `Model`, a frozen
value with four groups of switches, each named after what it acts on:
`model.ear` (the cochleagram's filters, BASS's gain, the threshold
floor), `model.noise` (the likelihood SD $\sigma_y$, dominance, the
correlogram term, and its $\sigma_r$), `model.harmonic` (the f0 floor,
inferred GP kernels, sparse spectra) and `model.whistle` (its frequency
floor, inferred kernels). Each field names its row of methods.md's
Options table, and `tests/test_model.py` fails if a field names no row
or a row is named by no field. `Model.default()` has every field at its
default; `Model.bass()` changes the floors to 87.5 Hz and infers the
kernels. `model.differences()` lists the fields that differ from the
default, with their rows, which is what a results page's Model section
states. `model.observation()`, `model.likelihood_sd(...)`,
`model.harmonic_source(...)` and `model.whistle_source(...)` build the
objects the rest of the package already takes.

The 14 experiment tools that print a run record (K5) and fit scenes
(every such tool but the two under `tools/source_room/`, whose block-power
model has its own settings) now build their cochleagram, likelihood SD
and sources from one `Model` made from their flags, and put every field of it in the `# run:` line under `"model"`.
Their flags and printed output are unchanged. The `hypotheses`
functions of `compare_two_notes.py`, `compare_aba.py`, `one_tone.py`
and `pair.py` take a `Model` in place of their separate option
arguments.

**Check.** 22 short jobs covering the 14 tools and every option (each
option on in at least one job; for example A08 with every
relative-pitch option at once, the correlogram term in its YIN and
linear forms, the gammatone and calibrated cochleagrams, the ABA and
Shepard tools with dominance and the threshold floor) were run in the
cloud on `main` at `baeeaa5` and on this branch, one thread each, with
the clock fixed so that the "seconds" columns read 0. Every output,
without its `# run:` and `# end:` lines, is byte-identical between the
two. The job list and runner are in the pull request's description.

**Not yet moved.** Library functions that build sources themselves
(`search.build`, `online.prefix_scene`) use the default sources, and
`scene.evaluate` and `online.run_online` still take `sigma`; the tools
pass these from the `Model`. The tools under `tools/samples/` (pictures
and sounds for results pages) still build their own cochleagrams, except
where they call a changed `hypotheses` function.

## 7. Step 3, second part: the prior's numbers as one value, 2026-12-07

**What changed.** `sonore_infer.priors.Priors` is a frozen value holding
every number of the scene model's prior: the structure prior (sources
per second, the geometric parameter of events per source), the
normal-gamma of each source's log durations and log rests, the three
trajectory priors (f0 and whistle frequency, harmonic level, whistle
level) with their fixed sigma and lengthscale, the four kernel priors
used when the kernels are inferred, the spectrum prior (sigma,
lengthscale, jitter) and the sparse spectrum's offsets. It has a `name`;
the default, `priors.PRIORS`, is named "BASS (Tables A.1-A.2)" and holds
the values the module constants hold, which stay as they are.

`Harmonic` and `Whistle` take a `priors` field (default `PRIORS`) and
read every number from it; a `Scene` takes its sources' priors (they
must all be the same) for the structure prior. The functions that read
a constant take the number as an argument whose default is that
constant. `Model` has a `priors` field; `model.harmonic_source` and
`model.whistle_source` pass it on, the run record holds every number of
it, and `model.differences()` names the prior and lists each number that
differs. A prior measured from recordings (sound-statistics G4 to G11)
is then `Model.default().changed(priors=dict(name=..., event_timing=...))`.

**Check.** The same 22 jobs as in §6, on this branch against `main` at
`baeeaa5`: every output, without its record lines, is byte-identical.
New tests check that a changed `Priors` reaches the sources and the
structure prior, and that changing the timing, level, or f0 prior
changes a source's log prior.

**Not moved.** The constant-parameter priors of milestone (a)
(`log_prior_log_frequency`, `log_prior_level`, `log_prior_spectrum`),
used only by `compare_mistuned_harmonic.py` (A01 to A04), still read
the module constants. `Scene.sample` takes `priors`; `search` and
`online` build their sources with the default priors.

## 8. Step 4: methods.md as the base model, then one section per option, 2026-12-07

methods.md §1 now describes only the default model, with every option
off; each of the nine options has its own section in a new §2 (what it
changes, its `Model` field and flag, which experiments used it, its
register entry). Inference, readout, and the source-and-room model
moved from §2, §3, and §4 to §3, §4 and §5. Three more changes, from the
review of 2026-12-07: the introduction names experiments N and T; every
fixed value in "The model at a glance" says whether it was hand-set or
fitted to recordings (model-testing G1); and the register of parts
(model-testing G12) moved from model-testing.md into methods.md. No
definition changed; Table A.2's kernel priors and the threshold of
hearing are now written out as numbers and a formula.

## 9. Step 5: recipes, `run` and `verify`, with B04 first, 2026-12-07

**What B04 is now.** `sonore_infer.recipes.B04` (in
`src/sonore_infer/recipes/two_notes.py`) is milestone (b)'s experiment as
a value: its 27 stimuli (the four intervals at 0, 10, 20, 40 and 80 ms, the
octave also at 120, 160, and 240 ms, and the four one-note controls), the
hypotheses compared (`one@<f0>`, `two`, `whistles`, as in B02), the
default model (`Model.default()`), the inference settings (at most
15000 Adam steps, stopping once the log joint rises by less than 0.5 over
1000 steps; 128 importance samples; 2000 variational steps) and seeds 0
to 9: 270 jobs, one stimulus at one seed each. Following Cho's decision of
2026-12-04 that past experiments need no reruns, the recipe is B04 on
today's default model, not a copy of the October run (that run used 300
steps, an f0 floor of 87.5 Hz and no stopping rule); step 6 runs it and
writes its "Today" column. The experiment's code moved from
`tools/bass/compare_two_notes.py` into the package; the tool keeps its
flags and calls the package, and the 22 jobs of §6 still give
byte-identical output (without the record lines) on this branch and on
`main` at `baeeaa5`.

**The commands.**

    python -m sonore_infer list
    python -m sonore_infer show B04
    python -m sonore_infer run B04 --out runs/B04 --jobs 6
    python -m sonore_infer verify B04 --quick

`run` starts each job not yet finished in its own Python process with one
thread (`OMP_NUM_THREADS=1` unless set), writes the job's output to
`<job>.txt` and its progress messages to `<job>.log`, and prints each
job's start, end and, for a failed job, its last 15 messages to the
console. An output is written under a temporary name and renamed when the
job ends, so a run stopped and started again continues with the jobs not
done. Each output holds, in order: the `# run:` record (K5), which now also
holds the recipe (its id, stimuli, inference settings, and seeds) and the
job; the tool's own text; a `# values:` line with every number of the
job at full precision (the log joint, each evidence estimate, the effective
sample sizes and the number of floored eigenvalues of each hypothesis, as
JSON; not the run times); and the `# end:` record.

`verify` runs the jobs again into a temporary folder and compares the
`# values:` lines with the stored outputs. If the stored output's machine
and environment match this one (processor, platform, Python, package
versions, lock file hash, PyTorch's vector code path, and the thread
variables), any difference fails (K4: bit-identical on one machine and
environment). On another machine every difference is printed with its
size but does not fail, because the tolerances across machines are set in
step 6 from K4's measurement. A job whose numbers have different names (a
hypothesis missing or added) fails on any machine.

**The quick version.** `recipe.quick()` is the same recipe with two
stimuli (octave 0 ms, just fifth 10 ms), seed 0, 100 Adam steps without a
stopping rule, 32 importance samples, and 200 variational steps: about 4
minutes on two cloud cores. Its numbers are not results (100 steps do not
reach the posterior mode); it exists to show that the code still gives the
same numbers. Its outputs from the cloud are stored in
`results/data/B04/quick/`, and a test checks that they were made by
today's quick recipe. CI runs `verify B04 --quick` on every pull request
(K7); the CI machine differs from the cloud container, so there it fails
only on a change of names and otherwise prints the differences.

**Not done yet.** The recipe has no `analysis` function (K1's table of
the page) or listener data and pass rule (G2): these come with step 6,
when B04's "Today" column is written. `tools/run_seeds.py` still runs the
other experiments until they become recipes (K8). A launcher script for
the PC is left until the first full run there.

## 10. Step 6, first part: A08 and C02 as recipes, 2026-12-07

Two more reference tests are recipes, made the same way as B04 (§9):
the experiment's code moved from its tool into the package, the tool keeps
its flags and calls it, and the tool's output is unchanged.

| Recipe | Code | Stimuli | Seeds | Jobs |
|---|---|---|---|---|
| A08 | `recipes/mistuned_harmonic.py` (was `tools/bass/scene_mistuned_harmonic.py`) | 100 Hz harmonic 1, 200 Hz harmonics 2 and 3, 400 Hz harmonic 3, each mistuned by 0 to 30% in steps of 5 | 0 to 9 | 280 |
| C02 | `recipes/aba.py` (was `tools/grammar/compare_aba.py`) | the paper's grid: 1, 3, 6, 9, and 12 st by onset-to-onset intervals of 67 to 150 ms | 0 | 30 |

Both use `Model.default()` and the same inference settings as B04 (at
most 15000 Adam steps, stopping at a rise under 0.5 over 1000; 128
importance samples; 2000 variational steps). So, unlike the stored pages,
A08's frequency floor is 30 Hz rather than 87.5 Hz, and C02's kernels are
fixed at the medians rather than inferred: these runs give the "Today"
column of model-testing §3 on the default configuration (G12).

**Check.** The 22 jobs of §6 (which include five runs of the
mistuned-harmonic tool and three of the ABA tools) give byte-identical
output, without the record lines, on this branch and on `main` at
`baeeaa5`, and a short starling (time-shift) run of `compare_aba.py`
gives the same numbers as on `main`.

**Quick versions** (stored in `results/data/<id>/quick/`, from the cloud):
A08 at 200 Hz harmonic 3, 10% and 100 Hz harmonic 1, 25% (about 2 minutes
on two cores); C02 at 1 and 6 st, 100 ms (about 11 minutes, since each
fit has 650 to 1280 parameters). CI runs `verify` on each of A08, B04 and
C02 as separate jobs.

**Next.** The online tests (O01 buildup, O03 reset, identical tones at
60 triplets) need their own inference settings (window, lag, Adam steps
per window, evidence times), so `Recipe` will take an online settings
value as well as `Inference`. P12, P01, and N03 follow.

## 11. Step 6, second part: the online tests as recipes, 2026-12-07

Reference tests 3, 4, and 5 run online, window by window, so their
inference settings differ from the batch fits of A08, B04, and C02.
`recipes.Online` holds them: the window (100 ms), the lag after which a
grid point is frozen (1 s), at most 2000 Adam steps per window, stopping
once a window gains less than 1 over 50 steps, a tone entering the scene
20 ms after its onset, the evidence every 0.5 s, and the past summarized
(online-speed S4). These defaults are design E7's budget, the one O02 chose
and O03 used. A recipe's `inference` is an `Inference` or an `Online`.

| Recipe | Code | Stimuli | Reference tests |
|---|---|---|---|
| O01 | `recipes/buildup.py` (was `tools/online/online_buildup.py`) | App. C.11's ABA triplets, A at 500 Hz: 4 and 8 st over 6 triplets, and 0 st (identical tones) over 60 triplets, 30 s | 3 (buildup) and 5 (identical tones) |
| O03 | `recipes/reset.py` (was `tools/online/online_reset.py`) | Cusack et al. (2004) at 4 and 6 st: a 10 s sequence, 1 s of silence, the second sequence's first 4 s; hypotheses one, two and their restart versions | 4 (reset) |

Identical tones (reference test 5) has no results page of its own; it is
the third condition of O01, since it is the buildup stimulus at 0 st.
O01 on the stored page used 30 or 150 Adam steps per window; the recipe
uses E7's budget, as O03 did. The reset rule (E12) is a readout of the
O03 runs (a source ends after 0.5 s of silence), not a model option, so
the recipe runs the restart hypotheses and the readout comes with the
analysis function.

**Check.** The buildup and reset jobs of §6 give byte-identical output on
this branch and on `main`, and so do two more runs that the identity set
does not cover: the buildup tool with two lags and the batch reference
(`--lag inf 1 --batch-steps 5`), and a short Cusack run with the restart
hypotheses.

**Quick versions.** O01: 8 st over one triplet with 30 Adam steps per
window (about 20 s). O03: Cusack et al. at 6 st with the first sequence
cut to 1 s and the second to 1 s, 250 ms windows and 30 steps per window
(about 5 minutes). Both are stored in `results/data/<id>/quick/` and
verified in CI.

**Cost of the full runs** [estimate from the stored pages' runs]: O03's
two conditions took 11 to 14 h each on Cho's PC; O01's 60-triplet
condition has not been run online with this budget, and the cost per
window grows with the length of the sound (O03 §Cost), so it may take a
day or more.

## 12. Step 6, third part: P01, P12 and N03, 2026-12-07

The last three reference tests are recipes, so all nine are: reference
test 7 is B04, tests 1 and 2 are A08 and C02, tests 3 and 5 are O01, test
4 is O03, and tests 6, 8 and 9 are below.

| Recipe | Code | Stimuli | Jobs |
|---|---|---|---|
| P01 | `recipes/shepard_tone.py` (was `tools/relative_pitch/one_tone.py`) | each of the 10 octave-spaced Shepard tones; hypotheses: one harmonic source started at each component up to 1300 Hz, and one whistle per component (decision P4) | 10 |
| P12 | `recipes/shepard_pair.py` (was `tools/relative_pitch/pair.py`) | the 90 ordered pairs of the 10 tones, harmonic up and down, from the first tone's component between 52 and 104 Hz and an octave either side; each mode scored at seeds 0, 1 and 2 (P27), so a job writes three blocks, one per seed | 270 |
| N03 | `recipes/time_shift.py` (was `tools/other_species/time_shift_online.py`) | Itatani & Klump's task online: A at 1000 Hz, 0 and 6 st, 22 background triplets and a target whose B is 0, 16 or 36 ms late; one hypothesis per job, as N03 ran | 12 |

All three use `Model.default()`. For P12 that differs from the stored page,
which used sparse spectra, the threshold of hearing and dominance; for P01
it differs in the frequency floor (30 Hz rather than 87.5 Hz). N03 used the
default model already, with E7's online budget, which is the recipe's.

**Check.** The onetone, pair, pair_plain and timeshift jobs of §6 give
byte-identical output on this branch and on `main`. A `pair.py --seeds 0 1`
run gives the same rows as on `main`, where it then crashed after the last
row: since the run record was added (§3 step 2), the end line was given
the hypothesis loop's start values instead of the start time. That is
fixed here.

**Quick versions.** P01: tone 1 with readings up to 50 Hz (one harmonic
reading and the whistles). P12: pair 1 to 6 from the middle reading,
seeds 0 and 1. N03: two triplets at 6 st, the target 36 ms late, hypothesis
two, 250 ms windows, and 30 steps per window. All stored and verified in CI.

**What is left of step 6.** Running the recipes in full on Cho's PC, and
an analysis function per recipe that turns the outputs into the page's
table and the pass or miss of its reference test.

## 13. Step 6, fourth part: an analysis per recipe, 2026-12-08

Each recipe now carries its reference tests (model-testing G2: listener
data and pass rule, as `ReferenceTest` values) and an `analyze` function
(K1's `analysis`). `python -m sonore_infer analyze <id> --out <folder>`
reads the `# values:` line of each finished job and prints the page's
table and, per reference test, **pass**, **miss**, or **not judged** when
the jobs the rule needs are not all there (a quick run is never judged).

All analyses score a hypothesis as the pages do: its variational
importance estimate of the evidence (the ELBO where that is not finite)
plus its structure prior, and average log odds over seeds. The shared
pieces are in `recipes/readout.py`.

A pass rule written in words still leaves choices; each recipe's
`ReferenceTest.reading` states the one taken, before any full run on the
default model:

| Test | Recipe | Table | Reading of the pass rule |
|---|---|---|---|
| 1 | A08 | mean log odds per mistuning; threshold by Eqn 2 | same rank order = Spearman correlation 1 with the listeners' thresholds over the four conditions; 100/1 between 2.3 and 9.2% |
| 2 | C02 | log odds on the grid | all six 1 st cells negative, all eighteen 6, 9, 12 st cells positive |
| 3 | O01 | log odds at the end of each triplet | higher at triplet 6 than at triplet 1, at 4 and 8 st (also says whether it rises at every triplet) |
| 4 | O03 | leaky log odds (τ 2.5 s) after each sequence's onset, and the reset rule (E12) beside it | the second sequence within 3.5 of a fresh one at 0.5, 1, 2, 3, 4 s, at 4 and 6 st, with the default readout; 3.5 is the agreement O03's page accepted for the reset rule |
| 5 | O01 | as test 3 | log odds at triplet 60 negative |
| 6 | P12 | mean P(up) per number of steps, pairs at 0 or 1 | evidence pooled over seeds (log of the mean of exp); "exactly 0 or 1" = within 0.0005 |
| 7 | B04 | log odds of two notes and whistles over the best one note | at 0 ms, two notes beat every other hypothesis for the fifth and both tritones; a one-note hypothesis beats every other for the octave |
| 8 | P01 | best harmonic reading against the best whistles, per tone | harmonic ahead at all 10 tones |
| 9 | N03 | log odds, drops, and task variable per delay | criterion = 0 st task variable at 11.2 ms, interpolated; 6 st threshold where the 6 st task variable reaches it, between 7 and 28 ms; not reached by 36 ms counts as beyond |

N03's recipe keeps N03's stimuli, which end with the target triplet (the
setup error recorded on its page), so its threshold is read from the runs,
not from the closed form the page used for its 46 ms.

**Check.** `tests/test_recipe_analysis.py` runs every analysis on the
stored quick outputs (none judged) and on made-up outputs that pass and
that miss each rule.

**What is left of step 6.** Running the recipes in full on Cho's PC, then
writing each page's "Today" column from `analyze`.

## 14. Notebook code with each result (K11 to K13), accepted 2026-12-11

**Why.** Cho asked (2026-12-10) how to build a model in a Jupyter notebook,
and said that "code recipes" meant runnable notebook code shipped with each
result, to run as it is or to change. Today's recipes (K1) reproduce a
result from the command line (`python -m sonore_infer run B04`), but they
write text files, not Python objects, and no results page has notebook code
beside it.

**What a notebook can do today.** Everything is importable, but at three
levels of difficulty:

- Easy: `Model.default().changed(noise={"sigma_db": 8})` makes a variant
  model, and `differences()` lists how it differs from the default;
  `recipes.get("B04")` gives the experiment as a value (conditions, seeds,
  inference budget, model).
- Possible but undocumented: each recipe module has a `run(conditions,
  model, inference, seed)` function that returns the fitted results as
  objects (`SceneResult`: best fit, Laplace, importance-sampling and
  variational evidence, structure prior), and a `hypotheses(condition,
  model)` function that lists each hypothesis with its scene and starting
  values. Nothing documents them for notebook use, and their names and
  arguments differ from recipe to recipe.
- Hard: building a new hypothesis by hand (a `Scene` of `Harmonic` and
  `Whistle` sources) needs starting values for every latent variable.

**K11. A composable library, not a notebook API.** Cho asked
(2026-12-10) why the underlying code should not be easy to compose instead
of adding an API for notebooks. Agreed. Each recipe module's `run` today
does three things in one loop: it fits, it writes the output text, and it
works out the log odds. It is split into four functions with the same
names and arguments in every recipe module:

- `stimulus(condition)`: the waveform of one condition;
- `hypotheses(condition, model)`: the hypotheses compared on it, each with
  its scene (the sources it contains) and its starting values;
- `fit(hypothesis, observed, model, inference, seed)`: one hypothesis
  fitted, as a `SceneResult` (best fit, evidence estimates, structure
  prior);
- `compare(results)`: the log odds of each hypothesis against the
  reference one (the best one-source hypothesis, or the recipe's own).

The text a job writes is made by a separate formatter from those results;
`run_job` (the command line) and a notebook call the same four functions.
The check is the one used for every refactor since step 3: the 22 short
cloud jobs stay byte-identical, and `verify --quick` matches the stored
quick outputs. A second, separate step (not part of K11) would let a new
hypothesis be built without hand-written starting values (starts drawn
from the prior or set from the stimulus). Recommended: this refactor, B04
first. A notebook-only module (`sonore_infer.notebook`, the first
proposal) is dropped; reading a stored run back into an analysis moves
into `sonore_infer.recipes`, where the command line uses it too.

**K12. A notebook per results page.** (A) `notebooks/<page>.ipynb` for
each phenomenon page (nine pages), built from its recipes, in four parts:
what the experiment is (with the stimulus to hear); the stored full run
loaded from `results/data/<ID>/full/` and the page's table redrawn from it
(so the numbers on the page are recomputed in front of the reader); one job
rerun at the quick budget (a few minutes on a laptop); and one marked cell
that changes the model and refits, to show how to try an option. A paired
plain-text copy (jupytext) makes changes readable in pull requests. (B)
Notebooks only for the reference tests. Recommended: (A), starting with the
two-notes page (B04) as a sample.

**K13. Keeping them working.** (A) CI runs every notebook at the quick
budget (`nbmake`), with a time limit; outputs are stripped before commit;
each page links its notebook. (B) Run them only by hand. Recommended: (A),
because a notebook no one runs stops working when the code changes.

**Cost.** The refactor moves existing code in nine recipe modules (two
or three pull requests, about one to two days); each notebook about an
hour; CI time grows by one quick job per notebook (B04's two quick jobs
took about 4 minutes together on the cloud machine, §9).

**Status.** Accepted by Cho on 2026-12-11 after reviewing B04's refactor and
its notebook; the other eight recipes follow the same pattern.


## 15. Results pages built from code (K14), accepted 2026-12-11

**The question.** After K11 to K13, Cho asked whether the results pages
on the website should carry the code themselves, as the galleries of
sonore do (`docs/gallery/build.py` in the sonore repository: each gallery
page is a runnable script; the page shows every figure and sound with the
code that made it folded under it, and the same script is written out as
a notebook with an "Open in Colab" link).

**K14. How a results page shows its code.** Options put to Cho:

- (A) **The page is built from code.** The page's source is one
  percent-format script, `notebooks/<page>.py`, holding the page's prose
  (Markdown cells) and code cells. `tools/pages.py` runs the code cells in
  order and writes `results/<page>.md`: each code cell's output (printed
  text, a Markdown table, figures saved as SVG under
  `results/plots/pages/<page>/`, sounds saved as FLAC under
  `results/sounds/pages/<page>/`) followed by the cell's code folded under a
  **Code** line. It writes `notebooks/<page>.ipynb` from the same cells, with
  links rewritten to GitHub, outputs stripped and an "Open in Colab" link.
  A cell marked `[slow]` (a fit, minutes long) is shown on the page but not
  run when the page is built; the notebook runs it. A cell marked
  `[manual]` (tens of minutes, added 2026-12-11 when the ABA page's second
  fit pair took CI past its 30-minute limit per notebook) is shown the same
  way, and the notebook tags it `skip-execution`, so CI skips it too. A
  cell marked `[setup]` (installing the package on Colab) is in the
  notebook only.
- (B) Markdown pages with code snippets copied in by hand: quicker, but
  the snippets can drift from the code that produced the numbers.
- (C) K12 as accepted: the page links its notebook and shows no code.

**Decision.** Cho chose (A) on 2026-12-11. It replaces K12's jupytext
pairing: the script is the one source, and the page and the notebook are
both generated from it. K12's four parts (stimuli, stored run, a fit at the
quick budget, a changed model) stay as the notebook's content.

**What runs when.** The page's code reads stored runs
(`results/data/<ID>/full/`) and draws stimuli, so it runs in seconds; the
fits of a recipe's full run take hours to days and are never rerun to
build a page. CI checks that every committed page and notebook matches its
script (`python tools/pages.py --all --check`, which compares the Markdown
and the notebook; figures and sounds are not compared, since their bytes
depend on library versions) and runs each notebook, slow cells included,
at the quick budget (K13). Edit the script, never the generated page.

**Sample.** The two-notes page (B01 to B04, C01): its B04 section now
redraws the recipe run's table and a figure of the log odds by asynchrony
from `results/data/B04/full/`, shows the stimuli with their cochleagrams
and sounds, and holds the fit and changed-model cells. The older sections
(B01 to B03, C01, the October B04 run) keep their hand-written tables,
since their runs predate the recipes. The other eight pages follow after
Cho has seen the sample.

**Rollout.** Cho merged the sample (PR #170) on 2026-12-11 and asked for
the rest. One pull request per page holding a reference test, each with
its recipe split into the four steps (K11): the mistuned harmonic page
(A08) first, then ABA (C02), the two Shepard pages (P01, P12), online
(O01, O03) and starlings (N03). In A08's split, `run` still fits both
hypotheses from one random-number generator, so its outputs are
unchanged (`verify A08 --quick`: identical). C02's and P01's splits also leave
`run`'s outputs unchanged (`verify C02 --quick` and `verify P01 --quick`:
identical). P01's hypotheses with two starts (sparse spectra) become two
hypotheses named `label [start k]`, and its `compare` adds their evidence
back together (log-sum-exp), as `run` always did. P12's split also leaves `run`'s outputs
unchanged; its `compare` gives each hypothesis's log posterior relative to
the best and P(up), the posterior mass of the hypotheses whose fit moves
up. The online recipes (O01, O03, N03) give the
same four steps with `OnlineHypothesis` values (a name and its whistle
sources); their `fit` runs one hypothesis online over the waveform and
returns its step at each window end, and `run`'s outputs are unchanged
(`verify O01`, `O03` and `N03 --quick`: identical). The online page (O01, O03) reads
the full runs stored in `results/data/O01/full` and `results/data/O03/full`.
O01's 0 st job was stopped by hand once its online run was done (Cho's
choice, 2026-12-19), because its optional `batch@online` check took about
5 hours per triplet; `tools/online/stopped_job.py` adds the `# values:`
line such a job never wrote, rebuilt from the lines it printed (two
decimals), and a `# end:` line saying so. The starlings page (N03) reads `results/data/N03/full`; the
recipe run on the default model gave the first run's numbers to the
printed digits.

## 16. Tolerances across machines for `verify` (K15 to K19), accepted 2026-12-20

**Why.** `verify` (K7) reruns a recipe's jobs and compares every number
with the stored outputs. On the machine and environment that made the
stored outputs it requires identical numbers, which §5 showed they are.
On any other machine it prints the differences and passes, because K4's
tolerances across machines were left to be measured. So today a rerun
on another machine checks only that the same quantities exist (the same
hypotheses, the same names). CI's `verify` job is such a rerun: GitHub's
machine never matches the cloud container that stored the quick outputs,
so it has never judged a number. Cho asked (2026-12-20) for `verify` to
judge reruns on another machine, in three tiers: identical numbers on
the same machine; the same conclusions on another machine; and the
numbers within a measured tolerance, with rows known to be unstable
marked as such instead of failing.

**Terms used in this section.**

- *Log odds* of hypothesis H1 over H2: log evidence of H1 plus its
  structure prior, minus the same for H2, in nats (natural log units).
  Positive favors H1.
- *Scored log odds*: the log odds as the pages and `analyze` read them
  (`readout.log_posterior`): each hypothesis's variational importance
  estimate of the evidence (the ELBO where that is not finite) plus its
  structure prior.
- *ESS*: the effective sample size of an importance estimate, the
  number of its draws that carry the weight (§5). The variational
  importance estimate draws 256 in every recipe job; the importance
  estimate from the Laplace proposal (`importance` in the outputs) draws
  128 at full budget and 32 at quick budget.
- *Floored eigenvalues*: how many eigenvalues of the Hessian at the
  posterior mode the Laplace estimate raised to its floor (§5).
- *Same machine*: the `# run:` records of the stored and new output agree
  on processor, platform, Python, package versions, lock file hash,
  PyTorch's vector code path, and the thread variables
  (`MACHINE_FIELDS` in `__main__.py`).

### Measurement, 2026-12-20

`tools/measurements/cross_machine.py` (new) reads the `# values:` lines of
two folders of outputs of one recipe and reports, for every job in both:
each number's difference by kind; the log odds of every pair of
hypotheses in each job, by estimate, in three groups (*floored differs*:
a Laplace pair where either hypothesis floored a different number of
eigenvalues on the two machines; *ESS < 10*: an importance-based pair
where either hypothesis has ESS under 10 on either machine; *stable*:
the rest), with the largest and median difference and how many change
sign; and the recipe's analysis on both, compared. Two pairs of
machines were measured:

1. **Quick budget, GitHub's CI machine against the cloud container.**
   The quick outputs stored in `results/data/<ID>/quick` (cloud: Intel
   Xeon, Linux, Python 3.13.18) against CI's `verify --quick` run on
   `main` at `3d35cac` (GitHub's Ubuntu runner, Python 3.14), for all
   eight recipes, 11 jobs. CI prints every differing number at full
   precision; the CI outputs were rebuilt from that log and the stored
   outputs.
2. **Full budget, Cho's PC against the cloud container.** 12 jobs of
   A08 and 4 of B04, drawn at random (seed 20261220) from the PC's full
   runs in `results/data/<ID>/full` (AMD Ryzen 5 7600X3D, Windows 11,
   Python 3.14.7), rerun in this container on `main` at `3d35cac`
   (Intel Xeon, Linux, Python 3.13.18, `uv sync --frozen`). Outputs in
   the project files, `cross-machine/` (`ci-quick/` holds the CI outputs rebuilt for comparison 1).

[measured] Results:

| Quantity | Quick, CI vs cloud (11 jobs) | Full, PC vs cloud (A08, 12 jobs) | Full, PC vs cloud (B04, 4 jobs) |
|---|---|---|---|
| Jobs identical in every number | 3 (both C02 jobs, O03) | 0 | 0 |
| Scored log odds, median and largest difference | 0.27 and 2.7 (B04); at most 0.33 elsewhere | 0.85 and 3.3 | 0.53 and 6.5 |
| Scored log odds that change sign | 0 | 0 of 12 | 0 of 32 |
| Laplace log odds, same floored count: largest difference | 3 × 10⁻⁴ | 1.7 (a fit that ended 0.29 apart in log joint) | 0.31 |
| Laplace log odds, floored count differs | 4 pairs, 16 apart, 1 changes sign (B04) | 2 pairs, 36 apart | 4 pairs, 27 apart (whistles: 5 floored on the PC, 2 in the cloud), none changes sign |
| Importance log odds (Laplace proposal) | up to 175 apart | up to 6 × 10⁶ apart, 2 change sign | up to 0.48 apart; 1 infinite on one machine only |
| Online log posterior (O01, one window with a different floored count) | 7.7 apart; window log odds 2.5 apart | not measured | not measured |
| Reference-test verdicts | all "not judged" on both (quick runs cover too few conditions) | not judged (12 of 280 jobs) | not judged |

Two facts from the stored full runs bear on the tiers. [measured, PC
full runs] The scored log odds rest on ESS under 10 almost everywhere:
the share of hypothesis pairs whose two variational estimates both have
ESS of 10 or more is 3% in A08 (of 280 pairs), 0% in B04 (2100), 0% in
C02 (30), 5% in P01 (174) and 0% in P12 (3240). And the importance
estimate from the Laplace proposal (`importance` in the outputs) is not
read by any page or analysis; with ESS near 1 it takes values such as
−6 × 10⁶ nats that differ by orders of magnitude between machines.

What this means: (a) a rule that marks every ESS-under-10 log odds
"unstable" and does not judge it would leave tier 3 judging 0 to 5% of
the numbers the pages read; (b) the scored log odds of single jobs
differed by a median of 0.5 to 0.9 nats and at most 6.5 nats between the
PC and the cloud, without any change of sign, on this sample (44 pairs
in 16 jobs); (c) a quick run judges no reference test,
so a tier 2 that checks only verdicts would check nothing in CI.

### K15. When numbers must be identical

- **(A) Keep today's rule.** Identical numbers are required when the two
  `# run:` records agree on all of `MACHINE_FIELDS`; otherwise tiers 2
  and 3 apply.
- **(B) Loosen it** to the fields that change arithmetic (vector code
  path, package versions, Python, operating system), so that, for
  example, two cloud containers whose kernel builds or clock speeds differ
  (the stored quick outputs come from two such containers) count as one
  machine.

**Recommendation: (A).** Calling a machine "different" when it is the
same only moves the check to tiers 2 and 3, which still judge; calling
it "the same" when it is not would make `verify` fail on differences
that §5 showed are expected. [inference] Both C02 quick jobs and O03's
came out identical on GitHub's machine, so (B) would gain little.

### K16. What counts as a conclusion (tier 2)

- **(A) Each recipe's analysis names its conclusions** as discrete
  values, compared exactly on any machine: each reference test's
  verdict (pass, miss, not judged); the sign of each log odds its
  table shows (per stimulus and seed-mean, or per job where the table
  shows jobs); which hypothesis wins where the table names one (B04,
  P01); for a threshold, the two grid steps it lies between (A08's
  mistuning in %, N03's delay in ms); for P12, which side of 0.5 P(up)
  is on. A sign or a side is "too close to call" and not compared when
  the stored value lies within K18's tolerance of zero (or of 0.5, or of
  a grid step); `verify` lists those.
- **(B) Read the conclusions off the printed table**, as
  `cross_machine.py` does today (the sign of every signed number in it).
  No change to the recipes, but it depends on the table's layout, and a
  number near zero would fail on noise.
- **(C) Only the reference-test verdicts.** Simplest, but a quick run
  judges none (measured above), so CI would check nothing.

**Recommendation: (A).** It states the conclusions in the recipe, where
a reader of the code can see them, and the "too close to call" rule
stops a log odds of 0.2 from failing a rerun because it came out −0.1.

### K17. Which numbers tier 3 judges

- **(A) Every number, unstable ones reported only.** Each number in
  `# values:` is compared with a tolerance for its kind; Laplace
  estimates with a different floored count and importance-based
  estimates with ESS under 10 are reported as "unstable" and do not
  fail. By the measurement, this judges 0 to 5% of the scored log odds.
- **(B) The log odds the pages read, with a looser tolerance where ESS
  is small.** Judge each job's scored log odds for every pair of its
  hypotheses (online recipes: each window's log odds), with one
  tolerance when both estimates have ESS of 10 or more and a larger one
  otherwise. Report, without judging: a Laplace log odds with a
  different floored count (online: a window where either hypothesis's
  floored count differs, and the windows after it); every raw evidence
  value, ESS, log joint and `importance` estimate. Names and derived
  numbers such as thresholds are covered by K16.
- **(C) No tier 3.** Conclusions only.

**Recommendation: (B).** It judges what the results pages say, and it
keeps the "unstable" label of the three tiers for the one case measured to
move a log odds by tens of nats (a different floored count), instead of
for the ESS-under-10 case that covers nearly every number.

### K18. How large the tolerances are, and where they are written

- **(A) Twice the largest difference measured between two machines,
  rounded up to a whole nat**, set separately for quick and full
  budgets and for ESS under 10 and 10 or more, written in one table in
  the package (`sonore_infer/tolerances.py`) with the measurement each
  value comes from; a recipe may override a value, with its reason. From
  the measurement above this gives, for scored log odds: quick, ESS
  under 10: 6 nats (2 × 2.7); full, ESS under 10: 14 nats (2 × 6.5). Where no pair was
  measured (ESS of 10 or more on both sides at full budget, online at
  full budget), the ESS-under-10 value is used until one is.
- **(B) A percentile of a larger sample** (for example the 99th of 100
  or more full jobs across all recipes). More defensible, but about 2
  days of cloud runs.
- **(C) A round number chosen by judgment** (for example 5 nats).

A tolerance of 14 nats on one job's log odds is wide: [measured,
`analyze B04` on the stored full run] the octave's log odds of two notes
over the best one note, mean over seeds, are −21 to −31 nats, so tier 3
alone would let through a change of half that size in one job. Changes that move a conclusion are caught by
tier 2 (K16), which compares the seed means the tables show.

**Recommendation: (A).** It uses the differences already measured and
names them; the factor 2 covers jobs not in the sample, and if a later
rerun on another machine goes beyond it, the new difference is recorded
and the table updated in a pull request that says so. [inference] The
sample (16 full jobs, two recipes) is small; before fixing the values I
would add full jobs of C02 (4), P01 (2), P12 (2), and N03 (4) in the
cloud, about 6 hours on four cores.

### K19. What `verify` does with each outcome

- **(A) Fail on any judged difference.** Exit status 1 when: the names
  differ (as now); numbers differ on the same machine (tier 1); a
  conclusion differs (tier 2); or a judged log odds differs by more
  than its tolerance (tier 3). "Unstable" and "too close to call" lines
  are printed and counted in the summary, and do not fail. CI's
  `verify` job then judges every recipe at the quick budget.
- **(B) Fail on tiers 1 and 2, warn on tier 3.**

**Recommendation: (A).** A rerun that is off by more than twice
anything measured is worth stopping for; if it turns out to be machine
noise, the tolerance table is where that is recorded. The cost is a CI
failure that may need a tolerance raised by hand.

**Order of work, once accepted.** (1) The extra full jobs of K18 in the
cloud, compared with the PC's runs, and the tolerance table. (2)
`Analysis.conclusions` in each of the eight recipes (K16), with a test
that `analyze` of the stored full runs still gives today's verdicts. (3)
`verify`'s three tiers and exit status (K17, K19), with tests on
made-up outputs for each outcome. One pull request each (in the end, all in #187 with the design; see "Built" below).

### Built, 2026-12-20

All three steps of the order of work went into one pull request (#187),
with the design.

**More measurement.** Six more full jobs from the PC's runs were rerun in
the cloud (container, as above): C02's 1 st at 100 ms and 9 st at 83 ms,
and N03's `one` hypothesis at 6 st with 16 ms and 36 ms delays. Four more
(two C02, two P01, two N03) and two P12 jobs were started and stopped
unfinished: a P12 job took about five hours in the container, and the
others ran past the container's two-hour limit for one command. Outputs
in the project files, `cross-machine/C02` and `cross-machine/N03`.
[measured] C02: scored log odds 2.3 apart at most (2 jobs), conclusions
the same. N03: log posteriors 0.17 apart at most (2 jobs), no floored
count different.

**A larger difference at quick budget.** On the first CI run of this
pull request, GitHub's machine reran C02's quick 6 st job and its scored
log odds of one stream over two came out −1449.0 against the stored
−1382.6, 66.4 apart; the next CI run, on another of GitHub's machines,
gave numbers identical to the stored ones. In the stored output, the
one-stream hypothesis's variational estimate rests on an effective sample
size of 1.0 (a single draw of 256 carries the weight), so the estimate is
the log weight of that one draw. [measured, PC full runs] The share of
hypothesis pairs where either estimate has an effective sample size under
2 is 40% in A08, 54% in B04, 37% in C02, 64% in P01 and 65% in P12. By
K18's rule the quick tolerance became 2 × 66.4, rounded up: 133 nats.

**The tolerance table** (`src/sonore_infer/tolerances.py`), each value
twice the largest difference measured, rounded up to a whole nat:

| Numbers | Quick budget | Full budget |
|---|---|---|
| Scored log odds of one job, an estimate with under 10 effective draws | 133 (C02 on GitHub's machine, above) | 14 (6.5, B04, PC vs cloud) |
| Scored log odds, both estimates with 10 or more effective draws | 6 (2.7, 11 quick jobs) | 14 (none measured; the value above) |
| Online log posterior or log odds at one window | 1 (0.007, N03) | 1 (0.17, N03) |

A conclusion is too close to call when its margin is within the largest
scored tolerance of its budget: 133 nats at quick budget, 14 at full.
What this means: at quick budget, tier 3 fails only on a move of more
than 133 nats, and 20 of the 26 conclusions of the stored quick runs
have margins under 133 and are too close to call, so CI's `verify` against
GitHub's machines checks mainly that the same quantities come out, as it
did before. Across machines at full budget, the check has teeth: of the
stored full runs' conclusions, those with margins over 14 nats are
compared. On the machine that made the stored outputs, tier 1 still
requires identical numbers.

**The code.** `Conclusion` (name, value, margin in nats) and
`Analysis.conclusions` in `sonore_infer.recipes`; each recipe's analysis
names its conclusions with the helpers `sign`, `winner`, `shift_margin`
and `with_verdicts` in `recipes/readout.py`. A threshold's margin is the
smallest uniform move of the log odds it is computed from that moves it
into another grid interval; a verdict's margin is the smallest of the
conclusions it rests on. `verify` on another machine judges each job's
scored log odds (`tolerances.judge_numbers`), then the conclusions of the
jobs both runs have (`tolerances.judge_conclusions`), prints the raw
numbers behind any failure, and exits 1 on any failure.
`tests/test_tolerances.py` checks each outcome on made-up outputs, that
every stored full run names its conclusions with one per verdict, and
that `verify` fails when a conclusion flips. Analyzed on the stored
full runs, the verdicts' margins are: test 1 (A08) 2.4, test 2 (C02)
17.3, test 3 (O01) 19.9, test 4 (O03) 37.0, test 5 (O01) 17.6, test 6
(P12) 0.25, test 7 (B04) 31.1, test 8 (P01) 5.1, test 9 (N03) 49.5 nats;
so a rerun on another machine at full budget would compare tests 2, 3,
4, 5, 7, and 9, and list tests 1, 6 and 8 as too close to call.
`tools/measurements/cross_machine.py` now compares the named conclusions
instead of the signs it read off the printed table.
