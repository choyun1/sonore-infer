# Documentation

Every design document follows the same pattern. It opens with "In short",
a paragraph on the problem and one on what is proposed, and "Terms", which
defines the words a reader outside the topic would not know. Then come
numbered decisions with options and a recommendation, and a record of what
Cho accepted and when. Once a decision is built, it gets a dated "What came
of it" line, and a later change adds a new dated line instead of rewriting
the old one. A design document names its GitHub issue under its title, and
it has one adversarial review (a fresh reviewer who tries to break it, with
evidence for each objection) before it goes to Cho; the pull request lists
what the review found and what was fixed. Code and docstrings state the
reason for a design choice in plain words, so they read without the design
documents; the decision's label may follow the reason as a pointer, with
its document named, for example "(milestone-c.md, C3 (B))" (Cho,
2026-12-12, the same rule as in sonore and sonore-sketch). A bare label in
place of a reason is rewritten when its file is next edited. Every document, design or
results, follows the [writing rule](#writing-rule-every-claim-says-what-it-means) below.
A design document that introduces an experiment also has a **Stimuli**
section: each stimulus it will use (or, for a sweep, both ends and one in
the middle) as a FLAC file and a cochleagram, made with
`tools/samples/preview_stimulus.py`, and the experiment is not run until Cho
has listened to them and said they are right
([listening-samples V9](design/listening-samples.md#v9-listening-before-a-run)).
Under its title, each document has a line such as
`<!-- nav: Listener noise; group: Relative pitch -->`, hidden on GitHub
and on the site, which gives its short name and group in the website's
menu ([website/README.md](../website/README.md)); a results page has the
same line with its short name only.

[overview.md](overview.md) says what the project is for and how it is
built, and [methods.md](methods.md) defines the models and the inference
engine mathematically. Both are also the first pages of the project
website (see [`website/`](../website/README.md)).

## Writing rule: every claim says what it means

Applies to every document in the repository: design documents, results
pages, overview, methods, READMEs (Cho, 2026-12-04). Each claim:

1. **Defines its quantities.** Say what a number is and its units: log odds
   of what over what, a threshold in % of f0, a p-value of which
   comparison. Define a term the first time it is used on the page
   (lesion, closed form, held out, prior on what).
2. **Names the comparison and the test.** What was compared with what,
   on which conditions, by which measure or statistical test, and where
   it comes from (a script, a results page, a section or figure of a
   paper).
3. **Says what the result means for this project.** What it changes,
   supports or rules out here, and its limits.
4. **Is plain.** No sentences written to sound like maxims (for example
   "a gain on one result does not pay for a loss on another"); say the
   concrete thing instead ("a change that fixes one result and breaks
   another is not kept").

Example. Not: "Uniform instead of fitted GP priors did not change the
aggregate match to listeners (p = 0.30)." But: what was made uniform (the
prior on each source's GP variance and lengthscale), what the match is
(the paper's dissimilarity, averaged over 12 experiments), what the
p-value tests (a bootstrap of the difference between the two models),
and what follows for us.

Text for readers outside the project (the website's pages, the results
pages, and the READMEs) is also written plainly, as a researcher explains
something to a student (Cho, 2026-12-30):

- It uses complete sentences, with no verbless fragments or taglines. A
  caption says "The top panel shows ..." or "This plays ...", not "Top:
  ..." or "440 Hz: ...".
- A heading says what its section covers ("Pitch of short tones"), not a
  catchy phrase ("Hear it first").
- It avoids balanced parallel lines, short punchy tails after a colon,
  rhetorical questions, and lists whose entries all start the same way.
- It says each thing once. A page's opening is not repeated in a list of
  its sections and again in a summary.
- Notes on when a checker last ran stay in the design documents.

Everywhere, spelling is American (behavior, color, center, analyze), and a
list of three or more items has a comma before its final "and" or "or"
(the Oxford comma: "pitch, loudness, and timbre"). Quoted text, titles, and
outside names keep their own spelling and punctuation.

## Design documents, by direction

The project has seven directions, and six documents cut across them. They share the package (whose modules are
arranged by what they are, not by direction; see the main README), but each
has its own design documents, tools and results.

| Direction | Document | Decisions | Accepted |
|---|---|---|---|
| **Reproducing the paper's model (BASS)** and testing it on new stimuli | [design/design-v1.md](design/design-v1.md): the project as a whole, and milestone (a), the mistuned harmonic | D1-D8 | 2026-10-05 |
| | [design/bass-code-check.md](design/bass-code-check.md): three items from design-v1 §1.1 checked against BASS's code at 48e3755 | none | n/a |
| | [design/milestone-b.md](design/milestone-b.md): milestone (b), two simultaneous notes | B1-B6 | 2026-10-07 |
| **Our own scene grammar** | [design/milestone-c.md](design/milestone-c.md): milestone (c), several events per source, inferred GP kernels, search over structures, ABA streaming | C1-C11 | 2026-10-11 |
| **Online inference** | [design/online.md](design/online.md): evidence accumulated window by window, and a phone-app roadmap | O1-O10 | 2026-10-13, O10 2026-10-14 |
| | [design/online-realtime.md](design/online-realtime.md): what real time would take, measured on the buildup runs | none | n/a |
| | [design/online-speed.md](design/online-speed.md): faster online inference, each change checked against O1 | S1-S6 | 2026-10-15 |
| | [design/order-effects.md](design/order-effects.md): reset after silence and the previous trial's context, run online | E1-E7 | 2026-10-28 |
| | [design/order-effects-reset.md](design/order-effects-reset.md): why the model resets wrongly after silence (experiment O03), and the reset rule | E8-E13 | 2026-11-02 |
| | [design/online-checks.md](design/online-checks.md): batch fits of long prefixes to check the online identical-tones result, with a batch Laplace Hessian built from the scene's structure | Y1-Y3 | Y1 2026-12-20; Y2, Y3 2026-12-31 |
| | [design/live-input.md](design/live-input.md): what sonore 0.10.0's streams give the online work, with the upgrade's check that no stimulus changes | L1-L3 | 2026-10-29 |
| **Source and room** | [design/source-reverb.md](design/source-reverb.md): a random spectrogram and its room's RT60, inferred together | R1-R8 | 2026-10-10 |
| **Relative pitch** | [design/relative-pitch.md](design/relative-pitch.md): direction of pitch change between Shepard tones (Shepard, 1964) | P1-P9 | 2026-10-18 |
| | [design/relative-pitch-prior.md](design/relative-pitch-prior.md): sparse harmonic spectra and a lower f0 floor, after experiments P01 and P02 | P10-P14 | 2026-10-18 |
| | [design/relative-pitch-listeners.md](design/relative-pitch-listeners.md): decision noise and lapse fitted to Shepard's listener groups, after experiments P03 and P08 | P15-P18 | 2026-10-28 |
| | [design/relative-pitch-dominance.md](design/relative-pitch-dominance.md): a hearing threshold and spectral dominance in the likelihood, after experiment P09, and their check on earlier results | P19-P23 | 2026-10-28, P22-P23 2026-10-30 |
| | [design/relative-pitch-group-iii.md](design/relative-pitch-group-iii.md): Group III's errors at small steps as noise on the heard interval, after experiment P09 | P24-P26 | 2026-11-02 |
| | [design/relative-pitch-seeds.md](design/relative-pitch-seeds.md): Shepard pairs on other seeds, run as experiment P12 | P27 | 2026-11-01 |
| **Timing in the likelihood** | [design/timing-likelihood.md](design/timing-likelihood.md): a likelihood that keeps timing (a correlogram), tested on the mistuned harmonic and the minor-third complex | T1-T7 | 2026-12-01 |
| **Other species** | [design/other-species.md](design/other-species.md): the same engine with another species as the observer, starting with European starlings hearing ABA sequences | N1-N8 | 2026-12-01 |
| **Testing the model** (across directions) | [design/model-testing.md](design/model-testing.md): what "the model" is (the default configuration, with a register of parts marked BASS or added), what may justify changing it, and nine reference tests every change is checked on | G1-G3, G12 | 2026-12-04 |
| | [design/sound-statistics.md](design/sound-statistics.md): the event-timing prior measured from speech, music, everyday and bird recordings, held-out tests of its form, and what it means for current work; a second candidate, the number of sources and their lifetimes | G4-G11, G13 | 2026-12-05 |
| **Listening** (across directions) | [design/listening-samples.md](design/listening-samples.md): sounds and cochleagrams on every results page (stimulus, best fits, posterior and prior draws), and every experiment's stimuli listened to by Cho before it runs | V1-V9 | 2026-12-04 |
| **Experiments as recipes** (across directions) | [design/model-library.md](design/model-library.md): the package as a model-building library, each experiment a recipe (a value holding its stimuli, model, inference and analysis), and what reproducing a result exactly takes, with `verify`'s tolerances across machines | K1-K19 | K1-K10 2026-12-05, K11-K14 2026-12-11, K15-K19 2026-12-20 |
| **Checking the evidence** (across directions) | [design/evidence-check.md](design/evidence-check.md): NUTS draws from the posterior of each hypothesis, turned into evidence by bridge sampling and into odds by a product-space sampler, as a check on the Laplace, importance and variational estimates, piloted on two-notes stimuli | X1-X10 | 2026-12-11 |
| **Noise source** (across directions) | [design/noise-source.md](design/noise-source.md): the paper's third source kind, an aperiodic sound with a level over time and a spectral shape, its prior from Table A.2, how it enters the likelihood without the frozen-sample penalty, how the search offers it, and how the reference tests are rechecked | U1-U8 | 2026-12-30 (U4 as option (D)) |

## Names used across the code

- **Milestones (a), (b), (c)**: the mistuned harmonic (App. C.6 of the
  paper), two simultaneous notes, and the scene grammar with ABA streaming
  (App. C.10). Defined in design-v1 D3 and the milestone documents.
- **Experiments (a) and (b)** in `tools/source_room/recovery.py` and
  `tools/source_room/atypical_rooms.py` are the two experiments of source-reverb.md R7,
  not milestones (a) and (b).
- **Decision numbers** carry the letter of their document: D (design-v1),
  B (milestone-b), R (source-reverb), C (milestone-c), O (online),
  S (online-speed), E (order-effects, E1-E7; order-effects-reset, E8-E13), L (live-input), P (relative-pitch),
  N (other-species), T (timing-likelihood), G (model-testing, G1-G3 and G12; sound-statistics, G4-G11 and G13),
  V (listening-samples), K (model-library), X (evidence-check), Y (online-checks),
  U (noise-source).
- **Experiment IDs** have two digits (A01–A08, B01–B04, C01–C03, N01, N03,
  O01–O03, P01–P13, R01, R02, T01, U01, U02; pages in [`results/`](../results/README.md)) and share
  letters with decision numbers, which have none (B1),
  so outside their own document both are written with their word: "experiment B01" is a result
  page, "decision B1" is a section of milestone-b.md. Inside a design
  document a bare number is one of its decisions; on a result page a bare
  ID is an experiment.

## Running and recording experiments

`pip install -e .` alone installs the differentiable core (NumPy, SciPy,
and torch). The `stimuli` extra adds sonore, which makes the stimuli and
serves as the test oracle, and the `dev` extra adds sonore, Pyro, and the
test and lint tools. The core never imports sonore, and
`tests/test_layers.py` checks this.

A run whose results go on a results page installs the exact versions in
`uv.lock`, resolved for Linux and Windows, with
`uv sync --frozen --extra dev`, so that the environment can be rebuilt
exactly (model-library.md, K6). Every experiment tool prints a `# run:`
line before its results, giving the command, git commit, package versions,
lock file, processor, and threads, and a `# end:` line after them
(`src/sonore_infer/provenance.py`; model-library.md, K5).

Each of the nine reference tests is a recipe, A08, B04, C02, O01, O03, P01,
P12, and N03 (O01 holds two tests), in `src/sonore_infer/recipes/`
(model-library.md, K1, K7, and K8). Recipes U01 and U02, the tone-in-noise test of
the noise source ([noise-source.md](design/noise-source.md)) in two passes, are run the
same way but are not among the nine.

CI runs the tests on Linux with Python 3.11 and 3.14, and on Windows with
Python 3.14, where it leaves out the tests marked slow. A pull request that
changes only Markdown, other than `docs/methods.md`, skips the tests, the
recipe checks, and the notebooks (`tools/ci_changes.py`).
