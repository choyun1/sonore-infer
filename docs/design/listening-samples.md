# Sounds and spectrograms on the results pages — design

<!-- nav: Sounds on the pages; group: Model and testing -->

Status: **accepted by Cho on 2026-12-04** (V1 to V9 as recommended; see
the last section). Decisions are numbered
V1 to V9 (V9 added the same day at Cho's request). A pilot built as recommended is on the
[A05 page](../../results/mistuned-harmonic.md#listen) (now part of the mistuned-harmonic page); nothing else is built.
AI-assisted (Claude); code as of `8c3f772`.

This is the document rewritten on 2026-12-07 to the
[writing rule](../README.md#writing-rule-every-claim-says-what-it-means);
no decision, option, or number changed. The text as accepted, with its
later answers, is kept at
[commit 753953c](https://github.com/choyun1/sonore-infer/blob/753953c/docs/design/listening-samples.md).

## In short

**The problem.** A results page gave numbers (log odds, thresholds) and
plots of them, but a reader could not hear whether the scene the model
settled on sounds like the stimulus, whether the losing hypothesis really
cannot produce the sound, or whether the prior makes sounds like the
stimulus at all.

**What was decided.** Each page gets a Listen section with, for two or
three stimuli near its threshold or boundary: the stimulus, each
hypothesis's best fit and each of its sources alone, and two posterior
draws per hypothesis; and once per page, 12 prior draws (V1, V3, V4, V5).
Every sound comes with the model's own cochleagram on one dB scale per
page (V2), at one fixed gain (V6), in Markdown tables the website gives a
player (V7). A05 first, then the rest family by family (V8). And every
new experiment's stimuli are heard by Cho before it is run (V9).

**What came of it.** Every results page has a Listen section, the last
added in PR #137, in FLAC (lossless compression) rather than WAV, by
Cho's choice of 2026-12-05, which kept every page under its 1 MB budget
with full-length sounds.

## Terms

- **Best fit**: the scene at a hypothesis's posterior mode, the values
  of its latents that the page's evidence was computed from, rendered as
  sound.
- **Posterior draw**: a scene drawn from the model's approximate
  posterior given the stimulus; **prior draw**: a scene drawn from the
  hypothesis's prior, before any sound is heard.
- **Importance-sampling proposal**, **effective sample size**: as in the
  [results index, Terms](../../results/README.md#importance-sampling),
  and [relative-pitch-seeds.md, Terms](relative-pitch-seeds.md#terms).
- **Cochleagram**: as in [design-v1.md, Terms](design-v1.md#terms).
- **Clipping**: a sample beyond the file format's largest value, which
  distorts the sound.

**Why.** Cho (2026-12-04): every experiment page should let the reader hear
draws from the generative process, with spectrograms of typical draws, so
that a result can be checked by ear. A page now gives numbers (log posterior
odds, thresholds), and plots of them. A reader cannot tell from those numbers
whether the scene the model settled on sounds like the stimulus, whether the
losing hypothesis lost because it really cannot produce the sound, or
whether the prior produces sounds like the stimulus at all. Listening to the
stimulus, the fitted scenes and draws from the model answers those three
questions directly, and a listener who hears something the model does not
(or the reverse) has found a concrete disagreement to report.

**How numbers are marked.** **[measured]**: from a committed script, named
next to it. **[estimate]**: my estimate, with its basis.

## Decisions at a glance

| Decision | Accepted (2026-12-04) | What came of it |
|---|---|---|
| V1. What each page gives | (A) For a few stimuli of the experiment: the stimulus; per hypothesis, the best-fit scene and each of its sources alone; per hypothesis, two posterior draws. Once per page: prior draws of each hypothesis | On every results page |
| V2. Which spectrogram | (A) The model's own cochleagram (the representation its likelihood compares), on one dB scale per page | As accepted |
| V3. Which prior draws, and how many | (A) Seeds 0 to 11, none chosen, as one sheet of 12 pictures, the first 3 also as sounds; draws that cannot be rendered are named, not replaced | As accepted |
| V4. Posterior draws | (B) Resampled from the importance-sampling proposal by its weights, with the effective sample size stated | As accepted, the effective sample size stated |
| V5. Which stimuli | (A) Two or three per page: on either side of the page's threshold or decision boundary, and at it | As accepted |
| V6. Sound files and level | (A) 16-bit mono WAV at the model's sampling rate (FLAC since 2026-12-05, see the amendment under V6), one fixed gain for every file; a file that would clip is turned down and the page says by how much | FLAC since 2026-12-05; every page under 1 MB |
| V7. How the page shows them | (A) A "Listen" section of Markdown tables (sound, picture, link to the sound file); the website adds a player to each link | As accepted |
| V8. Rollout | (A) After A05 is reviewed, one page per model family next, then the rest family by family; fitted parameters saved by the experiment scripts from now on | Done 2026-12-05, last page in PR #137 |
| V9. Listening before a run | (A) Every new experiment's design document carries its stimuli as sounds and cochleagrams, and the experiment is not run until Cho has listened to them and said so | In force for new experiments |

---

## V1. What each page gives

Each experiment compares hypotheses (one source against two, harmonic
against harmonic plus whistle, one stream against two). For each stimulus
shown, the candidates are:

1. **The stimulus.**
2. **The best fit of each hypothesis**: the parameters at the posterior mode
   that the page's evidence was computed from, rendered by the model's
   renderer. This is the sound the model "thinks it heard" under that
   hypothesis. Comparing it with the stimulus shows what the hypothesis
   gets wrong.
3. **Each source of a best fit, alone.** This is what the model would say
   each source sounds like if the reader could hear them separately: for
   example, at 20% mistuning the whistle alone is the mistuned harmonic.
4. **Posterior draws**: other scenes the model considers likely given the
   stimulus (V4). They show how tightly the stimulus constrains the scene.
5. **Prior draws**: scenes the hypothesis produces before hearing anything
   (V3). They show what kind of sounds the model expects, and so whether a
   hypothesis loses because of its prior.

- **(A) All five** (recommended). Measured on the pilot: 33 sounds and 35
  pictures for three stimuli, 0.92 MB in all (V6).
- (B) Stimulus and best fits only (1 to 3). About a third of the files; no
  way to hear the prior or the spread of the posterior.
- (C) Prior draws only. What Cho asked for literally, but it does not show
  what the model concluded about the experiment's stimuli.

## V2. Which spectrogram

- **(A) The model's own cochleagram** (recommended): the experiment's
  front end (for A05, BASS's FFT cochleagram: 64 channels from 20 to
  9423 Hz, 25 ms windows every 10 ms, in dB, floored at 20 dB). This is the
  picture the likelihood compares, so a difference between the stimulus's
  picture and a fit's picture is a difference the model is charged for, and
  anything at the 20 dB floor is invisible to the model. Every picture on a
  page uses the same color scale (pilot: 20 to 80 dB), so colors compare
  across pictures.
- (B) An ordinary short-time Fourier spectrogram (linear frequency, no
  floor). Familiar, and it shows detail the cochleagram drops (fine
  frequency, for example), but it is not what the model sees.
- (C) Both. Twice the pictures.

Pictures are small SVG files with an embedded PNG image of the levels and
drawn axes, 2 to 5 KB each [measured, pilot], made with numpy and the
standard library only (`tools/samples/sound_files.py`).

## V3. Which prior draws, and how many

"Typical" draws can be meant two ways: draws not chosen by anyone, or draws
selected for being representative. Selection needs a criterion (for
example, draws whose log prior density is near the median over many draws),
and any criterion hides the draws it rejects, which are often the ones that
show what is wrong with a prior.

- **(A) Unselected draws, seeds 0 to 11** (recommended), shown as one sheet
  of 12 cochleagrams per hypothesis, the first 3 also as sounds. A draw that
  cannot be rendered is named on the page, not replaced by the next seed.
  For pages where a count says more than 12 draws can (the pilot), a
  census over 300 seeds is given in numbers
  (`tools/samples/prior_census.py`).
- (B) Draws selected by a criterion such as log prior density near its
  median over 1000 draws.
- (C) Draws picked by hand.

The draws are made in the stimulus's own time window, because that is the
prior the evidence integrates over. The pilot shows why this matters
[measured, `prior_census.py`, seeds 0 to 299]: under the one-source prior
for A05's 0.5 s window, 14 of 300 draws cannot be rendered (an f0 that puts
the 12th harmonic above the 10 kHz Nyquist frequency, where the spectrum
prior is undefined), 71 of the 286 rendered draws rise above the
cochleagram's 20 dB floor in fewer than 5 windows (50 ms), and 112 of the 286 are loud
enough to clip at the fixed gain of V6 (the level prior reaches 115 dB in
seed 2). This is itself a finding to be read against the planned priors
from natural sound statistics (PR #120): the paper's prior puts most of its
mass on sounds unlike the stimuli it is tested with.

## V4. Posterior draws

The evidence estimates already define an approximate posterior: a Gaussian
proposal (the Laplace Gaussian at the mode; for pages that used it, the
variational Gaussian) and importance weights, each weight being
p(stimulus, parameters) divided by the proposal's density at those
parameters.

- (A) Draws from the Gaussian proposal itself. Cheap, but the Gaussian can
  be far wider than the posterior in directions the stimulus barely
  constrains. In the pilot, at 0% mistuning, a Laplace draw of harmonic plus
  whistle had a whistle at 200 Hz that saturated the pilot's 80 dB color
  scale, at least 20 dB above the stimulus's components in the cochleagram;
  the importance weights give such a draw almost no weight.
- **(B) Draws resampled by importance weight** (recommended): 128 proposals
  (the number A05's evidence uses), 2 picked with probability proportional
  to weight. These are the draws the importance-sampling estimate actually
  relies on. The page states the effective sample size, 1 / Σ w², the number
  of equally weighted draws the weights are worth; in the pilot it was 1.6
  to 6.4 of 128 [measured], so the two picks are often near-copies or the
  same draw, and the page says so.
- (C) No posterior draws; best fits only.

*Implementation note (2026-12-04, after acceptance).* The pilot drew its
own 128 proposals. The scripts now pick from the evidence estimate's own
importance draws, which `log_evidence` and `variational_evidence` return
with their log weights, so the picked draws are exactly ones the page's
estimate used, and a page with variational evidence picks from the
variational proposal. A05 rerun this way: effective sample sizes 1.1 to
10.6 of 128 [measured, `results/sounds/A05/manifest.txt`].

## V5. Which stimuli

- **(A) Two or three per page** (recommended), chosen by the page's own
  result before listening: one where the model clearly favors each
  hypothesis and one at the threshold or boundary. Pilot: 200 Hz,
  harmonic 1 mistuned by 0, 8 and 20% (A05's threshold is 8.2%; log
  posterior odds −20.6, −0.8 and 117.0).
- (B) Every condition on the page. A05 alone has 225; too many to hear or
  store.
- (C) One per page. Hearing one stimulus does not show what changes across
  the threshold.

## V6. Sound files and level

- **(A) 16-bit mono WAV at the model's sampling rate (20 kHz for the scene
  model), at one fixed gain for every file in the repository**
  (recommended): a sinusoid at 100 dB in the model's units peaks at digital
  full scale, so a 60 dB component peaks 40 dB below it and the 12-component
  stimuli about 18 dB below. Files then differ in loudness exactly as the
  model's sounds differ in level, so a quiet fit sounds quiet. A file whose
  peak would pass full scale is turned down to full scale, and the page
  says by how many dB. WAV plays in every browser and needs no encoder.
  0.5 s is 20 KB [measured].
- (B) Each file normalized to the same peak. Every file is audible, but
  level differences, which the model infers, are lost.
- (C) A compressed format (Ogg Opus or MP3). About a tenth of the size
  [estimate, from typical bit rates of 32 to 64 kbit/s against WAV's 320],
  but the codec alters exactly the fine detail an ear test listens for
  (a mistuned harmonic near threshold), and it needs an encoder.

**Size budget.** The pilot is 0.92 MB for 0.5 s stimuli. Pages with longer
stimuli (ABA sequences of several seconds, the online runs, the starling
sequences) would be 5 to 20 times larger per sound [estimate, from their
durations]. Recommended budget: at most 1 MB per page, met by fewer
stimuli or shorter excerpts where needed, and about 30 MB for all pages
[estimate, 37 pages]. results/data is 18 MB now.

**Amendment, 2026-12-05: FLAC instead of WAV.** The first rollout 
(PR #126) went over the budget on the long stimuli: C02 (3.1 s sequences)
2.9 MB with the silence after the last tone cut, N03 (7.41 s) 4.6 MB.
Cho asked whether compression was available. FLAC is lossless: it stores
the same 16-bit samples as the WAV file, so it does not have option (C)'s
problem of altering what the ear test listens for. Measured on the files
then committed, FLAC is a tenth to a fifteenth of WAV's size (C02 2.39 MB
of WAV to 0.23 MB, N03 4.15 to 0.31 MB, P03 0.82 to 0.13 MB), since these
sounds are mostly silence and pure tones. Every page so far is now under
1 MB including its pictures (0.5 to 0.9 MB), with no excerpts: C02's
files are back to the whole 3.1 s. FLAC plays in the website's players in
current Chrome, Firefox, Edge, and Safari; on GitHub the links download the
file, which common players open. The writer is `write_flac` in
`tools/samples/sound_files.py`, using soundfile (libsndfile), which sonore
already requires. Gain, clipping rule and sampling rate are unchanged.

## V7. How the page shows them

- **(A) A "Listen" section, after Plots** (recommended): per stimulus, a
  Markdown table with one row per sound: what it is, its cochleagram, and a
  plain link to its sound file (FLAC, see V6). GitHub removes audio players from Markdown,
  so on GitHub the links download the files. On the website, a short script
  (`website/assets/listen.js`) puts a player before every link to a FLAC
  (or WAV) file. Sounds and pictures live in `results/sounds/<ID>/`, with a
  `manifest.txt` listing each file, what it is, and its turn-down.
- (B) Raw HTML `<audio>` tags in the Markdown. Players on the website
  without a script, but nothing at all on GitHub, and the site build would
  have to rewrite the tags' paths.

The section is generated by a script per experiment under `tools/samples/`
that refits the shown stimuli exactly as the experiment did and checks that
the log odds match the committed ones.

## V8. Rollout

The scripts behind most pages do not save fitted parameters, only evidence
and odds, so every page needs its shown stimuli refitted. For A05 that took
85 s on the cloud machine [measured]. Other pages differ:

- Scene model, batch fits (A, B, C01, C03, P, T01): the same pattern as
  the pilot. T01's correlogram term makes fits about 5.7 times slower.
- Long or online runs (C02 ABA, O01 to O03, N01, N03): fits of minutes to
  hours per stimulus; the cloud may do one stimulus per page, otherwise
  Cho's PC.
- Source-and-room model (R01, R02): a different renderer
  (`sourceroom.py`), so its own script.
- Pages that compare against BASS's own code (A06) or only measure speed
  (O02): sounds of the stimulus only, or none.

- **(A) Review A05 first, then one page per family (B04, C02, P03, R01,
  N03), then the rest family by family**, each family in its own PR
  (recommended). From now on the experiment scripts also save each fit's
  parameters (a small file per stimulus), so later sounds need no refit.
- (B) All pages in one PR. One review, but large, and a change of mind on
  V1 to V7 after seeing it would redo everything.

This document is listed in the table in [docs/README.md](../README.md).
Once V1 to V9 are accepted, the convention goes into
[results/README.md](../../results/README.md) ("Conventions on every page"),
and V9 into the design-document pattern described at the top of
docs/README.md.

## V9. Listening before a run

Cho (2026-12-04): before any experiment is run, generate its stimuli so
that Cho can listen to them. The sections above put sounds on a page after
the run; this decision checks the stimulus before any compute is spent on
it. A wrong stimulus (a component at the wrong frequency, a level that
clips, a sequence with the wrong timing) is then caught by ear before the
model is fitted to it, instead of after hours of runs on Cho's PC.

- **(A) A required "Stimuli" section in every new experiment's design
  document, and a gate on the run** (recommended). The section has one row
  per stimulus condition that the experiment will use, or, where there are
  many, the conditions at the ends of each swept parameter and one in the
  middle: the call that makes it, its cochleagram, and its sound file. The
  files are made with `tools/samples/preview_stimulus.py`, which takes any
  stimulus function that returns a sonore `Sound` and its arguments, and
  writes the FLAC file and the picture with the same gain and dB scale as
  the Listen sections (V2, V6). They go in `docs/design/sounds/<document
  name>/`, so the website shows them with a player beside the design
  document. The experiment's thread does not start the runs until Cho has
  written that the stimuli sound right (or what is wrong with them); the
  design document's "Accepted" section records the date.
- (B) The same section, without the gate. Cheaper in waiting time, but a
  stimulus nobody has listened to can still be run.
- (C) Stimuli only on the results page after the run (V1 alone).

An example of the section, for the buildup ABA sequence that O01 uses (4 triplets, B
6 semitones above A; 2.0 s with its padding, 80 KB):

| Stimulus | Cochleagram | Listen |
| --- | --- | --- |
| `buildup_stimulus(triplets=4, semitones=6)` | ![aba-6st-4triplets](sounds/listening-samples/aba-6st-4triplets.svg) | [aba-6st-4triplets.flac](sounds/listening-samples/aba-6st-4triplets.flac) |

made by

```
python tools/samples/preview_stimulus.py sonore_infer.stimuli.buildup:buildup_stimulus \
    triplets=4 semitones=6 --name aba-6st-4triplets --out docs/design/sounds/listening-samples
```

For experiments that are designed in a thread without a design document
(a rerun with a new option, a new seed), the thread posts the same files in
its reply before the run, with the same gate.

## Accepted

Cho accepted V1 to V9 as recommended on 2026-12-04, after hearing the
A05 pilot, and merged PR #122. On 2026-12-05 the sound files changed
from WAV to lossless FLAC after Cho asked about compression (amendment
under V6).
