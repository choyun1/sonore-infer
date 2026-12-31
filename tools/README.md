# tools

Standalone scripts. Each one's docstring says what it does, how to run it
and what it prints; numbers in the design documents cite the script that
measured them. Most need the `stimuli` extra (sonore).

A script is defined by the experiment it runs, so the scripts are in one
folder per direction of the project, as sonore's philosophy puts it,
"folders follow meaning". The package in `src/` is not split this way,
because its modules serve every direction. Run each script from the
repository root, for example `python tools/grammar/compare_aba.py`.

| Folder | Direction |
|---|---|
| `bass/` | Milestones (a) and (b): the paper's model (BASS) on the mistuned harmonic and on two notes |
| `grammar/` | Milestone (c): scene grammar |
| `source_room/` | Source and room |
| `online/` | Online inference |
| `measurements/` | Measurements of the cochleagram and the machine, and readings of the paper |
| `relative_pitch/` | Relative pitch from Shepard tones |
| `other_species/` | Other species: the starlings' time-shift task |
| `rhythm/` | Candidate timing (rhythm) priors scored in closed form |
| `corpora/` | Lists of the recordings for the corpus pilot (sound-statistics G4 to G11); no audio |
| `samples/` | Sounds and cochleagram pictures for the results pages' Listen sections and the design documents' Stimuli sections |
| (top level) | `ci_changes.py` (whether a change needs CI's slow jobs), `results_plots.py`, `run_seeds.py` and `model_diagrams.py` (the plate diagrams of docs/methods.md, and each experiment's model with its differences from the default marked, in `results/plots/models/<ID>.svg`), which serve several directions |

In sonore's terms (its docs/design/philosophy.md), the scripts that import
`sonore_infer` measure what this package does; none of them is an
independent check of it. `table_a2_quartiles.py` and `rt60_prior_fit.py` do
not import the package.

## Milestone (a): the mistuned harmonic (App. C.6)

| Script | What it does |
|---|---|
| `bass/fit_mistuned_harmonic.py` | First step: best fits of one source and of two, without priors |
| `bass/compare_mistuned_harmonic.py` | One source or two by marginal likelihood. Its flags add the model's parts one at a time (FFT cochleagram, inferred timing, trajectories), as the steps of milestone (a) were run |
| `bass/scene_mistuned_harmonic.py` | The full model of the previous script re-run through `sonore_infer.scene`, printing the same table so the two can be compared line by line; `--cochleagram gammatone` and `--correlogram` add the options of design timing-likelihood (T2 to T7) |
| `bass/mistuning_thresholds.py` | Thresholds (Eqn 2) from the output of `compare_mistuned_harmonic.py` |
| `bass/variational_thresholds.py` | Thresholds (Eqn 2) by all four evidence estimates, from `scene_mistuned_harmonic.py` run with `--variational-steps` |
| `bass/sparse_options.py` | The relative-pitch-prior options (sparse spectra, a lower f0 floor) for the milestone (a) and (b) tools, scoring each start's mode separately (decision P14) |

## Milestone (b): two simultaneous notes

| Script | What it does |
|---|---|
| `bass/compare_two_notes.py` | One note or two (or one plus whistles) by marginal likelihood |
| `bass/two_notes_summary.py` | Log-odds and threshold tables from `compare_two_notes.py` outputs |
| `run_seeds.py` | Re-runs milestones (a) and (b) for more seeds, the ABA map (`--only aba`) and experiment N01 (`--only n01`), in parallel and resumably |

## Milestone (c): scene grammar

| Script | What it does |
|---|---|
| `grammar/compare_aba.py` | One stream or two for an ABA sequence by marginal likelihood (App. C.10); with `--stimulus time-shift`, for Itatani & Klump's starling stimuli (experiment N01) |
| `grammar/aba_map.py` | The ABA map of log odds from `compare_aba.py` outputs, combining reruns of one hypothesis, one table per A frequency (N01) |
| `grammar/aba_fit_steps.py` | How far one ABA hypothesis's fit has got after a given number of Adam steps |
| `grammar/search_scene.py` | Searches for a stimulus's best hypothesis without being given its structure (decisions C9, C10) |
| `grammar/search_starts.py` | Fits the search's two-note hypothesis to the just fifth (0 ms) from one of five starts |

## Source and room (docs/design/source-reverb.md)

| Script | What it does |
|---|---|
| `source_room/rt60_prior_fit.py` | RT60 prior and typical DRR from Traer & McDermott's IR survey (decisions R2, R8) |
| `source_room/room_gain_error.py` | Measures `RoomGain` against `synth_ir` renders (decision R3) |
| `source_room/block_power_error.py` | Measures `BlockPower`'s expected energies against sonore renders (decisions R3-R4) |
| `source_room/likelihood_slices.py` | Likelihood along one parameter at a time through the truth (decisions R4-R5) |
| `source_room/recovery.py` | Experiment (a) of decision R7: recover RT60 and the source's statistics |
| `source_room/atypical_rooms.py` | Experiment (b) of decision R7: the model heard through atypical rooms |

## Result pages (results/)

| Script | What it does |
|---|---|
| `results_plots.py` | Draws the SVG plots in `results/plots/` from the committed outputs in `results/data/` |
| `samples/mistuned_harmonic_samples.py` | Sounds (FLAC) and cochleagram pictures for A05's Listen section, in `results/sounds/A05/`: stimuli, best fits, posterior and prior draws (design listening-samples) |
| `samples/constant_mistuned_samples.py` | The same for A01 to A04 (the mistuned harmonic with constant-frequency sources, each page's cochleagram and whistle timing), in `results/sounds/<ID>/` |
| `samples/two_notes_samples.py` | The same for B04 (octave 0 and 240 ms, just fifth 0 ms), one process per stimulus, in `results/sounds/B04/`; with `--steps`, `--sigma` and `--variational-steps 0`, for B01 and B03 |
| `samples/aba_samples.py` | The same for C02 (ABA sequences), one process per stimulus and hypothesis, in `results/sounds/C02/`; with `--a-freq`, for N01 (the birds' triplets) |
| `samples/shepard_pair_samples.py` | The same for P03 (Shepard pairs from tone 1), one process per pair and hypothesis family, in `results/sounds/P03/`; with `--octave`, for P08 |
| `samples/shepard_tone_samples.py` | The same for P01, P02, P05 and P06 (one Shepard tone): the ten tones, and chosen hypotheses of `relative_pitch/one_tone.py` fitted with its options |
| `samples/source_room_samples.py` | The same for R01 (source and room), one process per true RT60, with band-energy pictures instead of cochleagrams, in `results/sounds/R01/`; with `--room`, for R02's atypical rooms |
| `samples/time_shift_samples.py` | The same for N03 (the starlings' time-shift task, run online): stimuli, the final online fit per hypothesis and prior draws, in `results/sounds/N03/` |
| `samples/online_samples.py` | The same for O01 and O02 (buildup of streaming, run online at O02's defaults), in `results/sounds/O01/` |
| `samples/order_samples.py` | The same for O03 (reset after silence): the stimuli, and the online fits of Beauvois & Meddis's test alone, in `results/sounds/O03/` |
| `samples/correlogram_samples.py` | The same for T01 (a correlogram term in the likelihood), one process per mistuning and term, in `results/sounds/T01/` |
| `samples/search_samples.py` | The same for C03: runs the structure search on one stimulus and renders its five finalists, in `results/sounds/C03/` |
| `samples/listen_tables.py` | Prints a Listen section's Markdown tables from the manifests in `results/sounds/<ID>/` |
| `samples/listening.py` | What the sample scripts share: prior draws by seed, posterior draws picked by importance weight, and the writer of sounds, pictures, sheets and manifests |
| `samples/prior_census.py` | Counts how much of each prior draw of the mistuned harmonic's hypotheses the model can see, and how many would clip |
| `samples/preview_stimulus.py` | One stimulus from any stimulus function as a FLAC file and a cochleagram picture, for a design document's Stimuli section before a run (design listening-samples V9) |
| `samples/sound_files.py` | The FLAC, cochleagram-picture and contact-sheet writers the sample scripts use |
| `samples/option_mistuned_samples.py` | The same for P07, P10 and P13 (the mistuned harmonic with the relative-pitch and hearing options), in `results/sounds/<ID>/` |

## Relative pitch (docs/design/relative-pitch.md)

| Script | What it does |
|---|---|
| `relative_pitch/one_tone.py` | How the model hears one Shepard tone: one harmonic source per octave reading, or whistles (P01, P02, P05, P06) |
| `relative_pitch/combine_starts.py` | One log posterior per tone and hypothesis from `one_tone.py` outputs fitted from several starts |
| `relative_pitch/search_tone.py` | The scene search (`grammar/search_scene.py`) on one Shepard tone, as a check on `one_tone.py`'s hypotheses |
| `relative_pitch/pair.py` | Whether a pair of Shepard tones is heard going up or down (P03, P08) |
| `relative_pitch/pair_summary.py` | P(up) per pair from `pair.py` outputs, beside Shepard's listeners (Fig. 3) |
| `relative_pitch/decompose.py` | Where a pair's up and down hypotheses differ, term by term (P09) |
| `relative_pitch/listener_noise.py` | Decision noise and lapse on the model's log odds fitted to Shepard's groups, and interval noise (P09, P11) |
| `relative_pitch/run_seeds.py` | Reruns P09's pairs with both options on several seeds (decision P27, P12) |
| `relative_pitch/average_seeds.py` | Averages `pair.py` outputs over seeds (P12) |

## Online inference (docs/design/online.md)

| Script | What it does |
|---|---|
| `online/online_buildup.py` | Buildup of streaming (App. C.11) in one online pass, against batch fits at each triplet's end |
| `online/leaky_odds.py` | Leaky log odds (decision O10) from `online_buildup.py` outputs, no new inference |
| `online/online_reset.py` | Reset of streaming after silence: Beauvois & Meddis (1997) and Cusack et al. (2004) sequences online, with restart hypotheses (order-effects E3) |
| `online/reset_summary.py` | O03's numbers from `online_reset.py` outputs: evidence over the test, leaky decision, restart gains, second sequence against the first, no new inference |
| `online/reset_rest_check.py` | Order-effects E8's diagnostic: `online_reset.py` with rests longer than a cutoff left out of the rhythm prior |
| `online/stopped_job.py` | Closes the output of an O01 job stopped by hand before its `# values:` line: adds that line, rebuilt from the printed window lines (two decimals), and a `# end:` line saying so; no new inference |
| `online/online_cost.py` | Where an online window's time goes (render, cochleagram, prior, Adam step, Hessian) as the sound grows |

## Measurements of the cochleagram, and readings of the paper

| Script | What it does |
|---|---|
| `measurements/channel_bandwidths.py` | Measures the effective bandwidth of the cochleagram's channels, gammatone against FFT |
| `measurements/table_a2_quartiles.py` | Which reading of Table A.2's parameters reproduces its quartiles (decision C3) |
| `measurements/sonore_stimuli.py` | Writes every stimulus made with sonore to a file, and compares two such files, to check a sonore upgrade |
| `measurements/tone_in_noise_gain.py` | Whether the U4 options' likelihoods treat a 1 kHz tone in noise differently: the gain from adding the tone to the prediction, per option, without fits (design noise-source U4) |
| `measurements/noise_fluctuation.py` | How far a frozen noise sample's cochleagram is from another noise's, and from the mean cochleagram, and what each costs in the likelihood (design noise-source U4) |
| `measurements/noise_likelihood.py` | How close a frozen sample, the mean cochleagram, and the mean cochleagram with the noise's own variance come to the likelihood averaged over noise samples, and the bias of the expected-cochleagram recipe with a tone and near the floor (design noise-source U4) |
| `measurements/noise_moment_table.py` | Measures, by Monte Carlo, the table of reading offsets and SDs that the expected cochleagram reads (`src/sonore_infer/noise_moments.npz`), per channel, against the spread ratio and the distance to the floor (design noise-source U4 (D)); about 5 min |
| `measurements/noise_expected_check.py` | Applies U4's pass rule to the expected cochleagram: its likelihood against the Monte Carlo average over noise samples, and its mean against the Monte Carlo mean, for noise alone and a 1 kHz tone in noise (design noise-source U4 (D)) |
| `measurements/streamed_cochleagram.py` | Our cochleagram from sonore's streamed gammatone envelopes, 10 ms at a time, against `Cochleagram`, and its time per block |

## Other species (docs/design/other-species.md)

Experiment N01 runs the milestone (c) tools on Itatani & Klump's (2014)
starling stimuli (`sonore_infer.stimuli.time_shift`):

    python tools/run_seeds.py --out n01 --only n01 --seeds 0 --tolerance 0.5 --jobs 4

`other_species/rhythm_surprise.py` scores the stimulus's own onsets with
the rhythm prior, with one stream and with two, for B-tone delays like
Itatani & Klump's: the closed-form estimate behind N03's design
(other-species.md §9.2). No fits.

    python tools/other_species/rhythm_surprise.py --triplets 4 --target 3

`other_species/time_shift_online.py` runs N03's task online (§9, N11): a
regular background, then a target triplet with its B tone delayed, both
hypotheses with O02's online defaults, and prints the log odds and the
task variable (the rhythm prior's drop) at the fitted and at the
stimulus's own onsets.

    python tools/other_species/time_shift_online.py --a-freq 1000 --semitones 6 --triplets 23 --delay-ms 16

N03's twelve online runs (0 and 6 semitones, delays of 0, 16 and 36 ms, both
hypotheses), resumable, in parallel:

    python tools/run_seeds.py --out n03 --only n03 --seeds 0 --jobs 6

`other_species/n03_summary.py` tabulates those runs (log odds, the drops
at fitted and at stimulus onsets, the mixed task variable, the closed form
with the target last and with one more triplet, hours per run):

    python tools/other_species/n03_summary.py n03/n03

## Rhythm prior (closed form)

`rhythm/rhythm_prior_candidates.py` scores candidate timing priors at the
tones' nominal onsets, with no fitting: the present prior, and the
periodic, independent-mean, floored and fading-memory forms that PR #119
proposed and sound-statistics G7 compares on corpus data. The `aba` table
gives the timing prior's log odds of two streams over one for regular
ABA- triplets; the `n03` table gives N03's criterion and the two-stream
delay that reaches it.

    python tools/rhythm/rhythm_prior_candidates.py aba --triplets 4 23 60
    python tools/rhythm/rhythm_prior_candidates.py n03 --triplets 24 --memory 4

## Corpus pilot (docs/design/sound-statistics.md)

| Script | What it does |
|---|---|
| `corpora/list_xeno_canto.py` | Lists the xeno-canto birdsong recordings for the timing corpus (one species; quality A or B, focal, no playback), each with its license and its half, fit or test, by recordist (G6, G7). Needs a personal API key in `XC_API_KEY`; downloads no audio |
| `corpora/select_fsd50k.py` | Selects the FSD50K clips with a single labeled source (footsteps, knocking, dripping, hammering) for the everyday-sound timing corpus, CC0 or CC BY only, split fit or test by uploader (G5 to G7); reads the ground truth and metadata, no audio |

## Machine and timing

| Script | What it does |
|---|---|
| `measurements/determinism.py` | Whether reruns of the same job are bit-identical on one machine and across machines, with and without PyTorch's and MKL's determinism settings (design model-library K4) |
| `measurements/machine_specs.py` | Prints the specs of this machine that matter for timing (decision D6) |
| `measurements/time_cochleagram.py` | Seconds per cochleagram forward and backward pass (decision D6) |
