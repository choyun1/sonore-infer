# sonore-infer

> **Under review.** This is a working record, not reviewed results. The
> work was done with AI assistance (Claude) and has not yet been checked
> carefully. Numbers, methods and interpretations may change.

sonore-infer is research code for a model of hearing, tested on humans and
other species: one that, given a sound, infers which sources made it, and
that should hear what listeners hear in listening experiments, including
their errors. It builds
on Cusimano, Hewitt & McDermott (2024), *Listening with generative models*
(Cognition 253, 105874), and is written from the paper, not from its code.
Pre-alpha.

## The idea

Hearing is treated as inference in a generative model of sound
(analysis by synthesis). The model says how a scene is made: a few
sources, each a harmonic tone or a whistle, each with a frequency and a
level that change smoothly over time, sounding in one or more events. A
renderer turns a scene into a waveform and a cochleagram turns the
waveform into a time-frequency picture, roughly what the ear passes on.

To hear a sound, the model asks which scenes could have made it. Each
answer to a question such as "one source or two?" is a separate
hypothesis. For each one the model finds the best-fitting scene and
estimates its **evidence**: how well the hypothesis explains the sound,
averaged over everything it leaves unknown. A hypothesis with more sources
always fits at least as well, but spreads its prior over more unknowns,
so the evidence has an Occam penalty built in. The posterior odds of two
hypotheses then say what the model hears, and how sure it is.

The definitions are on the [Methods](methods.md) page: the priors, the
renderer, the cochleagram and likelihood, and how the evidence is
estimated.

## Why it is built this way

- **Listeners are the reference, not the paper.** The paper's model is a
  strong starting point, and the first experiments reproduce it. A
  difference from the paper is chased only if it is larger than seed and
  machine noise and either shows our inference is not doing what we claim
  or changes how the model compares with listeners. Every results page
  says where we match the paper, where we don't, and where we chose not to
  care ([Against the paper](../results/README.md#against-the-paper)).
- **Our own code.** The paper's code (BASS) has no license, so none of it
  is in this repository. We read it only to check details, and ran it
  locally as a check ([A06](../results/mistuned-harmonic.md#a06)).
- **Decisions first.** Every change starts as a design document with
  numbered decisions, the options and a recommendation, and is built only
  once the decisions are accepted ([Design](README.md)).
- **Every number has a source.** Each number on a results page comes from
  a committed output and the script that made it, or is marked as an
  estimate.
- **Differentiable throughout.** The renderer and cochleagram are written
  in PyTorch, so a scene is fitted by gradient and the evidence's
  curvature comes from automatic differentiation. sonore, a separate NumPy
  library, makes the stimuli and serves as the reference the renderers are
  tested against; the core never imports it.

## What has been done

The work runs in seven directions. Each has its design documents and its
results pages.

| Direction | What it asks | Results |
|---|---|---|
| Reproducing the paper's model | Do we get the paper's mistuned-harmonic thresholds (Fig. 7D)? And what does the same model hear in two simultaneous notes? | [A01–A08](../results/mistuned-harmonic.md), [B01–B04](../results/two-notes.md#b02) |
| Our own scene grammar | Sources with several events, inferred Gaussian-process kernels, a search over structures, and ABA streaming (Fig. 8D) | [C01–C03](../results/scene-grammar.md#c02) |
| Online inference | The evidence accumulated window by window as the sound arrives, the buildup of streaming (Fig. 8F), and its reset after silence | [O01](../results/online.md#o01), [O02](../results/online.md#o02), [O03](../results/online.md#o03) |
| Relative pitch | Whether the model hears the direction of a step between Shepard tones as Shepard's (1964) listeners did | [P01–P13](../results/shepard-one-tone.md): one tone, [pairs](../results/shepard-pairs.md), [the options on earlier experiments](../results/relative-pitch-options.md) |
| Source and room | Whether a room's reverberation time can be told apart from the source from one sound | [R01](../results/source-room.md#r01), [R02](../results/source-room.md#r02) |
| Timing in the likelihood | Whether a correlogram term in the likelihood, beside the cochleagram, brings the mistuned-harmonic thresholds to listeners', and whether timing or only finer frequency does it | [T01](../results/mistuned-harmonic.md#t01) |
| Other species | Whether the same engine, given a starling's hearing, matches starlings' thresholds for hearing a time shift in ABA triplets (Itatani & Klump, 2014) | [N01](../results/starlings.md#n01), [N03](../results/starlings.md#n03) |

Five documents cut across the directions.
[model-testing.md](design/model-testing.md) says what "the model" is (the
default configuration, with a register of its parts marked as BASS's or
ours), when it may be changed, and the nine reference tests that every
change is checked on. [sound-statistics.md](design/sound-statistics.md)
sets out how the model's priors are to be measured from recordings of
natural sound instead of set by hand, starting with the prior on event
timing. [listening-samples.md](design/listening-samples.md) puts sounds
and cochleagrams on every results page, and has Cho listen to each
experiment's stimuli before it runs.
[model-library.md](design/model-library.md) makes each experiment a
recipe that can be rerun and checked exactly.
[evidence-check.md](design/evidence-check.md) checks the evidence
estimates with an MCMC sampler.

The [results index](../results/README.md) lists every experiment with its
result in one line, and what is planned. The main next step is the corpus
pilot of sound-statistics.md (decisions G4 to G11): measure the
event-timing prior from recordings of speech, music, everyday sounds and
birdsong, then rerun the reference tests with it. Also planned: more order
effects in streaming (the previous trial's context, attention), and the
timing likelihood on Shepard's minor-third complex.

## Where things are

- [Methods](methods.md): the model and the inference engine, defined.
- [Results](../results/README.md): one page per phenomenon, each experiment a section.
- [Design](README.md): the design documents and their decisions.
- [Code](../README.md): installing, testing, and a map of the package.
- Source: [github.com/choyun1/sonore-infer](https://github.com/choyun1/sonore-infer), MIT license.

This project is developed with AI assistance (Claude).
