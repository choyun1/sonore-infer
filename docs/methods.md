# Methods

> **Under review.** This is a working record, not reviewed results. The
> work was done with AI assistance (Claude) and has not yet been checked
> carefully. Definitions may change with the code.

This page defines the models and the inference engine mathematically, as
the code on `main` implements them. Each definition names the module that
computes it. Where the code departs from Cusimano, Hewitt & McDermott
(2024), *Listening with generative models* (Cognition 253, 105874), the
departure is marked **Departure** and points to the decision that made it.
Section, table and equation numbers in square brackets, such as [App. A.2],
are the paper's.

There are two models. They share only the ERB scale:

1. **Harmonic sources and whistles heard through a cochleagram**
   (experiments A, B, C, N, O, P, and T): §1 to §4. §1 is the default
   model, with every option off; §2 gives each option, one section each;
   §3 and §4 are how the model is fitted to a sound and read out.
2. **A random spectrogram heard through a room** (experiments R01 and R02):
   §5.

## Notation

Each formula's section ends with a sentence naming the test that checks it
against a second computation of the same quantity: a closed form, draws from the
generative model, sonore's own code, or the sums written out directly. The test and the
implementation were both written with AI assistance, so a shared wrong assumption can
pass both; where a section has no such check, its last sentence says so.


| Symbol | Meaning |
|---|---|
| $\mathbf{y}$ | the observation: the cochleagram of the sound heard |
| $H$ | a hypothesis: how many sources, of which kinds, with how many events each (the discrete structure) |
| $\boldsymbol\theta$ | the continuous latents of $H$ (frequencies, levels, spectrum, timing), $d$ numbers in all |
| $T$ | the sound's duration [s] |
| $t_g = g\,\Delta$ | the trajectory grid, $\Delta = 10$ ms, $g = 0, \dots, G$ with $G = \mathrm{round}(T/\Delta)$ |
| $E(f)$ | ERB number of frequency $f$ [Cams]: $E(f) = 9.265 \ln\left(1 + \frac{f}{24.7 \times 9.265}\right)$ (Glasberg & Moore, 1990) |
| $B(f)$ | equivalent rectangular bandwidth at $f$ [Hz]: $B(f) = 24.7\,(4.37 f / 1000 + 1)$ |
| $r_0$ | the level reference, an RMS of $10^{-6}$; levels are in dB re $r_0$ |
| $\mathcal{N}(x; \mu, s^2)$ | the normal density |

## The model at a glance

This section lists every quantity in the default model of §1: what
it is, the distribution it is drawn from (or the formula that computes
it), what it depends on, and whether it comes from BASS or was added by
this project. The sections after it give the full definitions. The
register below ("Register of parts", decision G12 of
[model-testing.md](design/model-testing.md)) gives each part's reason.
Each experiment page has a **Model** section that lists how its model
differs from this default.

### Every quantity in the default model

Per sound of duration $T$. Index $i$ runs over sources, $j$ over a
source's events, $g$ over the 10 ms grid, $k$ over harmonics, and
$(c, m)$ over the cells of the ear's representation (channel $c$, time
window $m$). The quantities are grouped by what they describe, in
the order of the outline diagram below. Within a group, the first row is
what the group produces (the timing group also has $m_i$), and each row marked
└─ is made from, or drawn from, the row above it at one less indent: for
example, the frequency trajectory $\phi_i$ is made from the mean
frequency $\bar\phi_i$ and the deviation $\boldsymbol\delta_i$, and
$\boldsymbol\delta_i$ is drawn from the frequency GP with the settings
below it. A computed quantity is written as a formula ($=$) of the
quantities it is made of; a latent is written with the distribution it is
drawn from ($\sim$). "Per" says how many there are, as the boxes of the
diagram do: one per sound, per source $i$, per event $j$ of a source, or
per cell $(c, m)$; "(all)" is a fixed setting, one value for the whole
model. "Latent" means not observed; what inference does with a latent
depends on its kind (see "What inference actually does" below): a
structure latent ($n$, $\kappa_i$, $m_i$) is set by the hypothesis being
scored, a latent marked "integrated out" is summed out in closed form,
and every other latent is fitted to the sound. "Computed" means a
deterministic function, with no randomness of its own. A fixed setting
is marked by where its value comes from (model-testing.md, G1):
"hand-set" when a person chose it (the paper's authors, BASS's code, or
this project), and "fitted" when it was measured from recordings (the
values of Table A.2 used here are the medians of priors that the paper
fitted to recordings of speech, instruments, birds, and textures). Every hand-set value stays until a
value measured from recordings replaces it (design sound-statistics).

| Quantity | Per | Kind | Definition | Origin | §  |
|---|---|---|---|---|---|
| **Scene** | | | | | |
| $n$, number of sources | sound | latent (discrete), structure: set per hypothesis | $n \sim \text{Poisson}(\lambda T)$ conditioned on $n \ge 1$: on average one source per second of sound | BASS paper (BASS's code: Poisson(1) whatever $T$) | 1.1 |
| └─&nbsp;$\lambda$, rate of sources | (all) | fixed, hand-set | $1\ \text{s}^{-1}$ (Table A.1) | BASS | 1.1 |
| **Kind of source $i$** | | | | | |
| $\kappa_i$ | source | latent (discrete), structure: set per hypothesis | $\kappa_i \sim \text{Uniform}\{\text{noise}, \text{harmonic}, \text{whistle}\}$; harmonic: an f0 and its harmonics; whistle: one pure tone; noise: a noise with a spectral shape | BASS | 1.1 |
| **Timing of source $i$** | | | | | |
| $\gamma_{ij}(t)$, gate of event $j$ (0 outside the event, 1 inside) | event | computed | $\gamma_{ij} =$ raised-cosine ramps at $a_{ij}$ and $a_{ij} + d_{ij}$ | added (BASS: sigmoid ramps) | 1.2 |
| └─&nbsp;$a_{ij}$, onset of event $j > 1$ | event | computed | $a_{ij} = a_{i,j-1} + d_{i,j-1} + r_{i,j-1}$ | BASS | 1.2 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─&nbsp;$a_{i1}$, first onset | source | latent | $a_{i1} \sim \mathcal U(0, T)$ | BASS | 1.2 |
| └─&nbsp;$d_{ij}$, duration of event $j$ | event | latent | $\log d_{ij} \sim \mathcal N(\mu^d_i, 1/\tau^d_i)$, independent over $j$ | BASS | 1.2 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─&nbsp;$(\mu^d_i, \tau^d_i)$, typical log duration and its precision | source | latent, integrated out | $(\mu^d_i, \tau^d_i) \sim \text{Normal-gamma}(\mu_0, \lambda_0, \alpha_0, \beta_0)$ | BASS | 1.2 |
| └─&nbsp;$r_{ij}$, rest after event $j$ | event | latent | $\log r_{ij} \sim \mathcal N(\mu^r_i, 1/\tau^r_i)$, independent over $j$ | BASS | 1.2 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─&nbsp;$(\mu^r_i, \tau^r_i)$, typical log rest and its precision | source | latent, integrated out | $(\mu^r_i, \tau^r_i) \sim \text{Normal-gamma}(\mu_0, \lambda_0, \alpha_0, \beta_0)$ | BASS | 1.2 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─&nbsp;$\mu_0, \lambda_0, \alpha_0, \beta_0$, normal-gamma settings | (all) | fixed, hand-set | $-1,\ 0.5,\ 2.5,\ 1$ (Table A.1) | BASS | 1.2 |
| $m_i$, number of events | source | latent (discrete), structure: set per hypothesis | $m_i \sim \text{Geometric}(p)$ on $1, 2, \dots$ | BASS | 1.1 |
| └─&nbsp;$p$, chance that an event is a source's last | (all) | fixed, hand-set | $1/2$ (Table A.1) | BASS | 1.1 |
| **Frequency of source $i$** | | | | | |
| $\phi_i(t_g)$, frequency trajectory in ERB number (f0 of a harmonic source, frequency of a whistle) | source | computed | $\phi_i(t_g) = \bar\phi_i + \delta_{ig}$ | BASS | 1.3 |
| └─&nbsp;$\bar\phi_i$, mean frequency | source | latent | $\bar\phi_i \sim \mathcal U(E(30\ \text{Hz}), 33.19)$, bounds hand-set | BASS; the 30 Hz floor added (BASS: 3 Cams, 87.5 Hz) | 1.3 |
| └─&nbsp;$\boldsymbol\delta_i$, frequency deviation on the grid | source | latent | $\boldsymbol\delta_i \sim \mathcal N(\mathbf 0, K_\phi)$, the frequency GP; its kernel $K_\phi$ is built from $\sigma_\phi, \ell_\phi, \beta_\phi, \epsilon_\phi$ and the gates $\gamma_{i\cdot}$ | BASS | 1.3 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─&nbsp;$\sigma_\phi, \ell_\phi, \beta_\phi, \epsilon_\phi$, frequency GP settings | (all) | fixed: $\sigma, \ell$ fitted (Table A.2's medians); $\beta$ fitted (Table A.2, to BASS's configuration's precision); $\epsilon$ hand-set | $5.9,\ 2.5\ \text{s},\ 0.437,\ 0.1$ | added for $\sigma, \ell$ (BASS infers them) | 1.3 |
| **Level of source $i$** | | | | | |
| $A_i(t_g)$, level trajectory [dB] | source | computed | $A_i(t_g) = \bar A_i + \eta_{ig}$ | BASS | 1.3 |
| └─&nbsp;$\bar A_i$, mean level | source | latent | $\bar A_i \sim \mathcal U(0, 120)$; noise source $\mathcal U(0, 80)$; bounds hand-set | BASS | 1.3 |
| └─&nbsp;$\boldsymbol\eta_i$, level deviation on the grid | source | latent | $\boldsymbol\eta_i \sim \mathcal N(\mathbf 0, K_A)$, the level GP; kernel as for frequency, with the level settings | BASS | 1.3 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─&nbsp;$\sigma_A, \ell_A, \beta_A, \epsilon_A$, level GP settings | (all) | fixed: $\sigma, \ell, \beta$ fitted; $\epsilon$ hand-set | harmonic source: $7.8,\ 0.18\ \text{s},\ 3.12,\ 0.5$; whistle: $1.3,\ 6.9\ \text{s},\ 0.542,\ 0.1$; noise source: $1.3,\ 0.05\ \text{s},\ 1.0,\ 0.5$, $\beta$ hand-set by the paper (chosen by $\kappa_i$) | added for $\sigma, \ell$ (BASS infers them) | 1.3 |
| **Spectrum of source $i$** | | | | | |
| $\mathbf s_i$, level of each harmonic relative to $A_i$ [dB], harmonic sources only | source | latent | $\mathbf s_i \sim \mathcal N(\mathbf 0, \Sigma)$, the spectrum GP over the harmonics' ERB numbers, which depend on $\phi_i$ (through $\tilde f_0$) | BASS | 1.4 |
| └─&nbsp;$\sigma_s, \ell_s, \epsilon_s$, spectrum GP settings | (all) | fixed: $\sigma_s, \ell_s$ fitted (Table A.2's medians); $\epsilon_s$ hand-set | $11.8$ dB, $4.7$ Cams, $0.5$ dB | added for $\sigma_s, \ell_s$ (BASS infers them) | 1.4 |
| └─&nbsp;$K$, number of harmonics | (all) | fixed, hand-set per experiment | | added (BASS: all below Nyquist) | 1.4 |
| $\mathbf H_i$, spectral shape of a noise source [dB], on a grid 0.3 ERB apart from 20 Hz to 9.1 kHz (113 points), shared by its events | source | latent | $\mathbf H_i \sim \mathcal N(\mathbf 0, K_H)$, $K_H(e, e') = \sigma_H^2 e^{-\lvert e - e' \rvert / \ell_H} + \epsilon_H^2 [e = e']$ over ERB numbers $e$ (Ornstein-Uhlenbeck, which allows sharp edges) | BASS | 1.4 |
| └─&nbsp;$\sigma_H, \ell_H, \epsilon_H$, noise spectrum GP settings | (all) | fixed: $\sigma_H, \ell_H$ fitted (Table A.2's medians); $\epsilon_H$ hand-set | $8.4$ dB, $16.5$ ERB, $0.5$ dB | added for $\sigma_H, \ell_H$ (BASS infers them) | 1.4 |
| **Sound** | | | | | |
| $x(t)$, the mixture | sound | computed | $x = \sum_i x_i$ | BASS | 1.5 |
| └─&nbsp;$x_i(t)$, sound of source $i$ | source | computed (latent for a noise source) | $x_i = \sum_j \gamma_{ij}(t) \sum_k$ (cosine at frequency $k\,E^{-1}(\phi_i)$ and level $A_i + s_{ik}$); a whistle has one component; a noise source is pink noise at level $A_i$, filtered by $\mathbf H_i$, and gated by $\gamma_{i\cdot}$, random given its latents | BASS | 1.5 |
| **The listener's ear** | | | | | |
| $\mathbf y$, the observed representation (the cochleagram of the sound heard) | cell | observed | $y_{cm} \sim \mathcal N(\hat y_{cm}, \sigma_y^2)$, independent over cells; with noise sources, $y_{cm} \sim \mathcal N(\bar y_{cm}, \sigma_y^2 + s_{cm}^2)$, the noise's random sample averaged out approximately | BASS; the approximation added | 1.6 |
| └─&nbsp;$\hat{\mathbf y}$, the ear's transform of the mixture before noise | cell | computed | $\hat{\mathbf y} = \mathcal C(x)$, an FFT cochleagram with BASS's channel gain (64 channels, human auditory-filter bandwidths) | BASS (code) | 1.7 |
| └─&nbsp;$\sigma_y$, noise SD | (all) | fixed, hand-set | 10 dB | BASS (code) | 1.6 |

### Diagram of the model

The model in outline. The arrows describe how the model assumes the
observation comes about, in two stages: in **the world**, each source
emits a sound $x_i$ and the sounds add up to the mixture $x$; then **the
listener's ear** turns the mixture into an auditory representation
$\mathbf y$, which is all the listener receives. Inference runs this story
backwards: given $\mathbf y$, which sources, kinds, timings, frequencies, and
levels make it probable? Not all of these are inferred the same way:
the number of sources, their kinds, and their numbers of events are set by
each hypothesis, and the rest is fitted to the sound for that hypothesis
(see "What inference actually does" below).

[![Plate diagram of the default model in outline](figures/model-overview.svg)](figures/model-overview.svg)

- **Each source** $i$ (there are $n$ of them; $n$ is set by the
  hypothesis being scored) has a kind
  $\kappa_i$ (harmonic: an f0 and its harmonics; whistle: one pure tone),
  a timing $\gamma_i$ (when its events start and stop), a frequency
  trajectory $\phi_i(t)$ (f0 of a harmonic source, frequency of a whistle,
  in ERB number), a level trajectory $A_i(t)$ in dB, and, for a harmonic
  source, a spectrum $\mathbf s_i$ (the level of each harmonic relative to
  $A_i$). Its sound $x_i(t)$ is computed from these (§1.5).
- **The mixture** is $x(t) = \sum_i x_i(t)$.
- **The ear** is a fixed transform $\mathcal C$ followed by noise:
  $y_{cm} = \mathcal C(x)_{cm} + \text{noise}$, the noise independent and
  Gaussian with SD $\sigma_y = 10$ dB in every cell (§1.6). The noise
  stands for everything the transform does not capture. This noise is the
  model's only randomness once the scene is chosen. The ear's
  representation $\mathbf y$ is a time-frequency array: the level in dB in
  each frequency channel $c$ in each time window $m$; a **cell** $(c, m)$
  is one channel in one window, one pixel of it. The transform is the
  listener's; in the default model it is a cochleagram tuned to human
  hearing (64 channels with human auditory-filter bandwidths, 20 Hz to
  9.4 kHz, 25 ms windows every 10 ms; §1.7). Another listener, such as a
  starling, would use a different transform with the same place in the
  diagram.
- To score a candidate scene, inference computes $\mathcal C(x)$ for the
  scene's mixture (written $\hat{\mathbf y}$ in §1.6) and measures how far
  the heard $\mathbf y$ is from it with the Gaussian noise above (the
  likelihood).

The same model in full, with every quantity of the table above. Each
circle of the outline is here split into the quantities it is made of,
and a tinted area (blue, green, orange) groups the quantities that make
up one outline circle, which has the same tint in the outline:
timing $\gamma_i$ (blue) into the number of events $m_i$, the first onset
$a_{i1}$, the typical duration and rest $(\mu^d_i, \tau^d_i)$ and
$(\mu^r_i, \tau^r_i)$, and the durations $d_{ij}$, rests $r_{ij}$, onsets
$a_{ij}$ and gates $\gamma_{ij}$ of each event $j$; frequency $\phi_i$
(green) into a mean $\bar\phi_i$ and a deviation $\boldsymbol\delta_i$;
level $A_i$ (orange) likewise into $\bar A_i$ and $\boldsymbol\eta_i$.
The circles outside the tinted areas ($n$, $\kappa_i$, $\mathbf s_i$,
$x_i$, $x$, $y_{cm}$) are the same in both diagrams, and the fixed
settings each prior uses are shown.
The ear is drawn as in the outline.

[![Plate diagram of the default model](figures/model-default.svg)](figures/model-default.svg)

(Click a diagram to open it full size.)

Both diagrams are graphical models in the usual notation (Bishop, 2006,
ch. 8). An arrow from $u$ to $v$ means that $v$ is drawn from a
distribution that depends on $u$, or computed by a formula that uses $u$.
The distributions and formulas themselves are not drawn; they are in the
table above and in §1.

- **Nodes.** A rounded square is a structure latent ($n$, $\kappa_i$, and
  $m_i$): each hypothesis sets it, by hand or by the search (§4.3), and
  hypotheses are compared by their evidence. A plain circle is a latent
  quantity fitted to the sound once the structure is set. A dashed circle
  is a latent integrated out in closed form, which no fit sets (the
  normal-gamma pairs of §1.2). The shaded circle, $y_{cm}$, is the one observed
  quantity: the ear's representation of the sound heard. A double circle is computed: a fixed function of the
  quantities with arrows into it, with no randomness of its own. A small
  black dot is a setting fixed by hand before inference (for example
  $\sigma_y = 10$ dB), or the given duration $T$. (In the outline, the
  circles $\gamma_i$, $\phi_i$, and $A_i$ are plain because each bundles
  latents; in the full diagram they are split into latents and computed
  parts, and the square $m_i$ comes out of the timing.)
- **Arrows.** On an arrow from $u$ to $v$, a solid head means $v$ is
  drawn from a distribution that uses $u$ (for example $T \to n$: $n \sim \text{Poisson}(\lambda T)$);
  a hollow head means $v$ is computed by a fixed formula that uses $u$,
  with nothing drawn (every arrow into a double circle). These arrowheads
  follow BUGS, where a solid arrow is a stochastic dependence and a hollow
  arrow a logical (deterministic) function. For example, the onset $a_{ij}$ of event $j$ is computed
  from the first onset $a_{i1}$ and the durations and rests before it, so
  it has arrows from $a_{i1}$, $d_{ij}$, and $r_{ij}$ (the arrows stand
  for the earlier events' $d$ and $r$ too).
- **Boxes (plates).** The quantities inside a box exist once for each
  value of the index in its corner: the source box once for each source
  $i = 1, \dots, n$, the event box once for each event $j = 1, \dots, m_i$
  of source $i$, and the bottom box once for each cochleagram cell
  $(c, m)$. A dashed arrow from a count ($n$ or $m_i$) to a box means that
  the count sets how many times the box repeats.
- **Simplifications in the full diagram.** The normal-gamma pairs
  $(\mu^d_i, \tau^d_i)$ and $(\mu^r_i, \tau^r_i)$ are integrated out in
  closed form (§1.2), so no fit sets them; they are drawn
  because the durations and rests of one source depend on each other
  through them. The bounds of the uniform priors on $\bar\phi_i$,
  $\bar A_i$ and $a_{i1}$ are not drawn; they are in the table above. The
  spectrum $\mathbf s_i$ exists only for a harmonic source ($\kappa_i$ =
  harmonic); a whistle has one component. The arrow from $\kappa_i$ to
  $x_i$ stands for this choice. The kind also picks which of the two
  level settings of §1.3 (harmonic level or whistle level)
  $\sigma_A, \ell_A, \beta_A, \epsilon_A$ are; that arrow, from
  $\kappa_i$ to $\boldsymbol\eta_i$, is left out to keep the diagram
  readable.

### What inference actually does

No experiment infers every quantity of the diagrams at once. Inference
works in two layers.

1. **The structure is set outside the fit.** A hypothesis fixes the
   number of sources $n$, the kind $\kappa_i$ of each source and the
   number of events $m_i$ of each source (the squares). In almost every
   experiment the hypotheses are written by hand (for the mistuned
   harmonic: one harmonic source, or one harmonic source plus one
   whistle), and the model's answer is whichever has the higher evidence
   (§3, §4.1). Only the search (§4.3, experiment
   [C03](../results/scene-grammar.md#c03)) builds hypotheses from the
   sound, and it too fixes each candidate's structure before fitting it.
2. **Given the structure, the other latents are fitted to the sound**
   (the plain circles). The fit finds the posterior mode by gradient
   ascent (§3.1), started from the stimulus's own parameters (the onsets,
   durations, frequencies, and levels used to make it, as in App. C of the
   paper) or, in the search, from the detector's candidates. The
   normal-gamma pairs $(\mu, \tau)$ are integrated out in closed form
   (§1.2). The GP settings stay fixed unless the inferred-kernel option is
   on (§2.1, used in experiment [C01](../results/two-notes.md#c01)).

How many numbers one fit sets: for one mistuned-harmonic stimulus at
200 Hz (0.5 s, trajectories on a 10 ms grid of 51 points), the harmonic
source has 118 (mean f0 and mean level, 51 deviations each, 12 harmonic
levels, onset and log duration) and the whistle 106 (the same without the
harmonic levels). The two-source hypothesis thus fits 224 numbers to
3,072 cochleagram cells (64 channels by 48 windows).

The fits themselves mostly succeed. The weak part is the evidence, the
number that compares hypotheses (§3):

- **Importance sampling has few effective draws.** In experiment
  [A05](../results/mistuned-harmonic.md#a05), the 450 importance estimates
  (225 rows, two hypotheses each) rest on 1 to 16 effective draws of 128,
  median 4 (§3.3).
- **The Hessian is often floored.** 48 of A05's 225 rows have a floored
  Hessian eigenvalue, which marks the Laplace estimate unreliable (§3.2);
  those rows are left out of A05's results.
- **The Laplace width decides the sign.** In experiment
  [T01](../results/mistuned-harmonic.md#t01), every log odds is a
  difference of two large terms: about +200 from the log joint at the
  mode (two sources fit better) and about −210 from the width terms of
  the Hessian (two sources pay more for their extra numbers). A check
  with the variational estimate (§3.4) kept every sign except one row
  with a floored Hessian; since then a row with a floored Hessian is
  rerun with the variational estimate, which replaces it.

The diagrams are drawn by `tools/model_diagrams.py` (an SVG file per
model in `docs/figures/`); a variant of the model for one experiment is
drawn by adding or removing nodes and arrows in that script.

### Options

Each option changes one row above, is off by default, and was added by
this project unless marked; §2 defines each, one section per option.
The experiment pages that use one say so in their Model section. In code,
each option is a field of
`sonore_infer.model.Model`, grouped by what it acts on (`model.ear`,
`model.noise`, `model.harmonic`, `model.whistle`, `model.noise_source`); `Model.default()` has
every option off, and `tests/test_model.py` checks that every field
names a row of this table (model-library.md, K2). The numbers of the
prior in §1 (Tables A.1 and A.2, with this project's departures) are
`model.priors`, a `sonore_infer.priors.Priors` value named after where
they come from; a prior measured from recordings will be another such
value (design sound-statistics).

| Option | What changes | §  | Used by |
|---|---|---|---|
| `infer_kernel` | $\sigma, \ell$ of each GP become latents with Table A.2's priors (BASS's own model) | 2.1 | C01, C02, N01, P10, and P13 (ABA) |
| `frequency_floor_hz=None` (`--paper-floor`) | floor of $\bar\phi$ back to BASS's 3 Cams (87.5 Hz) | 2.2 | every run before 2026-11-06 |
| Sparse spectra | each harmonic gets an offset $o_k$: present or absent, with $\pi \sim \mathcal U(0,1)$ | 2.3 | P03, P05 to P12 |
| Likelihood SD | $\sigma_y$ other than 10 dB | 2.4 | B03 (5 dB), P09 (25.4 dB check) |
| Threshold floor | $\mathbf y$ and $\hat{\mathbf y}$ floored at the threshold of hearing | 2.5 | P09 to P13 |
| Dominance | $\sigma_y$ per channel, $10 / \sqrt{w(f_c)}$ dB | 2.6 | P09 to P12 |
| Correlogram term | a second observation, the correlogram, with SD $\sigma_r$ | 2.7 | T01 |
| Gammatone cochleagram | $\hat{\mathbf y}$ from true gammatone filters | 2.8 | A01, T01 |
| `bass_gain=False` | each FFT channel calibrated | 2.9 | A02, A03 |
| Noise rendering | a noise source scored by the cochleagram of one fixed pink noise sample (`frozen`, BASS's), or by its expected cochleagram with $\sigma_y^2$ alone (`expected_mean_only`) | 2.10 | none yet |

### Changes to the default over time

An experiment page's model is the default at the time of its run, plus
its options. The default changed on these dates:

| Date | Change |
|---|---|
| 2026-10-06 | Trajectories and the harmonic source's onset and duration inferred (A05); before, frequency and level were constant and the harmonic's timing given (A01 to A04). Whistle timing inferred from A03 on. |
| 2026-10-06 | FFT cochleagram with BASS's uncalibrated gain (A04). |
| 2026-10-11 | Structure prior counts the $n!$ labelings of the sources (milestone-c.md, C6; PR #31): adds $\log 2 = 0.69$ to two sources' log odds against one. |
| 2026-11-06 | Floor of $\bar\phi$ at 30 Hz instead of 87.5 Hz (relative-pitch-prior.md, P13). |

### Register of parts

Every part of the model and every option, with where it comes from and
why (model-testing.md, G12; moved here from that document on
2026-12-07). **Origin** is *BASS* (the paper or BASS's code) or *added*
(this project); an added part stays marked added after it becomes the
default, so the model can always be read as BASS plus a listed set of
additions. **Kind of claim** is *sound* (how sounds are made, which
recordings could check), *listener* (the ear or the decision, from
physiology or psychophysics), *search* (how the answer is found or
approximated; it should not change what the model believes) or
*implementation* (a difference in how BASS's model is coded). **Reason**
says whether it was written before or after a result it was meant to fix
had missed (model-testing.md, G1).

| Part | Origin | Kind of claim | Reason, and when written | Status |
|---|---|---|---|---|
| Sources, events, GP trajectories, harmonic and whistle types, timing prior, Poisson number of sources, likelihood SD 10 dB | BASS | sound and listener | The paper's model | Default |
| FFT cochleagram and its uncalibrated channel gain | BASS (code) | implementation | Each moved our thresholds toward the paper's (A02, A04); not a claim about the ear (§1.7) | Default |
| Number of sources scored per the paper, not BASS's code | BASS (paper) | implementation | Follow the paper where it and the code differ | Default |
| Noise sources, BASS's third kind (noise-source.md, U1 to U3) | BASS | sound | Added 2026-12-31 after the event detector found fricatives and footsteps explained only as tones (sound-statistics.md, G18) | Default; no hypothesis of the reference tests holds one |
| Noise source scored by its expected cochleagram, with the reading's own variance (noise-source.md, U4 (D)) | added | implementation | For 1 s of pink noise at 70 dB, the cell-by-cell mismatch between two noise samples lowers the log likelihood by 584 nats on average, against 291 for the mismatch with the mean cochleagram (`tools/measurements/noise_fluctuation.py`); chosen by Cho 2026-12-30, before any result used it | Default |
| Noise source from one frozen sample (`frozen`) or the expected cochleagram without its variance (`expected_mean_only`) | BASS (`frozen`), added | implementation | Built beside the default for comparison (noise-source.md, U4) | Option |
| Smooth onset and offset gates instead of sigmoid ramps | added | implementation | So timing can be fitted by gradient | Default |
| GP kernel σ and ℓ fixed at Table A.2's medians | added (a simplification of BASS) | implementation | Cost; BASS infers them | Default |
| GP kernel σ and ℓ inferred (`infer_kernel`) | BASS | sound | The paper's own model (C01, C02) | Option |
| Number of harmonics K set per experiment | added | implementation | Cost | Default |
| f0 floor 30 Hz instead of 87.5 Hz | added | listener (near the lower limit of pitch) | After P01's miss (one Shepard tone); P13 found no change elsewhere | Default since 2026-11-06 |
| Evidence by Laplace and by a variational fit from the posterior mode | added | search | The paper's variational fits are from its proposals; A07 found the same thresholds | Default |
| Search over structures from a hand-built detector | added | search | No trained proposal network (milestone-c.md, C9 and C10) | Default where search is used |
| Several f0 starts | added | search | After C03's fifth came out as a note and a whistle | Option |
| Online inference, window by window | added | listener (sound heard as it arrives) | Before any miss (online.md, O1 to O10, 2026-10-13) | Default for online runs |
| Summarizing the past (online-speed.md, S4) | added | search | Speed; checked to move odds by 0.07 or less | Default for online runs |
| Leaky decision, τ_D 2.5 s (online.md, O10) | added | listener (memory fades) | Before any miss (2026-10-14) | Reported beside the full sum |
| Reset after 0.5 s of silence (order-effects-reset.md, E12), applied in O03's analysis | added | sound (a source has usually ended after 0.5 s of quiet) | After O03's miss | Analysis rule, not in the model code |
| Sparse harmonic spectra | added | sound (harmonics can be missing) | After P01's miss | Option, off (relative-pitch-prior.md, P13) |
| Threshold of hearing | added | listener | After P09's miss | Option, off (relative-pitch-prior.md, P13) |
| Spectral dominance | added | listener | After P09's miss | Option, off (relative-pitch-prior.md, P13) |
| Correlogram term in the likelihood | added | listener (the ear keeps periodicity) | Planned 2026-10-18 for a physiological reason; also aimed at misses (100 Hz harmonic 1, P06) | Option |
| Rhythm prior: periodic, independent mean, fading memory (PR #119) | added | sound | After O03's and N03's misses | Proposed, on hold (PR closed unmerged 2026-12-05; forms are candidates in sound-statistics G7) |

Rows marked "after a miss" are candidates under decision G1 of model-testing.md even where they are
already the default (the 30 Hz floor): their reason was written after
the result they changed, so they have not yet been tested by the route
G1 asks for.

## 1. The generative model

A scene is a set of sources. Each source is a **harmonic** source, a
**whistle** (a single frequency), or a **noise source** (an aperiodic sound
with a spectral shape), and emits one or more **events**: stretches of time
when it sounds. A source's level, and the frequency of a harmonic source or
a whistle, follow smooth trajectories over time, shared by its events. The
sound is the sum of the sources' waveforms.

### 1.1 Prior on the structure

A hypothesis $H$ has $n \ge 1$ sources, source $i$ of kind $\kappa_i$ with
$m_i \ge 1$ events. Its prior (`priors.log_prior_structure`) is

$$
p(H) = \underbrace{\frac{(\lambda T)^n e^{-\lambda T}}{n!\,\left(1 - e^{-\lambda T}\right)}}_{\text{number of sources}}
\cdot \underbrace{n!}_{\text{labelings}}
\cdot \underbrace{\left(\tfrac{1}{3}\right)^n}_{\text{kinds}}
\cdot \prod_{i=1}^{n} \underbrace{\tfrac{1}{2}\left(\tfrac{1}{2}\right)^{m_i - 1}}_{\text{events}},
\qquad \lambda = 1\ \text{s}^{-1}.
$$

The number of sources is Poisson with one source per second, conditioned
on at least one [Table A.1; design-v1.md, D8]. Each kind is uniform over noise,
harmonic, and whistle, and the number of events is Geometric(1/2) [Table
A.1]. A fitted hypothesis is one mode with labeled sources; the $n!$
relabelings are other modes of equal mass, so the prior counts them
(milestone-c.md, C6).

- **Departure from BASS's code, not the paper.** BASS scores the number of
  sources as Poisson(1) per scene, without the duration or the truncation
  ([bass-code-check.md](design/bass-code-check.md), item 1). We follow the
  paper.

The test `tests/test_priors_and_evidence.py::test_structure_prior_matches_sampling_from_the_generative_model` draws a million scenes from the generative model with numpy and checks that the fraction with each structure matches this formula within 6%. The test `::test_structure_prior` checks the formula written out term by term.

### 1.2 Event timing

For a source with events $j = 1, \dots, m$: the first onset $a_1$, the
durations $d_j$, and the rests $r_j$ between events, so that
$a_{j+1} = a_j + d_j + r_j$ [App. A.2, Eqns A.8–A.12]
(`scene._Events`).

$$
a_1 \sim \mathcal{U}(0, T).
$$

The log durations share an unknown mean and precision $(\mu, \tau)$ drawn
from a normal-gamma with $(\mu_0, \lambda_0, \alpha_0, \beta_0) =
(-1, 0.5, 2.5, 1)$ [Table A.1]; so do the log rests, with their own
$(\mu, \tau)$. Both are integrated out in closed form (milestone-c.md, C3 (D)). For
$k$ values $x_1, \dots, x_k$ with mean $\bar x$ and sum of squares
$S = \sum_i (x_i - \bar x)^2$ (`priors.NormalGammaMarginal`):

$$
\log p(x_{1:k}) = \log\Gamma(\alpha_k) - \log\Gamma(\alpha_0) + \alpha_0 \log\beta_0 - \alpha_k \log\beta_k
+ \tfrac12 \log\frac{\lambda_0}{\lambda_k} - \tfrac{k}{2}\log 2\pi,
$$

$$
\lambda_k = \lambda_0 + k, \qquad \alpha_k = \alpha_0 + \tfrac{k}{2}, \qquad
\beta_k = \beta_0 + \tfrac{S}{2} + \frac{\lambda_0 k (\bar x - \mu_0)^2}{2 \lambda_k},
$$

with $x_j = \log d_j$ ($k = m$) and, separately, $x_j = \log r_j$
($k = m - 1$). With one event this is a Student-t on $\log d_1$ with
$2\alpha_0$ degrees of freedom, location $\mu_0$, and squared scale
$\beta_0 (\lambda_0 + 1) / (\alpha_0 \lambda_0)$.

Each event's **gate** is a raised-cosine ramp up at the onset and down at
the offset, with ramp duration $\tau_r$ (the stimulus's own ramp):

$$
\gamma_j(t) = \rho(t - a_j)\,\rho(a_j + d_j - t), \qquad
\rho(u) = \tfrac12\left(1 - \cos\left(\pi \min(\max(u / \tau_r, 0), 1)\right)\right).
$$

- **Departure.** The paper's ramps are sigmoids, 18 ms in all [App. A.5].
  The gate is a smooth function of $a_j$ and $d_j$, so timing can be
  fitted by gradient.
- **Departure.** Here both ramps lie inside $[a_j, a_j + d_j]$, so $d_j$
  includes them. In the paper the onset and offset are the ramps' maxima
  [App. A.5], and BASS's code starts the on-ramp before $a_j$. The paper
  also has a minimum event duration [App. A.5]; this model has none. For a
  50 ms tone the duration prior differs by 0.27 to 0.62 nats between the
  two readings, and for a 0.5 s tone by under 0.01 nats (measured in a
  review of this page in December 2026).

The test `tests/test_priors_and_evidence.py::test_event_timing_prior_is_the_normal_gamma_marginal` draws 400 000 log durations from the normal-gamma with numpy and checks that the 10%, 50%, and 90% quantiles of the closed-form density match theirs within 0.02. The test `::test_event_timing_prior_integrates_to_one` checks that the density integrates to one.

### 1.3 Trajectories

Each source has a **frequency trajectory** $\phi(t_g)$ in ERB number (the
f0 of a harmonic source, the frequency of a whistle) and a **level
trajectory** $A(t_g)$ in dB, each a mean plus a Gaussian-process deviation
on the grid [App. A.2, Eqns A.13–A.17] (`priors.TrajectoryPrior`):

$$
\phi(t_g) = \bar\phi + \delta_g, \qquad A(t_g) = \bar A + \eta_g,
$$

$$
\bar\phi \sim \mathcal{U}(E(30\ \text{Hz}), 33.19)\ \text{Cams}, \qquad \bar A \sim \mathcal{U}(0, 120)\ \text{dB}, \qquad
\boldsymbol\delta \sim \mathcal{N}(\mathbf{0}, K_\phi), \qquad \boldsymbol\eta \sim \mathcal{N}(\mathbf{0}, K_A).
$$

The kernel of each process, on grid points $g, h$, is

$$
K_{gh} = \sigma^2 \exp\left(-\frac{(t_g - t_h)^2}{2\ell^2}\right)
+ \beta^2 \sum_{j=1}^{m} \gamma_j(t_g)\,\gamma_j(t_h)
+ \left(\epsilon^2 + 0.001\,\sigma\right) \mathbb{1}[g = h].
$$

The middle term correlates points within an event more strongly than
points in different events. With one event it is $\beta^2$ everywhere:
grid points outside the event are never heard, so their likelihood does not
depend on them. They still enter the spectrum prior, because $\tilde f_0$
in §1.4 averages $\phi$ over every grid point. In a review of this page in
December 2026, moving 10 of 61 points by 1 Cam changed a drawn spectrum's
log prior by 0.07 nats.

| Process | $\sigma$ | $\ell$ [s] | $\beta$ | $\epsilon$ |
|---|---|---|---|---|
| frequency (harmonic f0 and whistle) | 5.9 | 2.5 | 0.437 | 0.1 |
| harmonic level | 7.8 | 0.18 | 3.12 | 0.5 |
| whistle level | 1.3 | 6.9 | 0.542 | 0.1 |

$\sigma$ and $\ell$ are the medians of Table A.2. $\beta$ is Table A.2's
value, which the paper fitted to recordings (App. A.3: "we also fit a single
value of the non-stationary parameter β, shared across all sounds"), given
to BASS's configuration's precision; only the noise source's $\beta$ was set
by hand. $\epsilon$ is BASS's configuration.

- **The factor of 2.** The squared-exponential term has $2\ell^2$, as BASS's
  code has (gpytorch's RBF kernel). The paper's Eqn A.16 prints $\ell^2$
  with no 2. Table A.2's lengthscales were fitted with the code's form, so
  the code's is the one used here.

- **Departure.** The paper infers $\sigma$ and $\ell$ for every sound; we
  fix them at the medians. The option of §2.1 infers them.
- **Departure.** With several events the within-event term uses the gates
  $\gamma_j$, which lie between 0 and 1, instead of a hard 0 or 1, so the
  prior moves smoothly with the timing (milestone-c.md, C4).
- **Departure, the default since 2026-11-06.** The floor of $\bar\phi$ is
  $E(30\ \text{Hz})$, not 3 Cams (87.5 Hz), near the lower limit of pitch
  (`scene.FREQUENCY_FLOOR_HZ`; relative-pitch-prior.md, P12 and P13). It changed no mode
  on the earlier experiments checked
  ([P13](../results/P13-earlier-experiments-alone.md)); it only widens the
  uniform, which costs each source 0.06 nats. Runs before that date used
  the paper's floor (§2.2).

The test `tests/test_priors_and_evidence.py::test_trajectory_prior_covariance_and_density` checks the covariance entries against the kernel formula written out, and the density against a dense multivariate normal.

### 1.4 Harmonic spectrum

A harmonic source with $K$ harmonics (given per experiment) has a spectrum
$\mathbf{s} \in \mathbb{R}^K$ in dB, harmonic $k$'s level relative to the
source's. Its prior is a Gaussian process over the harmonics' ERB numbers
[App. A.3] (`priors.spectrum_distribution`):

$$
\mathbf{s} \sim \mathcal{N}(\mathbf{0}, \Sigma), \qquad
\Sigma_{kk'} = \sigma_s^2 \exp\left(-\frac{\left(E(k \tilde f_0) - E(k' \tilde f_0)\right)^2}{2\ell_s^2}\right) + \epsilon_s^2\,\mathbb{1}[k = k'],
$$

with $\sigma_s = 11.8$ dB, $\ell_s = 4.7$ Cams (Table A.2 medians),
$\epsilon_s = 0.5$, and $\tilde f_0 = E^{-1}\left(\frac{1}{G+1}\sum_g \phi(t_g)\right)$,
the f0 at the source's mean ERB number.

- **Departure.** The paper's harmonic sources have every harmonic below
  the Nyquist frequency; ours have $K$, set by the experiment. The recipes
  choose $K$ so that $K f_0$ starts at or below 5 kHz. A component is silent
  at the samples where a fit or a draw moves it to or above the Nyquist
  frequency (10 kHz), instead of aliasing to a lower frequency (since
  2026-12-31, issue #243; `tests/test_scene.py::test_harmonics_above_the_nyquist_frequency_are_silent`).
- **Departure.** The harmonic source differs from BASS in four more ways.
  In the paper and BASS's code the harmonics of the excitation are pink
  (harmonic $k$ at $-10\log_{10} k$ dB) before the spectrum is applied
  [App. A.5]. Here harmonic $k$ is at $A + s_k$ with no tilt, so a flat
  spectrum is this prior's mode. Matching a flat sound under BASS's tilt
  costs about 0.6 nats of spectrum prior per harmonic source, for 12
  harmonics at 100 to 400 Hz (measured in a review of this page in
  December 2026); how much of that reaches a log odds was not measured.
  BASS also samples the spectrum on a 0.3-ERB grid that moves with f0 in
  every window, and normalizes the excitation. Here $s_k$ is read at
  harmonic numbers, so it stays with harmonic $k$ when f0 moves, and $A$
  is the level of each component. BASS tapers components to zero between
  55 and 30 Hz and over the 1 kHz below its upper limit
  (bass-code-check.md, item 8), and this model has no taper, which matters
  now that the f0 floor is 30 Hz. Last, BASS's configuration adds
  $0.01\,\sigma_s$ to the spectrum kernel's diagonal, and here only
  $\epsilon_s^2$ is added.
- **Option.** Sparse spectra let harmonics be absent (§2.3).

The test `tests/test_priors_and_evidence.py::test_spectrum_prior_matches_numpy` checks this density against the same Gaussian-process density computed with numpy's solve and log determinant.

**A noise source's spectral shape.** A noise source has no frequency
trajectory. Its spectrum is a shape $\mathbf H \in \mathbb R^{113}$ in dB,
sampled every 0.3 ERB from ERB number 0.776 (20 Hz) to 34.38 (9.1 kHz),
within the span of the ear's channels, and shared by all its events
[App. A.2, A.5; noise-source.md, U2] (`priors.noise_spectrum_distribution`):

$$
\mathbf H \sim \mathcal N(\mathbf 0, K_H), \qquad
(K_H)_{ee'} = \sigma_H^2 \exp\left(-\frac{\lvert e - e' \rvert}{\ell_H}\right) + \epsilon_H^2\,\mathbb 1[e = e'],
$$

an Ornstein-Uhlenbeck kernel over ERB number, whose draws can have sharp
edges such as a band-limited noise's cutoff, with $\sigma_H = 8.4$ dB and
$\ell_H = 16.5$ ERB (Table A.2's medians) and $\epsilon_H = 0.5$ dB. Its
level trajectory is a level GP as in §1.3, with the noise row of Table A.2
($\sigma_A = 1.3$ dB, $\ell_A = 0.05$ s, $\beta_A = 1.0$, $\epsilon_A =
0.5$) and a mean level uniform on 0 to 80 dB. With `infer_kernel`, the
level GP's and the shape's $\sigma$ and $\ell$ are latents with Table A.2's
noise priors (§2.1). The tests `tests/test_noise_source.py::test_grid_has_113_points_over_the_ear`, `::test_spectrum_prior_is_ornstein_uhlenbeck`, and `::test_kernel_priors_reproduce_table_a2_medians` check the grid, the kernel, and the kernel priors' medians.

### 1.5 Rendering

The renderer maps $(H, \boldsymbol\theta)$ to a waveform, sampled at
$f_s = 20$ kHz (`sources.trajectory_event`, `scene.Scene.render`). For
each component of each source, frequency and level are interpolated
linearly from the grid to the sample times. A harmonic source's component
$k$ has

$$
f_k(t) = k\,E^{-1}(\phi(t)), \qquad L_k(t) = A(t) + s_k;
$$

a whistle has one component, $f_1(t) = E^{-1}(\phi(t))$ and $L_1(t) = A(t)$.
Event $j$ of source $i$ contributes (dropping the index $i$ on the
right-hand side)

$$
x_{ij}(t) = \gamma_j(t) \sum_k \sqrt2\, r_0\, 10^{L_k(t)/20} \cos\left(2\pi \int_{a_j}^{t} f_k(u)\,du\right),
$$

with the phase integral computed by a cumulative sum over samples, so every
component starts in cosine phase at the event's onset. The sound is

$$
x_i(t) = \sum_{j=1}^{m_i} x_{ij}(t), \qquad x(t) = \sum_{i=1}^{n} x_i(t):
$$

each source's waveform $x_i$ is the sum of its events, and the sound is the
sum of the sources' waveforms.

A component at steady level $L$ has RMS $r_0 10^{L/20}$, so $L$ is its
level in dB re $r_0$.

**A noise source** (`scene.NoiseSource.render`, `noise.render_noise`)
multiplies a pink noise excitation $e(t)$ (power proportional to $1/f$ from
20 Hz up, scaled so that through a flat shape its RMS is 1) by
$\sum_j \gamma_j(t)\, r_0 10^{A(t)/20}$, and filters the product by the
shape: each FFT bin's power is scaled by the sum, over the grid's bands
(raised-cosine bands 0.3 ERB apart), of each band's power gain times
$10^{H_e/10}$. With the shape at 0 dB its RMS is $r_0 10^{A/20}$, as for a
component. In the generative model $e(t)$ is random: a new noise for every
draw. :meth:`render` uses one fixed sample per source, seeded by the
source's name, which is what a listener hears from the model and what the
paper scores (App. A.5). By default the likelihood does not use that
sample (§1.6).

The test `tests/test_noise_source.py::test_flat_noise_has_its_level` checks
a flat noise's RMS against its level, and `::test_two_sources_draw_different_noise`
checks that two noise sources do not share a sample.

The test `tests/test_scene.py::test_constant_harmonic_source_reproduces_the_stimulus` renders a constant harmonic source here and compares it with the same stimulus made by sonore, and `::test_a_scene_sums_its_sources` checks the sum over sources.

### 1.6 Likelihood

The observation is a cochleagram $\mathbf{y}$: an auditory spectrogram,
the level in dB of the sound's energy in each of $C = 64$ frequency
channels (filters with human auditory-filter bandwidths, center frequencies 20 Hz to 9.4 kHz,
§1.7) in each of $M$ time windows (25 ms long, one every 10 ms). Index $c$
is the channel and $m$ the time window; a **cell** $(c, m)$ is one
channel in one window, one pixel of the cochleagram. Given
$(H, \boldsymbol\theta)$, the renderer's sound goes through the same
cochleagram, giving the scene's noise-free cochleagram $\hat{\mathbf y}(\boldsymbol\theta) = \mathcal{C}(x)$, and every
cell is an independent Gaussian around it [§2.2] (`cochleagram.gaussian_log_likelihood`):

$$
\log p(\mathbf{y} \mid \boldsymbol\theta, H) = \sum_{c=1}^{C} \sum_{m=1}^{M}
\log \mathcal{N}\left(y_{cm};\ \hat y_{cm}(\boldsymbol\theta),\ \sigma_y^2\right), \qquad \sigma_y = 10\ \text{dB}.
$$

All the randomness in the observation is this noise: the renderer and the
cochleagram are deterministic and differentiable, so gradients of the log
likelihood with respect to $\boldsymbol\theta$ come from automatic
differentiation.

- **Options.** Another $\sigma_y$ (§2.4), a floor at the threshold of
  hearing (§2.5), an SD per channel by spectral dominance (§2.6), and a
  second observation, the correlogram (§2.7).

**With noise sources.** A noise source's waveform is random given its
latents, so the likelihood its generative model defines is the Gaussian
above averaged over noise samples. The paper scores one fixed sample
instead (§2.10). By default (noise-source.md, U4 (D)) each cell is one
Gaussian whose mean is the cell's expected reading $\bar y_{cm}$ and whose
variance adds the reading's own variance $s_{cm}^2$ over noise samples:

$$
\log p(\mathbf{y} \mid \boldsymbol\theta, H) \approx \sum_{c, m}
\log \mathcal{N}\left(y_{cm};\ \bar y_{cm}(\boldsymbol\theta),\ \sigma_y^2 + s_{cm}^2(\boldsymbol\theta)\right)
$$

(`scene.Scene.log_likelihood`, `expected_noise.expected_reading`). Both
are computed for the FFT ear without drawing a sample. The other sources'
waveform gives each FFT bin of each window a steady component; a noise
source with power spectral density $S$ and amplitude $a(t)$ adds expected
power $a_m^2 K(f)$, with $K$ the noise's spectrum smoothed by the window's
and $a_m^2$ the window's mean square of $a$ (taken as constant within a
25 ms window, an approximation). Each bin's magnitude is then Rice
distributed; the pooled mean magnitudes give a level $L_0$; and the
offset of the mean dB reading from $L_0$ and its SD $s$ are read from a
table measured once by Monte Carlo
(`tools/measurements/noise_moment_table.py`), per channel, against how
far $L_0$ is above the floor and against how much the steady sources
steady the reading (the cell's spread ratio, an approximate SD with them
over the same without them). This is not a cell-by-cell model of the
whole joint distribution: neighboring cells of one noise sample are
correlated, and the Gaussian per cell ignores that.

- **Check.** `tools/measurements/noise_expected_check.py` compares this
  likelihood with a Monte Carlo average over 340 noise samples, for pink
  and high-pass noise at 35, 40, 50, and 70 dB, and for a 1 kHz tone at
  −10, 0, and +10 dB re 70 dB pink noise, on observations that are a new
  noise sample's cochleagram as it is and with $\sigma_y$ noise added.
  On 2026-12-31 it met the pass rule written in noise-source.md U4 before
  the check (within 5 nats per second of the Monte Carlo average, and the
  mean within 0.3 dB in every channel) on every condition for seeds 0, 1,
  and 2: the largest difference was 4.6 nats per second (pink noise at
  50 dB) and the largest mean bias 0.25 dB.
- **Departure from the paper.** The paper scores one fixed noise sample
  (option `frozen`, §2.10), whose own fluctuations the 10 dB noise must
  absorb; here the sample is averaged out. Only the FFT ear is written:
  with the gammatone ear or the correlogram term, a hypothesis with a
  noise source stops with an error unless `frozen` is chosen.

The test `tests/test_cochleagram.py::test_gaussian_log_likelihood` checks this likelihood against the Gaussian log density written out cell by cell, and `tests/test_scene.py::test_the_likelihood_sd_reaches_the_fit_and_the_evidence` checks that the chosen $\sigma_y$ reaches both the fit and the evidence.

### 1.7 The cochleagram

**FFT cochleagram** (the default from experiment A02 on;
`cochleagram.FFTCochleagram`). BASS computes its cochleagram with Ellis's
(2009) approximation: a short-time spectrum pooled into channels shaped
like gammatone filters [App. A.5]. With a symmetric Hann window $w$ of
$W = 500$ samples (25 ms), a hop of $R = 200$ samples (10 ms) and an FFT of
$N = 1024$ points,

$$
X_m[q] = \sum_{n=0}^{W-1} w[n]\, x[mR + n]\, e^{-2\pi i q n / N}, \qquad q = 0, \dots, N/2.
$$

Channel $c$ has center frequency $f_c$, the 64 centers equally spaced in
ERB number from 20 to 9423 Hz, and the magnitude response of a fourth-order
gammatone with bandwidth parameter $b_c = 0.5 \times 1.019\,B(f_c)$ (half an
ERB), normalized to 1 at $f_c$:

$$
G_c(f) = \frac{|\Gamma_c(f)|}{|\Gamma_c(f_c)|}, \qquad
\Gamma_c(f) = \left(b_c + i(f - f_c)\right)^{-4} + \left(b_c + i(f + f_c)\right)^{-4}.
$$

The cell's value is the pooled magnitude in dB, floored at 20 dB. The
formulas are written for the noise-free cochleagram $\hat{\mathbf y}$ of the
rendered sound $x$; the observed $\mathbf y$ is the same computation on the
sound heard.

$$
\hat y_{cm} = \max\left(20 \log_{10} \frac{\frac{1}{N} \sum_q G_c(f_q)\, |X_m[q]|}{r_0},\ 20\right).
$$

The factor $1/N$ is BASS's: the channels are not calibrated, so a
sinusoid reads below its level, by about 12.8 dB in the channel at 104 Hz
and 3.3 dB in the one at 2974 Hz (default from experiment A04 on, "BASS's
gain"). Calibrated channels are an option (§2.9).

True gammatone filters are an option (§2.8).

- **Departure, deliberate.** BASS's FFT cochleagram has channels 2 to 3.6
  times wider than true half-ERB filters below 600 Hz, and uncalibrated
  gains. Each moved our thresholds toward the paper's, so both are used to
  reproduce the paper ([A02](../results/A02-fft-cochleagram.md),
  [A04](../results/A04-bass-gain.md)). Neither is a claim about the ear.
- **What it leaves out.** The cochleagram keeps no phase, and smooths
  envelope modulation above a few tens of Hz. The design
  [timing-likelihood.md](design/timing-likelihood.md) and its first
  result, [T01](../results/mistuned-harmonic.md#t01), are about this.

The test `tests/test_cochleagram.py::test_calibrated_fft_cochleagram_reads_a_tone_at_a_center` checks that a 60 dB tone at a channel's center reads 60 dB within 0.01 dB, and the tests `::test_fft_channels_are_wider_at_low_frequencies` and `::test_bass_gain_is_a_fixed_offset_per_channel_and_largest_at_low_frequencies` check the channel widths and gains. BASS's code itself is not run in the tests. Its channel gains were compared with BASS's code once, on 2026-10-06, and agreed within 0.6 dB per channel (design-v1.md, D4).

## 2. Options

Each section below is one option: what it changes in §1, its field in
`sonore_infer.model.Model` (and the tools' flag), the experiments that
used it, and its entry in the register of parts. Every option is off in
the default model, and a results page's Model section names the options
its runs used. Options can be combined unless a section says otherwise.

### 2.1 Inferred GP kernels

`model.harmonic.infer_kernel` and `model.whistle.infer_kernel`
(`--infer-kernel`; `Model.bass()` has both on). Used by C01, C02, N01,
and the ABA runs of P10 and P13. BASS's own model: origin BASS, a claim
about sounds.

The $\sigma$ and $\ell$ of each Gaussian process (frequency, level and,
for a harmonic source, spectrum; §1.3, §1.4) become latents of each
source instead of fixed medians, each under Table A.2's prior
(`priors.KernelParameterPrior`). With $\psi$ one of these numbers,

$$
\psi = \operatorname{softplus}(u), \qquad
u \sim \mathcal N\left(\mu_\psi, \operatorname{softplus}(c_\psi)^2\right)
\ \text{truncated to}\ \left[\operatorname{softplus}^{-1}(\psi_{\min}), \operatorname{softplus}^{-1}(\psi_{\max})\right],
$$

where $\mu_\psi$ and $c_\psi$ are the table's two numbers (the second read
as the inverse softplus of the SD; `tools/measurements/table_a2_quartiles.py`
checks that this reading gives the table's quartiles) and
$[\psi_{\min}, \psi_{\max}]$ its bounds. The latent is $v$, with
$u = u_{\min} + (u_{\max} - u_{\min})\,\operatorname{sigmoid}(v)$, so that
every real $v$ is allowed and a Gaussian fitted to the posterior never
puts mass outside the bounds. A fit starts with $\psi$ at the median.

| Process | $\sigma$: $\mu, c$, bounds | $\ell$: $\mu, c$, bounds [s; Cams for the spectrum] |
|---|---|---|
| frequency (f0 and whistle) | 5.6, 4.7, [0.1, 33] | 2.2, 6.0, [0.01, 10] |
| harmonic level | 7.8, 2.2, [0.1, 50] | −1.7, 0.99, [0.01, 10] |
| whistle level | 1.0, −0.96, [0.1, 50] | 6.9, 0.23, [0.01, 10] |
| harmonic spectrum | 12.0, 4.6, [0.1, 50] | −0.13, 9.2, [0.1, 33] |

- **Departure.** The f0 lengthscale's lower bound is 0.01 s, not the
  0.1 s printed, because the table's own quartiles need 0.01
  ([C01](../results/C01-kernel-inferred.md)); BASS's configuration also
  has 0.01.

The test `tests/test_kernel_latents.py::test_kernel_priors_reproduce_the_quartiles_of_table_a2` and the script `tools/measurements/table_a2_quartiles.py` draw from each prior and compare the quartiles with those printed in Table A.2. The test `::test_truncated_normal_is_a_density_on_its_interval` checks that the truncated normal integrates to one on its interval.

### 2.2 The paper's f0 floor

`model.harmonic.frequency_floor_hz = None` and the same for whistles
(`--paper-floor`; `Model.bass()`). Every run before 2026-11-06 used it.
Origin BASS.

The floor of the mean frequency $\bar\phi$ (§1.3) goes back to Table
A.2's 3 Cams (87.5 Hz): $\bar\phi \sim \mathcal U(3, 33.19)$ Cams. The
upper bound 33.19 Cams (8 kHz) is BASS's configuration; Table A.2 prints 33.
Other
floors in Hz can be set the same way (`--floor`; design
relative-pitch-prior P12).

The tests `tests/test_sparse_spectrum.py::test_the_default_floor_is_30_hz_and_none_is_table_a2` and `::test_the_floor_admits_lower_frequencies_and_widens_the_uniform` check the floor and the width of the uniform it sets.

### 2.3 Sparse spectra

`model.harmonic.sparse_spectrum` (`--sparse-spectrum`; design
relative-pitch-prior P10 (B), P11 (B)). Used by P03 and P05 to P12.
Added, a claim about sounds (harmonics can be missing), written after
P01's miss; left off by decision P13 of relative-pitch-prior.md.

Each harmonic's level gets an offset $o_k$ whose prior says the harmonic
is present (near 0 dB) or absent (far below), with the probability of
present a latent too (`priors.presence_offset_distribution`):

$$
\pi = \operatorname{sigmoid}(z), \qquad z \sim \operatorname{Logistic}(0, 1)\ \ (\text{so } \pi \sim \mathcal{U}(0, 1)),
$$

$$
o_k \overset{\text{iid}}{\sim} \pi\,\mathcal{N}(0, 1^2) + (1 - \pi)\,\mathcal{N}(-40, 10^2)\ \text{dB}.
$$

The three numbers (1, −40, and 10 dB) are hand-set assumptions, not fits:
present within a dB or so, absent 40 dB down (below the cochleagram's
20 dB floor for the stimuli it was made for), give or take 10. The
rendered level of harmonic $k$ (§1.5) becomes $L_k(t) = A(t) + s_k + o_k$.
A fit from one start rarely moves a harmonic between present and absent,
so the tools fit each start on its own and add up the evidence of the
distinct modes (relative-pitch-prior.md, P14).

The test `tests/test_sparse_spectrum.py::test_presence_mixture_sums_present_and_absent_per_harmonic` checks the mixture written out harmonic by harmonic, and `::test_standard_logistic_is_beta_one_one_in_logit_coordinates` checks the standard logistic density and that it integrates to one.

### 2.4 Another likelihood SD

`model.noise.sigma_db` (`--sigma`). Used by B03 (5 dB) and P09 (a check
at 25.4 dB). $\sigma_y$ of §1.6 takes the given value instead of
BASS's 10 dB.

The test `tests/test_scene.py::test_the_likelihood_sd_reaches_the_fit_and_the_evidence` checks that a changed $\sigma_y$ reaches both the fit and the evidence.

### 2.5 Threshold floor

`model.ear.threshold_floor` (`--threshold-floor`; design
relative-pitch-dominance P19). Used by P09 to P13. Added, a claim about
the listener, written after P09's miss; left off by decision P13 of relative-pitch-prior.md.

Channel $c$ of both $\mathbf{y}$ and $\hat{\mathbf y}(\boldsymbol\theta)$
is floored at the larger of 20 dB and the threshold of hearing at $f_c$
(`hearing.threshold_of_hearing_db`; Terhardt et al., 1982, Eq. 8),

$$
T(f) = 3.64\,(f/1000)^{-0.8} - 6.5\,e^{-0.6\,(f/1000 - 3.3)^2} + 10^{-3}\,(f/1000)^4\ \text{dB SPL},
$$

converted to the channel's own units. This reads dB re $r_0$ as dB SPL.

The test `tests/test_hearing.py::test_threshold_matches_eq_8` checks the threshold against Terhardt's Eq. 8 written out, and `::test_threshold_floor_only_raises_low_channels` checks that the floor raises only the low channels.

### 2.6 Dominance

`model.noise.dominance` (`--dominance`; design relative-pitch-dominance
P20). Used by P09 to P12. Added, a claim about the listener, written
after P09's miss; left off by decision P13 of relative-pitch-prior.md. Not combined with the
correlogram term (§2.7).

Each channel gets its own SD, $\sigma_c = \sigma_y / \sqrt{w(f_c)}$, with

$$
w(f) = \left[1 + 0.07\,(f/700 - 700/f)^2\right]^{-1/2}
$$

($f$ in Hz; Terhardt et al., 1982, Eq. 12), so a channel counts in
proportion to its spectral dominance, which is largest at 700 Hz
(`hearing.dominance_sigma`).

The tests `tests/test_hearing.py::test_dominance_peaks_at_700_hz_and_is_symmetric_in_log_frequency` and `::test_dominance_sigma_shape_and_value` check the weight's peak, its symmetry, and its values.

### 2.7 Correlogram term

`model.noise.correlogram` (`"autocorrelation"`, `"yin"`, or `"linear"`)
and `model.noise.sigma_r` (`--correlogram`, `--sigma-r`;
timing-likelihood.md, T2 to T7). Used by T01. Added, a claim about the
listener (the ear keeps periodicity), planned 2026-10-18 for a
physiological reason and also aimed at misses (100 Hz harmonic 1, P06).

A second observation is added to the cochleagram
(`correlogram.Correlogram`, `correlogram.WithCorrelogram`). Each
channel's gammatone output $g_c(t)$ (the filters of §2.8, with the same
threshold floor) is half-wave rectified, $h_c = \max(g_c, 0)$, or not,
for the linear control of decision T3 in timing-likelihood.md. In time window $m$ (the cochleagram's:
Hann window $\tilde w$ normalized to sum to 1, 25 ms every 10 ms), at lag
$\tau$ from 0 to 35 ms,

$$
r_{cm}(\tau) = \sum_n \tilde w[n]\, h_c(mR + n)\, h_c(mR + n + \tau).
$$

The term compares either $r_{cm}(\tau) / r_{cm}(0)$ (timing-likelihood.md, T2 (A1);
`"autocorrelation"` and `"linear"`) or YIN's normalized difference
function (timing-likelihood.md, T2 (A2), `"yin"`; de Cheveigné & Kawahara, 2002), built from
$d_{cm}(\tau) = \sum_n \tilde w[n]\,(h_c(mR+n) - h_c(mR+n+\tau))^2$
divided by its mean over lags 1 to $\tau$. Denominators are floored at
the power of a rectified sinusoid at 20 dB. Every 5th lag (0.25 ms) is
kept, and each value is an independent Gaussian with SD $\sigma_r$,
added to the cochleagram's term:

$$
\log p = \sum_{c,m} \log \mathcal N\left(y_{cm}; \hat y_{cm}(\boldsymbol\theta), \sigma_y^2\right) +
\sum_{c,m,\tau} \log \mathcal N\left(\rho^{\text{obs}}_{cm\tau}; \rho_{cm\tau}(\boldsymbol\theta), \sigma_r^2\right),
$$

with $\rho$ the chosen measure. Fits start from a fit on the cochleagram
alone (timing-likelihood.md, T7).

The test `tests/test_correlogram.py::test_matches_direct_sums` checks both measures against the sums over samples computed directly in the test. The tests `::test_autocorrelation_peaks_at_the_period` and `::test_joined_likelihood_is_the_sum_of_both_terms` check the peak at the period and the sum of the two likelihood terms.

### 2.8 Gammatone cochleagram

`model.ear.filters = "gammatone"` (`--cochleagram gammatone`;
`cochleagram.Cochleagram`). Used by A01 and T01.

The same 64 gammatones as in §1.7, applied as filters: $e_c(t)$ is the
magnitude of the analytic signal of channel $c$ (its Hilbert envelope),
and with $\tilde w$ the Hann window normalized to sum to 1,

$$
\hat y_{cm} = \max\left(10 \log_{10} \frac{\frac12 \sum_n \tilde w[n]\, e_c^2(mR + n)}{r_0^2},\ 20\right),
$$

so a sinusoid at $f_c$ and level $L$ reads $L$. Unlike the FFT
cochleagram, each channel has the gammatone's own bandwidth at every
center frequency.

The tests `tests/test_cochleagram.py::test_filters_match_sonore`, `::test_envelopes_match_sonore`, and `::test_levels_match_sonore_time_domain_envelopes` compare the filters, envelopes, and levels with sonore's own filterbank.

### 2.9 Calibrated FFT channels

`model.ear.bass_gain = False` (`--cochleagram fft-calibrated` in
`compare_mistuned_harmonic.py`). Used by A02 and A03.

Each channel of the FFT cochleagram (§1.7) is divided by its response
to a sinusoid of RMS 1 at $f_c$ instead of by BASS's $N$, so that
sinusoid reads its level.

The test `tests/test_cochleagram.py::test_calibrated_fft_cochleagram_reads_a_tone_at_a_center` checks the calibration with a 60 dB tone.

### 2.10 Noise rendering

`model.noise_source.render`, `"expected"` by default (§1.6). Used by no
experiment yet.

- `"frozen"` is the paper's renderer (App. A.5), set by `Model.bass()`:
  the likelihood is §1.6's Gaussian around the cochleagram of the source's
  one fixed pink noise sample, as for the other kinds. For 1 s of pink
  noise at 70 dB, the mismatch between the frozen sample and a recording
  of another sample of the same noise lowers the log likelihood by 584
  nats on average, against 291 for the mismatch with the mean cochleagram
  (`tools/measurements/noise_fluctuation.py`).
- `"expected_mean_only"` uses the expected reading $\bar y_{cm}$ of §1.6
  with variance $\sigma_y^2$ alone. It was more than 200 nats per second
  above the Monte Carlo average on pink-noise observations without added
  noise (`noise_expected_check.py`), so it overstates how well a noise
  explains a recording.

The test `tests/test_noise_source.py::test_render_modes_score_finite_with_gradients`
checks that every mode gives a finite likelihood with finite gradients
and that `frozen` is the Gaussian around the rendered sample.

## 3. Inference for one hypothesis

For a hypothesis $H$, the log joint density is

$$
\log p(\mathbf{y}, \boldsymbol\theta \mid H) = \log p(\mathbf{y} \mid \boldsymbol\theta, H) + \log p(\boldsymbol\theta \mid H),
$$

the second term being the sum of §1.2 to §1.4's log densities
(`scene.Scene.log_joint`). Inference asks for the **evidence** (marginal
likelihood) of $H$ [App. B.1.1]:

$$
Z_H = p(\mathbf{y} \mid H) = \int p(\mathbf{y} \mid \boldsymbol\theta, H)\, p(\boldsymbol\theta \mid H)\, d\boldsymbol\theta.
$$

A hypothesis with more sources can always fit at least as well; $Z_H$
averages the fit over the prior, which builds in the Occam penalty.

### 3.1 Posterior mode

$$
\boldsymbol\theta^* = \arg\max_{\boldsymbol\theta} \log p(\mathbf{y}, \boldsymbol\theta \mid H),
$$

found by Adam with a step size per parameter in its own units (ERB number,
dB, seconds), from one or more starting points, keeping the best
(`fit.fit`, `scene.evaluate`). The starts are the stimulus's own parameters
as the paper gives them [App. C] for enumerated hypotheses, or the
detector's candidates in the search (§4.3). Milestones (a) and (b) ran 300
steps; from 2026-10-15 fits run until the objective rises by less than a
tolerance over 1000 steps.

This section has no formula to check. The test `tests/test_sources_and_fit.py::test_fit_recovers_f0_and_level` checks that a fit recovers a tone's known f0 and level.

### 3.2 Laplace estimate

With $\mathbf{Q}$ the Hessian of $-\log p(\mathbf{y}, \boldsymbol\theta \mid H)$
at $\boldsymbol\theta^*$ and $\lambda_1, \dots, \lambda_d$ its eigenvalues
(`evidence.log_evidence`),

$$
\log \hat Z_H^{\text{Laplace}} = \log p(\mathbf{y}, \boldsymbol\theta^* \mid H) + \frac{d}{2}\log 2\pi
- \frac12 \sum_{i=1}^{d} \log \max(\lambda_i, 10^{-6}).
$$

An eigenvalue raised to $10^{-6}$ means the mode is not a true peak (a flat
direction, or a saddle); the estimate is then marked unreliable. How a
results page treats such a row has changed over time. Up to A05 the row
was left out. A07 and T01 kept it (29 of T01's 80 held-out rows, with
`--keep-floored`). Since 2026-12-07 the row is rerun with the variational
estimate, which replaces it.

The test `tests/test_priors_and_evidence.py::test_evidence_of_a_gaussian_model` uses a model whose evidence is known in closed form and for which the Laplace estimate is exact.

### 3.3 Importance sampling

The Laplace Gaussian $q = \mathcal{N}(\boldsymbol\theta^*, \mathbf{Q}^{-1})$
(with the same floor) is the proposal for $S = 128$ draws:

$$
\hat Z_H^{\text{IS}} = \frac1S \sum_{s=1}^{S} w_s, \qquad
w_s = \frac{p(\mathbf{y}, \boldsymbol\theta_s \mid H)}{q(\boldsymbol\theta_s)}, \qquad
\boldsymbol\theta_s \sim q,
$$

unbiased for $Z_H$. The effective sample size
$\left(\sum_s w_s\right)^2 / \sum_s w_s^2$ says how well $q$ covers the
posterior.

The test `tests/test_priors_and_evidence.py::test_evidence_of_a_gaussian_model` checks this estimate against the same closed form, and `::test_draws_the_model_rejects_carry_no_weight` checks that draws the log joint rejects get zero weight.

### 3.4 Variational estimate

From experiment A07 on, as the paper does [App. B.3], a Gaussian is fitted
to the posterior by maximizing the evidence lower bound, then used as the
importance-sampling proposal (`evidence.variational_evidence`). The
coordinates are whitened by the Hessian at the mode: with
$\mathbf{Q} = V \operatorname{diag}(\lambda) V^\top$ and
$W = V \operatorname{diag}\left(\max(|\lambda_i|, 10^{-2})^{-1/2}\right)$,

$$
\boldsymbol\theta = \boldsymbol\theta^* + W\mathbf{z}, \qquad
q(\mathbf{z}) = \mathcal{N}\left(\boldsymbol\mu, \operatorname{diag}(e^{2\boldsymbol\omega})\right),
$$

$$
\mathcal{L}(\boldsymbol\mu, \boldsymbol\omega) = \mathbb{E}_{q}\left[\log p(\mathbf{y}, \boldsymbol\theta^* + W\mathbf{z} \mid H)\right]
+ \mathbb{H}[q] + \log|\det W| .
$$

$\mathcal{L}$ is maximized by Adam (2000 steps, rate 0.01, 10
reparameterized draws per step; draws outside the prior's support are left
out of a step). Some checks ran fewer steps; T01's ran 500. With every draw
inside the support $\mathcal{L} \le \log Z_H$. Where $q$ puts mass outside
the support its own ELBO is $-\infty$, so the bound reported is that of $q'$,
$q$ restricted to the support and renormalized, a proper distribution on it:

$$
\mathcal{L}(q') = \mathbb{E}_{q'}\left[\log p(\mathbf{y}, \boldsymbol\theta \mid H) - \log q(\boldsymbol\theta)\right] + \log P_q(\text{support}) \le \log Z_H,
$$

estimated from the draws that fall inside the support, with the mass
estimated by the fraction of draws inside (`evidence.restricted_elbo`). The
reported ELBO is the mean of the last tenth of the steps when no draw of the
fit or of importance sampling fell outside the support. Otherwise it is
$\mathcal{L}(q')$ estimated from the $S = 256$ importance draws, and it is
$-\infty$ when none of them is inside. Until 2026-12-31 the steps' mean was
reported in every case, with $\mathbb{H}[q]$ of the whole $q$, which can
exceed $\log Z_H$ (issue #242): on a uniform prior on [0, 1] with a Gaussian
likelihood centered at 0.95 with SD 0.1 (exact $\log Z_H = -0.37$) it gave
+0.79, and now gives −2.23. The fit itself is unchanged: the gradient of a
step's estimate is the same either way, and nothing pushes $q$ back inside
the support, so on that model $q$ drifts out (mean 1.35, 1% of its draws
inside) and the importance estimate is −2.22, 1.85 nats low
(`tests/test_priors_and_evidence.py::test_the_elbo_stays_below_log_z_with_a_bounded_prior`).
The importance estimate uses $q$ with $S = 256$ draws.

- **Departure.** The paper ran 250 steps of variational inference for each
  hypothesis in its search and longer fits for the best ones [App. B.2–B.3],
  starting from its proposals. We start from the posterior mode and whiten
  by its Hessian. A07 found the same thresholds by Laplace and by this.

The test `tests/test_priors_and_evidence.py::test_variational_evidence_of_a_gaussian_model` checks this estimate against the same closed form, and `::test_variational_evidence_where_the_curvature_at_the_mode_misleads` checks a model whose curvature at the mode makes the Laplace estimate far too small. Both test models have priors with full support; `::test_the_elbo_stays_below_log_z_with_a_bounded_prior` checks the bounded case above.

## 4. From evidence to what the model hears

### 4.1 Posterior over hypotheses

$$
\log p(H \mid \mathbf{y}) = \log Z_H + \log p(H) - \log p(\mathbf{y}),
$$

so for a set of hypotheses, $p(H_i \mid \mathbf{y}) \propto Z_{H_i}\, p(H_i)$,
normalized over the set. Two hypotheses are compared by their **log
posterior odds**:

$$
\log O_{21} = \left(\log Z_{H_2} + \log p(H_2)\right) - \left(\log Z_{H_1} + \log p(H_1)\right).
$$

$\log Z_H$ is whichever estimate the page says: Laplace, importance from
Laplace, or importance from the variational fit (the ELBO where
importance sampling fails).

The test `tests/test_thresholds.py::test_probability_from_log_odds` checks two values written out by hand. The sum over hypotheses has no separate check.

### 4.2 Thresholds

When hypothesis $H_0$ (say, one source) explains low values of a stimulus
parameter $v$ (say, mistuning) and $H_1$ high values, the paper defines the
threshold $\tau$ by Eqn 2. Read as integrals over $[v_{\min}, v_{\max}]$,
with the posterior interpolated linearly between the values run, it is the
area under the $H_0$ curve (`thresholds.threshold`):

$$
\tau = v_{\min} + \int_{v_{\min}}^{v_{\max}} p(H_0 \mid \mathbf{y}(v))\, dv.
$$

When $H_0$ wins everywhere, $\tau = v_{\max}$, which the paper reports as
not measurable. Some pages also give the rule in BASS's analysis code,
computed outside this repository because BASS has no license
([A06](../results/A06-bass-own-code.md)).

For Shepard pairs ([P03](../results/P03-shepard-pairs.md)), P(up) is the
posterior mass of the hypotheses whose fitted f0 (or whistle frequency)
rises from the first tone to the second.

The test `tests/test_thresholds.py::test_both_sides_of_eqn_2_balance` integrates the two sides of Eqn 2 numerically on a fine grid and checks that they are equal, and `::test_step_gives_the_crossing` checks where linear interpolation crosses a probability of 0.5.

### 4.3 Search over structures

Enumeration needs the hypotheses written by hand. The search
(`search.search`, milestone-c.md, C9 and C10, experiment
[C03](../results/C03-search.md)) builds them from the sound instead, after
the paper's sequential inference [App. B.2]:

1. A detector (`detect.detect`) finds onset groups in the cochleagram and,
   for each, candidate explanations: whistles at spectral peaks, and
   harmonic sources at f0s found by subharmonic summation.
2. Onset groups are taken in time order, one per round. Each kept
   hypothesis is extended by each explanation of the group (each event
   joining a compatible existing source or starting a new one), or by
   leaving the group out, within the paper's limits on sources and events
   [App. B.2.2].
3. Every extension is fitted (§3.1) to the sound up to the next group and
   ranked by $\log \hat Z^{\text{Laplace}} + \log p(H)$; the best few go on.
4. The detector is run again on what the best hypothesis leaves
   unexplained, and cleanup moves (remove, merge, change kind) are tried
   [App. B.2.4].
5. The best by the screen get the variational estimate (§3.4), which ranks
   them.

- **Option, off by default: several f0 starts** (`f0_scales`,
  `--f0-scales` in `search_scene.py`). Each hypothesis with a harmonic
  source is fitted once per scale $s$, from the detector's f0 start
  multiplied by $s$, and the fit with the highest log joint is kept. C03
  uses the scales 0.98, 0.99, 1, 1.01, and 1.02: the just fifth's two-note
  fit reaches the notes' f0s only from about 1% above the detector's.

- **Departure.** The paper's proposals come from a trained segmentation
  network and its screening fits are variational; ours come from a
  hand-built detector and screening uses MAP and Laplace (milestone-c.md, C9 (A)
  and C10 (B)).

The search has no closed form to check. The tests in `tests/test_search.py` check the detector and the moves on stimuli whose sources are known.

### 4.4 Online inference

For streaming and buildup ([O01](../results/O01-online-buildup.md),
[O02](../results/O02-online-speed.md); online.md, O1 to O10), the sound arrives in
windows $\mathbf{y}_1, \mathbf{y}_2, \dots$ ending at times $t_1, t_2,
\dots$ (`online.run_online`). The evidence of the sound so far is the
product of predictive likelihoods,

$$
\log p(\mathbf{y}_{1:k} \mid H) = \sum_{j=1}^{k} \log p(\mathbf{y}_j \mid \mathbf{y}_{1:j-1}, H),
$$

each term estimated as a difference of two Laplace estimates,
$\log \hat Z_j(F_j) - \log \hat Z_{j-1}(F_j')$, where $F_j$ is the set of
latents still free at window $j$ and $F_j'$ is $F_j$ without the latents
that window added. After each window a few Adam steps move only the free
latents.

- **Fixed lag** (online.md, O3 (B)). Grid deviations older than a lag $L$, and the
  timing of events that ended before $t_k - L$, are frozen at their values.
  Their prior terms stay in the log joint, so the free latents are
  conditioned on them exactly. Trajectory means and kernel latents are never
  frozen. With $L = \infty$ the terms telescope to the batch Laplace
  estimate of the whole prefix. A latent is frozen only after it has been
  free in one window term, so a source born more than $L$ after the start
  (or a grid point inside a long silence) is integrated once before its past
  freezes.
- **Leaky decision variable** (online.md, O10). With $\Delta_j^{(a)}$ and
  $\Delta_j^{(b)}$ two hypotheses' window terms,
  $D_k = \sum_{j \le k} e^{-(t_k - t_j)/\tau_D} \left(\Delta_j^{(a)} - \Delta_j^{(b)}\right)$;
  $\tau_D = \infty$ is the full log odds without the structure prior.
- **Reset after silence** (order-effects-reset E12, a readout and
  structure rule, not inferred; applied in the O03 analysis, not in
  `run_online`). After a silence of at least 0.5 s, $D$ is set to 0 and
  only hypotheses whose sources end at the silence and start anew after
  it are compared, so what follows is scored as a fresh sequence.
- **Summarizing the past** (online-speed.md, S4, default on). The likelihood of time
  windows that only frozen and whole-sound latents reach is replaced by
  its second-order Taylor expansion in the whole-sound latents
  (assumed-density filtering), so each step renders only the recent sound.

The tests `tests/test_online.py::test_window_terms_sum_to_the_exact_evidence_with_no_lag` and `::test_with_no_lag_the_online_total_is_the_batch_laplace_at_the_final_mode` check that with no lag the window terms add up to the batch Laplace estimate. The test `::test_the_past_summary_is_exact_at_its_expansion_point` checks the summary of the past, and `::test_leaky_log_odds` checks the leaky sum against its geometric-series limit.

## 5. The source-and-room model

Experiments [R01](../results/R01-source-and-room.md) and
[R02](../results/R02-atypical-rooms.md) ask whether a room's reverberation
time can be told apart from the source from one sound (source-reverb.md, R1 to R8).
The model is separate from §1 to §4.

Every quantity, as in "The model at a glance" for §1 (all added by this
project; BASS has no room):

| Quantity | Kind | Distribution or formula | Depends on | §  |
|---|---|---|---|---|
| $r$, median RT60 [s] | latent | Gamma, shape 1.9668, scale 0.2203 s (fitted to Traer & McDermott's survey) | none | 5.1 |
| DRR | fixed | 9.9 dB, the survey's median | none | 5.1 |
| $\kappa_b, \kappa_t$, correlation lengths across bands and time | latent | log-uniform on $[\psi_0/\sqrt{10}, \psi_0\sqrt{10}]$ | none | 5.1 |
| $s$, level SD [dB] | latent | log-uniform on $[3, 30]$ | none | 5.1 |
| $\mathbf l$, source levels, 39 bands by 41 steps | latent | $\mathcal N(\boldsymbol\mu, s^2 R_b \otimes R_t)$ | $\kappa_b, \kappa_t, s$ | 5.1 |
| $P_{bk}$, expected block energy [dB] | computed | source energies convolved with the room's expected gain, plus $\beta_e = -1.3$ dB | $\mathbf l, r$ | 5.2 |
| $\mathbf Y$, observed block energies [dB] | observed | $\mathcal N(P_{bk}, \sigma_e^2)$ above a floor, $\sigma_e = 3.6$ dB | $P$ | 5.2 |

[![Plate diagram of the source-and-room model](figures/model-source-room.svg)](figures/model-source-room.svg)

Symbols as in the diagram of the default model ("The model at a glance").
$\boldsymbol\psi_0$ stands for the ranges of the three log-uniform priors
on $\kappa_b$, $\kappa_t$, and $s$; $k$ and $\vartheta$ are the shape and
scale of the gamma prior on the RT60 $r$ (this $k$ is not the block index
of the box); $\mathbf l$ is the whole grid of
source levels (one node, because its 1,599 values are correlated with each
other); the box repeats over the 39 bands $b$ and 41 blocks $k$.

### 5.1 Latents and priors

- **The room**: its median RT60 $r$ [s], with a gamma prior fitted to
  Traer & McDermott's (2016) survey of everyday spaces
  (`room.log_prior_rt60`), shape $k = 1.9668$ and scale $\vartheta = 0.2203$ s:
  $p(r) = r^{k-1} e^{-r/\vartheta} / \left(\Gamma(k)\, \vartheta^k\right)$.
  The direct-to-reverberant ratio is fixed at the survey's median, 9.9 dB.
- **The source's statistics** $\boldsymbol\psi = (\kappa_b, \kappa_t, s)$:
  correlation lengths across bands [Cams] and time [s], and level SD [dB];
  each log-uniform on $[\psi_0/\sqrt{10}, \psi_0\sqrt{10}]$ around
  $\psi_0 = (8.78, 0.154)$ for the two lengths, and on $[3, 30]$ dB for $s$.
- **The source**: a grid of levels $\mathbf{l}$ in dB, 39 bands by 41 time
  steps of 10 ms, Gaussian with separable exponential correlation
  (McDermott, Wrobleski & Oxenham, 2011; `spectrotemporal.SpectrogramPrior`):

$$
\mathbf{l} \sim \mathcal{N}\left(\boldsymbol\mu,\ s^2\, R_b \otimes R_t\right), \qquad
(R_b)_{bb'} = \rho_b^{|b - b'|}, \quad (R_t)_{kk'} = \rho_t^{|k - k'|},
$$

$$
\rho_b = e^{-\Delta_E / \kappa_b}, \qquad \rho_t = e^{-\Delta / \kappa_t},
$$

  with $\Delta_E$ the band spacing in ERB number and $\mu_b$ rising with
  each band's width in Hz so the long-term spectrum is flat on average.
  Both factors are first-order autoregressions, so the density needs no
  dense covariance matrix.

The tests `tests/test_sourceroom.py::test_prior_matches_the_spectrogram_prior`, `tests/test_spectrotemporal.py::test_log_prob_matches_dense_gaussian`, and `tests/test_room.py::test_rt60_prior_is_the_gamma_density` check the source prior against the spectrogram prior, the spectrotemporal density against a dense Gaussian, and the RT60 prior against the gamma density.

### 5.2 Likelihood

The representation is the energy of each of the 39 half-cosine ERB bands
(20 to 4000 Hz) in 10 ms blocks (`blockpower.BlockPower`). The model
predicts its *expected* value: the source's expected block energies
$S_b(j)$, from $\mathbf{l}$, convolved band by band with the room's
expected gain $g_b(k; r)$, averaged over the room's random noise
(`room.RoomGain`):

$$
\mathbb{E}[e_b(k)] = \sum_j S_b(j)\, g_b(k - j; r).
$$

With $Y_{bk}$ the observed block energy in dB, $P_{bk} = 10\log_{10}\mathbb{E}[e_b(k)] + \beta_e$,
a floor $F = \max_{b,k} Y_{bk} - 60$ dB, and $\beta_e = -1.3$ dB,
$\sigma_e = 3.6$ dB measured against renders (`tools/source_room/block_power_error.py`),

$$
\log p(\mathbf{Y} \mid \mathbf{l}, r) = \sum_{b,k} \log \mathcal{N}\left(\max(Y_{bk}, F);\ \max(P_{bk}, F),\ \sigma_e^2\right).
$$

The test `tests/test_blockpower.py::test_phase_correlation_is_the_hypergeometric_function` checks the phase correlation against the hypergeometric function, and `::test_source_energy_matches_renders_on_average` and `tests/test_room.py::test_gain_predicts_reverberant_noise_on_average` check the predicted energies against sonore renders on average. The script `tools/source_room/block_power_error.py` measures $\sigma_e$.

### 5.3 Inference

(`sourceroom.infer`.) At fixed $(r, \boldsymbol\psi)$ the 1,599 levels are
integrated out by Laplace, at the mode found by Newton's method with the
exact Hessian $P$:

$$
\log p(\mathbf{Y} \mid r, \boldsymbol\psi) \approx \log p(\mathbf{Y} \mid \mathbf{l}^*, r)
+ \log \mathcal{N}(\mathbf{l}^*; \boldsymbol\mu, \Sigma_{\boldsymbol\psi}) + \frac{D}{2}\log 2\pi - \frac12 \log\det P .
$$

$\boldsymbol\psi$ is maximized and integrated out by Laplace in log
coordinates, and $r$ is placed on a grid of 15 points from 0.1 to 2 s,
refined where the posterior has mass, and integrated on those points to
give $p(r \mid \mathbf{Y})$.

The tests `tests/test_sourceroom.py::test_likelihood_derivatives_are_exact`, `::test_evidence_gradient_in_theta_is_exact`, and `::test_laplace_at_the_mode_equals_log_evidence` check the likelihood's value, gradient, and Hessian against autograd, the evidence's gradient in $\theta$, and that the expansion at the mode gives the Laplace estimate that the autograd path computes.

## References

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*.
  Springer. (Chapter 8: graphical models.)
- Cusimano, M., Hewitt, L. B., & McDermott, J. H. (2024). Listening with
  generative models. *Cognition*, 253, 105874.
- Ellis, D. P. W. (2009). Gammatone-like spectrograms. Web resource.
- Glasberg, B. R., & Moore, B. C. J. (1990). Derivation of auditory filter
  shapes from notched-noise data. *Hearing Research*, 47, 103–138.
- McDermott, J. H., Wrobleski, D., & Oxenham, A. J. (2011). Recovering
  sound sources from embedded repetition. *PNAS*, 108, 1188–1193.
- Särkkä, S. (2013). *Bayesian Filtering and Smoothing*. Cambridge
  University Press.
- Traer, J., & McDermott, J. H. (2016). Statistics of natural reverberation
  enable perceptual separation of sound and space. *PNAS*, 113,
  E7856–E7865.
