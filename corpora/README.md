# Recording lists for the timing-prior pilot

Step 2 of the corpus pilot ([sound-statistics.md](../docs/design/sound-statistics.md),
§4, decisions G4 to G11, accepted 2026-12-05). This folder lists which
recordings the pilot uses, with the license of each as read on the
provider's page on 2026-12-05. **No audio is committed** (G6): downloads
go to Cho's PC. The numbers derived from these recordings (rest
statistics, fitted priors) will be published in this repository; Cho
decided on 2026-12-04 that this includes numbers from non-commercial (NC)
recordings.

Each corpus is split into a **fit** half and a **test** half with no
talker, performer or uploader in both (G7 (A)).

## The four corpora

| Kind | Corpus and version | Which recordings | License (read 2026-12-05) | Fit / test | Timing labels, to check the detector (G5) | Status |
|---|---|---|---|---|---|---|
| Speech | LibriSpeech (Panayotov et al., 2015), OpenSLR 12 | `dev-clean` and `test-clean`: about 5.4 h and 40 talkers each [from memory], one talker per file | CC BY 4.0 ("**License:** CC BY 4.0", openslr.org/12) | `dev-clean` fit, `test-clean` test. LibriSpeech keeps the talkers of these two splits apart [from memory] | Word and phone alignments from the Montreal Forced Aligner, Zenodo 2619474 (Lugosch et al., 2019), CC BY 4.0, 623 MB | Ready |
| Music | URMP (Li et al., 2018): each instrument of 44 chamber pieces recorded separately, with note annotations | To choose once the terms are known | **No license stated** on the project page (labsites.rochester.edu/air/projects/URMP.html); the 12.5 GB package is behind a Google Form | By piece | Note annotations and MIDI scores, format not stated on the page | **Blocked**: needs Cho to fill in the form and read the terms that come with it |
| Music, fallback | MAESTRO v3.0.0 (Hawthorne et al., 2019) | All 1276 performances (198.7 h), as listed in the official index `maestro-v3.0.0.json` (SHA-256 `f587488423d7c0abd0858ac6f1a2a0ea0482e85519eee774a90eb3feb6bd1e04`) | CC BY-NC-SA 4.0 ("made available by Google LLC under a Creative Commons Attribution Non-Commercial Share-Alike 4.0 (CC BY-NC-SA 4.0) license", magenta.tensorflow.org/datasets/maestro) | MAESTRO's own `train` fit, `test` test; its splits keep each composition in one split [from memory] | MIDI aligned to the audio within about 3 ms | Ready, but see below |
| Everyday sounds | FSD50K (Fonseca et al., 2022), Zenodo 4060432 | 429 clips, listed in [`fsd50k_single_source.csv`](fsd50k_single_source.csv): footsteps 145, knocking 143, hammering 99, dripping 42 | Per clip, set by the Freesound uploader: listed clips are CC0 or CC BY only. The dataset as a whole is CC BY | By uploader (column `half`): 225 fit, 204 test | None (FSD50K labels whole clips, not events) | Ready |
| Birdsong | xeno-canto, *Sturnus vulgaris*, focal recordings | To choose through xeno-canto's API | Per recording, set by the recordist (expected mostly CC BY-NC-SA; not yet read: the site's terms page refuses automated readers) | By recordist | Some recordings have annotations; not checked | **Blocked**: API v3 needs a personal API key (checked 2026-12-05: the API answers "Missing or invalid 'key' parameter"; v2 is retired) |

## How the FSD50K list was made

[`tools/corpora/select_fsd50k.py`](../tools/corpora/select_fsd50k.py) reads
only FSD50K's two small metadata zips (ground truth, 335 kB; metadata,
6.7 MB). A clip is listed when:

1. its labels name one target class and otherwise only labels that every
   clip of that class carries (the class's parents in the ontology, such
   as Door for Knock), so no other sound is labeled in the clip;
2. where FSD50K has presence ratings, every rater marked the target class
   present and predominant;
3. its license is CC0 or CC BY.

Rule 3 left out 67 CC BY-NC clips and 17 Sampling+ clips that pass rules
1 and 2 (counts printed by the script). They can be added later if a
class has too few clips; dripping, with 42, is the smallest.

Rule 1 does not guarantee one sound source per clip: a footsteps clip can
hold two walkers, and background sound is not labeled in FSD50K. The
detector check (step 3) and listening to a sample of clips will show how
often this happens.

## Two choices for Cho

- **Music: URMP or MAESTRO.** URMP is closer to what the pilot needs: one
  instrument per file is one source, and the paper fitted its priors to
  it. A piano is polyphonic, so in MAESTRO many notes overlap, and the
  rests between one "source's" events are not well defined. URMP needs
  the form filled in and its terms read before use. Recommended: request
  URMP, and use MAESTRO only if URMP's terms do not allow publishing
  derived numbers.
- **Birdsong: a xeno-canto API key.** A key is tied to a xeno-canto
  account (xeno-canto.org/account). With one, a script can list the
  starling recordings and their licenses. The key would be kept on Cho's
  PC as an environment variable, never in the repository.

## References

- Panayotov, Chen, Povey & Khudanpur (2015), LibriSpeech: an ASR corpus
  based on public domain audio books, ICASSP.
- Lugosch, Ravanelli, Ignoto, Tomar & Bengio (2019), Speech model
  pre-training for end-to-end spoken language understanding, Interspeech
  (the alignments); McAuliffe et al. (2017), Montreal Forced Aligner,
  Interspeech.
- Li, Liu, Dinesh, Duan & Sharma (2018), Creating a multi-track classical
  music performance dataset for multi-modal music analysis, IEEE Trans.
  Multimedia.
- Hawthorne et al. (2019), Enabling factorized piano music modeling and
  generation with the MAESTRO dataset, ICLR.
- Fonseca, Favory, Pons, Font & Serra (2022), FSD50K: an open dataset of
  human-labeled sound events, IEEE/ACM TASLP 30:829–852.
