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
| Music | URMP (Li et al., 2018): each instrument of 44 chamber pieces recorded separately, 48 kHz | All 149 single-instrument tracks (`AuSep_*.wav`), listed in [`urmp_tracks.csv`](urmp_tracks.csv), transcribed from the dataset README's Table 1 (April 2018). 4.6 track-hours, 13 instruments | **No license stated.** The README asks for a citation and, optionally, a registration form; it sets no other condition | By composition (27 distinct, so the same music is never in both halves; column `half`): 65 tracks (1.9 h) fit, 84 (2.7 h) test | Note onsets, pitches and durations per track (`Notes_*.txt`), and frame-level f0 every 10 ms | Ready, pending Cho's OK to publish derived numbers with the citation |
| Music, fallback | MAESTRO v3.0.0 (Hawthorne et al., 2019) | All 1276 performances (198.7 h), as listed in the official index `maestro-v3.0.0.json` (SHA-256 `f587488423d7c0abd0858ac6f1a2a0ea0482e85519eee774a90eb3feb6bd1e04`) | CC BY-NC-SA 4.0 ("made available by Google LLC under a Creative Commons Attribution Non-Commercial Share-Alike 4.0 (CC BY-NC-SA 4.0) license", magenta.tensorflow.org/datasets/maestro) | MAESTRO's own `train` fit, `test` test; its splits keep each composition in one split [from memory] | MIDI aligned to the audio within about 3 ms | Ready, but see below |
| Everyday sounds | FSD50K (Fonseca et al., 2022), Zenodo 4060432 | 429 clips, listed in [`fsd50k_single_source.csv`](fsd50k_single_source.csv): footsteps 145, knocking 143, hammering 99, dripping 42 | Per clip, set by the Freesound uploader: listed clips are CC0 or CC BY only. The dataset as a whole is CC BY | By uploader (column `half`): 225 fit, 204 test | None (FSD50K labels whole clips, not events) | Ready |
| Birdsong | xeno-canto, *Sturnus vulgaris*, queried 2026-12-05 through API v3 | 893 of 2497 recordings, listed in [`xeno_canto_sturnus_vulgaris.csv`](xeno_canto_sturnus_vulgaris.csv): quality A or B, no other species named, no playback. 280 recordists, 32.7 h, of which 400 recordings (25.7 h) have "song" in their type | Per recording, set by the recordist, from the API's `lic` field: CC BY-NC-SA 746, CC BY-NC-ND 128, CC0 11, CC BY-SA 5, CC BY 2, CC BY-NC 1 | By recordist (column `half`): 514 fit, 379 test | None of the 893 has an annotation set | Ready |

## Where the recordings are kept

On Cho's PC, outside the repository checkout so they can never be
committed, in one folder with one subfolder per corpus, for example
`C:\Users\choyu\Data\corpora\URMP\` (the 44 piece folders directly inside).
Scripts find that folder through the environment variable
`SONORE_CORPORA`.

The event detector and its check against labels are in
[detector-check.md](detector-check.md).

## How the xeno-canto list was made

[`tools/corpora/list_xeno_canto.py`](../tools/corpora/list_xeno_canto.py)
queries xeno-canto's API v3 (`sp:"sturnus vulgaris"`) and keeps
recordings rated A or B, with no other species in their "also" field,
and not marked as using playback (counts left out: 1106 rated C to E or
unrated, 497 with another species, 1 with playback). The API needs a
personal key, read from the environment variable `XC_API_KEY`; it is
never stored in the repository. xeno-canto keeps adding recordings, so a
later run lists more; the CSV records the list as of 2026-12-05.

"Focal" here means only that no other species is named; a recording can
still hold several starlings, often a flock. The event detector (step 3)
needs one bird at a time, so the song recordings of single birds will
have to be picked out, by the recordists' remarks or by listening.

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

- **Music: publishing numbers derived from URMP.** URMP states no
  license (README, April 2018); it asks only for a citation. Recommended:
  use URMP as the music corpus and publish derived numbers with the
  citation. MAESTRO stays the fallback: a piano is polyphonic, so many of
  its notes overlap, and the rests between one source's events are not
  well defined. The file names in `urmp_tracks.csv` follow the README's
  naming rule and example; they are to be checked against the files on
  Cho's PC.
- **Birdsong: the 128 no-derivatives (ND) recordings.** ND licenses
  forbid sharing adapted versions of a recording. Publishing a rest
  statistic computed from one is not sharing the recording or an adapted
  version of it, so I read them as usable, like the other NC recordings.
  This is my reading, not legal advice; dropping them leaves 765.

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
