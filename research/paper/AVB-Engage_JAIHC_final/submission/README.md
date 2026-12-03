# JAIHC submission package: AVB-Engage

Prepared 2026-11-13 from `research/paper/AVB-Engage_JAIHC_final/` against the journal's submission guidelines
(link.springer.com/journal/12652/submission-guidelines) and the Springer Nature LaTeX template manual
(`research/paper/user-manual.pdf`). Details of every check: `docs/plan.md` §21. Revised 2026-11-14 after the full
review of the paper, the supplement and the code (`docs/plan.md` §22): fixes P1–P7 and the smaller items of §22.4 are
in `paper.tex`, `supplementary.tex` and `references.bib`, and the PDFs and this zip were rebuilt from them.

**Revised 2026-12-03 (`docs/plan.md` §22.12).** After five outside review points and an accuracy check of both
documents: `paper.tex` has one new sentence in Section 5.4.3 (the fusion without the network and with the video-only
network), the comparison wording now says "the best baseline trained on the training split" (abstract, Sections 5.1
and 5.3, Conclusion; the EngageNet paper also reports 69.29% for its fusion model retrained on training + validation
data, stated once, in Section 5.1), the Fig. 2 caption says the starred blocks "differ from AVT-CA", and the modality
dropout is called a token-level form. `supplementary.tex` has a new paragraph and Table S13, a footnote on the
participant count of Table S8, and four small corrections (two rounded values, gradient clipping in one sweep run,
the head-pose channels of frames without a face). The cover letter uses the same comparison wording. `paper.pdf`,
`ESM_1.pdf`, `cover_letter.pdf` and both zips were rebuilt from these sources (12 pages each for the paper and the
supplement), and the Overleaf project was updated the same day. **The Snapp draft was updated the same day too:**
the manuscript zip, `ESM_1.pdf` and the cover letter were replaced (each equal to the local file by SHA-256), the
abstract in the form was replaced by the paper's abstract in plain text, and Snapp's generated PDF is the new
version at 12 pages. Left for the corresponding author: his own check of that PDF, the three tick boxes and
"Submit manuscript".

## What was checked

- 12 pages including references, two-column `sn-jnl` class with the options `pdflatex,iicol,sn-basic`, author-year references
- abstract 249 words (150–250), 6 keywords (4–6), at most three heading levels
- "Statements and Declarations" before the references; LLM use documented in the Methods (Section 4.3)
- references alphabetical, DOI links where a DOI exists, BibTeX with `sn-basic.bst`; 23 references, all cited
  (Chumachenko et al. 2022, the network this code descends from, added on 2026-11-14; every field checked on Crossref)
- 2026-11-14 review fixes: the test-selected training recipe is disclosed (Section 4.3, Section S5), the decoding gain is
  stated as recipe-dependent (contribution 2, Section 5.3), the modified EfficientFace backbone and the origin of the
  intermediate fusion and modality dropout are stated (Sections 2, 3.1.2, 3.1.5), the weight range and the equal-thirds
  value are corrected (Section 5.4.3, Table S10), the Fig. 2 stars are explained correctly, and participant-level
  intervals are given (Section 5.4, Section S13); local tectonic build: paper 12 pp with more free room on p. 12 than
  before (right column ends at about 556 of 686 pt, previously 614), Fig. 2 caption still 7 lines, supplement 12 pp,
  no new warnings
- table footnotes as lower-case letters below the table; captions without final punctuation or colour words
- figures: Fig1 and Fig3 84 mm, Fig2 174 mm wide, lettering at 8–9 pt in Helvetica clones (FreeSans in
  Figs. 1–2, TeX Gyre Heros in Fig. 3; fonts embedded, none of Type 3), contrast ≥ 4.5:1, readable in grey, EPS plus
  PDF, file names `Fig1`, `Fig2`, `Fig3`; all vector except the spectrogram in Figs. 1–2 (lossless, 700 dpi or more)
- Fig. 1 (redesigned 2026-11-14) shows the real data of one test clip, and Fig. 2 its inputs and outputs as thumbnails, but with a
  drawn face and a clip without speech,
  so no participant's face or voice is published (Springer's consent rule for identifiable people)
- Online Resource 1 (`ESM_1.pdf`) carries the title, journal, authors and corresponding-author block
- no overfull boxes, no undefined references; numbers checked against the result files and the code

## Files (in `AVB-Engage_JAIHC_submission.zip`)

| Upload as | File(s) |
|---|---|
| Manuscript, LaTeX source | `1_manuscript_source/paper.tex`, `references.bib`, `sn-jnl.cls`, `sn-basic.bst`, plus `paper.bbl` (Overleaf's `output.bbl`, renamed) in case the system does not run BibTeX |
| Figures | `1_manuscript_source/Fig1.eps`, `Fig2.eps`, `Fig3.eps` (the `.pdf` versions are used when the system compiles with pdfLaTeX) |
| Manuscript PDF, for checking the system's build | `paper.pdf` |
| Supplementary material, "Online Resource 1" | `ESM_1.pdf` (caption, as in the paper's Supplementary information: decoding rules and threshold search, training objective, metrics, alignment, cross-attention blocks, training procedure and configuration, and further ablation, cost, label-granularity, per-level, behavior-branch, dataset, modality, fusion-weight and significance results) |
| Cover letter | `cover_letter.pdf` (the optional reviewer-suggestion sentence was removed on 2026-11-14) |

## Still to do by the authors, before uploading

1. Title block in `paper.tex` and `supplementary.tex`: filled 2026-11-14. Yuvraj Gupta (corresponding author;
   ygupta@sfsu.edu until 2026-12-02, then his personal address yuvrajgupta1808@gmail.com on Professor Sanchita's advice,
   because the SFSU address lapses about June 2027) and Sanchita Ghose (sanchitaghose@sfsu.edu, as on her SFSU faculty page), both at the Department
   of Computer Science, San Francisco State University, 1600 Holloway Avenue, San Francisco, CA 94132, USA (chosen by
   Yuvraj; her faculty page lists Computer Engineering in the School of Engineering, so Professor Sanchita should
   confirm her line). ORCIDs go into the submission form. Professor Sanchita reviewed this version and approved the
   submission on 2026-11-28.
2. Statements and Declarations in `paper.tex`: written 2026-11-14 (no funding; no competing interests; no new data,
   EngageNet obtained from its authors on request; code at the GitHub repository, whose `main` branch holds the
   paper's code since 2026-11-14 (`development` merged into `main`); CRediT contributions of Yuvraj Gupta and Sanchita Ghose; a short
   AI statement naming "generative AI tools"). Professor Sanchita checked them on 2026-12-01 (no funding, no competing
   interests; the code stays public during review).
3. `cover_letter.tex`: signature filled 2026-11-14 (Yuvraj Gupta, corresponding author); the optional bracketed
   sentence suggesting reviewers was deleted on 2026-11-14 (reviewers, with institutional e-mails, can still be
   suggested in the submission form).
4. Professor Sanchita's approval of the generative-AI statement (it covers the code, including the code that draws Figs. 1–2):
   given with her approval of the whole version on 2026-11-28.
5. Rebuilt 2026-11-14 with the real title block: paper 12 pages, supplement 11 pages, 0 overfull boxes. The address
   and the e-mail lines each wrap to two lines (10 mm taller than the placeholder). On Overleaf (pdfLaTeX, as the
   journal compiles it) Section 5 still starts at the foot of page 6 and page 12 has about 11 free lines; the local
   tectonic build breaks lines slightly differently (Section 5 on page 7, about 6 free lines), so judge the page
   budget on Overleaf, and before submitting put Overleaf's PDF in the zip as `paper.pdf`. After the 2026-11-14
   review fixes the local tectonic build is still 12 pages, with Section 5 now on page 6 and about 11 free lines on
   page 12, and the supplement is 12 pages. The revised `paper.tex`, `supplementary.tex`, `references.bib`,
   `cover_letter.tex` and this checklist were uploaded to Overleaf on 2026-11-15 and checked there: paper 12 pages
   (about a third of the last right-hand column free), supplement 12 pages, cover letter 1 page, 0 errors. Before
   submitting, download Overleaf's PDF and put it in the zip as `paper.pdf`. Recompile `cover_letter.tex` there on the
   day of submission as well: it sets no date, so it prints the day it is compiled (the copy in the zip says November
   14, 2026).
6. Preprint: the manuscript (LaTeX source and figures) is public in the GitHub repository since 2026-11-14. Springer
   Nature's preprint policy, which covers all its journals, allows this (a preprint is not prior publication and may
   be posted on any legal platform, before or during review) but asks authors to disclose it at submission: the cover
   letter says so, and if the submission form asks about preprints, answer yes and give the repository URL (there is
   no DOI). After acceptance, never post the publisher's typeset PDF, check the licence before pushing the accepted
   version, and add the article's DOI to the repository once it is published.

## Also required in the submission form itself

- Author contributions and competing interests: the journal publishes only what is entered in the form.
- Funding information (it goes to CrossMark).
- Graphics programs: Figs. 1–2 draw.io (diagrams.net) with data panels from Python (NumPy, librosa, Pillow);
  Fig. 3 TikZ (LaTeX), written by Python from the result file.
- Article type: original research article.
- ORCID iDs (recommended, not mandatory): Sanchita Ghose 0000-0003-0883-5718 (sent 2026-12-01); Yuvraj Gupta's own
  if registered.
- After the upload, open the PDF the system builds from the source and approve it only if it has 12 pages, the
  reference list and all three figures.

## Snapp form answers (prepared 2026-12-02; copy from here)

JAIHC submits through Snapp (submission.springernature.com, opened by "Submit your manuscript" on the journal page).
Its steps, per Springer's "How to submit": upload the manuscript (a .zip of the LaTeX source, compiled to a PDF by the
system) and the cover letter; confirm the title, abstract and authors it extracts; authors, affiliations, corresponding
author, funding and an authorship statement; declarations (policies, competing interests, dual publication,
third-party material, ethics); an optional Research Square preprint; review; Submit. Snapp compiles with pdfLaTeX on
TeX Live 2021: neither `paper.tex` nor `sn-jnl.cls` uses a LaTeX command newer than that (checked 2026-12-02), and the
paper loads only standard packages.

**Files**
- Manuscript: `submission/AVB-Engage_LaTeX_source.zip` (git-ignored build, 1.32 MB, 11 files, no folders):
  `paper.tex`, `paper.bbl`, `references.bib`, `sn-jnl.cls`, `sn-basic.bst`, `Fig1`–`Fig3` (.pdf and .eps). Every
  file equals the Overleaf copy by SHA-256; `sn-jnl.cls` has LF line endings as on Overleaf; `paper.bbl` is Overleaf's
  `output.bbl` of the paper build (23 entries, every cited key present). Rebuilt 2026-12-02 with the personal e-mail
  in `paper.tex` and uploaded to Snapp the same day.
- Supplementary material, Online Resource 1: `ESM_1.pdf` (rebuilt 2026-12-02 with the personal e-mail: 12 pages, the
  text of every page otherwise identical to the approved build). Caption: "The supplementary file, Online Resource 1 (ESM_1.pdf), gives the decoding rules and threshold search, the training objective, metrics, alignment, cross-attention blocks, training procedure and configuration, and further ablation, cost, label-granularity, per-level, behavior-branch, dataset, modality, fusion-weight and significance results."
- Cover letter: `cover_letter.pdf`, rebuilt 2026-12-02 (dated December 2, 2026, signed with the personal e-mail; the
  rest unchanged). It prints the compile date, so rebuild it if the upload moves to another day.

**Fields Snapp extracts (check them against these)**
- Title: AVB-Engage: Audio-Visual and Facial-Behavior Fusion for Ordinal Student Engagement Recognition
- Abstract (249 words): Automatic engagement recognition estimates from a webcam recording how engaged a student is during online learning. The task is harder than its four classes suggest: the engagement levels are ordered and imbalanced, the two middle levels look alike within a ten-second clip, and the audio track of a student watching an educational video carries a weak signal, so recent methods read the visual stream only. In this paper, we present AVB-Engage (audio, video and behavior), which fuses three sources of evidence. An audio-visual cross-attention network lets the face frames and the log-mel spectrogram attend to each other after the audio steps are pooled onto the video frames, and two models built on segment statistics of OpenFace action units, gaze and head pose read the facial behavior of the same clip. The class probabilities of the three models are averaged and decoded through the expected engagement level with thresholds fitted on the validation split, so that the order of the levels is used at prediction time. We evaluated AVB-Engage on the official EngageNet test split over three training seeds. Adding audio to video raises top-1 accuracy in seven of nine trained networks, decoding through the expected level adds 1.99 points over argmax decoding on identical weights, and averaging the network with the two behavior models adds about four points more because the models make different errors. AVB-Engage reaches 70.29% top-1 accuracy and a mean absolute error of 0.401 levels, against 67.61% for the best baseline trained on the training split.
- Snapp keeps the LaTeX macros in the abstract it extracts (`\ournet{}`, `\%`): replace them in the field (done
  2026-12-02). Topic: "Area 1. Problem-driven methodological innovations".
- Keywords: Student engagement recognition, Audio-visual fusion, Cross-attention, Facial action units, Ordinal classification, Online learning

**Authors** (order as in the paper)

| # | Name | E-mail | Affiliation | ORCID | Role |
|---|---|---|---|---|---|
| 1 | Yuvraj Gupta | yuvrajgupta1808@gmail.com (paper, Online Resource 1, cover letter and Springer account, since 2026-12-02) | Department of Computer Science, San Francisco State University, 1600 Holloway Avenue, San Francisco, CA 94132, USA | optional, none yet | corresponding and submitting author |
| 2 | Sanchita Ghose | sanchitaghose@sfsu.edu | same | 0000-0003-0883-5718 (Snapp has no ORCID field: she links it through her own Springer Nature account) | co-author |

**Declarations** (texts as in the paper)
- Funding: none. "The authors did not receive support from any organization for the submitted work."
- Competing interests: none. "The authors have no relevant financial or non-financial interests to disclose."
- Authorship statement: "Yuvraj Gupta: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft. Sanchita Ghose: Conceptualization, Supervision, Writing – review and editing. Both authors read and approved the final manuscript."
- Ethics: "No new data were collected for this study. It uses the EngageNet dataset, obtained from its authors on request, whose participants consented to the use of their data (Singh et al. 2023)." No identifiable participant is shown (Figs. 1–2
  use a drawn face); consent for publication is not applicable.
- Data availability: "The EngageNet dataset is available from its authors on request (Singh et al. 2023). The per-clip predictions of this study are available from the corresponding author on reasonable request."
- Code availability: "The code is publicly available at https://github.com/YuvrajGupta1808/AVTCA-Research." (public during review, agreed with Professor Sanchita 2026-12-01)
- Materials availability: Not applicable.
- Generative AI: "The authors used generative AI tools, following their specifications, to help write and debug the experiment and analysis code, check bibliographic metadata, and draft and edit text. The authors designed and ran all experiments, reviewed and revised all content, and take full responsibility for the article."
- Dual publication: not published and not under consideration elsewhere; the manuscript is public as a preprint in the
  GitHub repository (no DOI), as the cover letter says.
- Third-party material: none that needs permission.
- Research Square preprint (Snapp's optional offer): **opt in** (Professor Sanchita, 2026-12-02: "you can opt in").
  Research Square posts the submitted version at once, permanently, under CC BY 4.0, with a DOI; it does not affect the
  editorial decision.
- Suggested reviewers: none (optional; each needs an institutional e-mail).

## Overleaf

The Overleaf project "Springer Nature LaTeX Template" holds the same manuscript files in its `SpringerNature/` folder
(main document `SpringerNature/paper.tex`, pdfLaTeX, TeX Live 2026), and this checklist with `cover_letter.tex` in
its `submission/` folder. Built there on 2026-11-13: paper 12 pages, supplement 11 pages, 0 errors; the redesigned Fig. 1 (with Fig. 2 and
`paper.tex`) was uploaded on 2026-11-14 and builds at 12 pages, 0 errors; so does the filled title block (`paper.tex`,
`supplementary.tex`, `cover_letter.tex` and this checklist, uploaded the same day). The review fixes of 2026-11-14
(`docs/plan.md` §22) were uploaded on 2026-11-15 (the five changed files, each checked byte for byte against the
repository): paper 12 pages, 0 errors, 0 overfull boxes; supplement 12 pages; cover letter 1 page. The three hyperref
warnings ("Difference ... between bookmark levels") come from the template's `\bmhead`, a level-5 heading that follows
a level-1 section, as the template manual prescribes for the back matter; they only flatten the PDF bookmark tree,
not the printed pages. On 2026-12-02 the personal e-mail went into `paper.tex`, `supplementary.tex` and
`cover_letter.tex` there too, each equal to the repository by SHA-256: paper 12 pages, 0 errors; supplement 12 pages;
cover letter 1 page. On 2026-12-03 the revised `paper.tex`, `supplementary.tex`, `cover_letter.tex` and this checklist were
uploaded, each equal to the repository by SHA-256: paper 12 pages, 0 errors, 0 overfull boxes; supplement 12 pages.
Overleaf compiles the file open in the editor when that file declares its own LaTeX class (`supplementary.tex`,
`cover_letter.tex`), and the main document `paper.tex` otherwise (checked 2026-11-14): open `supplementary.tex` or
`cover_letter.tex` and recompile to get `ESM_1.pdf` or `cover_letter.pdf`, then reopen `paper.tex`. For the same
reason this checklist never quotes the class command: when it did, Recompile with the checklist open failed with
"README.tex" not found.

## Rebuilding

From `AVB-Engage_JAIHC_final/`: pdfLaTeX + BibTeX on `paper.tex` and `supplementary.tex` (Overleaf does this). Figures:
`figures/src/make_*_drawio.py` (avtca environment; `clip_panels.py` reads the example clip and the result files) →
`figures/src/export_drawio.js`
with Helvetica mapped to FreeSans by a private fontconfig file (`docs/plan.md` §21.15) → `FigN.pdf`;
`figures/src/make_confusion_tikz.py` → `figures/fig_confusion.tex`, then `figures/Fig3_source.tex` (XeTeX) → `Fig3.pdf`; then `gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=eps2write
-sOutputFile=FigN.eps FigN.pdf` (its default keeps the Fig. 1 spectrogram lossless; checked by a round trip).
