# Chemical dosing decision support in drinking water treatment

**Research materials for _A Calculation-Gated Assurance Framework for LLM-Assisted Chemical-Dosing Decision Support in Drinking-Water Treatment_**

The framework checks whether a proposed feed rate can be shown to an operator. It screens measurements, estimates transport delays, compares predictions with recent operation and checks numerical claims in generated responses. This repository contains the offline evaluation and the evidence used to compute the reported results.

[Run the analysis](#run-the-analysis) · [Manuscript map](#manuscript-map) · [Supplementary tables](Table_Index.csv) · [Research code](research/README.md) · [Videos](#videos-and-release-files)

![Calculation-gated architecture from Figure 2](figures/Figure_02.png)

## Run the analysis

Download and extract the public package or clone the repository. Run these commands from the directory containing this README. Both scripts use the Python standard library. The release was tested with Python 3.12.14. No credentials, network access, model weights or plant records are needed.

```bash
python reproduce.py --verify
python ranking.py
```

The first command checks the SHA-256 inventory and writes CSV files to `results/`. On a checkout with different line endings, use `python reproduce.py` for the statistical checks alone. The second command scores the archived rankings for four retrieval methods and computes paired bootstrap intervals in `results/retrieval/`. Both commands can be run again. Existing output tables in these directories will be replaced.

| Check | Expected result |
| --- | --- |
| Table 5 | All four channels withheld all 588 flagged records. Hold-out coverage ranged from 34.2% to 67.7%. |
| Table 6 | Adding the validator reduced unsourced statements from 1.71 to 0.02 per response. Grounded statements averaged 4.65 in both conditions. |
| Table 7 | No unauthorized dosing value was released in the 360 constructed fault cases. |
| Table B20 | Strict rejection released 166 of 300 control responses. Allowing specified calculations with display rounding limited to channel setpoints retained these 166 and released 63 additional responses. |
| Tables B23–B24 | Adding topology to RRF increased mean nDCG@10 by 0.0869 (paired 95% interval 0.0570 to 0.1178). |
| Tables B25–B26 | The normalized area under the risk–coverage curve ranged from 0.5494 to 0.6915 for the deviation gate and from 0.9428 to 1.0500 for tree dispersion. At training-set thresholds, tree dispersion retained 13.76% to 65.08% of hold-out records. |

## Manuscript map

| Section | Material | Files |
| --- | --- | --- |
| 2–3 | Plant schematic, architecture and validation example | [Figure 1](figures/Figure_01.png), [Figure 2](figures/Figure_02.png), [Figure 3](figures/Figure_03.png) |
| 4.1–4.3 | Experiment settings, scoring definitions and prompts | [B1–B6](supplement/), [Prompt templates](research/09_retrieval_ablation/prompt_templates.json) |
| 5.1–5.2 | Prediction drift, Table 5, gate comparisons and B25–B26 | [Gate results](data/gate/), [Figure 4](figures/Figure_04.png), [Figure 5](figures/Figure_05.png), [Figure 6](figures/Figure_06.png), [Figure 7](figures/Figure_07.png) |
| 5.3 | Archived response audit and Figure 8a | [Part A](supplement/Part_A.csv), [Statement labels](data/provenance/) |
| 5.4 | Retrieval and validation, Table 6, B1–B17 and B22–B24 | [Evaluation records](data/retrieval/), [Ratings](data/ratings/), [Figure 8](figures/Figure_08.png) |
| 5.5 | Release benchmark, Table 7 and B18–B21 | [Policy results](data/benchmark/), [Figure 9](figures/Figure_09.png) |

[Table_Index.csv](Table_Index.csv) lists all 26 supplementary tables. Figures [2](figures/Figure_02.pdf), [3](figures/Figure_03.pdf), [8](figures/Figure_08.pdf) and [9](figures/Figure_09.pdf) are supplied as vector PDFs with PNG previews. Figures 1 and 4–7 are manuscript panel exports. See the [source inventory](figures/crop_index.csv). With PyMuPDF and Pillow installed, run `python export_figures.py` to regenerate the nine PNGs in `results/figures/`.

## Interpreting the results

- **Gate replay.** Archive release rates use 44,052 retained records. Hold-out coverage uses 8,811 predictions per channel. The public files contain counts and sums of absolute errors. The reference is the recorded feed rate. The error metric measures agreement with past operation.
- **Response audit.** Part A preserves counts for 90 responses. The 522 positive controls form a subset of the 3,725 statements. Failure to trace a value means the retained evidence did not establish its source.
- **Retrieval.** Each of the six conditions has 135 scores. The 810 records include 135 P5 outputs obtained by validating the corresponding P4 drafts. [Validator counts](data/retrieval/validator_counts.csv) give the number of affected statements per query (B11). Provenance and answerability use 129 queries. Of the 78 reference lists marked complete, SE08 contained no facts and had no coverage score in any condition. Fact coverage averages the 77 available scores. Usability uses all 135 responses per condition.
- **Ranking.** Retrieval metrics for 135 queries. Each query has one judged pool formed from the union of the top ten passages from P1–P4 (3,038 pairs in total). Grades 1 and 2 count as relevant. Recall uses all relevant passages in that pool. Ideal DCG uses its ten highest grades. The ten queries with no relevant passage receive zero recall and nDCG in every condition. The scripts use graded gains of 2^grade − 1. [ranking.py](ranking.py) computes full-precision per-query metrics before aggregation and paired resampling (seed 20260919).
- **Tree dispersion.** Each tree receives the same nine unscaled inputs as the fitted forest. The kNN and Mahalanobis baselines use standardized inputs. Recomputing these scores requires the restricted model, timestamp split and replay files. To run script 15 locally, set PRIVATE_SUPPLEMENT to the folder containing 02_model_results and 04_safety_tests, and SELECTIVE_OUTPUT to a separate results directory.
- **Release.** Thirty operating states were crossed with 14 templates to form 420 cases. Prechecks stopped 240 cases. Five repeats for the remaining 180 cases produced 900 responses. The 2,100 rows in the repeat ledger include repeated precheck decisions. In B18, sentence omission released 442 fault responses. Of these, 365 contained unauthorized dosing values across 85 cases, and 77 contained no dosing value.

## Videos and release files

Open **Releases** and select **v1.1.0**. The videos are separate MP4 files with English narration and on-screen captions. Timed transcripts are available for [S1](captions/Video_S1.en.srt) and [S2](captions/Video_S2.en.srt).

| File | Contents |
| --- | --- |
| `Supplementary_Video_S1_AquaSmart_Walkthrough.mp4` | Operator interface, prechecks and examples of release and withholding, 3 min 03 s |
| `Supplementary_Video_S2_Inlet_Flow_and_PAC_Dosing.mp4` | One hour of influent flow, a four-channel comparison and a detailed PAC example, 2 min 06 s |
| `Supplementary_Material.html` | Offline reading edition of Part A and Tables B1–B26 |
| `Table_Index.csv` | Section and file references relative to the extracted package |
| `Reproducibility_Package_v1.1.0.zip` | Versioned copy of the public repository |
| `SHA256SUMS.txt` | Checksums for the release assets |

## Data availability

The public edition contains aggregate errors, anonymized scoring records, assessment labels, source code and manuscript illustrations. The videos and figures show selected examples. The underlying SCADA archive, plant identifiers, site-specific graph files, full model conversations, trained estimators, original assessment forms and third-party source texts are excluded. The [research code guide](research/README.md) identifies which analyses require restricted inputs. The public checks use recorded evaluations and do not call the original language models.

## Citation

Please cite the accompanying paper by its full title and identify the release version used in your analysis.
