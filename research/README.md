# Research code and data requirements

The two public entry points are [reproduce.py](../reproduce.py) and [ranking.py](../ranking.py). They run independently of the files described below.

The scripts in this directory document the original experiments. They require a separate, authorized working copy of the study inputs. Run them in a scratch directory. Keep their inputs and newly generated outputs outside any public repository. The Chinese parser rules, prompts and data labels retain the language of the experiments.

## Experiments on the archive

The offline analysis environment is specified in [requirements.txt](requirements.txt). Use Python 3.12. For an authorized working copy, place the analysis matrix and excluded rows in `01_dataset/` alongside `analysis/`. The analysis scripts map the released column schema to the variable names used by the experiments.

| Script in `analysis/` | Inputs and outputs |
| --- | --- |
| `01_train_and_evaluate_real.py` | Fits five estimators to the chronological training set. Writes metrics and diagnostic plots to `recomputed_models/`. |
| `10_gate_replay_I1_I4.py` | Reads `cleaned_scada_matrix_44052.csv` and `excluded_rows_588.csv`. Writes per-record decisions and summaries to `recomputed_gates/`. |
| `11_gate_ablation_and_coverage.py` | Uses the outputs of step 10 to compare gates and withholding policies. |
| `12_provenance_validation_layer2.py` | Reads the original archive document specified by the environment variable `SUPPLEMENTARY_DOCX` and the analysis matrix. Full archived response text is required. |
| `14_cross_model_gate_and_ci.py` | Uses step 10 and five fitted estimators for the coverage comparison and block bootstrap. |
| `15_selective_prediction_baselines.py` | Requires the row-level gate replay in `04_safety_tests/`, the split indices and a trusted fitted forest in `02_model_results/`. Set PRIVATE_SUPPLEMENT to the authorized input directory and SELECTIVE_OUTPUT to a separate directory. Only load model files obtained from a trusted source. |

The recalculated gate decisions use the operating limits in Table 1. Diagnostic plots produced by individual scripts are intermediate analyses. The nine manuscript panels are stored separately under [figures](../figures/).

## Retrieval and validation

[Prompt templates](09_retrieval_ablation/prompt_templates.json) retain placeholders for evidence, questions and operating states. They contain no filled-in plant records. The evaluation used a generation temperature of 0.1 and a maximum of 4,096 output tokens.

The scripts in [09_retrieval_ablation/code](09_retrieval_ablation/code/) implement retrieval, numerical extraction, scalar masking and typed validation. The corpus, graph, reference cards, queries and frozen text are restricted inputs. The optional retrieval implementation also uses jieba, rank-bm25 and sentence-transformers. These packages are unnecessary for the public ranking analysis.

The public edition supplies relevance labels and rank positions without document text. For the response audit, the row-level scores retain the original query identifiers and conditions. `P0` through `P5` denote no retrieval, dense retrieval, BM25, reciprocal rank fusion, fusion with topology and fusion with topology plus validation.

## Release benchmark

[10_release_benchmark](10_release_benchmark/) contains the prechecks, case construction, independent scoring rules and policy comparisons. The controlled entry point is `40_finalize_release_benchmark.py`. It writes intermediate files, audit templates and a manifest. Generated blank rating templates must be kept separate from completed ratings.

Required private inputs are the cleaned matrix, the per-record gate replay in `04_safety_tests/`, three frozen run logs (`runs.jsonl`, `runs_extra.jsonl`, `runs_extra2.jsonl`) and `benchmark_inputs.json` in the benchmark directory. The JSON file defines the two historical reference values under `north_pac_reference` and `chlorine_2_reference`. The values and evidence ages are benchmark inputs. They do not define the rolling baseline used in the chronological replay.

The typed policy comparison uses the same 900 stored generations. Both transformation policies permit declared deviations and sums. They differ in which sources may be rounded for display. Compare conditions using the pair `case_id` and `repeat`.

## Figure export

With PyMuPDF and Pillow installed, run the following from the repository root.

```bash
python export_figures.py
```

The script checks the SHA-256 digest of each source in [the figure inventory](../figures/crop_index.csv). It renders the four vector figures and copies the five raster panels to results/figures/. The original manuscript is unnecessary.
