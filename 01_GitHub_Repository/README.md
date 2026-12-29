# AquaSmart · Supplementary materials

**A Runtime Assurance Framework for LLM-Assisted Chemical-Dosing Decision Support in Drinking-Water Treatment**

[Release V1.2.0](https://github.com/python789712/AquaSmart-Dosing-Assurance/releases/tag/V1.2.0) · Offline evaluation at one drinking-water treatment plant

Download **AquaSmart_Supplement_V1.2.0.zip** from the release assets for the complete supplement, including both videos. Extract it and open [Supplementary_Material.html](Supplementary_Material.html) for the tables. The [table index](Table_Index.csv) gives the corresponding sections, denominators and CSV paths. Table identifiers are stable across releases. Gaps in numbering reflect the selection of analyses for this article. Empty cells indicate an unreported or inapplicable measure.

## Reproduce the public analyses

Run the following command in the directory containing this README with Python 3.12. The scripts use only the standard library and require no network connection, API key or model inference.

```sh
python reproduce.py --verify
```

The command checks the file hashes in [File_Manifest.csv](File_Manifest.csv), then writes CSV results under `results/`. The file manifest covers the public analysis files and documentation, excluding the manifest itself and Git settings. The release archive also includes a checksum list for the two videos. The [ranking script](ranking.py) runs independently with `python ranking.py`.

| Article | Public material | What the scripts check |
|---|---|---|
| Sections 3 and 4, Tables 1 and 5 | [Model settings](config/model_settings.json), [retrieval and judge prompts](config/prompt_templates.json), [benchmark prompts](config/benchmark_templates.json), [benchmark settings](data/benchmark/configuration.csv) | Template identifiers match all 14 case types. The prompts retain their original Chinese wording. No operational fields have been filled in. |
| Sections 5.1–5.2, Figs. 3–6 | [Replay summaries](data/gate/), B25–B26 and [B28](supplement/B28.csv) | Table 6, model-level reductions in Fig. 6, input ablation, the North PAC example and channel-specific delay coverage. |
| Section 5.3, Fig. 7a | [Archive counts](data/archive/) and [Part A](supplement/Part_A.csv) | Counts by response and unit, 522 direct quotations and the accounting of 3,725 numerical statements. |
| Section 5.4, Table 7 and Fig. 7b | [Document inventory](supplement/B12.csv), [scoring definitions](supplement/B6.csv), [retrieval records](data/retrieval/), [human ratings](data/ratings/) and [B27](supplement/B27.csv) | Judge means, human agreement, pooled rankings, 2,000 paired bootstrap samples and the topology comparison. |
| Section 5.5, Table 8 and Fig. 8 | [Case paths](data/benchmark/case_paths.csv), [outcomes by class](data/benchmark/table8_by_class.csv), B18–B21 and S13–S15 | Counts before generation, draft totals, review of edited responses, conditional upper bounds and policy arithmetic. |
| Figures 1–8 | [Article figures](figures/) | Each single-page PDF contains a 432 dpi rendering of the article layout of the corresponding figure, without surrounding article text. |

## Interpreting the evidence

**Replay.** All four channels report volumetric feed rates in L/h. The two PAC lines are distinct from the four sedimentation basins. The replay compares candidates with recorded operation. It generates no text. A delay interval defers attribution of a downstream change. B28 counts overlapping intervals once in the combined column, using the 16 possible active-channel patterns at each threshold.

Table 6 uses all 8,811 hold-out records. At 60% coverage, each channel retains 5,265 of 8,775 eligible records. The normalized AURC uses all 8,811 records. The day index in `day_errors.csv` starts on 25 January. The North PAC example in Supplementary Table S2 covers 26 January. Video S2 shows a separate prototype demonstration on 15 January. The cross-model comparison uses separately computed training discrepancies. Rounding at the threshold can change coverage slightly. Use Supplementary Tables S1 and S2 for the primary random-forest replay and the settings file for the thresholds reported in Section 3.3. Supplementary Table S3 reports an independent chronological replay. The forest reproduced 11.36% to 49.47% of the shifts in that replay. The original shuffled split cannot be reconstructed from the public summaries.

**Numerical provenance.** The archive audit allows any reconstructed source in Section 4.4. It reports 1,714 grounded statements, 2,010 unmatched statements and one indeterminate pH value. The retrieval ablation counts only matches to retrieved passages as grounded. P0–P4 have 675 generated responses. The masked condition in Table 7 uses the P4 outputs and requires no further model call. The P5 label in the public tables refers only to this condition. Its 135 records bring the total to 810. The nine historical editing items in the blinded audit are separate from P5. The denominators for fact coverage, answerability and usability are 77, 129 and 135 respectively.

**Retrieval.** The prototype fuses dense and BM25 rankings and supplies topology as context. In P4, a third ranking was active for 59 queries. For 55 of those, the top five changed. The 76 queries without an active third ranking used two rankings and had identical top-ten results under P3 and P4. The public pool uses anonymous passage identifiers. The 3,038 grades include the 300 pairs linked to blinded human ratings through `relevance_pairs.csv`. The corpus inventory lists 57 documents. The 11,556 passages and 53 evidence cards give 11,609 index items. The 4,898 records shown in the prototype database inspector in Video S1 belong to the demonstration database.

**Release benchmark.** Of 360 fault cases, 240 stopped before generation. The other 120 produced 600 drafts. The 60 control cases produced 300 drafts. A fault case counts once if any repeat releases a dosing value. Controls are counted per response. Strict rejection released 107 controls. Authorizing the specified calculations and restricting rounding to current feed rates released 168. Both policies had zero observed unauthorized releases in the 360 constructed fault cases. Neither result establishes safety in field operation.

**Scope of verification.** The scripts recompute statistics where individual scores, ranks, counts or error sums are available. The public files contain aggregate counts for the archive source assignments, the parser classifications in Table 7, the final validator decisions and the exchange test. Individual judge scores and retrieval rankings are available in anonymized form. Checks on those totals do not rerun the parsers or recover individual decisions. B19 describes the original 48 edited versions. Section 5.5 reports that 32 remained unchanged after refinement. B20 leaves the total for rounding all authorized values blank because the article provides only the unauthorized outcomes in the text.

## Demonstration videos

The release ZIP includes the following recordings in `videos/` and matching English subtitles in [captions](captions/). The original interface and narration use “North basin” and “South basin” for the North and South PAC lines. The recordings show selected example readings and excerpts from prototype responses.

- **S1 · AquaSmart walkthrough** (03:03). The first example shows how to inspect recorded feed rates and matched historical water quality. The plot shows pH and turbidity after the historical match. It does not estimate the effect of a dose. In the control case (01:35), the 0–100 L/h bounds screen inputs and cannot establish whether the dose is appropriate. The monthly median was supplied for offline evaluation. In the fault case (02:07), removing influent turbidity from the current input state triggers the input gate before generation. This is the I1 missing-input test in Table 8. Table 3 illustrates a different fault involving unauthorized rounding under I3.
- **S2 · Inlet flow and PAC dosing** (02:06). In a separate interface demonstration, the operator examines an hourly inlet-flow trend and compares both PAC candidates with recorded feed rates at the same archive minute. These candidates are shown for review. The release benchmark contains no generated response based on a predicted setpoint.

## Access to underlying records

The public package excludes raw SCADA records, fitted models, detailed plant connectivity data, full LLM conversation logs and source documents. Recomputing the ensemble standard deviation requires the restricted model and telemetry. Requests for underlying records should go to the corresponding authors and are subject to approval by the plant operator.
