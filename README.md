# When should a code search tool trust its own score?

A small, reproducible study of ranking and confidence calibration. It uses real code, keeps whole modules apart and publishes a result that did not go to plan.

**Short answer:** a trained ranker found the right function first more often than BM25 (0.425 against 0.340), but most of that came from adding a second search method. Simply adding the two search scores, with no training, reached 0.407. The ranker's confidence was not good enough to act on: no threshold met the target, and the most confident group was wrong about one time in five.

## The problem

An assistant that points to the wrong code wastes time. An assistant that knows when it is unsure can stay silent. That only works if a score of 0.9 really means "right about 90% of the time", also on code it has never seen.

## The task

| Part | Definition |
|---|---|
| Query | First sentence of a function's docstring, with the function's exact name removed. In 25% of queries every word of the name is still there, for example in another letter case |
| Correct answer | That function, indexed **without** its docstring |
| Corpus | The Python standard library, read from your own installation |
| Split | Whole top-level modules, assigned by a hash of the module name |

| Split | Modules | Queries |
|---|---|---|
| Train | 64 | 1,823 |
| Validation | 35 | 466 |
| Test | 41 | 942 |

## Method

```mermaid
flowchart LR
  A[Standard library] --> B[Remove docstrings]
  B --> C[Split by module]
  C --> D[BM25 and trigram search]
  D --> E[13 features]
  E --> F[Logistic regression]
  F --> G[Calibration]
  G --> H{Confident enough?}
  H -->|yes| I[Suggest]
  H -->|no| J[Stay silent]
```

1. Collect up to ten candidates for each query from three searches: code words, function names and character trigrams.
2. Train an L2-regularised logistic regression on the training modules.
3. Choose the penalty, the calibration method and the threshold on validation modules only. The method and the threshold are both judged on cross-fitted confidences, so no module is scored by a calibrator that has seen it.
4. Score the test modules with those choices fixed.

Intervals resample whole test modules, because functions in one module resemble each other. They do not include variation from retraining.

**Technology:** Python, NumPy, scikit-learn and pytest.

## Results

Python 3.13.9, 942 test queries from 41 unseen modules.

| Method | Right function first | Ranker's gain over it |
|---|---|---|
| BM25 on code words | 0.340 [0.303 to 0.370] | 0.085 [0.057 to 0.110] |
| Character trigrams | 0.399 [0.369 to 0.421] | 0.025 [0.015 to 0.035] |
| Both scores added, no training | 0.407 [0.369 to 0.438] | 0.018 [-0.004 to 0.038] |
| **Trained ranker** | **0.425** [0.392 to 0.448] | |

- **Training itself is not clearly worth it here.** Against the untrained sum, the interval for the gain includes zero.
- AUC is 0.873 and the Brier score is 0.053.
- The correct function is among the ten candidates for 77% of queries, so 0.77 is the ceiling for any ranker here. A random pick from the ten would score 0.077.
- **Leakage check:** with shuffled training labels the average over 50 runs is 0.110, with a wide range from 0.007 to 0.381. Every run is below the trained ranker. A single shuffled run would say very little.

### The part that did not work

The rule in the code is: use the lowest threshold that is at least 80% correct on validation data, with at least 30 suggestions. **No threshold passed.** At 0.80 the validation result was 84%, but it rested on 25 suggestions.

The test set shows why that minimum matters. These rows are exploratory, because they were compared on test data:

| Threshold | Validation: correct (suggestions) | Test: correct (suggestions) | Test interval |
|---|---|---|---|
| 0.50 | 72% (109) | 71% (302) | 67% to 76% |
| 0.75 | 74% (43) | 79% (121) | 72% to 84% |
| 0.90 | 90% (10) | 79% (62) | 68% to 87% |

The average calibration error over all test candidates is only 0.019, which sounds excellent. It is dominated by thousands of easy, low-scoring candidates. On the top suggestions, the ones a person would see, it is 0.073. In the most confident group the model predicted almost 100% and was right 79% of the time.

**What I would do with this in a product:** start with the untrained combination, do not show the confidence, and collect more high-confidence examples before choosing a threshold.

### What changed after review

The first version compared the ranker only with BM25, used one shuffled run and judged thresholds on the same data that fitted the calibrator. An independent review pointed this out. The baselines, the 50 runs and the cross-fitted thresholds were added after the test results had been seen. The model, features and test predictions did not change.

## Run it

```bash
python -m venv .venv          # python3 on some systems
. .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
retrieval-calibration       # about 20 seconds
pytest
```

Your results are written to `results/latest.json`. The published ones stay in `results/results.json`. Another Python version has a different standard library, so the numbers will change. The published figures are from 3.13.9.

## Where it goes wrong

The trained ranker's first result was wrong for 542 of 942 test queries:

| Cause | Queries |
|---|---|
| The right function was not among the ten candidates | 217 |
| Another candidate ranked first | 325 |

In 213 of those 325 cases the wrong result came from the same package. These are often near twins. "Wait until server is closed and all connections are dropped" describes `Server.wait_closed`, and the ranker returned `AbstractServer.wait_closed`. A person might accept that answer, but this study counts it as wrong.

The first cause can only be fixed by better search. The second needs features that tell similar functions apart, such as the class a method belongs to.

## Limitations

- Docstrings are written by the function's author. Real requests are vaguer, so these scores are likely to be optimistic.
- Each split is searched on its own. The test split has twice as many functions as validation, so its searches are harder. That may explain part of the overconfidence.
- Three packages (email, asyncio and multiprocessing) supply 43% of the test queries.
- The chosen penalty, C = 0.01, is the lowest value tried. A stronger one might do better.
- Some descriptions still contain every word of the function's name. Those queries are much easier: the ranker is right for 59% of them and for 37% of the others. The untrained sum shows the same pattern (57% and 35%).
- Only one function counts as correct, even when a similar one would also help.
- One corpus, one language and one split.
- Isotonic and sigmoid calibration were almost tied on validation (Brier 0.0522 and 0.0523). Isotonic was selected by the rule, and it tends to overfit small groups like the top one here.
- The features are simple. No neural embeddings are used.

## Data and licence

No data is included or downloaded. The study reads the standard library that ships with Python, which is covered by the [PSF License Agreement](https://docs.python.org/3/license.html). `results/results.json` contains statistics only.

The code is newly written for this demonstration and available under the MIT licence. It is a companion to a separate private study with a different data set, so the figures should not be compared. That study's written reports informed the questions asked here. The code here was newly written, and none of that study's data is included. It was built with AI-assisted implementation.
