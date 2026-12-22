# Filtered search: results

Lodestone's filtered search measured against hnswlib v0.8.0's filter callback, the ACORN authors' code and Lodestone's own parts, on SIFT-1M and GloVe-100 with synthetic filters, on a 1M subset of YFCC with its real tags, and on 1M arXiv abstracts with their own categories and dates. The protocol, fixed before any test query was searched, is [`docs/FILTERED_SEARCH.md`](../../docs/FILTERED_SEARCH.md) section 5, with D-048 to D-052. Every point here is in [`registry/trials.jsonl`](../../registry/trials.jsonl).

Lodestone's method is a planner, and there are two versions of it.

- **Planner v1** counts the vectors that pass the query's filter. If the count is at most a threshold T, it scans them exactly; otherwise it walks the graph, expanding through neighbours of neighbours when a neighbour fails the filter (`traverse2`: expansion depth 2, after ACORN-1). T was fitted on calibration queries and frozen (D-051): 50,007 on SIFT, 25,577 on GloVe and 10,002 on YFCC.
- **Planner v2** (D-054, [`FILTERED_SEARCH.md`](../../docs/FILTERED_SEARCH.md) section 4.7) adds a second walk and a local probe. `navigate` is hnswlib's filtered search, written in Lodestone: it walks the whole graph and only skips failing nodes when collecting results. The probe takes the node where the query's unfiltered descent through the upper layers reaches level 0, and counts the passing vectors among its level-0 neighbours and those of its first 8 neighbours, which gives a local pass rate r. A query is scanned exactly if its count c ≤ T or c·r ≤ K; otherwise it navigates if r ≥ τ, and walks with `traverse2` if not. T, K and τ were fitted per dataset by replaying calibration queries and frozen before the test run (D-055, D-056):

  | Dataset | T | K | τ |
  |---|---:|---:|---:|
  | SIFT-1M | 2,000 | 200 | 0.1 |
  | GloVe-100 | 5,000 | 1,000 | 0.3 |
  | YFCC 1M | 1,000 | 50 | 0.5 |

v1 was judged on the first test run and failed criterion 2. v2 was judged on a second test run over test queries the first never searched (D-053). Both results are reported here.

## State

| Run | Directory | Queries | What it measured | Registry study |
|---|---|---|---|---|
| Calibration, v1 | [`calib/`](calib/) | calibration split | exact scan and expansion-2 traversal at every level, to fit T | `filter-calib` |
| Pilot | [`pilot/`](pilot/) | calibration split | all methods on SIFT `label-rand` at three levels, to time the test sweep (D-052) | `filter-pilot` |
| Test, v1 | [`test/`](test/) | test split, lines ranked 1–1,000 by the D-048 hash | every method under D-052's scope; v1's criteria are judged here | `filter-test`, `filter-test-remeasure` |
| Calibration, v2 | [`calib2/`](calib2/) | calibration split | exact scan, probe, `traverse2` and `navigate` per query at every level, replayed to fit T, K and τ | `filter-calib2`, `filter-calib2-replay` |
| Test, v2 | [`test2/`](test2/) | test split, lines ranked 1,001–2,000 | planner v2 and hnswlib at every level; v2's criteria are judged here | `filter-test2` |
| arXiv, v2 | [`arxiv/`](arxiv/) | test split, up to 500 per setting | planner v2, not tuned for arXiv, and hnswlib; no pass bar (D-071, D-078) | `filter-arxiv2`, `filter-arxiv2-remeasure` |
| arXiv, set aside | [`arxiv-paged/`](arxiv-paged/) | the same | invalid: Windows paged WSL2's memory out while it ran (D-078). No figure from it is used | `filter-arxiv` |

The two test runs on SIFT, GloVe and YFCC used 1,000 test queries per cell, M 32, efConstruction 200, 5 timed passes and single-threaded search on a pinned core, with the methods interleaved and outside load logged (D-043), on AC power with the Ultimate Performance power plan. The v1 run used commit `848dda9` and ran between 2026-12-17 22:53 and 2026-12-19 12:33 UTC. The v2 run used commit `ff38fe8` and ran between 2026-12-20 11:37 and 22:56 UTC. Raw lines, load logs and session times are in each run's directory; the reports are [`test/summary.json`](test/summary.json) and [`test2/summary.json`](test2/summary.json).

## Verdict

| Criterion (section 5.7) | Planner v2 (second test run) | Planner v1 (first test run) |
|---|---|---|
| 1. Coverage: the planner reaches recall@10 ≥ 0.95 at every workload and level on SIFT and GloVe | **pass**, 120 of 120 settings | **pass**, 120 of 120 settings |
| 2. Against stock HNSW: wherever hnswlib's callback reaches 0.95, the planner's QPS at 0.95 is at least hnswlib's | **fail** at 15 of the 107 settings where hnswlib reaches 0.95: 10 on SIFT, 5 on GloVe | **fail** at 36 of 108: 25 on SIFT, 11 on GloVe |
| 3. Against ACORN: reported, no bar | not measured in the second run | ACORN-γ is faster than the planner at 2 of 40 SIFT and GloVe settings measured, ACORN-1 at none |

hnswlib's callback never reaches 0.95 at 13 settings in the second run and 12 in the first, all on `label-neg`. The planner reaches it at every one of them in both runs.

## Headline

Fixed in advance: SIFT-1M at selectivity s = 0.01 and 0.001 on `label-rand`, and s = 0.01 on `label-neg`. QPS is at recall@10 0.95, single-threaded, with the allow set built before timing. "End to end" adds back the time to build the query's allow set: 43–65 µs per query in the second run, 42–46 µs in the first. The two runs searched different test queries.

| Setting | Run | Lodestone QPS | End to end | hnswlib QPS | Best recall, Lodestone / hnswlib |
|---|---|---:|---:|---:|---|
| `label-rand`, s = 0.01 | v2 | 948 | 893 | 469 | 0.991 / 0.996 |
| | v1 | 996 | 952 | 548 | 1.000 / 0.996 |
| `label-rand`, s = 0.001 | v2 | 10,895 | 7,406 | 69 | 1.000 / 1.000 |
| | v1 | 13,070 | 8,453 | 78 | 1.000 / 0.999 |
| `label-neg`, s = 0.01 | v2 | 864 | 823 | not reached | 1.000 / 0.901 |
| | v1 | 828 | 792 | not reached | 1.000 / 0.896 |

v1 sends every query in these settings to the exact scan. v2 does too, except at `label-rand` s = 0.01, where 89% go to the exact scan through the probe (c·r ≤ K) and the rest to `traverse2`.

## Where criterion 2 fails: planner v2

Each cell is Lodestone's QPS divided by hnswlib's at recall 0.95, on the second test run. Bold cells are below 1.0, where the criterion fails. "h < 0.95" means hnswlib never reached 0.95 on the ef grid; its best recall is in brackets. `mixed` is defined only for s ≤ 0.05.

**SIFT-1M**

| Workload | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 | 0.005 | 0.002 | 0.001 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `label-rand` | 1.02 | **0.999** | **0.67** | 1.37 | 1.67 | 2.02 | 5.87 | 33 | 159 |
| `label-pos` | 1.00 | 1.04 | **0.96** | 1.03 | **0.88** | **0.79** | **0.84** | **0.83** | 1.18 |
| `label-neg` | h < 0.95 (0.90) | h < 0.95 (0.93) | h < 0.95 (0.87) | h < 0.95 (0.87) | h < 0.95 (0.89) | h < 0.95 (0.90) | h < 0.95 (0.92) | 1,558 | h < 0.95 (0.93) |
| `range-rand` | **0.95** | 1.02 | **0.75** | 1.22 | 1.82 | 2.01 | 5.27 | 22 | 65 |
| `range-pos` | 1.01 | 1.06 | 1.05 | **0.97** | 1.55 | 2.07 | 3.46 | 15 | 52 |
| `range-neg` | 3.09 | 21 | 46 | 36 | 113 | 301 | 982 | 3,666 | 8,924 |
| `mixed` | | | | 1.27 | 2.04 | 2.04 | 5.12 | 21 | 63 |

**GloVe-100**

| Workload | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 | 0.005 | 0.002 | 0.001 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `label-rand` | 1.03 | **0.75** | 1.06 | 1.34 | 3.26 | 6.89 | 18 | 77 | 335 |
| `label-pos` | 1.08 | **0.999** | 1.04 | 1.23 | 1.63 | 2.23 | 2.95 | 4.64 | 11 |
| `label-neg` | 2.60 | 9.09 | h < 0.95 (0.78) | h < 0.95 (0.70) | h < 0.95 (0.85) | h < 0.95 (0.93) | h < 0.95 (0.95) | 3,925 | 3,527 |
| `range-rand` | 1.00 | **0.76** | **0.99** | 1.42 | 3.36 | 6.74 | 15 | 43 | 114 |
| `range-pos` | 1.08 | **0.90** | 1.09 | 1.41 | 3.54 | 6.75 | 15 | 42 | 93 |
| `range-neg` | 1.06 | 1.20 | 1.96 | 3.60 | 10 | 29 | 89 | 626 | 2,236 |
| `mixed` | | | | 1.22 | 3.14 | 6.96 | 14 | 43 | 112 |

GloVe `label-neg` at 0.005 shows 0.95 in brackets because hnswlib's best recall, 0.945, rounds up.

The 15 failures fall into three groups. The share of queries sent to each plan is from the planner's point at the smallest ef that reaches 0.95.

- **Mild filters where v2 navigates every query (2 settings: SIFT `label-rand` 0.2 at 0.999, SIFT `range-rand` 0.5 at 0.95).** Here v2 runs hnswlib's algorithm, and the count and the probe cost the rest. This is the residue the forecast expected.
- **Mild filters where the probe sends queries to `traverse2` (8 settings, ratios 0.67 to 0.999).** On GloVe at s = 0.1 and 0.2 with random filters, the local rate is below τ = 0.3 for every query, so v2 walks with `traverse2` as v1 did, and runs at 0.75–0.99 of hnswlib. On SIFT at s = 0.1 with random filters, 54% of queries navigate and the rest walk with `traverse2`; the planner needs ef 24 to reach 0.95 where hnswlib needs ef 10, and runs at 0.67–0.75. GloVe `label-pos` and `range-pos` at 0.2 and SIFT `label-pos` at 0.1 are mixtures of the two walks.
- **SIFT with positively correlated filters at 0.2–5% passing (5 settings, ratios 0.79 to 0.97).** v2 splits these queries among the exact scan (69% at s = 0.002, falling to 1% at `range-pos` 0.05), `navigate` and `traverse2`, and hnswlib's walk is faster than the mixture. v1 lost these settings by more (0.09–0.62 of hnswlib), because it sent every query to the exact scan.

Every failure is at 0.67 or more of hnswlib's QPS, and 7 of the 15 are at 0.90 or more. v1's failures went as low as 0.09.

### The forecast against the result

D-056 wrote down a forecast before the second run: v2 would trail hnswlib at 4 GloVe and 18 SIFT settings. It trails at 5 and 10.

- **SIFT:** all 10 failures were among the 18 forecast. The other 8 forecast settings passed, at 1.00 to 1.06.
- **GloVe:** 3 of the 5 failures were forecast (`label-rand` 0.2, `range-pos` 0.2, `range-rand` 0.2). The 2 not forecast are `label-pos` 0.2 at 0.999 and `range-rand` 0.1 at 0.99. One forecast setting, `label-rand` 0.1, passed at 1.06.

The forecast compared v2's replayed calibration times with hnswlib's first-run times, so it was a rough check. It was right about where v2 would lose, and too pessimistic about how often.

## YFCC 1M: planner v2

Each row is a bucket of actual selectivity over YFCC test queries (lines ranked 1,001–2,000), up to 1,000 per bucket. There are no queries above the 0.1 bucket. YFCC carries no pass bar (section 5.7).

| Bucket | Passing (mean) | Lodestone QPS | hnswlib QPS | Ratio | Best recall, L / h |
|---|---:|---:|---:|---:|---|
| 0.00001 | 38 | 48,792 | 4.2 | 11,617 | 1.000 / 0.999 |
| 0.0001 | 143 | 19,699 | 20 | 1,000 | 1.000 / 0.996 |
| 0.0002 | 325 | 9,829 | 34 | 293 | 1.000 / 0.997 |
| 0.0005 | 705 | 6,753 | 77 | 88 | 1.000 / 0.990 |
| 0.001 | 1,481 | 3,527 | 115 | 31 | 0.995 / 0.993 |
| 0.002 | 3,232 | 2,192 | 221 | 9.92 | 0.991 / 0.990 |
| 0.005 | 7,242 | 1,528 | 457 | 3.34 | 0.991 / 0.991 |
| 0.01 | 14,117 | 2,050 | 763 | 2.69 | 0.991 / 0.995 |
| 0.02 | 29,998 | 3,122 | 1,389 | 2.25 | 0.991 / 0.994 |
| 0.05 | 73,045 | 3,589 | 2,466 | 1.46 | 0.993 / 0.993 |
| 0.1 | 143,088 | 3,786 | 3,628 | 1.04 | 0.992 / 0.991 |

- Lodestone is faster than hnswlib in every bucket.
- v2 is faster than v1 at the 0.002 and 0.005 buckets (2,192 against 1,792, and 1,528 against 803). There v1 sent every query to the exact scan (T = 10,002), and v2 sends 24% and 72% of them to `traverse2`. From 0.01 up, both versions walk nearly every query with `traverse2`, and v2 navigates at most 2%: YFCC's τ is 0.5, and the probe rarely sees that many passing neighbours. The two runs searched different queries.
- The 0.1 bucket was measured normally in this run: hnswlib at 3,628 QPS, against 142 in the first run's disturbed measurement.
- Building the allow set from YFCC's tags cost 0.18 to 3.4 ms per query in this run, more than the search in every bucket. hnswlib read the same prebuilt allow set; see the first run's notes below.

## arXiv 1M: planner v2 without tuning

One million arXiv abstracts embedded with bge-base-en-v1.5 (768 dimensions, cosine), searched with paper titles and filtered by the papers' own categories and dates (D-062, D-063). Planner v2 ran with the parameters D-066 fixed before the set was embedded, T = 2,000, K = 200 and τ = 0.3. They were not fitted to arXiv. There is no pass bar (D-071).

- `cat-own`: the query paper's own primary category, so passing papers tend to be near the query.
- `cat-rand`: a category drawn at random, so they tend to be far from it.
- `date-own`: a window of dates around the query paper's own.
- `date-rand`: a window at a random position.

A bucket is a query's actual selectivity, as for YFCC. The last column is the share of queries sent to each plan at ef 10. QPS is at recall@10 0.95; where the smallest ef, 10, already exceeds 0.95, it is the QPS at that ef.

| Workload | Bucket | Queries | Passing (mean) | Lodestone QPS | hnswlib QPS | Ratio | Best recall, L / h | Scan / navigate / `traverse2` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `cat-own` | 0.05 | 500 | 67,481 | 1,085 | 1,064 | 1.02× | 0.993 / 0.992 | 2% / 75% / 23% |
| `cat-own` | 0.02 | 500 | 29,348 | 997 | 798 | 1.25× | 0.992 / 0.990 | 5% / 59% / 37% |
| `cat-own` | 0.01 | 500 | 15,783 | 817 | 594 | 1.37× | 0.992 / 0.992 | 13% / 53% / 34% |
| `cat-own` | 0.005 | 500 | 8,162 | 841 | 540 | 1.56× | 0.993 / 0.994 | 24% / 30% / 46% |
| `cat-own` | 0.002 | 348 | 3,597 | 969 | 375 | 2.58× | 0.991 / 0.995 | 51% / 17% / 32% |
| `cat-own` | 0.001 | 78 | 1,562 | 1,409 | 180 | 7.81× | 1.000 / 0.997 | 100% / 0% / 0% |
| `cat-own` | 0.0005 | 25 | 782 | 2,622 | 115 | 22.80× | 1.000 / 0.996 | 100% / 0% / 0% |
| `cat-own` | 0.0002 | 9 | 385 | 16,356 | 64 | 257.58× | 1.000 / 1.000 | 100% / 0% / 0% |
| `cat-own` | 0.0001 | 1 | 199 | 35,737 | 1,254 | 28.49× | 1.000 / 1.000 | 100% / 0% / 0% |
| `cat-own` | 0.00001 | 3 | 68 | 65,324 | 10 | 6,342.13× | 1.000 / 1.000 | 100% / 0% / 0% |
| `cat-rand` | 0.05 | 150 | 66,910 | 153 | 21 | 7.24× | 0.992 / 0.993 | 36% / 7% / 57% |
| `cat-rand` | 0.02 | 500 | 27,966 | 130 | stopped | – | 0.991 / 0.918 | 74% / 2% / 24% |
| `cat-rand` | 0.01 | 500 | 15,511 | 176 | stopped | – | 0.992 / 0.937 | 87% / 1% / 12% |
| `cat-rand` | 0.005 | 500 | 7,786 | 302 | stopped | – | 0.993 / 0.946 | 94% / 1% / 6% |
| `cat-rand` | 0.002 | 500 | 3,341 | 592 | 7.0 | 84.54× | 0.996 / 0.964 | 99% / 0% / 1% |
| `cat-rand` | 0.001 | 454 | 1,501 | 1,434 | 5.2 | 275.77× | 1.000 / 0.966 | 100% / 0% / 0% |
| `cat-rand` | 0.0005 | 468 | 729 | 2,996 | 4.5 | 665.78× | 1.000 / 0.975 | 100% / 0% / 0% |
| `cat-rand` | 0.0002 | 164 | 390 | 11,417 | 2.5 | 4,566.64× | 1.000 / 0.977 | 100% / 0% / 0% |
| `cat-rand` | 0.0001 | 86 | 175 | 47,540 | 3.5 | 13,582.97× | 1.000 / 0.995 | 100% / 0% / 0% |
| `cat-rand` | 0.00001 | 247 | 56 | 75,000 | 1.5 | 49,999.87× | 1.000 / 0.997 | 100% / 0% / 0% |
| `date-own` | 0.5 | 500 | 500,127 | 1,713 | 1,602 | 1.07× | 0.992 / 0.992 | 0% / 95% / 5% |
| `date-own` | 0.2 | 500 | 200,126 | 1,099 | 1,140 | 0.96× | 0.992 / 0.994 | 0% / 31% / 69% |
| `date-own` | 0.1 | 500 | 100,157 | 1,083 | 788 | 1.37× | 0.991 / 0.993 | 0% / 6% / 94% |
| `date-own` | 0.05 | 500 | 50,153 | 1,066 | 661 | 1.61× | 0.993 / 0.990 | 1% / 0% / 99% |
| `date-own` | 0.02 | 500 | 20,145 | 610 | 303 | 2.01× | 0.992 / 0.994 | 7% / 0% / 93% |
| `date-own` | 0.01 | 500 | 10,154 | 302 | 200 | 1.51× | 0.992 / 0.993 | 72% / 0% / 28% |
| `date-own` | 0.005 | 500 | 5,168 | 400 | 118 | 3.38× | 0.999 / 0.992 | 99% / 0% / 1% |
| `date-own` | 0.002 | 500 | 2,164 | 876 | 56 | 15.73× | 1.000 / 0.996 | 100% / 0% / 0% |
| `date-own` | 0.001 | 500 | 1,166 | 1,598 | 34 | 47.28× | 1.000 / 0.992 | 100% / 0% / 0% |
| `date-rand` | 0.5 | 500 | 500,113 | 1,498 | 1,205 | 1.24× | 0.992 / 0.991 | 0% / 85% / 15% |
| `date-rand` | 0.2 | 500 | 200,137 | 885 | 476 | 1.86× | 0.991 / 0.993 | 0% / 15% / 85% |
| `date-rand` | 0.1 | 500 | 100,154 | 951 | 305 | 3.11× | 0.992 / 0.991 | 0% / 2% / 98% |
| `date-rand` | 0.05 | 500 | 50,167 | 742 | 264 | 2.81× | 0.994 / 0.990 | 3% / 0% / 97% |
| `date-rand` | 0.02 | 500 | 20,153 | 438 | 142 | 3.10× | 0.994 / 0.993 | 19% / 0% / 81% |
| `date-rand` | 0.01 | 500 | 10,172 | 255 | 92 | 2.77× | 0.990 / 0.993 | 86% / 0% / 14% |
| `date-rand` | 0.005 | 500 | 5,167 | 394 | 59 | 6.66× | 0.999 / 0.994 | 99% / 0% / 1% |
| `date-rand` | 0.002 | 500 | 2,153 | 817 | 31 | 26.02× | 1.000 / 0.995 | 100% / 0% / 0% |
| `date-rand` | 0.001 | 500 | 1,160 | 1,634 | 22 | 75.99× | 1.000 / 0.997 | 100% / 0% / 0% |

- **Coverage.** Lodestone reaches 0.95 at all 38 settings. hnswlib reaches it at 35. At the other three, `cat-rand` 0.02, 0.01 and 0.005, "stopped" means that its first point, ef 10, already took more than the 30 s allowed for a pass, at recall 0.918, 0.937 and 0.946 and 16, 13 and 9.5 QPS. A larger ef would probably reach 0.95, more slowly still, so these are limits of the time allowed and not of its recall.
- **Speed.** Lodestone is faster at 34 of the 35 settings where both reach 0.95. hnswlib is faster at `date-own` 0.2, by 4%. That setting, `cat-own` 0.05 (1.02×) and `date-own` 0.5 (1.07×) are best read as ties: leaving out the disturbed hnswlib point described in the measurement notes, QPS at 0.95 moved by up to 10% between two measurements of the same setting.
- **Where the gap comes from.** At 0.2% passing and below, nearly every query is scanned exactly (99% or more, except on `cat-own` 0.002) and the ratio grows as fewer vectors pass. On `cat-rand` it is large at every level. hnswlib's walk can't stop until it holds ef passing papers, and papers from an unrelated field are far from where the search starts.
- **The weak spot is around 1% passing on the date filters.** Lodestone's QPS falls to 302 and 255 there, lower than at the buckets on either side. The probe sends 72% and 86% of these queries to an exact scan of about 10,000 vectors, which costs roughly 4.5 ms at 768 dimensions. Parameters fitted to arXiv might do better; that was not tried.
- **Small buckets.** `cat-own` has 78, 25, 9, 1 and 3 test queries in its last five buckets, and `cat-rand` 0.0001 has 86. Their figures are listed for completeness and are not evidence of much.
- **Allow sets** took 39 to 347 µs per query to build, and are not in the QPS of either library.

## Planner v1: the first test run

Everything in this section is from the first test run ([`test/`](test/)), with planner v1 and the test lines ranked 1–1,000. It is the only run that measured the ablation and ACORN.

### Where criterion 2 failed

Each cell is Lodestone's QPS divided by hnswlib's at recall 0.95. Bold cells are below 1.0, where the criterion fails. "h < 0.95" means hnswlib never reached 0.95 on the ef grid; its best recall is in brackets. `mixed` is defined only for s ≤ 0.05.

**SIFT-1M**

| Workload | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 | 0.005 | 0.002 | 0.001 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `label-rand` | **0.54** | **0.61** | **0.83** | **0.27** | **0.69** | 1.82 | 6.25 | 35 | 169 |
| `label-pos` | **0.84** | **0.74** | **0.77** | **0.11** | **0.10** | **0.17** | **0.30** | **0.62** | 1.12 |
| `label-neg` | h < 0.95 (0.89) | h < 0.95 (0.94) | h < 0.95 (0.88) | h < 0.95 (0.87) | h < 0.95 (0.88) | h < 0.95 (0.90) | h < 0.95 (0.93) | 1,611 | h < 0.95 (0.92) |
| `range-rand` | **0.54** | **0.63** | **0.78** | **0.27** | **0.68** | 1.76 | 5.25 | 22 | 65 |
| `range-pos` | **0.67** | **0.73** | **0.91** | **0.09** | **0.42** | 1.22 | 3.31 | 14 | 48 |
| `range-neg` | 4.76 | 24 | 45 | 30 | 99 | 258 | 958 | 3,728 | 9,457 |
| `mixed` | | | | **0.22** | **0.67** | 1.72 | 5.22 | 23 | 49 |

**GloVe-100**

| Workload | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 | 0.005 | 0.002 | 0.001 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `label-rand` | **0.63** | **0.81** | **0.93** | 1.20 | 3.06 | 5.75 | 14 | 54 | 350 |
| `label-pos` | **0.90** | **0.97** | 1.05 | 1.33 | 1.47 | 1.07 | 1.93 | 4.89 | 9.59 |
| `label-neg` | 3.11 | 9.91 | h < 0.95 (0.79) | h < 0.95 (0.72) | h < 0.95 (0.85) | h < 0.95 (0.92) | 1,640 | 3,793 | 6,534 |
| `range-rand` | **0.67** | **0.77** | **0.99** | 1.72 | 3.49 | 6.64 | 16 | 43 | 103 |
| `range-pos` | **0.70** | **0.93** | 1.09 | 1.43 | 2.93 | 5.02 | 13 | 38 | 87 |
| `range-neg` | **0.85** | 1.39 | 1.90 | 2.96 | 11 | 26 | 103 | 572 | 1,856 |
| `mixed` | | | | 1.21 | 3.24 | 4.73 | 14 | 42 | 110 |

The 36 failures fall into two groups.

- **Mild filters, s ≥ 0.1 (23 settings: 12 on SIFT, 11 on GloVe; ratios 0.54 to 0.99).** Here the planner always walks the graph, and its expansion-2 walk is slower than hnswlib's, which walks the unfiltered graph and only skips failing nodes when collecting results. When most nodes pass, looking through neighbours of neighbours costs more distance computations than it saves. The gap is the walk's, not the planner's: at s = 0.1, the one mild level with ablations, Lodestone's walk alone (`traverse2` in the ablation table below) is within 10% of the planner at every setting where the criterion fails.
- **SIFT at s = 0.002 to 0.05 with random or positively correlated filters (13 settings; ratios 0.09 to 0.69).** SIFT's threshold of 50,007 sends every query with at most about 5% of vectors passing to the exact scan. hnswlib's walk is faster there because passing vectors are common enough, or close enough to the query, that its search finds them. Lodestone's own walk would also have been faster in some of these settings: on `label-pos` at s = 0.01 its expansion-1 walk ran at 8,354 QPS against the planner's 972 and hnswlib's 5,678. T is this high because calibration rules out any threshold that would send a setting to a walk that never reaches 0.95, and on SIFT's calibration queries the walk never reached 0.95 on `range-neg` at s = 0.01, 0.02 and 0.05. One count threshold can't tell those negatively correlated queries apart from random and positively correlated ones with the same count.

Where hnswlib doesn't fail outright, Lodestone's advantage comes from the exact scan at low selectivity and from the expansion-2 walk on negatively correlated filters. hnswlib never reaches 0.95 at 12 settings, all on `label-neg` (8 on SIFT, 4 on GloVe); the planner reaches it at all 12.

### YFCC 1M

Each row is a bucket of actual selectivity over the YFCC test queries, up to 1,000 per bucket. There are no queries above the 0.1 bucket. YFCC carries no pass bar (section 5.7).

| Bucket | Passing (mean) | Lodestone QPS | hnswlib QPS | Ratio | Best recall, L / h | Build allow set, µs |
|---|---:|---:|---:|---:|---|---:|
| 0.00001 | 38 | 43,550 | 3.5 | 12,443 | 1.000 / 1.000 | 665 |
| 0.0001 | 142 | 20,105 | 14 | 1,406 | 1.000 / 0.997 | 669 |
| 0.0002 | 330 | 10,025 | 34 | 297 | 1.000 / 0.997 | 579 |
| 0.0005 | 710 | 7,108 | 64 | 111 | 1.000 / 0.991 | 527 |
| 0.001 | 1,459 | 3,418 | 116 | 29 | 1.000 / 0.992 | 664 |
| 0.002 | 3,271 | 1,792 | 211 | 8.48 | 1.000 / 0.992 | 659 |
| 0.005 | 7,234 | 803 | 300 | 2.68 | 1.000 / 0.996 | 1,057 |
| 0.01 | 14,096 | 1,478 | 621 | 2.38 | 0.990 / 0.995 | 1,049 |
| 0.02 | 29,842 | 2,636 | 1,025 | 2.57 | 0.990 / 0.994 | 1,339 |
| 0.05 | 72,919 | 3,118 | 2,182 | 1.43 | 0.992 / 0.992 | 2,750 |
| 0.1 | 143,154 | 1,293 | 142 | 9.13 | 0.994 / 0.991 | 3,635 |

- Lodestone is faster than hnswlib in every bucket.
- Building the allow set from YFCC's tags costs 0.5 to 3.6 ms per query, far more than on the synthetic sets (42 to 442 µs on SIFT). At 0.01 and above that cost is larger than the search: end to end, Lodestone's QPS at 0.05 would be about 330. hnswlib's callback read the same prebuilt allow set, so its own cost of evaluating tags isn't measured either.
- **The 0.1 bucket was disturbed and its ratio shouldn't be read as a result.** It was measured first, right after the four YFCC indexes were built. From 07:32 to 07:53 UTC every method ran at a fraction of its later speed: hnswlib's QPS at 0.95 was 142, against 2,182 in the 0.05 bucket where half as many vectors pass, and Lodestone's QPS rose elevenfold between ef 64 and ef 96. Outside load on the Windows side was 0.13 to 0.23 CPUs then, so the protocol's check did not flag it. The cause wasn't identified. The row is kept as measured.

### Ablation and ACORN

QPS at recall 0.95 at the three ablation levels (D-052). "< 0.95" means the method never reached 0.95; its best recall is in brackets. `traverse1` and `traverse2` are Lodestone's walk alone at expansion depth 1 and 2; `exact` is the exact scan alone; `postfilter` is Lodestone's unfiltered search with over-fetch, then filtered.

| Dataset | Workload | s | planner | hnswlib | exact | traverse1 | traverse2 | postfilter | ACORN-γ | ACORN-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SIFT | `label-rand` | 0.1 | 2,990 | 3,592 | 166 | < 0.95 (0.89) | 2,949 | 1,947 | 2,041 | 729 |
| SIFT | `label-rand` | 0.01 | 996 | 548 | 1,005 | < 0.95 (0.50) | 1,117 | 275 | < 0.95 (0.93) | 638 |
| SIFT | `label-rand` | 0.001 | 13,070 | 78 | 12,613 | 1,415 | 146 | < 0.95 (0.39) | < 0.95 (0.01) | < 0.95 (0.33) |
| SIFT | `label-pos` | 0.1 | 5,429 | 7,026 | 161 | 6,846 | 5,363 | 1,918 | 1,690 | 241 |
| SIFT | `label-pos` | 0.01 | 972 | 5,678 | 974 | 8,354 | 5,626 | 273 | 3,393 | 789 |
| SIFT | `label-pos` | 0.001 | 5,266 | 4,700 | 5,152 | 12,485 | 8,228 | 148 | < 0.95 (0.57) | < 0.95 (0.66) |
| SIFT | `label-neg` | 0.1 | 719 | < 0.95 (0.88) | 165 | 328 | 730 | < 0.95 (0.00) | 55 | < 0.95 (0.86) |
| SIFT | `label-neg` | 0.01 | 828 | < 0.95 (0.90) | 830 | 1,162 | 1,025 | < 0.95 (0.00) | 484 | 148 |
| SIFT | `label-neg` | 0.001 | 5,212 | < 0.95 (0.92) | 5,318 | 3,223 | 2,567 | < 0.95 (0.00) | < 0.95 (0.95) | 791 |
| SIFT | `range-rand` | 0.1 | 2,877 | 3,668 | 162 | < 0.95 (0.89) | 2,881 | 1,967 | 1,909 | 746 |
| SIFT | `range-rand` | 0.01 | 970 | 551 | 950 | < 0.95 (0.50) | 1,058 | 279 | 721 | 637 |
| SIFT | `range-rand` | 0.001 | 5,086 | 78 | 5,174 | < 0.95 (0.95) | 145 | < 0.95 (0.41) | < 0.95 (0.02) | < 0.95 (0.29) |
| SIFT | `range-pos` | 0.1 | 3,870 | 4,260 | 160 | 3,075 | 3,847 | 1,944 | 2,331 | 469 |
| SIFT | `range-pos` | 0.01 | 957 | 783 | 993 | < 0.95 (0.70) | 2,349 | 279 | 1,100 | 580 |
| SIFT | `range-pos` | 0.001 | 5,091 | 106 | 5,165 | < 0.95 (0.94) | 130 | < 0.95 (0.75) | < 0.95 (0.42) | < 0.95 (0.66) |
| SIFT | `range-neg` | 0.1 | 736 | 16 | 154 | < 0.95 (0.75) | 921 | < 0.95 (0.05) | 167 | 13 |
| SIFT | `range-neg` | 0.01 | 981 | 3.8 | 1,046 | < 0.95 (0.71) | < 0.95 (0.93) | < 0.95 (0.02) | < 0.95 (0.35) | < 0.95 (0.32) |
| SIFT | `range-neg` | 0.001 | 23,643 | 2.5 | 24,423 | 2,228 | 1,503 | < 0.95 (0.00) | < 0.95 (0.83) | < 0.95 (0.80) |
| SIFT | `mixed` | 0.01 | 755 | 439 | 726 | < 0.95 (0.51) | 1,020 | 221 | 589 | 638 |
| SIFT | `mixed` | 0.001 | 3,224 | 66 | 5,449 | < 0.95 (0.95) | 152 | < 0.95 (0.40) | < 0.95 (0.01) | < 0.95 (0.28) |
| GloVe | `label-rand` | 0.1 | 335 | 362 | 154 | < 0.95 (0.88) | 366 | 356 | 79 | 10 |
| GloVe | `label-rand` | 0.01 | 875 | 152 | 1,037 | < 0.95 (0.47) | 228 | 136 | < 0.95 (0.92) | 16 |
| GloVe | `label-rand` | 0.001 | 13,743 | 39 | 14,052 | < 0.95 (0.94) | 50 | < 0.95 (0.39) | < 0.95 (0.01) | < 0.95 (0.26) |
| GloVe | `label-pos` | 0.1 | 577 | 549 | 108 | 597 | 572 | 458 | 126 | < 0.95 (0.93) |
| GloVe | `label-pos` | 0.01 | 838 | 779 | 894 | 1,819 | 1,609 | 168 | 402 | 50 |
| GloVe | `label-pos` | 0.001 | 4,038 | 421 | 4,180 | 3,827 | 3,132 | 86 | < 0.95 (0.58) | < 0.95 (0.71) |
| GloVe | `label-neg` | 0.1 | 260 | < 0.95 (0.79) | 280 | 177 | 241 | < 0.95 (0.03) | < 0.95 (0.94) | < 0.95 (0.91) |
| GloVe | `label-neg` | 0.01 | 1,319 | < 0.95 (0.92) | 1,411 | 1,121 | 952 | < 0.95 (0.00) | 312 | < 0.95 (0.94) |
| GloVe | `label-neg` | 0.001 | 7,188 | 1.1 | 6,458 | 3,807 | 3,180 | < 0.95 (0.00) | < 0.95 (0.71) | < 0.95 (0.87) |
| GloVe | `range-rand` | 0.1 | 356 | 361 | 150 | < 0.95 (0.88) | 337 | 351 | 49 | 12 |
| GloVe | `range-rand` | 0.01 | 1,028 | 155 | 839 | < 0.95 (0.47) | 180 | 136 | 28 | 15 |
| GloVe | `range-rand` | 0.001 | 4,086 | 40 | 4,280 | < 0.95 (0.93) | 60 | < 0.95 (0.40) | < 0.95 (0.03) | < 0.95 (0.33) |
| GloVe | `range-pos` | 0.1 | 435 | 400 | 155 | < 0.95 (0.95) | 428 | 366 | 76 | 12 |
| GloVe | `range-pos` | 0.01 | 831 | 166 | 897 | < 0.95 (0.55) | 191 | 146 | 33 | 15 |
| GloVe | `range-pos` | 0.001 | 4,343 | 50 | 4,654 | < 0.95 (0.93) | 60 | < 0.95 (0.52) | < 0.95 (0.11) | < 0.95 (0.43) |
| GloVe | `range-neg` | 0.1 | 347 | 183 | 156 | 151 | 262 | < 0.95 (0.56) | 59 | < 0.95 (0.95) |
| GloVe | `range-neg` | 0.01 | 1,302 | 50 | 1,199 | < 0.95 (0.87) | 346 | < 0.95 (0.37) | 48 | 14 |
| GloVe | `range-neg` | 0.001 | 20,974 | 11 | 22,674 | 1,471 | 199 | < 0.95 (0.07) | < 0.95 (0.00) | < 0.95 (0.37) |
| GloVe | `mixed` | 0.01 | 564 | 119 | 895 | < 0.95 (0.47) | 225 | 127 | 22 | 14 |
| GloVe | `mixed` | 0.001 | 4,273 | 39 | 4,594 | < 0.95 (0.94) | 59 | < 0.95 (0.41) | < 0.95 (0.03) | < 0.95 (0.33) |
| YFCC | `tags` | 0.1 | 1,293 | 142 | 83 | 658 | 2,394 | 1,610 | 927 | 415 |
| YFCC | `tags` | 0.01 | 1,478 | 621 | 461 | < 0.95 (0.63) | 1,631 | 192 | 1,001 | 554 |
| YFCC | `tags` | 0.001 | 3,418 | 116 | 3,272 | < 0.95 (0.94) | 99 | < 0.95 (0.76) | < 0.95 (0.51) | < 0.95 (0.72) |

- **The two plans need each other.** The exact scan alone is slow at s = 0.1 (83 to 280 QPS) and the walk alone often misses 0.95 at s = 0.001. The planner reaches 0.95 in every setting.
- **The planner against the plan it chose.** Where the planner sent every query to the exact scan, it did the same work as the `exact` column, but in a different process at a different time; see the measurement notes for how far the two agree.
- **ACORN.** ACORN-γ is faster than the planner at two settings: SIFT `label-pos` at 0.01 (3,393 against 972) and SIFT `range-pos` at 0.01 (1,100 against 957). Both are positively correlated filters that the planner sends to the exact scan. ACORN-γ and ACORN-1 miss 0.95 at many settings below s = 1/γ, where the ACORN paper's own system would switch to pre-filtering (D-049).
- **Post-filtering** fails on every negatively correlated setting, with best recall near 0, as expected: the query's unfiltered neighbours almost all fail the filter.

## Index size

On-disk size of each graph; for Lodestone and hnswlib this includes the vectors.

| Dataset | Lodestone | hnswlib | ACORN-γ (γ 12, M_β 64) | ACORN-1 |
|---|---:|---:|---:|---:|
| SIFT-1M | 741 MiB | 752 MiB | 974 MiB | 931 MiB |
| GloVe-100 | 751 MiB | 763 MiB | 1,027 MiB | 975 MiB |
| YFCC 1M | 985 MiB | 996 MiB | 1,218 MiB | 1,175 MiB |
| arXiv 1M | 3,183 MiB | 3,193 MiB | not measured | not measured |

The allow set is a bitset of N bits per query, 122 KiB at N = 1M, built before the search and freed after it.

## Measurement notes

**arXiv run (planner v2).** Commit `6a597ba`, with two settings measured again at `9cd94f6`, on 2026-12-22 between 13:45 and 15:10 UTC. Three timed passes, up to 500 queries per setting, a 30 s cap per pass.

- **One index in memory at a time.** Two 3.2 GiB indexes don't fit beside each other on this laptop without Windows paging them out, which spoiled the first run. Each setting was measured by one process per library, in alternating order, so the passes are not interleaved as they are in the other runs (D-078).
- **Outside load and paging.** The median sample of outside load was 0.11 logical CPUs, and 7 of 952 samples were above 1.0. No setting was above that limit. Three settings were measured again and the second measurement is used: `cat-rand` 0.01 for paging, and `date-own` 0.2 and 0.05 under the rule of D-079, which was added after the results were seen because a disturbed hnswlib point at `date-own` 0.05 understated it (488 QPS at recall 0.95, 661 when measured again).
- **One setting is still flagged.** `date-own` 0.2 saw paging in its second measurement too. The first gave Lodestone 1,217 QPS against 1,129, the second 1,099 against 1,140.
- **Spread between passes.** The median ratio of a point's fastest pass to its slowest is 1.03, and 95% of points are below 1.16. Nine hnswlib points passed the 30 s cap and have a single pass.

**Second test run (planner v2).**

- **Outside load.** The median 5-second sample of CPU used by other Windows processes was 0.12 logical CPUs over the run, and 0.7% of samples were above 1.0. Three settings averaged more than 1.0 during their first measurement and were measured again, as D-043 requires: SIFT `label-rand` at 0.05, 0.1 and 0.2. The report uses the second measurement. No setting is above the limit in the measurement used; the highest is SIFT `label-neg` at 0.2, at 0.91 CPUs.
- **Spread between passes.** The median ratio of a point's fastest pass to its slowest is 1.03, and 95% of points are below 1.26.
- **One process.** The planner and hnswlib ran interleaved in one process, as in the first run's criteria measurements.

**First test run (planner v1).**

- **Outside load.** The median 5-second sample of CPU used by other Windows processes was 0.18 logical CPUs over the run, and 7% of samples were above 1.0. Seven settings averaged more than 1.0 during their first measurement and were measured again, as D-043 requires: SIFT `range-neg` at 0.2 and 0.5, SIFT `mixed` at 0.005, GloVe `mixed` at 0.02 and 0.05, GloVe `range-rand` at 0.2 and YFCC at 0.0001. The report uses the second measurement. No setting is above the limit in the measurement used; the highest is GloVe `label-rand` at 0.1, at 0.95 CPUs.
- **Spread between passes.** Each point is the median of 5 timed passes. The median ratio of a point's fastest pass to its slowest is 1.10, and 95% of points are below 2.4. A few points vary far more, mostly on the slow walks that don't reach 0.95; the YFCC 0.1 bucket above is the one case where every method in a setting was affected.
- **Across processes.** The planner and hnswlib ran interleaved in one process; the other methods ran in a second process over the same graph (D-052). At the 35 settings where the planner sent every query to the exact scan, its QPS should equal the exact scan's. The ratio has a median of 0.98 and lies between 0.84 and 1.23, except at SIFT `mixed` at 0.001 (0.59: 3,224 against 5,449) and GloVe `mixed` at 0.01 (0.63: 564 against 895). Comparisons across the two processes carry an uncertainty of that size. The criteria compare the planner with hnswlib, inside the first process.
- **What isn't timed.** Allow sets are built before timing and shared by every method, hnswlib's callback included (section 5.5). The headline's end-to-end column adds Lodestone's build time back.

## Reproduce

arXiv, planner v2 (about 80 minutes; needs the embeddings from `python -m lodestone.arxiv`):

```bash
ONE_AT_A_TIME=1 SPLIT=test STOP_RECALL=0.99 METHODS=planner,hnswlib DATASETS=arxiv-1m \
  MAX_QUERIES=500 REPEATS=3 MAX_PASS_SECONDS=30 \
  THRESHOLD_ARXIV=2000 PROBE_LIMIT_ARXIV=200 NAVIGATE_RATE_ARXIV=0.3 \
  scripts/filter_sweep.sh results/filtered/arxiv
PYTHONPATH=python python -m lodestone.filter_eval record results/filtered/arxiv --study filter-arxiv2
PYTHONPATH=python python -m lodestone.filter_eval report results/filtered/arxiv --study filter-arxiv2 --out results/filtered/arxiv/summary.json
```

Planner v1, the first test run:

```bash
cmake -S . -B ~/lodestone-build/p3-bench -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLODESTONE_BUILD_BENCH=ON -DLODESTONE_BUILD_TESTS=OFF -DLODESTONE_ACORN_DIR=$HOME/lodestone-deps/ACORN
cmake --build ~/lodestone-build/p3-bench
SPLIT=test STOP_RECALL=0.99 METHODS=planner,hnswlib \
  AB_METHODS=exact,traverse1,traverse2,postfilter,acorn-gamma,acorn-1 AB_LEVELS=0.1,0.01,0.001 \
  THRESHOLD_SIFT=50007 THRESHOLD_GLOVE=25577 THRESHOLD_YFCC=10002 \
  scripts/filter_sweep.sh results/filtered/test
PYTHONPATH=python python -m lodestone.filter_eval record results/filtered/test --study filter-test
PYTHONPATH=python python -m lodestone.filter_eval report results/filtered/test --study filter-test --out results/filtered/test/summary.json
```

Planner v2, its calibration, the fit and the second test run:

```bash
SPLIT=calib STOP_RECALL=0.99 METHODS=exact,probe,traverse2,navigate PER_QUERY=1 \
  MAX_QUERIES=500 REPEATS=3 MAX_PASS_SECONDS=15 \
  scripts/filter_sweep.sh results/filtered/calib2
PYTHONPATH=python python -m lodestone.filter_eval record results/filtered/calib2 --study filter-calib2
PYTHONPATH=python python -m lodestone.filter_replay results/filtered/calib2 --study filter-calib2-replay \
  --out results/filtered/calib2/replay.json
SPLIT=test SAMPLE_SKIP=1000 STOP_RECALL=0.99 METHODS=planner,hnswlib \
  THRESHOLD_SIFT=2000 PROBE_LIMIT_SIFT=200 NAVIGATE_RATE_SIFT=0.1 \
  THRESHOLD_GLOVE=5000 PROBE_LIMIT_GLOVE=1000 NAVIGATE_RATE_GLOVE=0.3 \
  THRESHOLD_YFCC=1000 PROBE_LIMIT_YFCC=50 NAVIGATE_RATE_YFCC=0.5 \
  scripts/filter_sweep.sh results/filtered/test2
PYTHONPATH=python python -m lodestone.filter_eval record results/filtered/test2 --study filter-test2
PYTHONPATH=python python -m lodestone.filter_eval report results/filtered/test2 --study filter-test2 --out results/filtered/test2/summary.json
```

The sweep needs the datasets from Phase 1, the workloads from `python -m lodestone.filter_workloads`, the YFCC subset from `python -m lodestone.yfcc`, and their ground truth, all under `$LODESTONE_DATA`; [`scripts/filter_sweep.sh`](../../scripts/filter_sweep.sh) lists the steps. ACORN is commit `c259f11` of `stanford-futuredata/ACORN`, built as section 5.6 describes. The first test sweep takes about 37 hours on this laptop, the v2 calibration about 5 and the second test sweep about 11. The sweeps need WSL2 for the Windows-side load sampler.
