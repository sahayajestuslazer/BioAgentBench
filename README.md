
# BioAgentBench

A reproducible benchmark for evaluating LLM-powered
scientific agents on biomedical data analysis tasks.

**Initial research release:** 69/90 correct responses (76.67% overall accuracy) across three hosted LLM configurations.

## Overview

BioAgentBench evaluates the ability of large language
models (LLMs) to autonomously select and execute
scientific tools, analyze biomedical measurements,
perform numerical calculations, and produce
scientifically correct structured responses.

The benchmark uses published COVID-19 vaccine and
immune-response data from Dogra et al. (2023).

Three LLMs are evaluated using a common LangChain
agent architecture, scientific toolset, task collection,
and automated evaluation pipeline.

## Benchmark at a Glance

| Component                      | Description |
| ------------------------------ | ----------- |
| LLMs                           | 3           |
| Agent framework                | LangChain   |
| Biomedical datasets            | 7           |
| Published measurements         | 75          |
| Scientific tools               | 9           |
| Benchmark tasks                | 10          |
| Task categories                | 5           |
| Repetitions per task and model | 3           |
| Formal experimental runs       | 90          |

## Objectives

BioAgentBench investigates the following questions:

1. How accurately can LLM-powered agents perform
   biomedical data analysis tasks?
2. Can agents autonomously select and execute
   appropriate scientific tools?
3. How consistently do agents perform across
   repeated experiments?
4. How do models differ in execution reliability,
   latency, token consumption, and structured
   output compliance?
5. What types of failures occur during agentic
   scientific workflows?

## Dataset

The benchmark uses publicly available supporting
data from the following publication:

Dogra et al. (2023).
A modeling-based approach to optimize COVID-19
vaccine dosing schedules for improved protection.
JCI Insight, 8(13), e169860.

Paper: https://doi.org/10.1172/jci.insight.169860

The supporting data contain published measurements
of immune responses following COVID-19 infection
and vaccination.

Measurements used in this benchmark include:

- Viral load
- Antibody concentration
- Naive CD4+ and CD8+ T-cell concentrations
- Effector CD4+ and CD8+ T-cell concentrations
- Interferon concentrations
- IL-6 concentration

Data from Figures 2A–2D and Figure 3 are
preprocessed into a standardized tabular format.

The benchmark contains 75 measurements across
seven extracted data series or groups.

These are published graph-level measurements,
not individual patient records.

The original workbook and processed CSV are not distributed in this release. Download the supporting workbook from the [original publication](https://doi.org/10.1172/jci.insight.169860) and regenerate the processed data locally. See [DATA_NOTICE.md](DATA_NOTICE.md) for attribution and third-party data considerations.

## Architecture

```mermaid
flowchart TD
    A[Biomedical Supporting Data] --> B[Data Preprocessing]
    B --> C[Standardized Dataset]
    C --> D[Scientific Tools]
    C --> E[Ground Truth Generation]
    F[Benchmark Tasks] --> G[LangChain Agent]
    H[GPT-4o-mini] --> G
    I[Gemini 3.5 Flash-Lite] --> G
    J[Qwen 3.8 27B] --> G
    G <--> D
    G --> K[Structured Responses and Execution Traces]
    K --> L[Automated Evaluator]
    E --> L
    L --> M[Performance Analysis and Visualization]
```

## Models Evaluated

| Provider | Model identifier          |
| -------- | ------------------------- |
| OpenAI   | `gpt-4o-mini`           |
| Google   | `gemini-3.5-flash-lite` |
| Groq     | `qwen/qwen3.8-27b`      |

All models use the same scientific tools,
benchmark questions, system instructions,
and evaluation criteria.

Provider-specific generation settings and API
constraints are documented in the implementation.

## Scientific Tools

The agents have access to nine scientific tools.

| Tool                              | Function                                      |
| --------------------------------- | --------------------------------------------- |
| `get_measurement`               | Retrieve an individual measurement            |
| `get_time_series`               | Retrieve chronological measurements           |
| `convert_log_concentration`     | Convert log10 values to linear concentrations |
| `calculate_percentage_decrease` | Calculate concentration decrease              |
| `calculate_mean`                | Calculate arithmetic mean                     |
| `find_peak`                     | Identify peak observed measurements           |
| `calculate_concentration_ratio` | Compare linear concentrations                 |
| `fit_exponential_decay`         | Estimate an exponential decay rate            |
| `calculate_half_life`           | Calculate exponential decay half-life         |

Agents autonomously select the appropriate tools
and their arguments based on each benchmark question.

## Benchmark Tasks

| ID  | Category    | Description                                             |
| --- | ----------- | ------------------------------------------------------- |
| T01 | Retrieval   | Retrieve viral load                                     |
| T02 | Retrieval   | Retrieve antibody concentration                         |
| T03 | Computation | Convert logarithmic concentration                       |
| T04 | Computation | Calculate percentage decrease                           |
| T05 | Statistics  | Calculate mean viral load                               |
| T06 | Statistics  | Identify peak antibody concentration                    |
| T07 | Comparison  | Compare CD4+ and CD8+ concentrations                    |
| T08 | Comparison  | Compare antibody concentrations across treatment groups |
| T09 | Modeling    | Estimate exponential decay rate                         |
| T10 | Modeling    | Estimate antibody half-life                             |

The tasks cover single-step retrieval and
multi-step scientific workflows.

Ground-truth answers are generated programmatically
from the published supporting data.

The modeling tasks use a simplified exponential
decay model and do not reproduce the original
mechanistic model developed by Dogra et al.

## Experimental Methodology

Each model is evaluated on ten benchmark tasks,
with three repetitions per task.

Total experiments:

3 models × 10 tasks × 3 repetitions = 90 runs.

The experimental methodology includes:

- A common LangChain agent architecture.
- Identical benchmark questions.
- A shared scientific toolset.
- Fresh agent execution for each experiment.
- Randomized execution order using a fixed seed.
- Automated numerical and unit validation.
- Execution trace collection where available.
- Incremental result persistence.
- Configuration and source-file integrity tracking.

Pilot experiments were conducted to validate the
agent implementation before formal benchmarking.

Pilot results are excluded from the formal results.

## Evaluation Metrics

| Metric                  | Description                                             |
| ----------------------- | ------------------------------------------------------- |
| Execution success       | Agent execution returns without an exception            |
| Task completion         | Agent produces a finite numerical answer                |
| Numerical accuracy      | Answer agrees with the reference value within tolerance |
| Unit accuracy           | Reported unit agrees with the expected unit             |
| Overall accuracy        | Both numerical answer and unit are correct              |
| JSON compliance         | Response follows the required JSON structure            |
| Execution latency       | Time required for agent execution                       |
| Token consumption       | Provider-reported input and output tokens               |
| Tool calls              | Number of recorded scientific tool invocations          |
| Reference tool coverage | Fraction of reference tool names invoked                |
| Repeatability           | Tasks answered correctly in every repetition            |

A relative numerical tolerance of 1% is used
for continuous numerical answers.

The peak-day identification task requires an
exact numerical match.

Reference tool coverage measures tool invocation,
not independent verification of argument correctness
or successful tool execution.

## Results

### Overall Performance

| Metric                            | GPT-4o-mini | Gemini 3.5 Flash-Lite | Qwen 3.8 27B |
| --------------------------------- | ----------: | --------------------: | -----------: |
| Experimental runs                 |          30 |                    30 |           30 |
| Correct answers                   |          30 |                    28 |           11 |
| Overall accuracy                  |        100% |                93.33% |       36.67% |
| Execution success                 |        100% |                  100% |       36.67% |
| Task completion                   |        100% |                93.33% |       36.67% |
| JSON compliance                   |        100% |                93.33% |       13.33% |
| Mean latency, all runs (s)        |        4.57 |                  8.65 |         9.35 |
| Mean latency, successful runs (s) |        4.57 |                  8.65 |         2.96 |
| Mean reported tokens              |       2,643 |                 3,886 |        5,675 |
| Consistently correct tasks        |       10/10 |                  9/10 |         0/10 |

Token averages are calculated using complete
token records from 30 OpenAI, 30 Google,
and 11 Groq executions.

![Overall accuracy](results/figures/01_overall_accuracy.png)

### Task-Wise Accuracy

![Task-wise accuracy](results/figures/02_task_accuracy_heatmap.png)

GPT-4o-mini correctly completed all benchmark
tasks across all repetitions.

Gemini correctly completed nine tasks across
all repetitions but returned incomplete answers
in two half-life estimation experiments.

### Failure Analysis

![Outcome distribution](results/figures/03_outcome_distribution.png)

| Outcome           | OpenAI | Google | Groq |
| ----------------- | -----: | -----: | ---: |
| Correct           |     30 |     28 |   11 |
| API rate limit    |      0 |      0 |   17 |
| Incomplete answer |      0 |      2 |    0 |
| Recursion limit   |      0 |      0 |    2 |

API rate-limit failures are retained in the
end-to-end evaluation because they affect
practical agent deployment reliability.

However, they should not be interpreted as
direct evidence of incorrect scientific reasoning.

### Conditional Accuracy

![Conditional accuracy](results/figures/06_conditional_accuracy.png)

| Evaluation condition              | OpenAI | Google |   Groq |
| --------------------------------- | -----: | -----: | -----: |
| All runs                          |   100% | 93.33% | 36.67% |
| Excluding API rate-limit failures |   100% | 93.33% | 84.62% |
| Successful executions only        |   100% | 93.33% |   100% |

Conditional accuracy provides additional insight
into model performance when execution failures
are excluded.

These conditional results are subject to
selection bias and should not be interpreted
as a controlled comparison of reasoning ability.

### Scientific Task Categories

![Category accuracy](results/figures/07_category_accuracy.png)

### Execution Latency

![Latency distribution](results/figures/04_latency_distribution.png)

Qwen achieved the lowest mean latency among
successful executions, but its end-to-end
reliability was substantially affected by
API rate limits and recursion-limit failures.

### Token Consumption

![Token consumption](results/figures/05_token_consumption.png)

Token consumption is reported only for executions
with complete token usage records.

Missing token records from failed executions
are not treated as zero consumption.

Token accounting may differ across providers.

### Reliability and Structured Output

![Reliability and compliance](results/figures/08_reliability_compliance.png)

## Key Findings

- GPT-4o-mini achieved the highest end-to-end
  accuracy under the evaluated configuration.
- Gemini demonstrated strong performance but
  exhibited inconsistent completion of the
  antibody half-life estimation task.
- Qwen produced correct scientific answers in
  all 11 successful executions but experienced
  substantial execution reliability limitations.
- Scientific answer correctness, execution
  reliability, and structured output compliance
  represent distinct dimensions of agent performance.
- All three models achieved complete reference
  tool-name coverage in available execution traces.
- Repeated experiments revealed performance
  variation that was not apparent during pilot testing.

## Evaluation Revision

Following the initial evaluation, three
scientifically correct answers were found to
have been incorrectly classified because the
unit normalization function did not recognize
equivalent dimensionless ratio expressions.

The evaluator was revised to recognize these
equivalent expressions and applied uniformly
to all 90 original experimental responses.

No additional model calls were made.

The original evaluation and figures are
preserved in `results/evaluation_v1/`.

The revision is documented in:

- `results/evaluation_changes.csv`
- `results/evaluation_revision.json`

The overall accuracy changed from 73.33%
to 76.67% following this correction.

## Repository Structure

```text
BioAgentBench/
├── benchmark/
│   └── tasks.json
├── results/
│   ├── figures/
│   ├── tables/
│   ├── evaluation_v1/
│   │   ├── evaluator.py
│   │   ├── benchmark_evaluated.csv
│   │   ├── figures/
│   │   └── tables/
│   ├── benchmark_evaluated.csv
│   ├── experiment_metadata.json
│   ├── evaluation_changes.csv
│   └── evaluation_revision.json
├── preprocess_data.py
├── generate_benchmark.py
├── scientific_tools.py
├── agent.py
├── evaluator.py
├── run_benchmark.py
├── reevaluate_benchmark.py
├── analyze_results.py
├── test_scientific_tools.py
├── test_normalization.py
├── verify_reproducibility.py
├── preserve_evaluator.py
├── security_check.py
├── requirements.txt
├── requirements-lock.txt
├── .env.example
├── .gitignore
├── DATA_NOTICE.md
├── LICENSE
└── README.md
```

## Installation

Python 3.11 was used for the experiments.

Clone the repository, open a terminal in its root directory, and create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements-lock.txt
```

## API Configuration

Create a `.env` file using `.env.example`
as a template.

```text
OPENAI_API_KEY=your_openai_api_key
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
```

API keys must not be committed to the repository.

## Running the Benchmark

### 1. Prepare the data

Download the Supporting Data Values workbook
from the original JCI Insight publication.

Create the `data/raw/` directory (it is not included in the public repository) and place the following file there:

```text
jciinsight-8-169860-s109.xlsx
```

Run:

```bash
python preprocess_data.py
```

### 2. Generate benchmark tasks

```bash
python generate_benchmark.py
```

### 3. Validate scientific tools

```bash
python test_scientific_tools.py
```

### 4. Execute the benchmark

Run this command in a separate experimental copy of the repository. In that copy, move the existing `results/` directory outside the workspace before running the command, so the published results and metadata are not overwritten. The current evaluator is the revised version; a fresh run will record its own configuration and hashes.

```bash
python run_benchmark.py
```

The benchmark uses commercial LLM APIs and
may incur API charges.

The execution script supports resuming interrupted
experiments when the recorded configuration
and tracked source files remain unchanged.

### 5. Analyze results

```bash
python analyze_results.py
```

This step generates statistical tables and
visualizations without additional API calls.

### Reproduce the published analysis (offline)

The public repository includes the evaluated results and analysis outputs. To regenerate the eight figures and seven statistical tables, install the dependencies and run:

```bash
python analyze_results.py
```

No API keys, original workbook, or new model calls are required for this analysis.

The original raw model responses, detailed execution traces, and pilot responses are retained locally but are not included in the initial public release pending sensitive-information and third-party data-rights review. Consequently, independent re-evaluation of the original responses is not possible using the public files alone. `reevaluate_benchmark.py` requires the original local raw responses.

## Reproducibility and Experiment Integrity

SHA-256 hashes of seven experimental files were recorded before the formal benchmark. All seven hashes were verified locally after the experiment. The original evaluator is preserved in `results/evaluation_v1/evaluator.py` and matches the original recorded hash exactly.

The repository includes original and revised evaluated results, experiment metadata, dependency versions, validation tests, and evaluation revision history.

After downloading and preprocessing the original workbook, run:

```bash
python verify_reproducibility.py
python -m pip check
python test_scientific_tools.py
python test_normalization.py
```

Local validation passed all 10 scientific tool tests and all eight biomarker normalization tests. File hashes verify byte-level integrity; differences in line endings or regenerated file serialization may affect hash comparisons across platforms.

The original experiment metadata records the pre-revision evaluator hash. Do not resume the original experiment with the revised evaluator. Exact reproduction of hosted LLM responses is not guaranteed because model versions, API behavior, and provider infrastructure may change.

## Limitations

- The benchmark contains only ten scientific tasks.
- Three repetitions per task provide limited
  evidence of performance variability; the 90 runs are not 90 independent scientific questions.
- Pilot tasks overlap with formal benchmark tasks, and the two modeling tasks are related.
- The dataset contains published graph-level
  measurements rather than individual patient data.
- The modeling tasks use a simplified exponential
  decay model.
- API rate limits and provider-specific generation
  settings affect cross-model comparability.
- Failed executions do not contain complete
  token usage records or execution traces.
- Ground-truth generation and scientific tools
  share mathematical methods.
- The benchmark evaluates one agent architecture
  and does not compare different orchestration
  frameworks.
- The evaluator revision was performed after
  the initial formal evaluation.
- Raw responses and pilot traces are not publicly distributed in this initial release, limiting independent response-level auditing.
- Actual monetary API costs were not measured.
- The results are descriptive and do not establish
  general superiority of one model over another.

## Future Work

- Expand the number and diversity of biomedical tasks.
- Incorporate additional biomedical datasets.
- Evaluate more LLMs and orchestration frameworks.
- Introduce more complex scientific workflows.
- Evaluate tool argument correctness and provenance.
- Investigate agent error recovery mechanisms.
- Improve evaluation of scientific explanations.
- Develop more controlled infrastructure comparisons.

## License and Data Attribution

The original software is intended for release under the MIT License; see `LICENSE`. Third-party data are subject to their own terms. See `DATA_NOTICE.md` for source attribution.

## Reference

Dogra et al. (2023).
A modeling-based approach to optimize COVID-19
vaccine dosing schedules for improved protection.
JCI Insight, 8(13), e169860.

https://doi.org/10.1172/jci.insight.169860

## Disclaimer

BioAgentBench is an independent research
proof of concept intended for scientific agent
benchmarking. It is not affiliated with or endorsed by the authors of the source publication.

It is not a clinical decision-support system
and must not be used to make medical or
vaccination recommendations.
