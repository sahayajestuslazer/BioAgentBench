
# Data Attribution and Licensing

BioAgentBench uses published immune-response measurements
obtained from the Supporting Data Values of:

Dogra et al. (2023).
A modeling-based approach to optimize COVID-19 vaccine
dosing schedules for improved protection.
JCI Insight, 8(13), e169860.

https://doi.org/10.1172/jci.insight.169860

Copyright (c) 2023 Dogra et al.

The original article is published under the Creative
Commons Attribution 4.0 International License:

https://creativecommons.org/licenses/by/4.0/

Supporting Data Values:

https://insight.jci.org/articles/view/169860/sd/2

## Data Transformations

BioAgentBench extracts measurements from Figures 2A–2D
and Figure 3 and transforms them into a standardized
tabular format for scientific agent benchmarking.

Transformations include:

- Restructuring measurements into long-format records.
- Standardizing biomarker names and measurement units.
- Adding dataset identifiers and source references.
- Generating numerical benchmark reference answers.

The original workbook and processed dataset are not
distributed directly through this repository.

Users can download the supporting workbook from the
original publication and regenerate the processed
dataset using preprocess_data.py.

The underlying measurements originate from clinical
studies cited in the original publication.

Any applicable third-party rights remain with their
respective rights holders.

The software license for BioAgentBench does not
supersede the licensing terms of third-party data.

BioAgentBench is an independent research project and
is not affiliated with or endorsed by the authors
of the original publication.
