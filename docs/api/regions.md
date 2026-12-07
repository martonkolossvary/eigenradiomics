# Region Measures API

Plain measures of the image regions. `describe_regions` gives one row per
sample: the volume of its region, the mean, SD and median of its values and the
share of each value class; the same for value ranges (components), the connected
parts of one component, and on request the share of the voxels in each bin of a
histogram. The measures can go next to the scores in
`compute_score_correlations`.

::: eigenradiomics.regions.describe_regions
