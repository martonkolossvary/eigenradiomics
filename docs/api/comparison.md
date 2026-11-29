# Comparison API

Compare the feature results of several exposures side by side, for example the
primary, secondary and tertiary comparisons of a trial: volcano plots in one grid,
an UpSet chart of the features that pass the FDR in each combination, and plots of
the agreement of the effects. `plot_agreement_overview` joins the UpSet chart and
the agreement panels of one model tier in one figure, with one legend. Results from
one cohort share patients, so an overlap shows consistency, not an independent
replication.

::: eigenradiomics.comparison.significance_overlap

::: eigenradiomics.comparison.plot_volcano_grid

::: eigenradiomics.comparison.plot_significance_upset

::: eigenradiomics.comparison.plot_effect_agreement

::: eigenradiomics.comparison.plot_agreement_overview
