# Score Examples API

Example images of the score extremes. `select_examples` chooses, for each score
(a module score, a principal component or a factor), the samples near a low and
a high quantile, optionally on the residual after a straight-line fit on
covariates such as the log volume of the region. `plot_example_gallery` shows one
row per score and one tile per chosen sample, each tile a view of the region of
the sample in millimetres, in a grey window or in value classes.

::: eigenradiomics.score_examples.select_examples

::: eigenradiomics.score_examples.plot_example_gallery
