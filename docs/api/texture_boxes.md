# Texture Boxes API

Synthetic texture boxes: idealised 3-D images that show what can move a score,
with no patient data. `make_texture_box` makes one box, `sample_texture_parameters`
draws the parameters of many boxes, `make_texture_boxes` makes the boxes of a parameter
table, and `search_texture_extremes` scores the boxes with a function of the
caller and flags the boxes in a usual range. `select_examples` and
`plot_example_gallery` then show the boxes at the extremes.

::: eigenradiomics.texture_boxes.make_texture_box

::: eigenradiomics.texture_boxes.sample_texture_parameters

::: eigenradiomics.texture_boxes.make_texture_boxes

::: eigenradiomics.texture_boxes.search_texture_extremes
