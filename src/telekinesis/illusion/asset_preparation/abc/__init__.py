"""Select usable models of the ABC CAD dataset, one chunk at a time.

ABC (Koch et al., "ABC: A Big CAD Model Dataset For Geometric Deep
Learning", CVPR 2019, https://deep-geometry.github.io/abc-dataset) holds
about one million Onshape models in 100 chunks per file format. The copyright
of each model belongs to its creator (Onshape Terms of Use 1.g.ii), so models
are screened one by one against a licence policy before their geometry is
used.
"""
