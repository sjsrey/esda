# ESDA TODO

- global methods (Moran, Geary, G) do not work with the rng. They do work with the old random.seed however.
- fix Gistar warning with a graph is used. It is saying that the weights are row standardized, which they are not. The warning should flag the fact that the self-weight is indeed 0 for the notebook example (line 369)
- finish local join counts when I have connectivity
- in the losh neighborhood Queen.from_dataframe works with a point geoseries as it determines voronoi neighbors. Graph raises an error.
