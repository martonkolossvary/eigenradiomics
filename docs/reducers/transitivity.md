# Transitivity Module Reducer (TC, experimental)

!!! warning "Experimental"
    Components of up to `exact_max_size` features (default 25) are solved
    exactly. Larger components use a local search. On 200 random problems of
    15 to 25 features, the local search reached the exact optimum on 98.5% of
    them, but its largest gap was 36% above the optimum, more than the 5% limit
    of the plan. So the class is not in `__all__`: import it from
    `eigenradiomics.reducers`.

`TransitivityModuleReducer` groups correlated features by transitivity
clustering (Wittkop et al. 2010), the method with the best silhouette results
in the comparison of Wiwie et al. (2015). For a threshold T, two features with a
similarity above T tend to share a module, and two features below T tend to be
apart. TC finds the partition with the lowest editing cost: the sum of s − T
over the split pairs above T, plus the sum of T − s over the joined pairs below
T. The threshold is a correlation level, which is easy to explain. With
`correlation_method="kendall"`, use lower thresholds: Kendall's tau is smaller
than r for the same link (see [Choose the correlation](index.md#choose-the-correlation)).

```python
from eigenradiomics.reducers import TransitivityModuleReducer

reducer = TransitivityModuleReducer()    # threshold="auto": silhouette over T = 0.50..0.95
scores_train = reducer.fit_transform(X_train)

reducer.threshold_          # the chosen T
reducer.component_table_    # each component: size, solver ("exact" or "local"), cost
reducer.selection_table_    # the silhouette and the editing cost of each T
```

---

## How it works

1. The reducer checks the input, fills missing values, leaves out constant
   features, and computes S and the costs C = S − T.
2. An optimal partition never joins two connected components of the graph with
   C > 0, so the reducer solves each component alone.
3. A component of up to `exact_max_size` features gets an exact integer program
   (one 0/1 variable for each pair, three transitivity constraints for each
   triple), solved by HiGHS through `scipy.optimize.milp`. Without a proven
   optimum in 10 seconds, the reducer warns and uses the local search.
4. A larger component gets a local search from two starts (average-linkage
   groups cut at 1 − T, and the whole component as one module): single features
   move to the best module, and two modules join while that lowers the cost.
5. With `threshold="auto"`, the reducer keeps the T in `threshold_grid` with the
   highest mean silhouette. Small modules are grey; the modules get the names
   M1, M2, ... by decreasing size.

The solver is not the FORCE heuristic of the Java program TransClust, so the
results can differ from TransClust for large components. TC has no tree: the
heatmap and `plot_dendrogram()` use a tree inside each module and then a tree of
the modules.
