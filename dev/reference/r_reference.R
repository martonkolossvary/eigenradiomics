#!/usr/bin/env Rscript
# Reference results from R for the feature-module reducers.
#
# Run from the repository root, after dev/reference/make_inputs.py:
#   Rscript dev/reference/r_reference.R
#
# The script reads tests/data/reference/*.csv and writes
# tests/data/reference/r_reference.json. Labels, medoids and clusterings are
# 1-based, as in R. The tests read the JSON file, so CI does not need R.
# The clustering methods use the stored distance matrices (1 - abs(Pearson r),
# without ties). The Pearson, Spearman, Kendall and biweight midcorrelation
# distances computed here from the data are for the test of the similarity
# helper. The "missing" versions remove fixed values first and use the pairwise
# complete rows.

suppressPackageStartupMessages({
  library(cluster)
  library(dynamicTreeCut)
  library(jsonlite)
})

ref_dir <- file.path("tests", "data", "reference")
if (!dir.exists(ref_dir)) stop("Run this script from the repository root.")

read_matrix <- function(name) {
  m <- as.matrix(read.csv(file.path(ref_dir, paste0(name, ".csv")), check.names = FALSE))
  storage.mode(m) <- "double"
  m
}

read_distance <- function(name) {
  D <- read_matrix(paste0(name, "_distance"))
  rownames(D) <- colnames(D)
  D
}

# The missing values of the "missing" distances (1-based rows and columns). The
# test removes the same values.
with_missing <- function(X) {
  X[c(2, 9, 30), 1] <- NA
  X[c(4, 9), 4] <- NA
  X[11, 6] <- NA
  X
}

# The biweight midcorrelation with maxPOutliers = 0.05, as the WGCNA FAQ advises.
bicor_distance <- function(X, use = "all.obs") {
  unname(1 - abs(WGCNA::bicor(X, maxPOutliers = 0.05, use = use)))
}

hc_heights <- c(0.3, 0.5, 0.7)
hc_ks <- 2:8

# hclust with four linkages ("mcquitty" is WPGMA, "weighted" in SciPy), cut by
# height and by k. The mean silhouette width is given for each cut by k.
hclust_reference <- function(D) {
  d <- as.dist(D)
  out <- list()
  for (method in c("average", "complete", "single", "mcquitty")) {
    tree <- hclust(d, method = method)
    by_height <- lapply(hc_heights, function(h) unname(cutree(tree, h = h)))
    names(by_height) <- format(hc_heights)
    by_k <- lapply(hc_ks, function(k) {
      labels <- unname(cutree(tree, k = k))
      list(labels = labels, silhouette = mean(silhouette(labels, d)[, "sil_width"]))
    })
    names(by_k) <- as.character(hc_ks)
    out[[method]] <- list(heights = sort(tree$height), cutree_h = by_height, cutree_k = by_k)
  }
  out
}

# cutreeHybrid on the average-linkage tree, with the settings that the reducer
# passes to PyWGCNA. R computes maxCoreScatter and minGap from deepSplit.
dynamic_reference <- function(D, min_size) {
  tree <- hclust(as.dist(D), method = "average")
  out <- list()
  for (deep in 0:4) {
    for (pam_stage in c(TRUE, FALSE)) {
      cut <- cutreeHybrid(
        dendro = tree, distM = D, minClusterSize = min_size, deepSplit = deep,
        pamStage = pam_stage, pamRespectsDendro = FALSE, respectSmallClusters = FALSE,
        verbose = 0
      )
      key <- sprintf("deep_split_%d_pam_stage_%s", deep, tolower(pam_stage))
      out[[key]] <- as.integer(unname(cut$labels))
    }
  }
  list(min_cluster_size = min_size, labels = out)
}

# pam with the original algorithm and with FastPAM1 ("f_3"). The objective holds
# the BUILD and SWAP values: the mean distance to the nearest medoid.
pam_reference <- function(D, ks) {
  d <- as.dist(D)
  out <- list()
  for (variant in c("original", "f_3")) {
    by_k <- lapply(ks, function(k) {
      fit <- pam(d, k = k, diss = TRUE, variant = variant)
      widths <- unname(silhouette(fit$clustering, d)[, "sil_width"])
      list(
        medoids = unname(fit$id.med), clustering = unname(fit$clustering),
        objective = unname(fit$objective), silhouette = mean(widths), silhouette_widths = widths
      )
    })
    names(by_k) <- as.character(ks)
    out[[variant]] <- by_k
  }
  out
}

feature_sets <- c("features_a", "features_b")
patient_sets <- c("patients_a")
inputs <- c(feature_sets, patient_sets)
csv_files <- file.path(ref_dir, c(paste0(inputs, ".csv"), paste0(inputs, "_distance.csv")))
md5 <- as.list(unname(tools::md5sum(csv_files)))
names(md5) <- basename(csv_files)

result <- list(
  meta = list(
    R = R.version.string,
    cluster = as.character(packageVersion("cluster")),
    dynamicTreeCut = as.character(packageVersion("dynamicTreeCut")),
    jsonlite = as.character(packageVersion("jsonlite")),
    rrcov = as.character(packageVersion("rrcov")),
    WGCNA = as.character(packageVersion("WGCNA")),
    input_md5 = md5,
    note = "Labels, medoids and clusterings are 1-based."
  ),
  features = list(),
  patients = list()
)

for (name in feature_sets) {
  X <- read_matrix(name)
  D <- read_distance(name)
  result$features[[name]] <- list(
    pearson_distance = unname(1 - abs(cor(X, method = "pearson"))),
    spearman_distance = unname(1 - abs(cor(X, method = "spearman"))),
    kendall_distance = unname(1 - abs(cor(X, method = "kendall"))),
    bicor_distance = bicor_distance(X),
    kendall_missing_distance = unname(
      1 - abs(cor(with_missing(X), method = "kendall", use = "pairwise.complete.obs"))
    ),
    bicor_missing_distance = bicor_distance(with_missing(X), use = "pairwise.complete.obs"),
    hclust = hclust_reference(D),
    dynamic = dynamic_reference(D, 4),
    pam = pam_reference(D, 2:8)
  )
}
# Maximum-likelihood factor analysis (stats::factanal) of features_a with 4
# factors: the uniquenesses, and the varimax loadings without Kaiser
# normalization, as scikit-learn rotates.
fa <- factanal(read_matrix("features_a"), factors = 4, rotation = "none",
               control = list(nstart = 1, opt = list(factr = 1e3)))
# stats::promax (m = 4), with a tight varimax stop rule (eps = 1e-12, not 1e-5).
promax_tight <- function(x, m = 4) {
  xx <- varimax(x, eps = 1e-12)
  x <- xx$loadings
  U <- lm.fit(x, x * abs(x)^(m - 1))$coefficients
  U <- U %*% diag(sqrt(diag(solve(t(U) %*% U))))
  list(loadings = x %*% U, rotmat = xx$rotmat %*% U)
}
pm <- promax_tight(loadings(fa))
inverse <- solve(pm$rotmat)
result$features$features_a$factanal <- list(
  factors = 4,
  uniquenesses = unname(fa$uniquenesses),
  varimax_loadings = unname(unclass(varimax(loadings(fa), normalize = FALSE, eps = 1e-12)$loadings)),
  promax_loadings = unname(unclass(pm$loadings)),
  promax_correlations = unname(inverse %*% t(inverse))
)

# Spherical PCA (rrcov::PcaLocantore) of features_a: MAD scaling, 4 components,
# and the stop rule delta = 1e-8 of RobustPCAReducer.
sph <- rrcov::PcaLocantore(read_matrix("features_a"), k = 4, scale = TRUE, delta = 1e-8)
result$features$features_a$pca_locantore <- list(
  k = 4,
  center = unname(sph@center),
  scale = unname(sph@scale),
  loadings = unname(unclass(sph@loadings)),
  eigenvalues = unname(sph@eigenvalues),
  scores = unname(sph@scores)
)

for (name in patient_sets) {
  result$patients[[name]] <- list(pam = pam_reference(read_distance(name), 2:6))
}

out_file <- file.path(ref_dir, "r_reference.json")
write_json(result, out_file, digits = NA, auto_unbox = TRUE)
cat("Wrote", out_file, "\n")
