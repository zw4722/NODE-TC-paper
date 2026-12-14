# PACE baselines of the simulation study: sparse functional principal component analysis (fdapace, per variable,
# fraction of variance explained 0.95, at most 5 components), scores of all variables concatenated and scaled, then
#   pace_kmeans: kmeans(Z, K, nstart = 1)
#   pace_gmm:    Mclust(Z, G = K) (hierarchical-clustering start; if Mclust fails, kmeans with nstart = 1)
# Usage (from the repository root):
#   OMP_NUM_THREADS=1 Rscript experiments/simulation/baselines/run_pace_baselines.R data/simulation/tasks.csv results/simulation/labels 16
# Output: <out>/<method>/<task>.csv with columns id, pred. Finished tasks are skipped.
suppressPackageStartupMessages({ library(data.table); library(fdapace); library(mclust); library(parallel) })
args <- commandArgs(trailingOnly = TRUE)
tasks <- fread(args[1])
out <- args[2]
ncores <- if (length(args) >= 3) as.integer(args[3]) else 8L

lab_path <- function(m, task) file.path(out, m, paste0(task, ".csv"))
load_task <- function(dd) {
  obs <- fread(file.path(dd, "observations.csv")); setnames(obs, 1, "id")
  xcols <- grep("^x", names(obs), value = TRUE)
  for (v in xcols) set(obs, j = v, value = (obs[[v]] - mean(obs[[v]])) / sd(obs[[v]]))
  setorder(obs, id, t)
  list(obs = obs, xcols = xcols, ids = sort(unique(obs$id)))
}
save_labels <- function(m, task, ids, pred) {
  dir.create(file.path(out, m), recursive = TRUE, showWarnings = FALSE)
  fwrite(data.table(id = ids, pred = as.integer(pred)), lab_path(m, task))
}
pace_scores <- function(D) {
  sp <- split(D$obs, by = "id", keep.by = TRUE)[as.character(D$ids)]
  Lt <- lapply(sp, function(s) s$t)
  lapply(D$xcols, function(v) {
    Ly <- lapply(sp, function(s) s[[v]])
    FPCA(Ly, Lt, list(dataType = "Sparse", methodSelectK = "FVE", FVEthreshold = 0.95, maxK = 5, error = TRUE,
                      verbose = FALSE))$xiEst
  })
}
run_one <- function(i) {
  tk <- tasks[i]; K <- tk$k
  need_km <- !file.exists(lab_path("pace_kmeans", tk$task))
  need_gm <- !file.exists(lab_path("pace_gmm", tk$task))
  if (!need_km && !need_gm) return(invisible(NULL))
  D <- load_task(tk$data_dir)
  Z <- scale(do.call(cbind, pace_scores(D)))
  if (need_km) { set.seed(42); save_labels("pace_kmeans", tk$task, D$ids, kmeans(Z, K, nstart = 1)$cluster) }
  if (need_gm) { set.seed(42)
    fit <- tryCatch(Mclust(Z, G = K, verbose = FALSE), error = function(err) NULL)
    p <- if (is.null(fit) || is.null(fit$classification)) kmeans(Z, K, nstart = 1)$cluster else fit$classification
    save_labels("pace_gmm", tk$task, D$ids, p) }
  cat(sprintf("[%s] pace done\n", tk$task))
  invisible(NULL)
}
res <- mclapply(seq_len(nrow(tasks)), function(i)
  tryCatch(run_one(i), error = function(err) cat(sprintf("[ERROR] %s: %s\n", tasks$task[i], conditionMessage(err)))),
  mc.cores = ncores)
cat("done\n")
