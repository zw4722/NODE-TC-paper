# R baseline methods for the colorectal cancer cohort, K = 3 (Fig. 4f, Supplementary Table S8).
#   MFPCA-GMM  multivariate FPCA (Happ and Greven) with sparse PACE univariate expansions, which estimate each curve's
#              scores from its observed months only (panel_monthly_na.csv), then a Gaussian mixture (mclust)
#   GBMTM      group-based multivariate trajectory model (gbmt) on the measurement days (gbmt_long.csv)
# Inputs from baseline_inputs.py. Writes results/crc/baselines/labels_r.csv (method, patient_id, label).
# Usage (from the repository root): Rscript experiments/colorectal_cancer/baselines.R [baselines directory]
suppressPackageStartupMessages({ library(MFPCA); library(funData); library(mclust); library(gbmt) })

K <- 3; NF <- 14; NM <- 36
args <- commandArgs(TRUE)
DIR <- if (length(args)) args[1] else file.path(Sys.getenv("NODE_TC_RESULTS", "results"), "crc", "baselines")
TP <- c(0, (seq_len(NM) - 0.5) / 12)          # month centres, years

panel <- read.csv(file.path(DIR, "inputs", "panel_monthly_na.csv"), check.names = FALSE,
                  colClasses = c(patient_id = "character"))
pids <- panel$patient_id
res <- data.frame()
add <- function(m, lab) {
  res <<- rbind(res, data.frame(method = m, patient_id = pids, label = as.integer(factor(lab))))
  cat(sprintf("%s sizes %s\n", m, paste(table(lab), collapse = "/")))
}

# ---------------- MFPCA-GMM ----------------
# The PACE step of MFPCA truncates the measurement-error variance at zero; for the heavy-tailed tumour markers the
# estimate is zero and scores cannot be computed for patients with fewer observed months than components. The
# variance is floored at 1 % of the variable's mean variance (the role of the regularisation parameter of fdapace);
# the rest is the package's own PACE.
floor_pace_sigma2 <- function() {
  txt <- paste(deparse(MFPCA:::.PACE, width.cutoff = 500L), collapse = "\n")
  pat <- "sigma2 <- max(1/(X[T1.max] - X[T1.min]) * sum(DIAG * w, na.rm = TRUE), 0)"
  if (!grepl(pat, txt, fixed = TRUE)) stop("unexpected MFPCA:::.PACE source; sigma2 floor not applied")
  rep <- paste0("sigma2 <- { s2 <- 1/(X[T1.max] - X[T1.min]) * sum(DIAG * w, na.rm = TRUE); ",
                "fl <- 0.01 * mean(diag.G0, na.rm = TRUE); max(s2, fl) }")
  f2 <- eval(parse(text = sub(pat, rep, txt, fixed = TRUE)))
  environment(f2) <- asNamespace("MFPCA")
  utils::assignInNamespace(".PACE", f2, ns = "MFPCA")
}
floor_pace_sigma2()
fd <- multiFunData(lapply(0:(NF - 1), function(j)
  funData(argvals = TP, X = as.matrix(panel[, sprintf("f%d_m%d", j, 0:NM)]))))
set.seed(1)
uni <- lapply(seq_len(NF), function(i) list(type = "uFPCA", nbasis = 10, pve = 0.95))
m <- MFPCA(fd, M = 10, uniExpansions = uni)
add("MFPCA-GMM", Mclust(m$scores, G = K, verbose = FALSE)$classification)

# ---------------- GBMTM ----------------
# polynomial degree 2 requested; gbmt lowers it to the largest degree the data allow (1 here)
gl <- read.csv(file.path(DIR, "inputs", "gbmt_long.csv"), colClasses = c(patient_id = "character"))
set.seed(1)
g <- gbmt(x.names = paste0("v", seq_len(NF)), unit = "patient_id", time = "t", ng = K, d = 2, data = gl,
          scaling = 0, quiet = TRUE)
lab <- rep(NA_integer_, length(pids))
for (h in seq_along(g$assign.list)) lab[match(g$assign.list[[h]], pids)] <- h
lab[is.na(lab)] <- as.integer(names(which.max(table(lab))))
add("GBMTM", lab)

write.csv(res, file.path(DIR, "labels_r.csv"), row.names = FALSE)
