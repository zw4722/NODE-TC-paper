# Latent class mixed model (LCMM) with K = 4 for the raw, irregularly timed official SOFA scores (Fig. 3g,
# Supplementary Note 2). Linear time trend, random intercept, class-specific random-effect variance; patients with at
# least 2 scores spanning at least 6 h. Classes are numbered by increasing mean observed SOFA (display_rank).
# Usage (from the repository root): Rscript experiments/mimic_iv/fit_sofa_lcmm.R
suppressPackageStartupMessages(library(lcmm))
results <- Sys.getenv("NODE_TC_RESULTS", unset = "results")
root <- file.path(results, "mimic_iv", "sofa")
out <- file.path(root, "lcmm")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
long <- read.csv(file.path(root, "raw_sofa_long_irregular.csv"))
cohort <- read.csv(file.path(root, "analysis_cohort.csv"))

nobs <- aggregate(sofa ~ subject_id, long, length); names(nobs)[2] <- "n_obs"
span <- aggregate(t_hour ~ subject_id, long, function(z) diff(range(z))); names(span)[2] <- "span_hours"
eligible <- merge(nobs, span, by = "subject_id")
eligible <- eligible[eligible$n_obs >= 2 & eligible$span_hours >= 6, ]
d <- merge(cohort, eligible["subject_id"], by = "subject_id")
long <- merge(long, d["subject_id"], by = "subject_id")
long$time_days <- long$t_hour / 24
cat("LCMM patients:", nrow(d), "of", nrow(cohort), "; scores:", nrow(long), "\n")

base <- hlme(fixed = sofa ~ time_days, random = ~1, subject = "subject_id", ng = 1, data = long, maxiter = 150,
             verbose = FALSE)
fit <- gridsearch(rep = 15, maxiter = 120, minit = base,
                  hlme(fixed = sofa ~ time_days, mixture = ~time_days, random = ~1, subject = "subject_id", ng = 4,
                       nwg = TRUE, data = long, maxiter = 250, verbose = FALSE))
if (fit$conv != 1) stop(paste("LCMM did not converge:", fit$conv))
pp <- fit$pprob
cls <- merge(d, pp[, c("subject_id", "class")], by = "subject_id")
longx <- merge(long, cls[, c("subject_id", "class")], by = "subject_id")
means <- aggregate(sofa ~ class, longx, mean)
means <- means[order(means$sofa), ]
means$display_rank <- seq_len(nrow(means))
cls <- merge(cls, means[, c("class", "display_rank")], by = "class")
write.csv(pp, file.path(out, "posterior_linear_K4.csv"), row.names = FALSE)
write.csv(cls[, c("subject_id", "class", "display_rank")], file.path(out, "selected_lcmm_membership.csv"),
          row.names = FALSE)
write.csv(means, file.path(out, "selected_lcmm_display_mapping.csv"), row.names = FALSE)
write.csv(data.frame(K = 4, convergence = fit$conv, BIC = fit$BIC, loglik = fit$loglik,
                     min_class_prop = min(prop.table(table(cls$display_rank))), n = nrow(cls), events = sum(cls$event)),
          file.path(out, "lcmm_summary.csv"), row.names = FALSE)
saveRDS(fit, file.path(out, "selected_lcmm_model.rds"))
cat("LCMM K = 4: BIC", fit$BIC, "\n")
