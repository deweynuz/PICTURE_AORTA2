#!/usr/bin/env Rscript
# ==============================================================================
# bootstrap_internal.R — article 2: internal validation of the main model (LGMM, K selected) in the derivation set
#
#   B bootstrap samples of the derivation PATIENTS (with replacement; a patient drawn twice enters twice under two
#   identifiers). In each sample the main model is re-fitted with the same structure as in fit_models.R:
#     1. from the estimates of the original model (B = original$best), then
#     2. a short grid search (A2_BOOT_REP random starts x A2_BOOT_MAXITER iterations, initialised from a K = 1 model
#        fitted on the sample); the solution with the higher log-likelihood is kept.
#   The re-fitted model then classifies the ORIGINAL 623 derivation patients (predictClass), so that every
#   bootstrap partition can be compared with the original one on the same patients (Python step s9_internal.py).
#
# Outputs (exchange/r_out/bootstrap/):
#   boot_<b>.csv          uid, class of every original derivation patient under the model of sample b
#   boot_summary.csv      one row per sample: conv, loglik, BIC, entropy, smallest class (%), min APPA, minutes
# Resume: finished samples are skipped; delete a boot_<b>.csv to redo it.
#
# Run:  Rscript r/bootstrap_internal.R            (hours; same machine as fit_models.R)
# Environment: A2_NBOOT (100) A2_BOOT_REP (5) A2_BOOT_MAXITER (20) A2_NPROC (cores-1) A2_METHOD (lgmm) A2_K (4)
# ==============================================================================
suppressPackageStartupMessages({ library(lcmm); library(splines) })

.args <- commandArgs(FALSE)
.file <- sub("^--file=", "", grep("^--file=", .args, value = TRUE))
.file <- gsub("~+~", " ", .file, fixed = TRUE)   # R escapes spaces in --file= (path with "Mobile Documents")
ROOT <- Sys.getenv("A2_ROOT", unset = if (length(.file)) dirname(dirname(normalizePath(.file))) else getwd())
EXCH <- file.path(ROOT, "exchange"); OUT <- file.path(EXCH, "r_out"); BO <- file.path(OUT, "bootstrap")
dir.create(BO, recursive = TRUE, showWarnings = FALSE)
envi <- function(n, d) as.integer(Sys.getenv(n, as.character(d)))
NBOOT   <- envi("A2_NBOOT", 100)
REP     <- envi("A2_BOOT_REP", 5)
MAXITER <- envi("A2_BOOT_MAXITER", 20)
NPROC   <- envi("A2_NPROC", max(1, parallel::detectCores() - 1))
METHOD  <- Sys.getenv("A2_METHOD", "lgmm")
K       <- envi("A2_K", 4)
SEED0   <- 20261127
stopifnot(METHOD == "lgmm")   # the internal validation concerns the main model

LOGCON <- file(file.path(BO, "boot_log.txt"), open = "a"); sink(LOGCON, split = TRUE)
cat(sprintf("\n##### bootstrap started %s  B=%d  REP=%d  MAXITER=%d  NPROC=%d  %s K=%d\n",
            format(Sys.time()), NBOOT, REP, MAXITER, NPROC, toupper(METHOD), K))

DATA_MD5 <- unname(tools::md5sum(file.path(EXCH, "traj_for_R.csv")))
ck <- readRDS(file.path(OUT, "checkpoints", sprintf("derivation_%s_K%d.rds", METHOD, K)))
if (!identical(ck$data_md5, DATA_MD5)) stop("the saved derivation model was fitted on another traj_for_R.csv")
orig <- ck$model

traj <- read.csv(file.path(EXCH, "traj_for_R.csv"))
kn   <- read.csv(file.path(EXCH, "knots.csv")); kv <- setNames(kn$value, kn$knot)
basis <- function(t) {
  b <- ns(t, knots = c(kv["internal1"], kv["internal2"]), Boundary.knots = c(kv["boundary_low"], kv["boundary_high"]))
  b <- as.data.frame(unclass(b)[, 1:3, drop = FALSE]); names(b) <- c("t1", "t2", "t3"); b
}
d0 <- traj[traj$set == "derivation", ]
d0$y <- log(d0$scr_norm); d0 <- cbind(d0, basis(d0$dt_d))
ids <- unique(d0$uid); byid <- split(d0, d0$uid)

entropy <- function(P) 1 + sum(P * log(pmax(P, 1e-12))) / (nrow(P) * log(ncol(P)))

sumf <- file.path(BO, "boot_summary.csv")
for (b in seq_len(NBOOT)) {
  f <- file.path(BO, sprintf("boot_%03d.csv", b))
  if (file.exists(f)) next
  set.seed(SEED0 + b); t0 <- Sys.time()
  draw <- sample(ids, length(ids), replace = TRUE)
  db <- do.call(rbind, lapply(seq_along(draw), function(i) { x <- byid[[as.character(draw[i])]]; x$uid <- i; x }))
  m_start <- tryCatch(hlme(y ~ t1 + t2 + t3, mixture = ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid", ng = K,
                           data = db, nwg = TRUE, B = orig$best, maxiter = 200, nproc = NPROC),
                      error = function(e) NULL)
  m1 <- tryCatch(hlme(y ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid", ng = 1, data = db, maxiter = 200,
                      nproc = NPROC), error = function(e) NULL)
  m_grid <- if (is.null(m1)) NULL else tryCatch(
    gridsearch(hlme(y ~ t1 + t2 + t3, mixture = ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid", ng = K,
                    data = db, nwg = TRUE, nproc = NPROC), rep = REP, maxiter = MAXITER, minit = m1),
    error = function(e) NULL)
  cand <- Filter(function(m) !is.null(m) && m$conv == 1, list(start = m_start, grid = m_grid))
  mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  if (!length(cand)) {
    cat(sprintf("  b=%d: no converged fit (%.1f min)\n", b, mins))
    row <- data.frame(b = b, conv = 0, source = NA, loglik = NA, BIC = NA, entropy = NA, pct_min = NA, appa_min = NA,
                      minutes = round(mins, 2))
  } else {
    m <- cand[[which.max(sapply(cand, function(x) x$loglik))]]
    src <- names(cand)[which.max(sapply(cand, function(x) x$loglik))]
    P <- as.matrix(m$pprob[, paste0("prob", 1:K)]); cl <- m$pprob$class
    n <- as.integer(table(factor(cl, levels = 1:K)))
    appa <- sapply(1:K, function(j) if (any(cl == j)) mean(P[cl == j, j]) else NA)
    pc <- predictClass(m, newdata = d0)          # the ORIGINAL derivation patients
    write.csv(pc[, c("uid", "class")], f, row.names = FALSE)
    row <- data.frame(b = b, conv = 1, source = src, loglik = m$loglik, BIC = m$BIC, entropy = entropy(P),
                      pct_min = 100 * min(n) / length(cl), appa_min = min(appa, na.rm = TRUE), minutes = round(mins, 2))
    cat(sprintf("  b=%d: %s, BIC=%.1f, smallest class %.1f %% (%.1f min)\n", b, src, m$BIC, row$pct_min, mins))
  }
  write.table(row, sumf, sep = ",", row.names = FALSE, col.names = !file.exists(sumf), append = file.exists(sumf))
}
cat("\nDone. Next:  python3 run_article2.py analysis   (step s9_internal)\n")
sink(); close(LOGCON)
