#!/usr/bin/env Rscript
# ==============================================================================
# fit_models.R — article 2: latent-class models of creatinine trajectories (day 0–10.5)
#
#   Outcome: y = log(creatinine / baseline). On the raw ratio a few extreme trajectories (up to 16 x baseline)
#   make the mixture likelihood numerically zero and no model with K >= 2 can be fitted (run of 16 Nov 2026).
#   Predicted curves are written back on the ratio scale (exp), i.e. as geometric means.
#
#   LGMM -> hlme()  Gaussian outcome
#   LCMM -> lcmm()  same structure + spline link (5 knots at quantiles) for the right-skewed ratio
#
# Common structure (SAP §4): natural cubic spline of time, 3 df, knots fixed in exchange/knots.csv
# (tertiles of the derivation measurement times), class-specific mean curve, random intercept + slope,
# class-specific variance (nwg). No covariate, no KDIGO variable.
#
# For each set (derivation, validation) x method x K = 1..KMAX:
#   exchange/r_out/checkpoints/<set>_<method>_K<k>.rds   the fitted model (resume point)
#   exchange/r_out/pprob_<set>_<method>_K<k>.csv         uid, class, prob1..probK
#   exchange/r_out/curves_<set>_<method>_K<k>.csv        predicted mean curve per class (grid 0–10.5 d)
#   exchange/r_out/frozen_<method>_K<k>.csv              derivation model applied to the validation patients
#   exchange/r_out/model_selection.csv                   one row per fit (loglik, BIC, entropy, class sizes, APPA)
#
# Run from anywhere:   Rscript r/fit_models.R          (see RUN_GUIDE.md)
# Environment variables: A2_REP (100) A2_MAXITER (50) A2_NPROC (cores-1) A2_KMAX (6)
#                        A2_SETS ("derivation,validation") A2_METHODS ("lgmm,lcmm")
#                        A2_TRIAL=1 : timing trial (10 starts x 10 iterations, derivation only) written to
#                                     exchange/r_out_trial/, never read by the analysis
# Interrupted run: launch again, finished fits are reused. To refit one model, delete its .rds.
# ==============================================================================
suppressPackageStartupMessages({ library(lcmm); library(splines) })

.args <- commandArgs(FALSE)
.file <- sub("^--file=", "", grep("^--file=", .args, value = TRUE))
.file <- gsub("~+~", " ", .file, fixed = TRUE)   # R escapes spaces in --file= (path with "Mobile Documents")
ROOT <- Sys.getenv("A2_ROOT", unset = if (length(.file)) dirname(dirname(normalizePath(.file))) else getwd())
EXCH <- file.path(ROOT, "exchange")
if (!file.exists(file.path(EXCH, "traj_for_R.csv")))
  stop("exchange/traj_for_R.csv not found. Run first:  python3 run_article2.py export")
envi <- function(n, d) as.integer(Sys.getenv(n, as.character(d)))
TRIAL   <- envi("A2_TRIAL", 0) == 1      # timing trial: few starts, derivation only, separate output folder
OUT <- file.path(EXCH, if (TRIAL) "r_out_trial" else "r_out"); CK <- file.path(OUT, "checkpoints")
dir.create(CK, recursive = TRUE, showWarnings = FALSE)
# the console output is also appended to exchange/r_out/fit_log.txt (same on Mac and Windows)
LOGCON <- file(file.path(OUT, "fit_log.txt"), open = "a"); sink(LOGCON, split = TRUE)
cat(sprintf("\n##### run started %s on %s (%s, lcmm %s)\n", format(Sys.time()), Sys.info()[["nodename"]],
            R.version.string, as.character(packageVersion("lcmm"))))
REP     <- envi("A2_REP", if (TRIAL) 10 else 100)
MAXITER <- envi("A2_MAXITER", if (TRIAL) 10 else 50)
NPROC   <- envi("A2_NPROC", max(1, parallel::detectCores() - 1))
KMAX    <- envi("A2_KMAX", 6)
SETS    <- strsplit(Sys.getenv("A2_SETS", if (TRIAL) "derivation" else "derivation,validation"), ",")[[1]]
METHODS <- strsplit(Sys.getenv("A2_METHODS", "lgmm"), ",")[[1]]   # LCMM removed from the article (27 Nov 2026)
SEED0   <- 20261115
cat(sprintf("Settings: K=1..%d  REP=%d  MAXITER=%d  NPROC=%d  sets=%s  methods=%s\n",
            KMAX, REP, MAXITER, NPROC, paste(SETS, collapse = "+"), paste(METHODS, collapse = "+")))

DATA_MD5 <- unname(tools::md5sum(file.path(EXCH, "traj_for_R.csv")))   # a saved fit is reused only on the same data
traj  <- read.csv(file.path(EXCH, "traj_for_R.csv"))
stopifnot(identical(names(traj), c("uid", "set", "dt_d", "scr_norm")))   # nothing else may reach the model
kn    <- read.csv(file.path(EXCH, "knots.csv")); kv <- setNames(kn$value, kn$knot)
basis <- function(t) {
  b <- ns(t, knots = c(kv["internal1"], kv["internal2"]),
          Boundary.knots = c(kv["boundary_low"], kv["boundary_high"]))
  b <- as.data.frame(unclass(b)[, 1:3, drop = FALSE]); names(b) <- c("t1", "t2", "t3"); b
}
stopifnot(all(traj$scr_norm > 0))
traj$y <- log(traj$scr_norm)
OUTCOME <- "log_ratio"
traj <- cbind(traj, basis(traj$dt_d))
# Support of the LCMM link function: it must cover every value of BOTH sets, otherwise the derivation model
# cannot be applied to the validation patients. Only the range is shared, never the validation values.
YRANGE <- c(floor(min(traj$y) * 100) / 100, ceiling(max(traj$y) * 100) / 100)
grid <- data.frame(dt_d = seq(0, kv["boundary_high"], by = 0.25)); grid <- cbind(grid, basis(grid$dt_d))

fit_k <- function(d, method, k, m1) {
  if (method == "lgmm") {
    if (k == 1) hlme(y ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid", ng = 1, data = d,
                     maxiter = 200, nproc = NPROC)
    else gridsearch(hlme(y ~ t1 + t2 + t3, mixture = ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid",
                         ng = k, data = d, nwg = TRUE, nproc = NPROC),
                    rep = REP, maxiter = MAXITER, minit = m1)
  } else {
    if (k == 1) {
      m <- lcmm(y ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid", ng = 1, data = d,
                link = "5-quant-splines", range = YRANGE, maxiter = 300, nproc = NPROC)
      tries <- 0                        # not converged: restart from the last estimates, up to 3 times
      while (m$conv != 1 && tries < 3) {
        tries <- tries + 1; cat(sprintf("   K=1 not converged (conv=%d): restart %d\n", m$conv, tries))
        m <- lcmm(y ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid", ng = 1, data = d,
                  link = "5-quant-splines", range = YRANGE, maxiter = 500, nproc = NPROC, B = m$best)
      }
      m
    }
    else gridsearch(lcmm(y ~ t1 + t2 + t3, mixture = ~ t1 + t2 + t3, random = ~ dt_d, subject = "uid",
                         ng = k, data = d, link = "5-quant-splines", range = YRANGE, nwg = TRUE,
                         nproc = NPROC),
                    rep = REP, maxiter = MAXITER, minit = m1)
  }
}

quality <- function(pp, k) {
  if (k == 1) return(list(entropy = NA, n = nrow(pp), appa = 1))
  pp <- pp[!is.na(pp$class), , drop = FALSE]
  if (nrow(pp) == 0) return(list(entropy = NA, n = rep(0L, k), appa = rep(NA_real_, k)))
  P <- as.matrix(pp[, paste0("prob", 1:k)])
  list(entropy = 1 + sum(P * log(pmax(P, 1e-12))) / (nrow(P) * log(k)),
       n = as.integer(table(factor(pp$class, levels = 1:k))),
       appa = sapply(1:k, function(j) if (any(pp$class == j)) mean(P[pp$class == j, j]) else NA))
}

curves <- function(m, k) {
  p <- tryCatch(predictY(m, newdata = grid, var.time = "dt_d", draws = TRUE),
                error = function(e) predictY(m, newdata = grid, var.time = "dt_d"))
  pr <- as.data.frame(p$pred); nm <- names(pr)
  do.call(rbind, lapply(1:k, function(j) {
    suf <- if (k == 1) "" else paste0("_class", j)
    pick <- function(pre) { c0 <- paste0(pre, suf); if (c0 %in% nm) pr[[c0]] else rep(NA_real_, nrow(pr)) }
    est <- pick("Ypred_50"); if (all(is.na(est))) est <- pick("Ypred")
    lo <- pick("Ypred_2.5"); if (all(is.na(lo))) lo <- pick("lower.Ypred")
    hi <- pick("Ypred_97.5"); if (all(is.na(hi))) hi <- pick("upper.Ypred")
    data.frame(dt_d = grid$dt_d, class = j, pred = exp(est), lower = exp(lo), upper = exp(hi))   # ratio scale
  }))
}

rows <- list()
write_selection <- function() write.csv(do.call(rbind, rows), file.path(OUT, "model_selection.csv"), row.names = FALSE)

for (si in seq_along(SETS)) for (method in METHODS) {
  set <- SETS[si]; mi <- match(method, c("lgmm", "lcmm"))
  d <- traj[traj$set == set, ]
  cat(sprintf("\n=== %s / %s : %d patients, %d creatinine values ===\n", set, toupper(method),
              length(unique(d$uid)), nrow(d)))
  m1 <- NULL
  for (k in 1:KMAX) {
    ck <- file.path(CK, sprintf("%s_%s_K%d.rds", set, method, k))
    fit <- if (file.exists(ck)) readRDS(ck) else NULL
    # a saved fit is reused only if it converged, on the same outcome scale and the same data file
    if (!is.null(fit) && identical(fit$outcome, OUTCOME) && identical(fit$data_md5, DATA_MD5) && fit$model$conv == 1)
      cat(sprintf("  K=%d reused (checkpoint)\n", k))
    else {
      seed <- SEED0 + 10000 * match(set, c("derivation", "validation")) + 1000 * mi + k
      set.seed(seed); t0 <- Sys.time()
      m <- tryCatch(fit_k(d, method, k, m1), error = function(e) {
        cat("   ! K =", k, "failed:", conditionMessage(e), "\n"); NULL })
      mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
      cat(sprintf("  K=%d fitted in %.1f min%s\n", k, mins,
                  if (is.null(m)) " (FAILED)" else sprintf(" (conv=%d, BIC=%.1f)", m$conv, m$BIC)))
      if (is.null(m)) next
      fit <- list(model = m, minutes = mins, seed = seed, rep = REP, maxiter = MAXITER, outcome = OUTCOME,
                  data_md5 = DATA_MD5)
      saveRDS(fit, ck)
    }
    m <- fit$model
    if (k == 1) m1 <- m
    if (is.null(m1)) stop("K = 1 model missing: cannot initialise the grid search")
    pp <- m$pprob; q <- quality(pp, k); tag <- sprintf("%s_%s_K%d", set, method, k)
    write.csv(pp, file.path(OUT, paste0("pprob_", tag, ".csv")), row.names = FALSE)
    cv <- tryCatch(curves(m, k), error = function(e) { cat("   ! curves failed:", conditionMessage(e), "\n"); NULL })
    if (!is.null(cv)) write.csv(cv, file.path(OUT, paste0("curves_", tag, ".csv")), row.names = FALSE)
    if (set == "derivation" && k > 1 && m$conv == 1) {
      fz <- tryCatch(predictClass(m, newdata = traj[traj$set == "validation", ]),
                     error = function(e) { cat("   ! frozen application failed:", conditionMessage(e), "\n"); NULL })
      if (!is.null(fz)) write.csv(fz, file.path(OUT, sprintf("frozen_%s_K%d.csv", method, k)), row.names = FALSE)
    }
    rows[[tag]] <- data.frame(
      set = set, method = method, outcome = OUTCOME, K = k, conv = m$conv, loglik = m$loglik, npm = length(m$best),
      BIC = m$BIC, AIC = m$AIC, entropy = q$entropy,
      n_patients = nrow(pp), n_unclassified = sum(is.na(pp$class)), n_min = min(q$n),
      pct_min = 100 * min(q$n) / nrow(pp), appa_min = min(q$appa), class_n = paste(q$n, collapse = "|"),
      class_appa = paste(round(q$appa, 3), collapse = "|"),
      minutes = round(fit$minutes, 2), seed = fit$seed, rep = fit$rep, maxiter = fit$maxiter)
    write_selection()
  }
}
writeLines(c(capture.output(sessionInfo())), file.path(OUT, "sessionInfo.txt"))
cat(if (TRIAL) "\nTrial done (exchange/r_out_trial). Full run:  Rscript r/fit_models.R\n"
    else "\nDone. Next:  python3 run_article2.py analysis\n")
sink(); close(LOGCON)
