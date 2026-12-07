#!/usr/bin/env Rscript
# ==============================================================================
# predict_early.R — early classification: the derivation model (already fitted, no new fit) is applied to the
# creatinine values of the first days only (day 0 to A2_EARLY_DAY, default 3), in derivation and validation.
#
#   input : exchange/traj_for_R.csv, exchange/knots.csv, exchange/r_out/checkpoints/derivation_<method>_K<k>.rds
#   output: exchange/r_out/early_<method>_K<k>_D<day>.csv   uid, set, n_early, class, prob1..probK
#
#   Rscript r/predict_early.R <method> <K>        e.g.  Rscript r/predict_early.R lgmm 4     (seconds)
# ==============================================================================
suppressPackageStartupMessages({ library(lcmm); library(splines) })
.args <- commandArgs(FALSE)
.file <- sub("^--file=", "", grep("^--file=", .args, value = TRUE))
.file <- gsub("~+~", " ", .file, fixed = TRUE)   # R escapes spaces in --file= (path with "Mobile Documents")
ROOT <- Sys.getenv("A2_ROOT", unset = if (length(.file)) dirname(dirname(normalizePath(.file))) else getwd())
EXCH <- file.path(ROOT, "exchange"); OUT <- file.path(EXCH, "r_out")
a <- commandArgs(TRUE); method <- if (length(a) >= 1) a[1] else "lgmm"; k <- if (length(a) >= 2) as.integer(a[2]) else 4L
DAY <- as.numeric(Sys.getenv("A2_EARLY_DAY", "3"))

fit <- readRDS(file.path(OUT, "checkpoints", sprintf("derivation_%s_K%d.rds", method, k)))
stopifnot(identical(fit$outcome, "log_ratio"), fit$model$conv == 1)
traj <- read.csv(file.path(EXCH, "traj_for_R.csv"))
stopifnot(identical(unname(tools::md5sum(file.path(EXCH, "traj_for_R.csv"))), fit$data_md5))   # same data as the fit
kn <- read.csv(file.path(EXCH, "knots.csv")); kv <- setNames(kn$value, kn$knot)
b <- ns(traj$dt_d, knots = c(kv["internal1"], kv["internal2"]), Boundary.knots = c(kv["boundary_low"], kv["boundary_high"]))
b <- as.data.frame(unclass(b)[, 1:3, drop = FALSE]); names(b) <- c("t1", "t2", "t3")
traj <- cbind(traj, b); traj$y <- log(traj$scr_norm)
early <- traj[traj$dt_d <= DAY, ]
n_early <- table(early$uid)
pc <- predictClass(fit$model, newdata = early)
pc$n_early <- as.integer(n_early[as.character(pc$uid)])
pc$set <- traj$set[match(pc$uid, traj$uid)]
f <- file.path(OUT, sprintf("early_%s_K%d_D%g.csv", method, k, DAY))
write.csv(pc, f, row.names = FALSE)
cat(sprintf("early classification (day 0-%g) of %d patients -> %s\n", DAY, nrow(pc), f))
