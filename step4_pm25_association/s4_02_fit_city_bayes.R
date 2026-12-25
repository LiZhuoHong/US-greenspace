#!/usr/bin/env Rscript
###############################################################################
# Step 4 (Figure 5) - 2/5
# Bayesian spatial regression of the monthly-mean PM2.5 (August 2022) on the
# area of the eight greenspace types, fitted separately for every city
# (Methods, "Greenspace types and ambient PM2.5").
#
#   PM2.5_i = beta_0 + sum_g beta_g * A_{g,i} + f(s_i) + eps_i,   eps_i ~ N(0, sigma^2)
#
#   i        1-km grid cell of the PM2.5 product
#   A_{g,i}  area (km2) of greenspace type g in cell i (pixel count x pixel area)
#   f(s_i)   smooth spatial effect on the grid coordinates (row, col): a
#            reduced-rank Gaussian process (Hilbert-space basis, brms gp(k, c)),
#            with the number of basis functions scaled with the number of cells
#
# Predictors are standardised before fitting and the coefficients are returned
# to the units of the PM2.5 column per km2. Priors: normal(0, sd(PM2.5)) on each slope,
# normal(mean, 3 sd) on the intercept, brms defaults (half Student-t) on the
# residual and Gaussian-process scale parameters. Sampling: Stan through brms
# (cmdstanr backend), 4 chains x 8,000 iterations, 4,000 warm-up.
#
# Input : City_stats_csv/<city>_stats.csv   one row per 1-km PM2.5 cell with the columns
#         city, row, col, pm25, <type>_count for the eight types (0.6-m pixels
#         of the type in the cell), total_pixels, green_space_rate
# Output: city_results/betas_<city>.csv     (median, 95% credible interval, P(beta < 0), Rhat)
#         city_results/beta_km2_draws_<city>.rds, fit_<city>.rds
#         city_results/betas_ALL_cities.csv
#
# Run one city with  ONLY_CITY=<city> Rscript s4_02_fit_city_bayes.R
###############################################################################

## ============================== CONFIG ===================================
BASE_DIR     <- Sys.getenv("PM25_OUT_DIR", "/path/to/bayes_outputs")
CITY_CSV_DIR <- Sys.getenv("GREENSPACE_PM25_DIR", "/path/to/PM25/City_stats_csv")

RESULT_DIR   <- file.path(BASE_DIR, "city_results")
PLOT_DIR     <- file.path(BASE_DIR, "diagnostics")

PIXEL_SIZE_M <- 0.6
RESPONSE     <- "pm25"
COORDS       <- c("row", "col")
GREEN_TYPES  <- c("EBF","DBF","ENF","DNF","MF","ES","DS","Grass")

PM25_MIN <- 1; PM25_MAX <- 1000

CHAINS <- 4; ITER <- 8000; WARMUP <- 4000
ADAPT_DELTA <- 0.95; MAX_TREEDEPTH <- 12
GP_K <- 15; GP_C <- 1.25
SEED <- 123

MIN_GRIDS <- 50
OVERWRITE <- FALSE
ONLY_CITY <- Sys.getenv("ONLY_CITY", "")

## ============================= LIBRARIES =================================
suppressMessages({
  library(brms)
  library(posterior)
})

HAVE_PLOT <- requireNamespace("bayesplot", quietly = TRUE)
if (HAVE_PLOT) suppressMessages({
  library(bayesplot)
  library(ggplot2)
})

options(mc.cores = min(CHAINS, parallel::detectCores()))
dir.create(RESULT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(PLOT_DIR, recursive = TRUE, showWarnings = FALSE)

## ======================= FIT ONE CITY ====================================
fit_one_city <- function(csv_path) {
  
  city <- sub("_stats\\.csv$", "", basename(csv_path))
  tag  <- gsub("[^A-Za-z0-9]+", "_", city)
  
  out_csv <- file.path(RESULT_DIR, paste0("betas_", tag, ".csv"))
  if (!OVERWRITE && file.exists(out_csv)) {
    cat("skip (already done):", city, "\n")
    return(invisible(NULL))
  }
  
  df <- read.csv(csv_path)
  
  green_cols <- paste0(GREEN_TYPES, "_count")
  
  if (!all(c(RESPONSE, COORDS, green_cols) %in% names(df))) {
    cat("skip (missing cols):", city, "\n")
    return(invisible(NULL))
  }
  
  ## clean PM2.5
  n_raw <- nrow(df)
  df <- df[is.finite(df[[RESPONSE]]) &
             df[[RESPONSE]] >= PM25_MIN &
             df[[RESPONSE]] <= PM25_MAX, , drop = FALSE]
  
  if (nrow(df) < MIN_GRIDS) {
    cat("skip (too few grids):", city, "\n")
    return(invisible(NULL))
  }
  
  cat(sprintf("\n========== %s (%d grids) ==========\n", city, nrow(df)))
  
  ## area conversion
  area_km2 <- as.matrix(df[, green_cols]) * (PIXEL_SIZE_M^2 / 1e6)
  colnames(area_km2) <- GREEN_TYPES
  
  area_sd <- apply(area_km2, 2, sd)
  keep <- area_sd > 0 & is.finite(area_sd)
  
  types <- GREEN_TYPES[keep]
  area_km2 <- area_km2[, keep, drop = FALSE]
  area_sd <- area_sd[keep]
  
  Z <- scale(area_km2)
  
  model_df <- data.frame(df[, c(RESPONSE, COORDS)], Z)
  
  k_city <- max(4, min(GP_K, floor(sqrt(nrow(df)) / 2)))
  
  form <- bf(as.formula(paste0(
    RESPONSE, " ~ ", paste(types, collapse = " + "),
    " + gp(", paste(COORDS, collapse = ", "),
    ", k = ", k_city, ", c = ", GP_C, ")"
  )))
  
  resp_mean <- mean(model_df[[RESPONSE]])
  resp_sd <- sd(model_df[[RESPONSE]])
  
  priors <- c(
    set_prior(sprintf("normal(%f, %f)", resp_mean, 3 * resp_sd), class = "Intercept"),
    set_prior(sprintf("normal(0, %f)", resp_sd), class = "b")
  )
  
  fit <- brm(
    form,
    data = model_df,
    family = gaussian(),
    prior = priors,
    backend = "cmdstanr",
    chains = CHAINS,
    iter = ITER,
    warmup = WARMUP,
    control = list(adapt_delta = ADAPT_DELTA,
                   max_treedepth = MAX_TREEDEPTH),
    seed = SEED,
    refresh = 0
  )
  
  draws <- as_draws_df(fit)
  slope_vars <- paste0("b_", types)
  
  conv <- summarise_draws(
    subset_draws(draws, variable = slope_vars),
    "rhat", "ess_bulk"
  )
  
  cat(sprintf("  GP k=%d | worst Rhat=%.4f\n",
              k_city, max(conv$rhat)))
  
  beta_km2 <- sweep(as.matrix(draws[, slope_vars]), 2, area_sd, "/")
  colnames(beta_km2) <- types
  
  coef_tbl <- data.frame(
    city = city,
    type = types,
    beta_per_km2 = apply(beta_km2, 2, median),
    CrI_low = apply(beta_km2, 2, quantile, 0.025),
    CrI_high = apply(beta_km2, 2, quantile, 0.975),
    prob_negative = colMeans(beta_km2 < 0),
    zero_fraction = colMeans(area_km2 == 0),
    rhat = conv$rhat[match(types, sub("^b_", "", conv$variable))]
  )
  
  write.csv(coef_tbl, out_csv, row.names = FALSE)
  
  saveRDS(beta_km2,
          file.path(RESULT_DIR, paste0("beta_km2_draws_", tag, ".rds")))
  
  saveRDS(fit,
          file.path(RESULT_DIR, paste0("fit_", tag, ".rds")))
  
  cat("saved:", city, "\n")
  invisible(coef_tbl)
}

## ================================ LOOP ===================================
run_all <- function() {
  
  files <- list.files(CITY_CSV_DIR,
                      pattern = "_stats\\.csv$",
                      full.names = TRUE)
  
  cat("FOUND FILES:", length(files), "\n")
  cat("Example:", head(basename(files)), "\n")
  
  if (nzchar(ONLY_CITY)) {
    files <- files[basename(files) == paste0(ONLY_CITY, "_stats.csv")]
  }
  
  for (f in files) {
    tryCatch(
      fit_one_city(f),
      error = function(e)
        cat("ERROR:", basename(f), conditionMessage(e), "\n")
    )
  }
  
  parts <- list.files(RESULT_DIR,
                      pattern = "^betas_.*\\.csv$",
                      full.names = TRUE)
  
  all <- do.call(rbind, lapply(parts, read.csv))
  write.csv(all,
            file.path(RESULT_DIR, "betas_ALL_cities.csv"),
            row.names = FALSE)
  
  cat("DONE\n")
}

if (sys.nframe() == 0) run_all()