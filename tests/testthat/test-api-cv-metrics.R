test_that("eval_mlpp computes Poisson log-likelihood and deviance from vectors or model+data", {
  set.seed(42)
  pred <- runif(10, 0.1, 1.0)
  y <- c(1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
  v <- c(0, 0, 0, 0.1, 0.2, 0.1, 0.1, 0.2, 0.2, 0.1)

  ll_exp <- sum(log(pred[y == 1])) - sum(v * pred)
  v_safe <- v
  v_safe[y == 1] <- pmax(v_safe[y == 1], 1e-15)
  mu <- v_safe * pred
  dev_exp <- 2 * (sum(-log(mu[y == 1])) - sum(y - mu))

  both <- eval_mlpp(pred, y, v)
  expect_named(both, c("loglik", "deviance"))
  expect_equal(unname(both["loglik"]), ll_exp)
  expect_equal(unname(both["deviance"]), dev_exp)
  expect_equal(eval_mlpp(pred, y, v, metric = "loglik"), ll_exp)
  expect_equal(eval_mlpp(pred, y, v, metric = "deviance"), dev_exp)

  p <- 0.2
  ll_p <- sum(log(pred[y == 1] * p)) - sum(v * pred * p)
  expect_equal(eval_mlpp(pred, y, v, metric = "loglik", p_scale = p), ll_p)

  # Zero-event vector
  y0 <- c(0, 0, 0)
  v0 <- c(0.2, 0.3, 0.5)
  lam0 <- c(1.5, 2.0, 0.5)
  ev0 <- eval_mlpp(lam0, y0, v0, p_scale = 0.5)
  expect_equal(unname(ev0["loglik"]), -sum(v0 * 0.5 * lam0))
  expect_equal(unname(ev0["deviance"]), 2 * sum(v0 * 0.5 * lam0))

  expect_error(eval_mlpp(c(1, NA), c(1, 0), c(0.5, 0.5)), "finite")
  expect_error(eval_mlpp(c(1, 2), c(2, 0), c(0.5, 0.5)), "0 \\(dummy\\) and 1 \\(event\\)")
  expect_error(eval_mlpp(c(1, 2), c(1, 0), c(-1, 1)), "non-negative")
  expect_error(eval_mlpp(c(1, 2), c(1, 0), c(0.5, 0.5), p_scale = 0), "p_scale")

  skip_if_no_python("xgboost")
  dat <- make_small_mlpp_data()
  fit <- fit_gbpp(dat, engine = "xgboost", objective = "poisson", n_trees = 4L, max_depth = 2L)
  m_res <- eval_mlpp(fit, dat)
  pred_fit <- predict(fit, dat$X, type = "intensity")
  expect_equal(m_res, eval_mlpp(pred_fit, dat$y, dat$quadrature_weight), tolerance = 1e-10)

  # Vector-baseline model requires explicit baseline override
  b_vec <- seq(-0.5, 0.5, length.out = nrow(dat$X))
  fit_bv <- fit_gbpp(dat, engine = "xgboost", objective = "poisson", n_trees = 4L, baseline = b_vec)
  expect_error(eval_mlpp(fit_bv, dat), "observation-specific vector")
  pred_bv <- predict(fit_bv, dat$X, type = "intensity", baseline = b_vec)
  expect_equal(eval_mlpp(fit_bv, dat, baseline = b_vec), eval_mlpp(pred_bv, dat$y, dat$quadrature_weight), tolerance = 1e-10)
})

test_that("cv_mlpp executes cleanly across engines and conserves spatial measure + caller RNG", {
  skip_if_not_installed("spatstat.data")
  skip_if_not_installed("spatstat.random")
  skip_if_no_python(c("xgboost", "lightgbm", "catboost"))

  set.seed(505)
  W <- spatstat.geom::owin(c(0, 8), c(0, 6))
  pp <- spatstat.random::runifpoint(25, win = W)
  covs <- list(z1 = spatstat.geom::as.im(function(x, y) x + 0.2 * y, W = W))
  dat_p <- prepare_mlpp(pp, covariates = covs, nd = 8L)

  set.seed(999)
  r1 <- stats::runif(1)
  set.seed(999)
  seed_before <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)

  cv_p <- cv_mlpp(dat_p, engine = "xgboost", n_trees = 5L, folds = 3L, seed = 42L, verbose = FALSE)
  expect_identical(get(".Random.seed", envir = .GlobalEnv, inherits = FALSE), seed_before)
  expect_equal(stats::runif(1), r1)

  expect_s3_class(cv_p, "mlpp_cv")
  expect_length(cv_p$folds, 3L)
  expect_true(is.numeric(cv_p$metrics$loglik_mean))
  expect_true(is.numeric(cv_p$metrics$deviance_mean))
  for (k in seq_len(3L)) {
    expect_equal(cv_p$folds[[k]]$weight_sum, spatstat.geom::area(W), tolerance = 1e-6)
    expect_equal(cv_p$folds[[k]]$train_weight_sum, spatstat.geom::area(W), tolerance = 1e-6)
  }

  out <- utils::capture.output(ret <- print(cv_p))
  expect_identical(ret, cv_p)
  expect_true(any(grepl("Stochastic Thinning Cross-Validation Results", out)))

  # Logistic CV with LightGBM and CatBoost
  dat_logi <- prepare_mlpp(pp, covariates = covs, quadrature_method = "logistic", nd = 8L)
  cv_lgb <- cv_mlpp(dat_logi, engine = "lightgbm", objective = "logistic", n_trees = 5L, folds = 3L, seed = 7L, verbose = FALSE)
  cv_cb <- cv_mlpp(dat_logi, engine = "catboost", objective = "logistic", n_trees = 5L, folds = 3L, seed = 7L, verbose = FALSE)
  expect_true(is.finite(cv_lgb$metrics$loglik_mean))
  expect_true(is.finite(cv_cb$metrics$loglik_mean))

  # Network measure conservation
  data(simplenet, package = "spatstat.data")
  lp <- spatstat.linnet::runiflpp(20, L = simplenet)
  lcov <- list(z1 = spatstat.linnet::linfun(function(x, y, seg, tp) x + seg, L = simplenet))
  dat_net <- prepare_mlpp(lp, covariates = lcov, nd = 10L)
  cv_n <- cv_mlpp(dat_net, engine = "xgboost", n_trees = 5L, folds = 3L, seed = 42L, verbose = FALSE)
  net_len <- spatstat.geom::volume(simplenet)
  for (k in seq_len(3L)) {
    expect_equal(cv_n$folds[[k]]$weight_sum, net_len, tolerance = 1e-6)
    expect_equal(cv_n$folds[[k]]$train_weight_sum, net_len, tolerance = 1e-6)
  }

  expect_error(cv_mlpp(dat_p, folds = 1L), "at least 2")
  expect_error(cv_mlpp(dat_p, folds = 50L), "at least equal")
  expect_error(cv_mlpp(dat_p, folds = 3L, baseline = c(0, 1)), "scalar or have length")
  expect_error(cv_mlpp(dat_p, folds = 3L, baseline = NA_real_), "finite numeric")

  # Independent multinomial thinning produces variable fold counts across seeds
  counts <- sapply(1:5, function(s) {
    z <- cv_mlpp(dat_p, engine = "xgboost", n_trees = 1L, folds = 3L, seed = s)
    vapply(z$folds, function(f) sum(f$y), numeric(1))
  })
  expect_true(any(apply(counts, 1, stats::sd) > 0))

  # Empty held-out test fold evaluates cleanly with finite metrics
  set.seed(77)
  pp3 <- spatstat.random::runifpoint(3, win = W)
  dat3 <- prepare_mlpp(pp3, covariates = covs, nd = 6L)
  cv_empty <- cv_mlpp(dat3, engine = "xgboost", n_trees = 2L, folds = 3L, seed = 1L)
  expect_true(any(vapply(cv_empty$folds, function(f) sum(f$y) == 0L, logical(1))))
  for (f in cv_empty$folds) {
    expect_true(is.finite(f$loglik) && is.finite(f$deviance))
  }

  # Network thinning fold losing positive-mass segment is rejected
  lp_seg <- spatstat.linnet::lpp(
    data.frame(x = c(0.1, 0.2, 0.3), y = c(0.1, 0.2, 0.3), seg = c(1L, 2L, 2L), tp = c(0.2, 0.3, 0.6)),
    L = simplenet,
    check = FALSE
  )
  d_seg <- mlpp_data(
    X = data.frame(x = c(0.1, 0.2, 0.3)),
    y = c(1, 1, 0),
    locations = lp_seg,
    quadrature_weight = c(1, 0.5, 0.5),
    window = simplenet,
    type = "network"
  )
  expect_error(
    cv_mlpp(d_seg, engine = "xgboost", n_trees = 2L, folds = 2L, seed = 1L),
    "positive-mass segment"
  )

  # Training-only network interaction recomputation inside cv_mlpp
  dat_net_int <- attach_interaction(dat_net, rmax = 0.05, nr = 16L, exact = FALSE, nd = 20L)
  cv_net_int <- cv_mlpp(
    dat_net_int,
    engine = "xgboost",
    objective = "iterative_poisson",
    n_trees = 3L,
    folds = 3L,
    seed = 21L
  )
  expect_true(is.finite(cv_net_int$metrics$loglik_mean))
})
