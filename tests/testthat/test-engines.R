test_that(".norm_params standardizes parameters and cross-engine aliases", {
  xgb_res <- mlpp:::.norm_params(
    engine = "xgboost",
    n_trees = 50L,
    learning_rate = 0.03,
    max_depth = 4L,
    subsample = 0.8,
    colsample_bytree = 0.7,
    random_seed = 42L,
    verbose = FALSE,
    user_params = list(learning_rate = 0.09, gamma = 0.5)
  )
  expect_equal(xgb_res$n_trees, 50L)
  expect_equal(xgb_res$params$eta, 0.09)
  expect_null(xgb_res$params$learning_rate)
  expect_equal(xgb_res$params$gamma, 0.5)
  expect_equal(xgb_res$params$nthread, 1L)

  lgb_res <- mlpp:::.norm_params(
    engine = "lightgbm",
    n_trees = 75L,
    user_params = list(subsample = 0.8, colsample_bytree = 0.7, max_depth = 4L)
  )
  expect_equal(lgb_res$params$bagging_fraction, 0.8)
  expect_equal(lgb_res$params$bagging_freq, 1L)
  expect_equal(lgb_res$params$feature_fraction, 0.7)
  expect_equal(lgb_res$params$num_leaves, 16L)
  expect_equal(lgb_res$params$num_threads, 1L)
  expect_equal(lgb_res$params$min_sum_hessian_in_leaf, 1e-3)
  expect_null(lgb_res$params$subsample)

  cat_res <- mlpp:::.norm_params(
    engine = "catboost",
    n_trees = 100L,
    subsample = 0.8,
    user_params = list(max_depth = 4L, seed = 77L, colsample_bytree = 0.7)
  )
  expect_equal(cat_res$params$depth, 4L)
  expect_null(cat_res$params$max_depth)
  expect_equal(cat_res$params$random_seed, 77L)
  expect_null(cat_res$params$seed)
  expect_equal(cat_res$params$rsm, 0.7)
  expect_null(cat_res$params$colsample_bytree)
  expect_equal(cat_res$params$bootstrap_type, "Bernoulli")
  expect_equal(cat_res$params$one_hot_max_size, 0L)

  expect_error(mlpp:::.norm_params("xgboost", n_trees = -1L), "n_trees")
  expect_error(mlpp:::.norm_params("xgboost", learning_rate = -0.1), "learning_rate")
  expect_error(mlpp:::.norm_params("xgboost", max_depth = 0L), "max_depth")
  expect_error(mlpp:::.norm_params("xgboost", subsample = 1.5), "subsample")
  expect_error(mlpp:::.norm_params("xgboost", colsample_bytree = 0), "colsample_bytree")

  # XGBoost base_score override warning
  expect_warning(
    mlpp:::.norm_params("xgboost", user_params = list(base_score = 0.5)),
    "base_score"
  )

  # LightGBM unlimited max_depth (-1L) preserves num_leaves = 31L > 1
  p_lgb_unlim <- mlpp:::.norm_params("lightgbm", user_params = list(max_depth = -1L))$params
  expect_equal(p_lgb_unlim$num_leaves, 31L)

  # CatBoost bootstrap_type omits subsample for No/Bayesian and keeps it for MVS
  for (bt in c("No", "Bayesian")) {
    p_cb <- mlpp:::.norm_params("catboost", user_params = list(bootstrap_type = bt))$params
    expect_false("subsample" %in% names(p_cb))
  }
  p_cb_mvs <- mlpp:::.norm_params("catboost", subsample = 0.8, user_params = list(bootstrap_type = "MVS"))$params
  expect_equal(p_cb_mvs$subsample, 0.8)
})

test_that("XGBoost DMatrix preserves feature count and names", {
  skip_if_no_python("xgboost")

  d1 <- mlpp:::.xgb_dmatrix(X = data.frame(numeric = 1:5), y = c(0, 1, 0, 1, 0))
  expect_equal(d1$num_col(), 1L)
  expect_identical(reticulate::py_to_r(d1$feature_names), "numeric")

  d2 <- mlpp:::.xgb_dmatrix(X = data.frame(x1 = 1:5, x2 = 5:1), y = c(0, 1, 0, 1, 0))
  expect_equal(d2$num_col(), 2L)
  expect_identical(reticulate::py_to_r(d2$feature_names), c("x1", "x2"))
})

test_that("XGBoost, LightGBM, and CatBoost match R reference derivatives across all 6 objectives", {
  skip_if_no_python(c("xgboost", "lightgbm", "catboost"))

  data <- make_small_mlpp_data()
  data$statistical_weight <- c(1.0, 0.8, 1.2, 0.9, 1.1, 0.7, 1.3, 1.0)
  prediction <- seq(-0.6, 0.8, length.out = nrow(data$X))

  objectives <- c(
    "poisson",
    "weighted_poisson",
    "logistic",
    "weighted_logistic",
    "iterative_poisson",
    "iterative_logistic"
  )

  xgb <- reticulate::import("xgboost", delay_load = FALSE)
  dtrain_xgb <- xgb$DMatrix(data = as.matrix(data$X), label = as.numeric(data$y))

  lgb <- reticulate::import("lightgbm", delay_load = FALSE)
  dtrain_lgb <- lgb$Dataset(data = as.matrix(data$X), label = as.numeric(data$y))
  dtrain_lgb$construct()

  extract_cb <- function(py_obj, approx, targets, weights = NULL) {
    ders <- py_obj$calc_ders_range(
      reticulate::r_to_py(as.list(approx)),
      reticulate::r_to_py(as.list(as.numeric(targets))),
      if (is.null(weights)) NULL else reticulate::r_to_py(as.list(as.numeric(weights)))
    )
    list(
      gradient = -vapply(ders, function(pair) as.numeric(pair[[1]]), numeric(1)),
      hessian = -vapply(ders, function(pair) as.numeric(pair[[2]]), numeric(1))
    )
  }

  for (obj_name in objectives) {
    expected <- mlpp:::.ref_deriv(data = data, eta = prediction, objective = obj_name)

    py_xgb <- mlpp:::.make_obj(
      "xgboost", obj_name,
      v = data$quadrature_weight,
      delta = data$dummy_intensity,
      w = data$statistical_weight,
      A = data$interaction_integral
    )
    res_xgb <- py_xgb(reticulate::r_to_py(prediction), dtrain_xgb)
    expect_equal(as.numeric(reticulate::py_to_r(res_xgb[[1]])), expected$gradient, tolerance = 1e-12)
    expect_equal(as.numeric(reticulate::py_to_r(res_xgb[[2]])), expected$hessian, tolerance = 1e-12)

    py_lgb <- mlpp:::.make_obj(
      "lightgbm", obj_name,
      v = data$quadrature_weight,
      delta = data$dummy_intensity,
      w = data$statistical_weight,
      A = data$interaction_integral
    )
    res_lgb <- py_lgb(reticulate::r_to_py(prediction), dtrain_lgb)
    expect_equal(as.numeric(reticulate::py_to_r(res_lgb[[1]])), expected$gradient, tolerance = 1e-12)
    expect_equal(as.numeric(reticulate::py_to_r(res_lgb[[2]])), expected$hessian, tolerance = 1e-12)

    if (obj_name %in% c("iterative_poisson", "iterative_logistic")) {
      py_cb <- mlpp:::.make_obj(
        "catboost", obj_name,
        v = data$quadrature_weight,
        delta = data$dummy_intensity,
        w = data$statistical_weight,
        A = data$interaction_integral
      )
      got_cb <- extract_cb(py_cb, prediction, data$y)
      expect_equal(got_cb$gradient, expected$gradient, tolerance = 1e-12)
      expect_equal(got_cb$hessian, expected$hessian, tolerance = 1e-12)
    }
  }

  for (obj_name in c("poisson", "weighted_poisson", "logistic", "weighted_logistic")) {
    expected <- mlpp:::.ref_deriv(data = data, eta = prediction, objective = obj_name)
    py_cb_sl <- mlpp:::.make_obj("catboost", obj_name)
    approx_shifted <- if (grepl("poisson", obj_name)) {
      prediction + log(data$quadrature_weight)
    } else {
      prediction - log(data$dummy_intensity)
    }
    pool_w <- if (grepl("weighted", obj_name)) data$statistical_weight else NULL
    got_sl <- extract_cb(py_cb_sl, approx_shifted, data$y, weights = pool_w)
    expect_equal(got_sl$gradient, expected$gradient, tolerance = 1e-12)
    expect_equal(got_sl$hessian, expected$hessian, tolerance = 1e-12)
  }
})

test_that("fit_gbpp strips params$objective and predict enforces output_margin for xgboost", {
  skip_if_not_installed("spatstat.geom")
  skip_if_no_python("xgboost")

  set.seed(123)
  win <- spatstat.geom::owin(c(0, 10), c(0, 10))
  pts <- spatstat.geom::ppp(x = runif(200, 0, 10), y = runif(200, 0, 10), window = win)
  X <- data.frame(x1 = rnorm(200), f1 = factor(sample(c("a", "b", "c"), 200, replace = TRUE)))
  y <- c(rep(1L, 40L), rep(0L, 160L))
  w <- rep(100 / 160, 200)
  dat <- mlpp_data(X = X, y = y, locations = pts, quadrature_weight = w, window = win, type = "planar")

  fit_clean <- fit_gbpp(dat, engine = "xgboost", n_trees = 15L, learning_rate = 0.1, max_depth = 3L, random_seed = 42L)
  expect_warning(
    fit_guarded <- fit_gbpp(
      dat,
      engine = "xgboost",
      n_trees = 15L,
      learning_rate = 0.1,
      max_depth = 3L,
      random_seed = 42L,
      params = list(objective = "count:poisson")
    ),
    "Ignoring user-supplied `params\\$objective`"
  )

  pred_clean <- predict(fit_clean, newdata = X, type = "link")
  expect_equal(predict(fit_guarded, newdata = X, type = "link"), pred_clean, tolerance = 1e-10)
  expect_false(grepl("count:poisson", fit_guarded$save_config(), fixed = TRUE))

  fit_dirty <- fit_clean
  fit_dirty$set_param("objective", "count:poisson")
  expect_equal(predict(fit_dirty, newdata = X, type = "link"), pred_clean, tolerance = 1e-10)
})

test_that("LightGBM and CatBoost guard objectives, support small-n, unlimited depth, and bootstrap types", {
  skip_if_not_installed("spatstat.random")
  skip_if_no_python(c("lightgbm", "catboost"))

  # Small-n LightGBM works with default params (auto min_data_in_bin / min_data_in_leaf)
  small_dat <- make_small_mlpp_data()
  m_lgb_small <- fit_gbpp(small_dat, engine = "lightgbm", objective = "poisson", n_trees = 3L)
  expect_true(all(is.finite(predict(m_lgb_small, small_dat$X, type = "intensity"))))

  # User-supplied params$objective / params$loss_function warned and ignored
  expect_warning(
    fit_gbpp(small_dat, engine = "lightgbm", n_trees = 3L, params = list(objective = "regression")),
    "Ignoring user-supplied `params\\$objective`"
  )
  expect_warning(
    fit_gbpp(small_dat, engine = "catboost", n_trees = 3L, params = list(loss_function = "RMSE")),
    "Ignoring user-supplied `params\\$loss_function`"
  )

  # LightGBM unlimited max_depth (-1L) and CatBoost bootstrap types end-to-end
  set.seed(12)
  W <- spatstat.geom::square(1)
  pts <- spatstat.random::runifpoint(25, win = W)
  cov_x <- spatstat.geom::as.im(function(x, y) x, W = W)
  dat <- prepare_mlpp(pts, covariates = list(x = cov_x), nd = 16L)

  m_lgb_unlim <- fit_gbpp(dat, engine = "lightgbm", n_trees = 5L, params = list(max_depth = -1L))
  expect_true(all(is.finite(predict(m_lgb_unlim, dat$X, type = "intensity"))))

  for (bt in c("No", "Bayesian", "MVS")) {
    m_cb_bt <- fit_gbpp(dat, engine = "catboost", n_trees = 5L, params = list(bootstrap_type = bt))
    expect_true(all(is.finite(predict(m_cb_bt, dat$X, type = "intensity"))))
  }

  # CatBoost iterative_* rejects Ordered and emits exactly 1 warning on subsample / bootstrap_type override
  dat_iter <- dat
  dat_iter$interaction_integral <- rep(0.05, nrow(dat_iter$X))
  expect_error(
    fit_gbpp(dat_iter, engine = "catboost", objective = "iterative_poisson", n_trees = 3L, params = list(boosting_type = "Ordered")),
    "Ordered"
  )

  m_it1 <- NULL
  w1 <- testthat::capture_warnings({
    m_it1 <- fit_gbpp(dat_iter, engine = "catboost", objective = "iterative_poisson", n_trees = 3L, subsample = 0.8)
  })
  expect_length(w1, 1L)
  expect_equal(attr(m_it1, "params")$bootstrap_type, "No")
  expect_null(attr(m_it1, "params")$subsample)

  m_it2 <- NULL
  w2 <- testthat::capture_warnings({
    m_it2 <- fit_gbpp(
      dat_iter,
      engine = "catboost",
      objective = "iterative_poisson",
      n_trees = 3L,
      params = list(bootstrap_type = "Bayesian")
    )
  })
  expect_length(w2, 1L)
  expect_equal(attr(m_it2, "params")$bootstrap_type, "No")
  expect_null(attr(m_it2, "params")$subsample)
})

test_that("CatBoost iterative objectives match full-vector normalization across blocks and converge for N > 1000", {
  skip_if_not_installed("spatstat.random")
  skip_if_no_python("catboost")

  cb_mod <- mlpp:::.py_mod("catboost")
  v_vec <- rep(1.0, 1000L)
  d_vec <- rep(1.0, 1000L)
  A_vec <- rep(1.0, 1000L)
  eta_vec <- c(rep(0.0, 500L), rep(log(3.0), 500L))
  eta2_vec <- c(rep(0.2, 500L), rep(log(4.0), 500L))
  y_vec <- rep(0.0, 1000L)

  for (obj_nm in c("iterative_poisson", "iterative_logistic")) {
    o_full <- cb_mod$make_objective(obj_nm, v = v_vec, delta = d_vec, A = A_vec, init_eta = eta_vec)
    r_full <- o_full$calc_ders_range(eta_vec, y_vec, NULL)
    r2_full <- o_full$calc_ders_range(eta2_vec, y_vec, NULL)

    o_blk <- cb_mod$make_objective(obj_nm, v = v_vec, delta = d_vec, A = A_vec, init_eta = eta_vec)
    r_blk <- c(
      o_blk$calc_ders_range(eta_vec[1:500], y_vec[1:500], NULL),
      o_blk$calc_ders_range(eta_vec[501:1000], y_vec[501:1000], NULL)
    )
    r2_blk <- c(
      o_blk$calc_ders_range(eta2_vec[1:500], y_vec[1:500], NULL),
      o_blk$calc_ders_range(eta2_vec[501:1000], y_vec[501:1000], NULL)
    )

    g_full <- vapply(r_full, `[[`, numeric(1), 1L)
    g_blk <- vapply(r_blk, `[[`, numeric(1), 1L)
    expect_equal(g_blk, g_full, tolerance = 1e-12, info = obj_nm)

    g2_full <- vapply(r2_full, `[[`, numeric(1), 1L)
    g2_blk <- vapply(r2_blk, `[[`, numeric(1), 1L)
    ratios <- g2_blk / g2_full
    expect_lt(max(ratios) - min(ratios), 1e-12, label = paste0(obj_nm, "_sweep2_spread"))
  }

  # End-to-end CatBoost iterative fits on N > 1000 rows (multi-block)
  set.seed(2027)
  W <- spatstat.geom::square(1)
  cov_x <- spatstat.geom::as.im(function(x, y) x, W = W)
  pp_big <- spatstat.random::rpoispp(function(x, y) 250 * exp(2.0 * (x - 0.5)), win = W)

  dat_big <- prepare_mlpp(pp_big, covariates = list(x = cov_x), nd = 32L, objective = "poisson")
  dat_big$interaction_integral <- rep(0.02, nrow(dat_big$X))
  expect_gt(nrow(dat_big$X), 1000L)
  m_cb_ip <- fit_gbpp(dat_big, engine = "catboost", objective = "iterative_poisson", n_trees = 6L, learning_rate = 0.1, max_depth = 3L)
  p_cb_ip <- predict(m_cb_ip, dat_big$X, type = "link")
  expect_true(all(is.finite(p_cb_ip)))
  expect_gt(stats::cor(p_cb_ip, dat_big$X$x), 0.5)

  dat_big_log <- prepare_mlpp(pp_big, covariates = list(x = cov_x), nd = 32L, objective = "logistic")
  dat_big_log$interaction_integral <- rep(0.02, nrow(dat_big_log$X))
  m_cb_il <- fit_gbpp(dat_big_log, engine = "catboost", objective = "iterative_logistic", n_trees = 6L, learning_rate = 0.1, max_depth = 3L)
  p_cb_il <- predict(m_cb_il, dat_big_log$X, type = "link")
  expect_true(all(is.finite(p_cb_il)))
  expect_gt(stats::cor(p_cb_il, dat_big_log$X$x), 0.5)
})

test_that("CatBoost iterative objectives with categorical features avoid CTR row-order leakage and preserve RNG", {
  skip_if_not_installed("spatstat.random")
  skip_if_no_python("catboost")

  set.seed(101)
  W <- spatstat.geom::owin(c(0, 1000), c(0, 500))
  cov_z1 <- spatstat.geom::as.im(function(x, y) (x - 500) / 300, W = W)
  cov_c1 <- cut(
    spatstat.geom::as.im(function(x, y) x, W = W),
    breaks = c(-1, 333, 667, 1001),
    labels = c("A", "B", "C")
  )
  pp <- spatstat.random::rpoispp(
    function(x, y) (1000 / 500000) * exp(0.6 * (x - 500) / 300),
    win = W
  )
  n_ev <- spatstat.geom::npoints(pp)

  for (obj_nm in c("iterative_poisson", "iterative_logistic")) {
    dat <- prepare_mlpp(pp, covariates = list(z1 = cov_z1, c1 = cov_c1), nd = 25L, objective = obj_nm)
    dat$interaction_integral <- rep(0.0, length(dat$y))
    # Confirm fixture is event-first (worst case for has_time = TRUE CTR leakage)
    expect_equal(dat$y[seq_len(n_ev)], rep(1L, n_ev))

    set.seed(777)
    seed_before <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    m <- fit_gbpp(
      dat,
      engine = "catboost",
      objective = obj_nm,
      n_trees = 25L,
      learning_rate = 0.05,
      max_depth = 3L,
      random_seed = 42L
    )
    expect_identical(get(".Random.seed", envir = .GlobalEnv, inherits = FALSE), seed_before)

    p_link <- predict(m, dat$X, type = "link")
    p_int <- predict(m, dat$X, type = "intensity")
    expect_gt(stats::cor(p_link, dat$X$z1), 0.7, label = obj_nm)
    if (obj_nm == "iterative_poisson") {
      rel_cal <- abs(sum(dat$quadrature_weight * p_int) - n_ev) / n_ev
      expect_lt(rel_cal, 0.15, label = obj_nm)
    } else {
      d_bt <- prepare_mlpp(pp, covariates = list(z1 = cov_z1, c1 = cov_c1), nd = 25L, objective = "poisson")
      p_bt <- predict(m, d_bt$X, type = "intensity")
      rel_cal <- abs(sum(d_bt$quadrature_weight * p_bt) - n_ev) / n_ev
      expect_lt(rel_cal, 0.15, label = obj_nm)
    }
  }
})
