test_that("fit_gbpp fits across all engines with unified API", {
  skip_if_no_python(c("xgboost", "lightgbm", "catboost"))

  data <- make_small_mlpp_data()

  m_xgb <- fit_gbpp(
    data = data,
    engine = "xgboost",
    objective = "poisson",
    params = list(max_depth = 2L, learning_rate = 0.1),
    n_trees = 5L
  )
  expect_s3_class(m_xgb, "mlpp_model")
  expect_s3_class(m_xgb, "gbpp_model")
  expect_s3_class(m_xgb, "gbpp_xgboost")
  expect_equal(attr(m_xgb, "engine"), "xgboost")
  expect_equal(attr(m_xgb, "objective"), "poisson")

  m_lgb <- fit_gbpp(
    data = data,
    engine = "lightgbm",
    objective = "poisson",
    params = list(max_depth = 2L, learning_rate = 0.1),
    n_trees = 5L
  )
  expect_s3_class(m_lgb, "mlpp_model")
  expect_s3_class(m_lgb, "gbpp_lightgbm")
  expect_equal(attr(m_lgb, "engine"), "lightgbm")

  m_cat <- fit_gbpp(
    data = data,
    engine = "catboost",
    objective = "poisson",
    params = list(depth = 2L, learning_rate = 0.1),
    n_trees = 5L
  )
  expect_s3_class(m_cat, "mlpp_model")
  expect_s3_class(m_cat, "gbpp_catboost")
  expect_equal(attr(m_cat, "engine"), "catboost")
})

test_that("fit_gbpp fits and predicts all 6 objectives across engines", {
  skip_if_no_python(c("xgboost", "lightgbm", "catboost"))

  data <- make_small_mlpp_data()
  objectives <- c(
    "poisson",
    "weighted_poisson",
    "logistic",
    "weighted_logistic",
    "iterative_poisson",
    "iterative_logistic"
  )

  for (eng in c("xgboost", "lightgbm", "catboost")) {
    extra_params <- if (eng == "lightgbm") {
      list(min_data_in_leaf = 1L, feature_pre_filter = FALSE)
    } else if (eng == "catboost") {
      list(depth = 2L)
    } else {
      list(max_depth = 2L, eta = 0.1)
    }

    for (obj_name in objectives) {
      fit <- fit_gbpp(
        data = data,
        engine = eng,
        objective = obj_name,
        params = extra_params,
        n_trees = 5L
      )
      p_link <- predict(fit, newdata = data$X, type = "link")
      p_int <- predict(fit, newdata = data$X, type = "intensity")
      expect_length(p_link, nrow(data$X))
      expect_true(all(is.finite(p_link)))
      expect_equal(p_int, exp(p_link), tolerance = 1e-6)
    }
  }
})

test_that("CatBoost defaults to one_hot_max_size = 0 and supports Ordered boosting", {
  skip_if_no_python("catboost")

  set.seed(11)
  n <- 40L
  dat <- mlpp_data(
    X = data.frame(
      x1 = stats::rnorm(n),
      road_bin = factor(sample(c("Arteri", "Lokal"), n, replace = TRUE), levels = c("Arteri", "Lokal"))
    ),
    y = as.numeric(stats::runif(n) < 0.3),
    locations = data.frame(x = stats::runif(n), y = stats::runif(n)),
    quadrature_weight = stats::runif(n, 0.5, 1.5),
    type = "planar"
  )

  fit_default <- fit_gbpp(dat, engine = "catboost", objective = "poisson", n_trees = 10L, max_depth = 3L, verbose = FALSE)
  expect_equal(as.integer(fit_default$get_param("one_hot_max_size")), 0L)

  fit_ordered <- fit_gbpp(
    dat,
    engine = "catboost",
    objective = "poisson",
    n_trees = 10L,
    max_depth = 3L,
    params = list(boosting_type = "Ordered"),
    verbose = FALSE
  )
  expect_equal(as.character(fit_ordered$get_param("boosting_type")), "Ordered")
  expect_true(all(is.finite(predict(fit_ordered, dat$X, type = "link"))))
})

test_that("predict.mlpp_model respects type contract: link, intensity, raw, im, linim", {
  skip_if_not_installed("spatstat.data")
  skip_if_no_python("xgboost")

  data <- make_small_mlpp_data()
  m_xgb <- fit_gbpp(data = data, engine = "xgboost", objective = "poisson", n_trees = 5L)

  p_intensity <- predict(m_xgb, newdata = data$X, type = "intensity")
  p_link <- predict(m_xgb, newdata = data$X, type = "link")
  p_raw <- predict(m_xgb, newdata = data$X, type = "raw")

  expect_equal(p_intensity, exp(p_link), tolerance = 1e-6)
  expect_equal(p_link, p_raw + attr(m_xgb, "baseline"), tolerance = 1e-6)

  # Spatial im and linim
  dat_sp <- mlpp_data(
    X = data.frame(x = c(0.5, 1.5, 2.5), y = c(0.5, 1.5, 2.5), v1 = c(1, 3, 5)),
    y = c(1, 0, 0),
    locations = data.frame(x = c(0.5, 1.5, 2.5), y = c(0.5, 1.5, 2.5)),
    quadrature_weight = c(1, 1, 1)
  )
  m_sp <- fit_gbpp(dat_sp, engine = "xgboost", objective = "poisson", max_depth = 2L, n_trees = 3L)

  win <- spatstat.geom::owin(c(0, 3), c(0, 3))
  cov_im <- spatstat.geom::as.im(function(x, y) x + y, W = win, eps = 1)
  expect_error(predict(m_sp, newdata = win, type = "im"), "Missing required covariates")
  pred_im <- predict(m_sp, newdata = list(v1 = cov_im), type = "im")
  expect_s3_class(pred_im, "im")
  expect_equal(pred_im$dim, c(3, 3))

  L <- spatstat.data::simplenet
  cov_lin <- spatstat.linnet::as.linim(spatstat.linnet::linfun(function(x, y, seg, tp) x + y, L))
  expect_error(predict(m_sp, newdata = L, type = "linim"), "Missing required covariates")
  pred_lin <- predict(m_sp, newdata = list(v1 = cov_lin), type = "linim")
  expect_s3_class(pred_lin, "linim")
})

test_that("network pipelines work end-to-end across Poisson, Logistic, and Iterative objectives", {
  skip_if_not_installed("spatstat.data")
  skip_if_not_installed("spatstat.linnet")
  skip_if_no_python("xgboost")

  set.seed(123)
  fixture <- make_network_integration_fixture(n = 30L)
  base_data <- prepare_mlpp(x = fixture$point_pattern, covariates = fixture$covariates, nd = 20L)

  data_fixed <- base_data
  data_fixed$interaction_integral <- rep(0.01, length(data_fixed$y))

  data_est <- attach_interaction(data = base_data, rmax = 0.005, nr = 32L)
  expect_length(data_est$interaction_integral, nrow(data_est$X))
  expect_true(all(is.finite(data_est$interaction_integral)))

  cases <- list(
    list(obj = "poisson", dat = base_data),
    list(obj = "logistic", dat = base_data),
    list(obj = "iterative_poisson", dat = data_fixed),
    list(obj = "iterative_logistic", dat = data_fixed),
    list(obj = "iterative_poisson", dat = data_est),
    list(obj = "iterative_logistic", dat = data_est)
  )

  for (case in cases) {
    model <- fit_gbpp(
      data = case$dat,
      engine = "xgboost",
      objective = case$obj,
      params = list(eta = 0.1, max_depth = 2L),
      n_trees = 5L
    )
    preds <- predict(model, newdata = case$dat$X, type = "intensity")
    expect_true(all(is.finite(preds)) && all(preds > 0), info = case$obj)
  }
})

test_that("fit_gbpp rejects invalid inputs and print.mlpp_model handles scalar and vector baselines", {
  data <- make_small_mlpp_data()
  expect_error(fit_gbpp(data = data, engine = "invalid_engine"))
  expect_error(fit_gbpp(data = list(not = "data"), engine = "xgboost"), "mlpp_data")

  skip_if_no_python("xgboost")
  fit_scalar <- fit_gbpp(data, engine = "xgboost", objective = "poisson", n_trees = 3L)
  out_s <- utils::capture.output(ret_s <- print(fit_scalar))
  expect_identical(ret_s, fit_scalar)
  expect_true(any(grepl("Baseline \\(eta0\\)", out_s)))

  fit_vec <- fit_gbpp(
    data,
    engine = "xgboost",
    objective = "poisson",
    n_trees = 3L,
    baseline = seq(-1.0, 0.0, length.out = nrow(data$X))
  )
  out_v <- utils::capture.output(print(fit_vec))
  expect_true(any(grepl("vector", out_v)))
})

test_that(".init_baseline matches exact formulas and solves non-uniform logistic uniroot", {
  w <- c(1.0, 0.5, 2.0, 1.5, 0.8, 1.2, 0.7, 1.3)
  y <- c(1, 1, 0, 0, 1, 0, 0, 0)
  v <- c(0.1, 0.2, 0.3, 0.4, 0.15, 0.25, 0.35, 0.25)
  dat_wp <- mlpp_data(
    X = data.frame(x1 = seq_along(y)),
    y = y,
    locations = data.frame(x = seq_along(y), y = seq_along(y)),
    quadrature_weight = v,
    dummy_intensity = rep(20.0, length(y)),
    statistical_weight = w,
    type = "planar"
  )

  bl_wp <- mlpp:::.init_baseline(dat_wp, "weighted_poisson")
  expect_equal(bl_wp$attr_val, log(sum(w * y) / sum(w * v)), tolerance = 1e-12)

  bl_wl <- mlpp:::.init_baseline(dat_wp, "weighted_logistic")
  expect_equal(bl_wl$attr_val, log(20.0 * sum(w * y) / sum(w * (1 - y))), tolerance = 1e-12)

  delta_nu <- seq(10, 80, length.out = length(y))
  dat_nu <- dat_wp
  dat_nu$dummy_intensity <- delta_nu
  bl_nu <- mlpp:::.init_baseline(dat_nu, "logistic")
  score_nu <- sum(stats::plogis(bl_nu$attr_val - log(delta_nu)) - y)
  expect_lt(abs(score_nu), 1e-8)
})

test_that("constant-only covariates fit exact intercept-only models across objectives and serialize", {
  n <- 8L
  w <- c(0.5, 1.5, 0.8, 1.2, 1.0, 0.6, 1.4, 1.0)
  y <- c(1, 0, 1, 0, 1, 0, 0, 0)
  v <- rep(0.25, n)
  delta <- rep(4.0, n)
  dat_c <- mlpp_data(
    X = data.frame(const = rep(1.0, n)),
    y = y,
    locations = data.frame(x = seq_len(n), y = seq_len(n)),
    quadrature_weight = v,
    dummy_intensity = delta,
    statistical_weight = w,
    interaction_integral = rep(0.2, n),
    type = "planar"
  )

  expected_eta <- list(
    poisson = log(sum(y) / sum(v)),
    weighted_poisson = log(sum(w * y) / sum(w * v)),
    logistic = log(4.0 * sum(y) / sum(1 - y)),
    weighted_logistic = log(4.0 * sum(w * y) / sum(w * (1 - y))),
    iterative_poisson = log(sum(y) / sum(v))
  )

  for (obj_nm in names(expected_eta)) {
    m <- fit_gbpp(dat_c, engine = "xgboost", objective = obj_nm, n_trees = 5L)
    expect_equal(attr(m, "n_trees"), 0L, info = obj_nm)
    expect_true(isTRUE(attr(m, "intercept_only")), info = obj_nm)
    p_link <- predict(m, dat_c$X, type = "link")
    expect_equal(p_link, rep(expected_eta[[obj_nm]], n), tolerance = 1e-8, info = obj_nm)

    ex <- explain_mlpp(m, dat_c, subset = "all")
    expect_equal(rowSums(ex$shap) + ex$bias, p_link, tolerance = 1e-8, info = obj_nm)
  }

  # intercept_only input guard and save_mlpp/load_mlpp round-trip
  m_ic <- fit_gbpp(dat_c, engine = "xgboost", objective = "poisson", n_trees = 5L)
  expect_error(predict(m_ic, data.frame(const = c(1.0, NA_real_)), type = "link"), "finite")
  tmp <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp), add = TRUE)
  save_mlpp(m_ic, tmp)
  m_ic2 <- load_mlpp(tmp)
  expect_equal(predict(m_ic2, dat_c$X, type = "link"), predict(m_ic, dat_c$X, type = "link"))
})

test_that("predict guards missing/non-finite inputs, unnamed matrices, clamping, numeric-factor matrices, and spatial baselines", {
  skip_if_not_installed("spatstat.data")
  skip_if_no_python(c("xgboost", "lightgbm", "catboost"))

  # NA/Inf rejection across all 3 engines in fit_gbpp and predict
  base_df <- data.frame(
    num = c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
    cat = factor(c("A", "B", "A", "B", "A", "B", "A", "B"), levels = c("A", "B"))
  )
  mk_dat <- function(X) {
    mlpp_data(
      X = X,
      y = c(1, 0, 1, 0, 1, 0, 0, 0),
      locations = data.frame(x = seq_len(8), y = seq_len(8)),
      quadrature_weight = rep(0.25, 8),
      type = "planar"
    )
  }
  df_bad_num <- base_df; df_bad_num$num[1] <- Inf
  df_bad_cat <- base_df; df_bad_cat$cat[1] <- NA
  dat_ok <- mk_dat(base_df)

  for (eng in c("xgboost", "lightgbm", "catboost")) {
    expect_error(fit_gbpp(mk_dat(df_bad_num), engine = eng, n_trees = 2L), "finite", info = eng)
    expect_error(fit_gbpp(mk_dat(df_bad_cat), engine = eng, n_trees = 2L), "missing|finite", info = eng)

    m <- fit_gbpp(dat_ok, engine = eng, n_trees = 3L)
    expect_error(predict(m, df_bad_num, type = "link"), "finite", info = eng)
    expect_error(predict(m, df_bad_cat, type = "link"), "missing|finite", info = eng)
  }

  # Unnamed matrix works with matching column count and errors on mismatch
  X_mat <- matrix(seq(0.1, 1.0, length.out = 10), ncol = 1, dimnames = list(NULL, "x"))
  dat_mat <- mlpp_data(
    X = X_mat,
    y = c(1, 0, 1, 0, 1, 0, 0, 0, 0, 0),
    locations = matrix(seq_len(20) / 20, ncol = 2),
    quadrature_weight = rep(0.1, 10),
    type = "planar"
  )
  m_cb_mat <- fit_gbpp(dat_mat, engine = "catboost", n_trees = 4L)
  expect_length(predict(m_cb_mat, X_mat, type = "link"), 10L)
  expect_equal(predict(m_cb_mat, unname(X_mat), type = "link"), predict(m_cb_mat, X_mat, type = "link"))
  expect_error(predict(m_cb_mat, matrix(1:20, ncol = 2), type = "link"), "column\\(s\\), expected 1")

  # Intensity clamping at exp(-50) and exp(50); link remains unclamped
  m_hi <- fit_gbpp(dat_mat, engine = "xgboost", n_trees = 2L, baseline = 100.0)
  m_lo <- fit_gbpp(dat_mat, engine = "xgboost", n_trees = 2L, baseline = -100.0)
  expect_true(all(predict(m_hi, X_mat, type = "link") > 90))
  expect_equal(predict(m_hi, X_mat, type = "intensity"), rep(exp(50), nrow(X_mat)), tolerance = 1e-10)
  expect_true(all(predict(m_lo, X_mat, type = "link") < -90))
  expect_equal(predict(m_lo, X_mat, type = "intensity"), rep(exp(-50), nrow(X_mat)), tolerance = 1e-10)

  # Numeric matrix matches data.frame for numeric-looking factor levels across all 3 engines
  df_fac <- data.frame(
    f = factor(c("1", "2", "1", "2", "1", "2", "1", "2", "1", "2"), levels = c("1", "2")),
    z = seq(0.1, 1.0, length.out = 10)
  )
  dat_fac <- mlpp_data(
    X = df_fac,
    y = c(1, 0, 1, 0, 1, 0, 0, 0, 0, 0),
    locations = data.frame(x = 1:10, y = 1:10),
    quadrature_weight = rep(0.1, 10),
    type = "planar"
  )
  df_new <- data.frame(f = factor(c("1", "2"), levels = c("1", "2")), z = c(0.2, 0.8))
  mat_new <- matrix(c(1, 2, 0.2, 0.8), nrow = 2, dimnames = list(NULL, c("f", "z")))
  mat_unseen <- matrix(c(3, 0.5), nrow = 1, dimnames = list(NULL, c("f", "z")))
  for (eng in c("xgboost", "lightgbm", "catboost")) {
    m_fac <- fit_gbpp(dat_fac, engine = eng, n_trees = 5L)
    expect_equal(predict(m_fac, mat_new, type = "link"), predict(m_fac, df_new, type = "link"), tolerance = 1e-10, info = eng)
    expect_error(predict(m_fac, mat_unseen, type = "link"), "unseen categorical level", info = eng)
  }

  # Spatial im baseline: grid-length vector accepted, wrong-length rejected
  W <- spatstat.geom::owin(c(0, 3), c(0, 3))
  cov_im <- spatstat.geom::as.im(function(x, y) x + y, W = W, dimyx = c(3, 3))
  im_bl <- seq(-0.5, 0.5, length.out = 9L)
  m_sp <- fit_gbpp(dat_mat, engine = "xgboost", n_trees = 3L)
  pred_im_bl <- predict(m_sp, newdata = list(x = cov_im), type = "im", dimyx = c(3, 3), scale = "link", baseline = im_bl)
  raw_im <- predict(m_sp, newdata = list(x = cov_im), type = "im", dimyx = c(3, 3), scale = "link", baseline = 0.0)
  expect_equal(as.vector(pred_im_bl$v), as.vector(raw_im$v) + im_bl, tolerance = 1e-10)
  expect_error(
    predict(m_sp, newdata = list(x = cov_im), type = "im", dimyx = c(3, 3), baseline = rep(0, 4)),
    "length"
  )

  # Spatial linim baseline: scalar accepted, vector rejected
  data(simplenet, package = "spatstat.data")
  set.seed(11)
  lpts <- spatstat.linnet::runiflpp(15, L = simplenet)
  lcov <- list(x = spatstat.linnet::linfun(function(x, y, seg, tp) x, L = simplenet))
  ldat <- prepare_mlpp(lpts, covariates = lcov, nd = 20L)
  lfit <- fit_gbpp(ldat, engine = "xgboost", n_trees = 4L)
  expect_s3_class(predict(lfit, newdata = lcov, type = "linim", baseline = 0.2), "linim")
  expect_error(predict(lfit, newdata = lcov, type = "linim", baseline = rep(0, 10)), "scalar")
})
