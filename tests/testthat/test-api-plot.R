test_that("plot.mlpp_model works for planar im and un-truncated link scale", {
  skip_if_no_python("xgboost")

  data <- mlpp_data(
    X = data.frame(x = c(0.5, 1.5, 2.5), y = c(0.5, 1.5, 2.5), v1 = c(1, 3, 5)),
    y = c(1, 0, 0),
    locations = data.frame(x = c(0.5, 1.5, 2.5), y = c(0.5, 1.5, 2.5)),
    quadrature_weight = c(1, 1, 1)
  )

  model <- fit_gbpp(
    data,
    engine = "xgboost",
    objective = "poisson",
    params = list(eta = 0.1, max_depth = 2L),
    n_trees = 2L
  )

  win <- spatstat.geom::owin(c(0, 3), c(0, 3))
  cov1 <- spatstat.geom::as.im(function(x, y) x + y, W = win, eps = 1)
  pts <- spatstat.geom::ppp(x = 1, y = 1, window = win)

  with_null_pdf({
    p_int <- plot(model, newdata = list(v1 = cov1), type = "intensity")
    expect_s3_class(p_int, "im")

    p_lnk <- plot(model, newdata = list(v1 = cov1), type = "link", overlay_points = TRUE, pts = pts)
    expect_s3_class(p_lnk, "im")
    expect_equal(p_lnk$v, log(p_int$v), tolerance = 1e-6)
    expect_error(plot(model), "must be supplied")

    # Large negative baseline (-60) should NOT be clamped when type = "link"
    model_extreme <- fit_gbpp(
      data,
      engine = "xgboost",
      objective = "poisson",
      params = list(eta = 0.1, max_depth = 2L),
      n_trees = 2L,
      baseline = -60.0
    )
    p_ext <- plot(model_extreme, newdata = list(v1 = cov1), type = "link")
    expect_true(all(p_ext$v[!is.na(p_ext$v)] < -55))

    # Vector-baseline model with scalar baseline override matches predict(..., baseline = 0.0)
    m_bv <- fit_gbpp(
      data,
      engine = "xgboost",
      objective = "poisson",
      params = list(eta = 0.1, max_depth = 2L),
      n_trees = 2L,
      baseline = c(-0.5, 0.0, 0.5)
    )
    p_bv <- plot(m_bv, newdata = list(v1 = cov1), type = "link", baseline = 0.0)
    exp_bv <- predict(m_bv, newdata = list(v1 = cov1), type = "im", scale = "link", baseline = 0.0)
    expect_equal(p_bv$v, exp_bv$v, tolerance = 1e-10)
  })
})

test_that("plot.mlpp_model renders network linim surfaces, baseline overrides, and overlays lpp events", {
  skip_if_not_installed("spatstat.data")
  skip_if_no_python("xgboost")

  set.seed(123)
  data(simplenet, package = "spatstat.data")
  pts <- spatstat.linnet::runiflpp(12, L = simplenet)
  lcov <- list(cx = spatstat.linnet::linfun(function(x, y, seg, tp) x + y, L = simplenet))
  dat <- prepare_mlpp(pts, covariates = lcov, nd = 10L)
  fit <- fit_gbpp(dat, engine = "xgboost", objective = "poisson", n_trees = 4L, verbose = FALSE)

  lb_vec <- seq(-0.5, 0.5, length.out = nrow(dat$X))
  fit_bv <- fit_gbpp(dat, engine = "xgboost", objective = "poisson", n_trees = 4L, baseline = lb_vec)

  with_null_pdf({
    p_net <- plot(fit, newdata = lcov, type = "intensity", overlay_points = TRUE, pts = pts)
    expect_s3_class(p_net, "linim")
    expect_warning(plot(fit, newdata = lcov, type = "link", overlay_points = TRUE), "must be provided")

    p_net_bv <- plot(fit_bv, newdata = lcov, type = "link", baseline = 0.0)
    exp_net_bv <- predict(fit_bv, newdata = lcov, type = "linim", scale = "link", baseline = 0.0)
    expect_s3_class(p_net_bv, "linim")
    expect_equal(p_net_bv$v, exp_net_bv$v, tolerance = 1e-10)
  })
})

test_that("plot.mlpp_cv renders planar/network, matrix, and empty-fold objects cleanly", {
  skip_if_not_installed("spatstat.data")
  win <- spatstat.geom::square(1)
  cv_with_win <- structure(
    list(
      metrics = list(loglik_mean = -1.0, loglik_sd = 0.1, deviance_mean = 2.0, deviance_sd = 0.2),
      folds = list(
        list(y = c(1, 0), locations = data.frame(x = c(0.2, 0.5), y = c(0.3, 0.5)), window = win),
        list(y = c(1, 0), locations = data.frame(x = c(0.8, 0.5), y = c(0.7, 0.5)), window = win)
      ),
      type = "planar"
    ),
    class = "mlpp_cv"
  )
  cv_no_win <- cv_with_win
  cv_no_win$folds[[1]]$window <- NULL
  cv_no_win$folds[[2]]$window <- NULL

  # Unnamed matrix and mixed empty fold without window
  cv_unnamed <- structure(
    list(
      metrics = list(loglik_mean = 0, loglik_sd = 0, deviance_mean = 0, deviance_sd = 0),
      folds = list(
        list(y = c(0, 0), locations = matrix(c(0.2, 0.4, 0.3, 0.5), ncol = 2), window = NULL),
        list(y = c(1, 0), locations = matrix(c(0.6, 0.8, 0.7, 0.9), ncol = 2), window = NULL)
      ),
      type = "planar"
    ),
    class = "mlpp_cv"
  )

  # Empty-string matrix colnames and all-empty folds without window
  loc_empty1 <- matrix(c(0.1, 0.3, 0.2, 0.4), ncol = 2, dimnames = list(NULL, c("", "")))
  loc_empty2 <- matrix(c(0.5, 0.7, 0.6, 0.8), ncol = 2, dimnames = list(NULL, c("", "")))
  cv_all_empty <- structure(
    list(
      metrics = list(loglik_mean = 0, loglik_sd = 0, deviance_mean = 0, deviance_sd = 0),
      folds = list(
        list(y = c(0, 0), locations = loc_empty1, window = NULL),
        list(y = c(0, 0), locations = loc_empty2, window = NULL)
      ),
      type = "planar"
    ),
    class = "mlpp_cv"
  )

  # Network (linnet) CV object
  data(simplenet, package = "spatstat.data")
  set.seed(15)
  lp1 <- spatstat.linnet::runiflpp(4, L = simplenet)
  lp2 <- spatstat.linnet::runiflpp(4, L = simplenet)
  cv_net <- structure(
    list(
      metrics = list(loglik_mean = 0, loglik_sd = 0, deviance_mean = 0, deviance_sd = 0),
      folds = list(
        list(y = c(1, 1, 0, 0), locations = lp1, window = simplenet),
        list(y = c(1, 0, 0, 0), locations = lp2, window = simplenet)
      ),
      type = "network"
    ),
    class = "mlpp_cv"
  )

  with_null_pdf({
    expect_invisible(plot(cv_with_win, separate = TRUE))
    expect_invisible(plot(cv_with_win, separate = FALSE))
    expect_invisible(plot(cv_no_win, separate = FALSE))
    expect_invisible(plot(cv_unnamed, separate = TRUE))
    expect_invisible(plot(cv_unnamed, separate = FALSE))
    expect_invisible(plot(cv_all_empty, separate = TRUE))
    expect_invisible(plot(cv_all_empty, separate = FALSE))
    expect_invisible(plot(cv_net, separate = TRUE))
    expect_invisible(plot(cv_net, separate = FALSE))
  })
})
