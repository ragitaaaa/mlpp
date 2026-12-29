# Helper fixtures and shared utilities for mlpp testthat suite

make_small_mlpp_data <- function() {
  X <- matrix(
    c(
      0.0, 0.0,
      0.0, 1.0,
      1.0, 0.0,
      1.0, 1.0,
      0.5, 0.5,
      0.2, 0.8,
      0.8, 0.2,
      0.3, 0.7
    ),
    ncol = 2,
    byrow = TRUE
  )
  colnames(X) <- c("feat1", "feat2")
  n <- nrow(X)

  mlpp_data(
    X = X,
    y = c(1, 0, 1, 0, 1, 0, 0, 1),
    locations = X,
    quadrature_weight = rep(1.0 / n, n),
    dummy_intensity = rep(2.0, n),
    statistical_weight = rep(1.0, n),
    interaction_integral = rep(0.01, n),
    window = NULL,
    type = "planar"
  )
}

make_network_integration_fixture <- function(n = 8L, seed = 42L) {
  if (!is.null(seed)) {
    set.seed(seed)
  }
  simplenet <- spatstat.data::simplenet

  point_pattern <- spatstat.linnet::runiflpp(
    n = n,
    L = simplenet
  )

  network <- spatstat.linnet::as.linnet(point_pattern)

  covariate_1 <- spatstat.linnet::as.linim(
    function(x, y) x + y,
    L = network,
    delta = 0.1
  )

  covariate_2 <- spatstat.linnet::as.linim(
    function(x, y) x^2 + y^2,
    L = network,
    delta = 0.1
  )

  list(
    point_pattern = point_pattern,
    covariates = list(
      x_sum = covariate_1,
      x2_y2 = covariate_2
    )
  )
}

with_null_pdf <- function(expr) {
  grDevices::pdf(file = NULL)
  on.exit(
    if (grDevices::dev.cur() > 1L) grDevices::dev.off(),
    add = TRUE
  )
  force(expr)
}

mlpp_subprocess_load_lines <- function() {
  pkg_root <- normalizePath(testthat::test_path("../.."), winslash = "/")
  desc_path <- file.path(pkg_root, "DESCRIPTION")
  has_source_r <- dir.exists(file.path(pkg_root, "R")) &&
    length(list.files(file.path(pkg_root, "R"), pattern = "\\.[Rr]$")) > 0L
  is_built <- file.exists(desc_path) &&
    !is.na(read.dcf(desc_path, fields = "Built")[1L, 1L]) &&
    nzchar(read.dcf(desc_path, fields = "Built")[1L, 1L])
  if (has_source_r && !is_built) {
    sprintf('pkgload::load_all("%s", quiet = TRUE)', pkg_root)
  } else {
    libs <- normalizePath(.libPaths(), winslash = "/", mustWork = FALSE)
    c(
      sprintf('.libPaths(c("%s", .libPaths()))', paste(libs, collapse = '", "')),
      "library(mlpp)"
    )
  }
}

run_mlpp_rscript <- function(lines, unset_py_env = FALSE) {
  rscript_exe <- file.path(
    R.home("bin"),
    if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript"
  )
  testthat::skip_if_not(file.exists(rscript_exe), "Rscript binary not found.")

  prefix <- if (isTRUE(unset_py_env)) {
    'Sys.unsetenv(c("MLPP_PYTHON", "GBPP_PYTHON", "RETICULATE_PYTHON"))'
  } else {
    character(0)
  }
  f_scr <- tempfile(fileext = ".R")
  on.exit(unlink(f_scr), add = TRUE)
  writeLines(c(prefix, mlpp_subprocess_load_lines(), lines), f_scr)

  out <- system2(rscript_exe, args = shQuote(f_scr), stdout = TRUE, stderr = TRUE)
  status <- attr(out, "status")
  list(
    output = out,
    status = if (is.null(status)) 0L else as.integer(status)
  )
}

skip_if_no_python <- function(modules = character()) {
  testthat::skip_on_cran()
  tryCatch(mlpp:::.init_python(), error = function(e) NULL)
  testthat::skip_if_not(
    reticulate::py_available(initialize = TRUE),
    "Python is not available."
  )
  for (mod in modules) {
    testthat::skip_if_not(
      reticulate::py_module_available(mod),
      paste0("Python module '", mod, "' is not available.")
    )
  }
  invisible(TRUE)
}
