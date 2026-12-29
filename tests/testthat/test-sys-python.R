test_that("package metadata is valid", {
  ver <- utils::packageVersion("mlpp")
  expect_true(is.package_version(ver))
})

test_that("mlpp Python backend path resolves cleanly", {
  py_dir <- mlpp:::.py_path()
  expect_type(py_dir, "character")
  expect_true(dir.exists(py_dir))
  expect_true(file.exists(file.path(py_dir, "gbpp_xgboost.py")))
  expect_true(file.exists(file.path(py_dir, "gbpp_lightgbm.py")))
  expect_true(file.exists(file.path(py_dir, "gbpp_catboost.py")))
})

test_that("mlpp Python environment configures and reports all boosting packages", {
  skip_if_no_python(c("xgboost", "lightgbm", "catboost"))

  expect_no_error(mlpp:::.init_python())
  expect_no_error(reticulate::py_config())
  expect_true(reticulate::py_available())

  expect_no_error(reticulate::import("xgboost"))
  expect_no_error(reticulate::import("lightgbm"))
  expect_no_error(reticulate::import("catboost"))

  out <- utils::capture.output(status <- check_mlpp_python())
  expect_type(status, "logical")
  expect_true(all(c("numpy", "scipy", "pandas", "lightgbm", "catboost", "xgboost") %in% names(status)))
  expect_true(all(status))
  expect_true(any(grepl("MLPP Python Environment Diagnostic", out)))
})

test_that("Python initialization rejects conflicting env vars and allows matching paths", {
  skip_if_no_python()
  real_py <- normalizePath(reticulate::py_config()$python, winslash = "/")

  # Conflicting MLPP_PYTHON vs RETICULATE_PYTHON
  res_mlpp <- run_mlpp_rscript(c(
    'Sys.setenv(MLPP_PYTHON = "/path/a/python", RETICULATE_PYTHON = "/path/b/python")',
    'tryCatch({ mlpp:::.init_python(); cat("NO_ERROR\\n") }, error = function(e) cat("ERR:", conditionMessage(e), "\\n"))'
  ), unset_py_env = TRUE)
  expect_equal(res_mlpp$status, 0L, info = paste(res_mlpp$output, collapse = "\n"))
  expect_true(any(grepl("Conflicting Python environment variables", res_mlpp$output)))

  # Conflicting GBPP_PYTHON vs RETICULATE_PYTHON
  res_gbpp <- run_mlpp_rscript(c(
    'Sys.setenv(GBPP_PYTHON = "/path/a/python", RETICULATE_PYTHON = "/path/b/python")',
    'tryCatch({ mlpp:::.init_python(); cat("NO_ERROR\\n") }, error = function(e) cat("ERR:", conditionMessage(e), "\\n"))'
  ), unset_py_env = TRUE)
  expect_equal(res_gbpp$status, 0L, info = paste(res_gbpp$output, collapse = "\n"))
  expect_true(any(grepl("Conflicting Python environment variables", res_gbpp$output)))

  # Matching MLPP_PYTHON and RETICULATE_PYTHON succeeds
  res_same <- run_mlpp_rscript(c(
    sprintf('Sys.setenv(MLPP_PYTHON = "%s", RETICULATE_PYTHON = "%s")', real_py, real_py),
    'mlpp:::.init_python()',
    'cat("SAME_OK=TRUE\\n")'
  ), unset_py_env = TRUE)
  expect_equal(res_same$status, 0L, info = paste(res_same$output, collapse = "\n"))
  expect_true(any(grepl("^SAME_OK=TRUE$", res_same$output)))
})

test_that("Python initialization preserves explicit reticulate::use_python() over local .venv", {
  skip_if_no_python()
  real_py <- normalizePath(reticulate::py_config()$python, winslash = "/")

  tmp_fake <- tempfile("fake_proj_")
  dir.create(file.path(tmp_fake, ".venv", "Scripts"), recursive = TRUE)
  dir.create(file.path(tmp_fake, ".venv", "bin"), recursive = TRUE)
  writeLines("not a real python", file.path(tmp_fake, ".venv", "Scripts", "python.exe"))
  writeLines("not a real python", file.path(tmp_fake, ".venv", "bin", "python"))
  on.exit(unlink(tmp_fake, recursive = TRUE), add = TRUE)

  res <- run_mlpp_rscript(c(
    sprintf('setwd("%s")', normalizePath(tmp_fake, winslash = "/")),
    sprintf('reticulate::use_python("%s", required = TRUE)', real_py),
    'mlpp:::.init_python()',
    'cat("ACTIVE_PY=", normalizePath(reticulate::py_config()$python, winslash = "/"), "\\n", sep = "")'
  ), unset_py_env = TRUE)
  expect_equal(res$status, 0L, info = paste(res$output, collapse = "\n"))

  hit <- grep("^ACTIVE_PY=", res$output, value = TRUE)
  expect_length(hit, 1L)
  active_py <- sub("^ACTIVE_PY=", "", hit[1L])
  if (.Platform$OS.type == "windows") {
    expect_identical(tolower(active_py), tolower(real_py))
  } else {
    expect_identical(active_py, real_py)
  }
})

test_that("save_mlpp and load_mlpp validate input arguments", {
  expect_error(save_mlpp(list(), tempfile(fileext = ".rds")), "mlpp_model")
  m_dummy <- structure(list(), class = "mlpp_model")
  expect_error(save_mlpp(m_dummy, ""), "non-empty file path")
  expect_error(load_mlpp(file.path(tempdir(), "does_not_exist_mlpp_12345.rds")), "does not exist")
})
