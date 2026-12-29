#' mlpp: Machine Learning for Point Processes
#'
#' Fits machine learning models for inhomogeneous spatial point process intensity
#' functions (currently supporting gradient boosted decision trees via
#' [fit_gbpp()]) on planar windows (`ppp`) and linear networks (`lpp`), integrating
#' `spatstat` quadrature schemes and interaction diagnostics with Python boosting
#' backends (`xgboost`, `lightgbm`, `catboost`) through `reticulate`.
#'
#' @details
#' Note that `mlpp` estimates first-order spatial intensity functions
#' \eqn{\lambda(u)} on planar windows or linear networks rather than the complete
#' finite point process probability distribution. Main entry points in the
#' package workflow:
#' - **Python backend setup**: [install_mlpp_python()], [check_mlpp_python()].
#' - **Data preparation**: [prepare_mlpp()], [mlpp_data()].
#' - **Weights & interaction**: [attach_weights()], [attach_interaction()].
#' - **Model fitting, prediction & persistence**: [fit_gbpp()],
#'   [predict.mlpp_model()], [plot.mlpp_model()], [save_mlpp()], [load_mlpp()].
#' - **Evaluation, cross-validation & explainability**: [eval_mlpp()],
#'   [cv_mlpp()], [explain_mlpp()].
#'
#' **Python backend requirements**: Requires Python (>= 3.9) with `numpy`,
#' `scipy`, `pandas`, and at least one boosting backend (`xgboost >= 2.0`,
#' `lightgbm >= 4.0`, `catboost >= 1.2`). Calling `mlpp` without Python or a
#' requested engine raises an informative error pointing to [install_mlpp_python()].
#'
#' @references
#' Baddeley, A., Rubak, E., & Turner, R. (2015). *Spatial Point Patterns:
#' Methodology and Applications with R*. Chapman and Hall/CRC.
#'
#' Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system.
#' *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
#' Discovery and Data Mining*, 785--794. \doi{10.1145/2939672.2939785}
#'
#' Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu,
#' T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree.
#' *Advances in Neural Information Processing Systems*, 30, 3146--3154.
#'
#' Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A.
#' (2018). CatBoost: Unbiased boosting with categorical features. *Advances in
#' Neural Information Processing Systems*, 31, 6638--6648.
#' \doi{10.48550/arXiv.1706.09516}
#'
#' Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B.,
#' Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020).
#' From local explanations to global understanding with explainable AI for trees.
#' *Nature Machine Intelligence*, 2(1), 56--67.
#' \doi{10.1038/s42256-019-0138-9}
#'
#' Cronie, O., Moradi, M., & Biscio, C. A. N. (2024). A cross-validation-based
#' statistical theory for point processes. *Biometrika*, 111(2), 625--641.
#' \doi{10.1093/biomet/asad041}
#'
#' Lu, C., Guan, Y., van Lieshout, M.-C., & Xu, G. (2025). XGBoostPP: Tree-based
#' estimation of point process intensity functions. *Journal of Computational and
#' Graphical Statistics*, 35(1), 229--240. \doi{10.1080/10618600.2025.2520582}
#'
#' Choiruddin, A., Tasbihi, N. L., Abbad, M. A., Syukron, M., Widhianingsih,
#' T. D. A., & Mateu, J. (2026). XGBoost algorithm for a spatial point process
#' intensity estimation based on logistic loss. *Computational Journal of
#' Mathematical and Statistical Sciences*, 5(2), 472--496.
#' \doi{10.21608/cjmss.2026.452469.1353}
#'
#' @seealso [prepare_mlpp()], [mlpp_data()], [fit_gbpp()], [cv_mlpp()],
#'   [explain_mlpp()]
#'
#' @examples
#' if (requireNamespace("spatstat.random", quietly = TRUE) &&
#'     reticulate::py_available() &&
#'     reticulate::py_module_available("xgboost")) {
#'   win <- spatstat.geom::square(1)
#'   cov_x <- spatstat.geom::as.im(function(x, y) x, W = win)
#'   cov_y <- spatstat.geom::as.im(function(x, y) y, W = win)
#'   pts <- spatstat.random::rpoispp(function(x, y) 80 * exp(1.2 * (x - 0.5)), win = win)
#'   dat <- prepare_mlpp(pts, covariates = list(x = cov_x, y = cov_y), nd = 24L)
#'   fit <- fit_gbpp(dat, engine = "xgboost", objective = "poisson", n_trees = 15L)
#'   eval_mlpp(fit, dat)
#' }
#'
#' @importFrom stats complete.cases predict sd
"_PACKAGE"

## usethis namespace: start
## usethis namespace: end

## mockable bindings: start
## mockable bindings: end
NULL
