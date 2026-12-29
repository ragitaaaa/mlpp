#' Fit a Gradient Boosted Point Process Model
#'
#' Fits a gradient boosting model to spatial point process intensity functions on
#' planar or linear network domains using point-process specific objectives and
#' modern gradient boosting backends (XGBoost, LightGBM, CatBoost).
#'
#' @param data An object of class `mlpp_data` constructed via [prepare_mlpp()]
#'   or [mlpp_data()]. Supports continuous numeric features as well as
#'   factor or character categorical covariates across all three engines.
#' @param engine Boosting backend engine: `"xgboost"` (default), `"lightgbm"`,
#'   or `"catboost"`.
#' @param objective Point process objective function: `"poisson"` (default),
#'   `"weighted_poisson"`, `"logistic"`, `"weighted_logistic"`,
#'   `"iterative_poisson"`, or `"iterative_logistic"`.
#' @param n_trees Number of boosting rounds (trees). Default is `100L`.
#' @param learning_rate Learning rate (shrinkage factor). Default is `0.05`.
#' @param max_depth Maximum tree depth. Default is `6L`.
#' @param subsample Row subsampling ratio in `(0, 1]`. Default is `1.0`.
#' @param colsample_bytree Column (feature) subsampling ratio in `(0, 1]`. Default is `1.0`.
#' @param random_seed Random seed for reproducibility. Default is `123L`.
#' @param verbose Logical flag indicating whether training progress is printed. Default is `FALSE`.
#' @param baseline Optional numeric scalar or observation-length vector for the
#'   initial log-intensity intercept \eqn{\eta_0}. If `NULL` (default), Poisson
#'   objectives use \eqn{\log(\sum_i w_i y_i / \sum_i w_i v_i)} (with unit
#'   \eqn{w_i} for `"poisson"` and `"iterative_poisson"`), and logistic
#'   objectives solve the homogeneous estimating equation
#'   \eqn{\sum_i w_i (\mathrm{plogis}(\eta_0 - \log \delta_i) - y_i) = 0}
#'   (equal to
#'   \eqn{\log(\delta \cdot \sum_{i: y_i = 1} w_i / \sum_{i: y_i = 0} w_i)}
#'   when \eqn{\delta_i \equiv \delta}, reducing to
#'   \eqn{\log(\delta \cdot n_{\mathrm{ev}} / n_{\mathrm{du}})} under equal
#'   weights).
#' @param params Named list of backend-specific parameters to override or
#'   supplement defaults. Common hyperparameter aliases (e.g., `learning_rate`,
#'   `max_depth`, `subsample`, `colsample_bytree`, `random_seed`) are mapped
#'   to each backend automatically. All engines default to single-threaded
#'   execution (`nthread = 1L`, `num_threads = 1L`, `thread_count = 1L`) for
#'   reproducibility and CRAN compliance unless overridden here.
#' @param ... Additional arguments passed to the backend fit call.
#'
#' @details
#' `fit_gbpp()` models the inhomogeneous point process intensity function
#' \eqn{\lambda(u)} (not the complete finite point process distribution) on a
#' planar window \eqn{W} or linear network \eqn{\mathcal{L}} on the log scale,
#' \deqn{\log \lambda(u) = \eta_0 + F(z(u)), \qquad F(z(u)) = \sum_{k=1}^{K} f_k(z(u)),}
#' where \eqn{F(z(u))} is an ensemble of \eqn{K} (`n_trees`) regression trees
#' evaluated on covariate vector \eqn{z(u) \in \mathbb{R}^p}. At each boosting
#' step, custom gradients \eqn{g_i} and Fisher-scoring / second-order curvatures
#' \eqn{h_i} with respect to the log-intensity \eqn{\eta_i = \log \lambda_i} are
#' supplied to the Python backend.
#'
#' Let \eqn{y_i \in \{0, 1\}} denote the event indicator, \eqn{v_i > 0} the
#' Berman-Turner quadrature weight, \eqn{\delta_i > 0} the dummy intensity,
#' \eqn{\pi_i = \mathrm{plogis}(\eta_i - \log \delta_i) = \lambda_i / (\lambda_i + \delta_i)},
#' \eqn{w_i > 0} the static statistical weight, and \eqn{A_i} the spatial
#' interaction integral:
#' - **Fixed composite likelihood objectives** (`"poisson"`, `"weighted_poisson"`,
#'   `"logistic"`, `"weighted_logistic"`):
#'   \deqn{g_i = w_i (v_i \lambda_i - y_i), \quad h_i = w_i v_i \lambda_i \quad\text{(Poisson family)},}
#'   \deqn{g_i = w_i (\pi_i - y_i), \quad h_i = w_i \pi_i (1 - \pi_i) \quad\text{(Logistic family)},}
#'   with \eqn{w_i \equiv 1} for unweighted objectives.
#' - **Iteratively reweighted estimating equation objectives**
#'   (`"iterative_poisson"`, `"iterative_logistic"`): recompute normalized
#'   dependence weights \eqn{w_i^{\mathrm{iter}} = \tilde{w}_i / \bar{\tilde{w}}} at
#'   the current prediction \eqn{\lambda_i = \exp(\eta_i)} using
#'   \deqn{\tilde{w}_i = \frac{1}{\max(10^{-4},\, 1 + \lambda_i A_i)} \quad\text{(iterative Poisson)},}
#'   \deqn{\tilde{w}_i = \frac{\lambda_i + \delta_i}{\delta_i \max(10^{-4},\, 1 + \lambda_i A_i)} \quad\text{(iterative Logistic)},}
#'   and substitute \eqn{w_i^{\mathrm{iter}}} into \eqn{g_i} and \eqn{h_i} above.
#'   Because these weights depend on \eqn{\eta_i}, `"iterative_*"` optimizes
#'   iteratively reweighted estimating equations rather than a fixed convex loss.
#'   Even when \eqn{A_i = 0}, `"iterative_logistic"` applies the non-uniform
#'   importance ratio \eqn{1 + \lambda_i/\delta_i} (Choiruddin et al., 2026), so
#'   fitted trees differ from `"logistic"` unless \eqn{\lambda_i / \delta_i} is
#'   constant across all observations.
#'
#' Iterative objectives check global admissibility at the initial baseline (raising
#' an informative error when all observations satisfy \eqn{1 + \lambda_i A_i \le 0})
#' and safeguard localized small-sample boundary dips with the `1e-4` denominator
#' floor during tree updates.
#'
#' Categorical (factor/character) covariates are treated as **unordered**
#' categories across all three engines: native Pandas `Categorical` splits via
#' `enable_categorical = TRUE` in XGBoost, native `categorical_feature`
#' partitioning in LightGBM, and Ordered Target Statistics (`cat_features`) in
#' CatBoost. When all covariate columns in `data$X` are constant, `fit_gbpp()`
#' avoids degenerate tree-backend failures by fitting an exact pure-R
#' intercept-only model (`n_trees = 0L`) satisfying \eqn{\sum_i g_i = 0}.
#'
#' When `engine = "lightgbm"`, `min_sum_hessian_in_leaf` defaults to `1e-3` (and
#' for `nrow(data$X) < 20L`, `min_data_in_bin` and `min_data_in_leaf` are lowered
#' to `1L`) so small-Hessian logistic fits split leaves cleanly.
#'
#' In CatBoost (`engine = "catboost"`), stateless objectives (`"poisson"`,
#' `"weighted_poisson"`, `"logistic"`, `"weighted_logistic"`) support `Ordered`
#' boosting, `Bernoulli` subsampling, and multi-threading, whereas stateful
#' iterative objectives (`"iterative_poisson"`, `"iterative_logistic"`) require
#' full-batch `boosting_type = "Plain"` (`has_time = TRUE`, `thread_count = 1L`,
#' `subsample = 1.0`).
#'
#' @return An S3 object inheriting from `c("gbpp_<engine>", "gbpp_model", "mlpp_model")`
#'   wrapping the fitted Python booster (or intercept-only model) together with
#'   metadata attributes `engine`, `objective`, `baseline`, `feature_names`,
#'   `factor_levels`, `params`, `n_trees`, `serialized_model`,
#'   `serialized_format`, `data_info` (plus `cat_features` for LightGBM/CatBoost
#'   when factors are present, and `intercept_only` for constant-only fits).
#'   Supports [predict.mlpp_model()], [print.mlpp_model()], [plot.mlpp_model()],
#'   [eval_mlpp()], [explain_mlpp()], and [save_mlpp()].
#'
#' @references
#' Berman, M., & Turner, T. R. (1992). Approximating point process likelihoods
#' with GLIM. *Journal of the Royal Statistical Society: Series C (Applied Statistics)*,
#' 41(1), 31--38. \doi{10.2307/2347614}
#'
#' Guan, Y., & Shen, Y. (2010). A weighted estimating equation approach for
#' inhomogeneous spatial point processes. *Biometrika*, 97(4), 867--880.
#' \doi{10.1093/biomet/asq047}
#'
#' Baddeley, A., Coeurjolly, J.-F., Rubak, E., & Waagepetersen, R. (2014).
#' Logistic regression for spatial Gibbs point processes. *Biometrika*,
#' 101(2), 377--392. \doi{10.1093/biomet/ast056}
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
#' @seealso [prepare_mlpp()], [mlpp_data()], [predict.mlpp_model()],
#'   [eval_mlpp()], [cv_mlpp()], [explain_mlpp()], [save_mlpp()]
#'
#' @examples
#' if (requireNamespace("spatstat.random", quietly = TRUE) &&
#'     reticulate::py_available() &&
#'     reticulate::py_module_available("xgboost")) {
#'   win <- spatstat.geom::square(1)
#'   pts <- spatstat.random::rpoispp(function(x, y) 40 * exp(1.2 * x), win = win)
#'   cov_x <- spatstat.geom::as.im(function(x, y) x, W = win)
#'   dat <- prepare_mlpp(pts, covariates = list(x = cov_x), nd = 16L)
#'   fit <- fit_gbpp(dat, engine = "xgboost", objective = "poisson", n_trees = 10L)
#'   print(fit)
#' }
#' @export
fit_gbpp <- function(
    data,
    engine = c("xgboost", "lightgbm", "catboost"),
    objective = c(
      "poisson",
      "weighted_poisson",
      "logistic",
      "weighted_logistic",
      "iterative_poisson",
      "iterative_logistic"
    ),
    n_trees = 100L,
    learning_rate = 0.05,
    max_depth = 6L,
    subsample = 1.0,
    colsample_bytree = 1.0,
    random_seed = 123L,
    verbose = FALSE,
    baseline = NULL,
    params = list(),
    ...
) {
  engine <- match.arg(engine)
  objective <- match.arg(objective)

  if (!inherits(data, "mlpp_data")) {
    stop("`data` must be an `mlpp_data` object.", call. = FALSE)
  }

  .check_data(data, objective = objective)
  if (is.null(ncol(data$X)) || ncol(data$X) == 0L) {
    stop(
      "`data$X` must contain at least one covariate column.",
      call. = FALSE
    )
  }

  norm <- .norm_params(
    engine = engine,
    n_trees = n_trees,
    learning_rate = learning_rate,
    max_depth = max_depth,
    subsample = subsample,
    colsample_bytree = colsample_bytree,
    random_seed = random_seed,
    verbose = verbose,
    user_params = params
  )

  is_constant <- all(vapply(seq_len(ncol(data$X)), function(j) {
    v <- if (is.matrix(data$X)) data$X[, j] else data$X[[j]]
    length(unique(v[!is.na(v)])) <= 1L
  }, logical(1)))

  if (is_constant) {
    return(.fit_intercept(
      data = data,
      engine = engine,
      objective = objective,
      params = norm$params,
      baseline = baseline
    ))
  }

  switch(
    engine,
    xgboost = .fit_xgb(
      data = data,
      objective = objective,
      params = norm$params,
      n_trees = norm$n_trees,
      baseline = baseline,
      ...
    ),
    lightgbm = .fit_lgb(
      data = data,
      objective = objective,
      params = norm$params,
      n_trees = norm$n_trees,
      baseline = baseline,
      ...
    ),
    catboost = .fit_cb(
      data = data,
      objective = objective,
      params = norm$params,
      n_trees = norm$n_trees,
      baseline = baseline,
      ...
    )
  )
}
