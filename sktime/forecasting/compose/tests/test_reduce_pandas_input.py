"""Pin tests for issue #8755: let ``make_reduction`` pass pandas to its estimator.

Issue: https://github.com/sktime/sktime/issues/8755

The 1st generation recursive reducer (``RecursiveTabularRegressionForecaster``,
which is what ``make_reduction(..., strategy="recursive")`` returns) converts
the windowed data to ``numpy`` before calling ``estimator.fit``. Column names
are lost, so the fitted sklearn estimator never gets ``feature_names_in_`` and
feature importances cannot be linked back to lags / exogenous variables.

Target API (mirrors ``TabularToSeriesAdaptor(input_type=...)``, as asked for
in the issue):

    RecursiveTabularRegressionForecaster(..., input_type="numpy" | "pandas")
    make_reduction(..., input_type="numpy" | "pandas")

``input_type="numpy"`` (default) keeps today's behaviour exactly.
``input_type="pandas"`` passes a ``pd.DataFrame`` with one column per feature to
``estimator.fit`` *and* ``estimator.predict``, named ``"<variable>_lag_<k>"``.
This is the same naming the global-pooling path already produces through
``WindowSummarizer`` (e.g. ``"c0_lag_1"``).

Status at v0.38.4 (the commit this file was written against):

* Section A, ``test_pandas_*``: FAIL. They describe the fix. The issue is
  done when all of them pass.
* Section B, ``test_unchanged_*``: PASS. These are regression guards and
  must keep passing after the fix.
"""

__author__ = ["vmiloserdov"]

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sktime.datasets import load_airline, load_longley
from sktime.forecasting.compose import (
    RecursiveTabularRegressionForecaster,
    TransformedTargetForecaster,
    make_reduction,
)
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.series.exponent import ExponentTransformer
from sktime.utils._testing.hierarchical import _make_hierarchical

pytestmark = pytest.mark.skipif(
    not run_test_for_class(RecursiveTabularRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)

WINDOW_LENGTH = 3
FH = [1, 2, 3, 4, 5]


class _SpyRegressor(LinearRegression):
    """LinearRegression that records exactly what the reducer passes to it."""

    def fit(self, X, y, sample_weight=None):
        self.fit_X_ = X.copy()
        self.fit_y_ = np.asarray(y).copy()
        self.predict_Xs_ = []
        return super().fit(X, y, sample_weight=sample_weight)

    def predict(self, X):
        self.predict_Xs_.append(X.copy())
        return super().predict(X)


def _data(with_X):
    """Return (y, X). With X: longley TOTEMP ~ GNP, POP. Without: airline."""
    if with_X:
        y, X = load_longley()
        return y, X[["GNP", "POP"]]
    return load_airline(), None


def _expected_names(y, X, window_length=WINDOW_LENGTH):
    variables = [y.name] + ([] if X is None else list(X.columns))
    return {f"{v}_lag_{k}" for v in variables for k in range(1, window_length + 1)}


def _recursive(input_type="pandas", estimator=None, **kwargs):
    if estimator is None:
        estimator = _SpyRegressor()
    return make_reduction(
        estimator,
        window_length=WINDOW_LENGTH,
        strategy="recursive",
        input_type=input_type,
        **kwargs,
    )


# =============================================================================
# Section A: target behaviour. All FAIL at v0.38.4, all must PASS when done.
# =============================================================================


def test_pandas_issue_example():
    """The exact snippet from issue #8755 works once the option is enabled."""
    y = load_airline()
    regressor = RandomForestRegressor(n_estimators=10, random_state=0)
    forecaster = make_reduction(
        regressor, window_length=15, strategy="recursive", input_type="pandas"
    )
    forecaster.fit(y)

    names = forecaster.estimator_.feature_names_in_  # AttributeError today
    assert len(names) == 15
    # the motivating use case: map feature importances back to named features
    importances = pd.Series(forecaster.estimator_.feature_importances_, index=names)
    assert importances.index.is_unique


def test_pandas_param_on_class_and_make_reduction():
    """``input_type`` exists, defaults to "numpy", and is forwarded by the factory.

    Note: ``make_reduction`` uses ``construct_dispatch``, which silently drops
    parameters the target class does not declare. The param has to be added
    to both ``make_reduction`` and the class ``__init__``.
    """
    default = RecursiveTabularRegressionForecaster(LinearRegression())
    assert default.get_params()["input_type"] == "numpy"

    forecaster = make_reduction(
        LinearRegression(), strategy="recursive", input_type="pandas"
    )
    assert isinstance(forecaster, RecursiveTabularRegressionForecaster)
    assert forecaster.get_params()["input_type"] == "pandas"
    assert clone(forecaster).get_params()["input_type"] == "pandas"


@pytest.mark.parametrize("input_type", ["polars", "pd.DataFrame", None])
def test_pandas_invalid_input_type_raises(input_type):
    """Unknown values are rejected with a ValueError (at init or at fit)."""
    y, _ = _data(with_X=False)
    with pytest.raises(ValueError, match="input_type"):
        forecaster = _recursive(input_type=input_type)
        forecaster.fit(y)


@pytest.mark.parametrize("with_X", [False, True])
def test_pandas_estimator_fit_receives_named_dataframe(with_X):
    """``estimator.fit`` gets a DataFrame with one named column per feature."""
    y, X = _data(with_X)
    forecaster = _recursive().fit(y, X=X, fh=FH)
    est = forecaster.estimator_

    assert isinstance(est.fit_X_, pd.DataFrame)
    n_vars = 1 if X is None else 1 + X.shape[1]
    assert est.fit_X_.shape[1] == WINDOW_LENGTH * n_vars
    assert est.fit_X_.columns.is_unique
    assert all(isinstance(c, str) for c in est.fit_X_.columns)
    assert list(est.feature_names_in_) == list(est.fit_X_.columns)


@pytest.mark.parametrize("with_X", [False, True])
def test_pandas_feature_names_match_column_contents(with_X):
    """Column ``"<var>_lag_<k>"`` really holds ``var`` lagged by ``k`` steps.

    This checks the meaning of each column, not just its label, so a fix that
    puts the right names on the wrong columns (wrong order) fails here.
    """
    y, X = _data(with_X)
    forecaster = _recursive().fit(y, X=X, fh=FH)
    est = forecaster.estimator_
    fit_X = est.fit_X_

    assert set(fit_X.columns) == _expected_names(y, X)

    # Find the time position of the first regression target in y.
    targets = est.fit_y_.ravel()
    m = len(targets)
    t0 = next(
        t
        for t in range(len(y) - m + 1)
        if np.allclose(y.to_numpy()[t : t + m], targets)
    )

    source = y.to_frame() if X is None else pd.concat([y, X], axis=1)
    for col in fit_X.columns:
        var, k = col.rsplit("_lag_", 1)
        k = int(k)
        expected = source[var].to_numpy()[t0 - k : t0 - k + m]
        np.testing.assert_allclose(
            fit_X[col].to_numpy(), expected, err_msg=f"column {col!r}"
        )


def test_pandas_unnamed_y_still_gets_valid_names():
    """``y.name is None`` must not produce "None_lag_1" collisions or crash."""
    y = load_airline().rename(None)
    forecaster = _recursive().fit(y, fh=FH)
    names = list(forecaster.estimator_.feature_names_in_)
    assert len(names) == WINDOW_LENGTH
    assert len(set(names)) == WINDOW_LENGTH
    assert all(isinstance(n, str) and n for n in names)


@pytest.mark.parametrize("with_X", [False, True])
def test_pandas_predict_uses_same_columns_and_no_sklearn_warning(with_X):
    """predict also passes named DataFrames, so sklearn does not warn.

    Converting only in ``fit`` makes sklearn emit "X does not have valid
    feature names, but ... was fitted with feature names" on every recursive
    predict step.
    """
    y, X = _data(with_X)
    X_train = None if X is None else X.iloc[:-5]
    y_train = y.iloc[:-5]
    forecaster = _recursive().fit(y_train, X=X_train, fh=FH)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        forecaster.predict(fh=FH, X=X)
    feature_name_warnings = [w for w in caught if "feature names" in str(w.message)]
    assert not feature_name_warnings, [str(w.message) for w in feature_name_warnings]

    est = forecaster.estimator_
    assert len(est.predict_Xs_) == len(FH)  # one call per recursive step
    for X_pred in est.predict_Xs_:
        assert isinstance(X_pred, pd.DataFrame)
        assert list(X_pred.columns) == list(est.feature_names_in_)


def test_pandas_predict_feature_values_for_sparse_horizon():
    """Named lags advance through every recursive step of a sparse horizon."""

    class _FixedPredictionRegressor(_SpyRegressor):
        def predict(self, X):
            self.predict_Xs_.append(X.copy())
            return np.full(len(X), 100 + len(self.predict_Xs_))

    y = pd.Series(range(10, 17), name="target")
    X = pd.DataFrame({"a": range(20, 30), "b": range(30, 40)})
    fh = [1, 3]
    forecaster = _recursive(estimator=_FixedPredictionRegressor()).fit(
        y, X=X.iloc[: len(y)], fh=fh
    )
    predictions = forecaster.predict(X=X.iloc[len(y) :])

    recorded = forecaster.estimator_.predict_Xs_
    assert len(recorded) == 3
    actual = pd.concat(recorded, ignore_index=True)
    expected = pd.DataFrame(
        {
            "target_lag_1": [16, 101, 102],
            "target_lag_2": [15, 16, 101],
            "target_lag_3": [14, 15, 16],
            "a_lag_1": [26, 27, 28],
            "a_lag_2": [25, 26, 27],
            "a_lag_3": [24, 25, 26],
            "b_lag_1": [36, 37, 38],
            "b_lag_2": [35, 36, 37],
            "b_lag_3": [34, 35, 36],
        }
    )
    pd.testing.assert_frame_equal(actual, expected, check_like=True, check_dtype=False)
    pd.testing.assert_series_equal(
        predictions, pd.Series([101.0, 103.0], index=[7, 9], name=y.name)
    )


@pytest.mark.parametrize("with_X", [False, True])
def test_pandas_predictions_identical_to_numpy_mode(with_X):
    """Switching ``input_type`` changes only the container, not the numbers."""
    y, X = _data(with_X)
    X_train = None if X is None else X.iloc[:-5]
    y_train = y.iloc[:-5]

    preds = {}
    for input_type in ["numpy", "pandas"]:
        f = _recursive(input_type=input_type, estimator=LinearRegression())
        f.fit(y_train, X=X_train, fh=FH)
        preds[input_type] = f.predict(fh=FH, X=X)

    pd.testing.assert_series_equal(preds["numpy"], preds["pandas"])


def test_pandas_sklearn_pipeline_as_estimator():
    """An sklearn Pipeline as the estimator also sees the feature names."""
    y, X = _data(with_X=True)
    pipe = make_pipeline(StandardScaler(), LinearRegression())
    forecaster = _recursive(estimator=pipe).fit(y, X=X, fh=FH)
    assert set(forecaster.estimator_.feature_names_in_) == _expected_names(y, X)
    forecaster.predict(fh=FH, X=X)


def test_pandas_works_inside_sktime_pipeline():
    """The option also works when the reducer is wrapped in a pipeline.

    A reviewer on the earlier attempt (#8872) pointed out that a ``fit``-kwarg
    based approach breaks inside pipelines. An ``__init__`` param should not.
    """
    y, _ = _data(with_X=False)
    pipe = TransformedTargetForecaster(
        [("log", ExponentTransformer(power=0.5)), ("reduce", _recursive())]
    )
    pipe.fit(y, fh=FH)
    inner = pipe.forecaster_.estimator_
    # upstream transformers may rename / drop the series name, so only check
    # the lag structure here, not the variable prefix
    names = list(inner.feature_names_in_)
    assert len(names) == WINDOW_LENGTH
    assert sorted(n.rsplit("_lag_", 1)[1] for n in names) == ["1", "2", "3"]
    pipe.predict()


def test_pandas_global_pooling_accepts_input_type():
    """Global pooling already passes DataFrames; the new param must not break it."""
    y = _make_hierarchical(
        hierarchy_levels=(2,), min_timepoints=20, max_timepoints=20, random_state=0
    )
    forecaster = make_reduction(
        LinearRegression(),
        window_length=WINDOW_LENGTH,
        strategy="recursive",
        pooling="global",
        input_type="pandas",
    )
    forecaster.fit(y, fh=[1, 2])
    assert list(forecaster.estimator_.feature_names_in_) == [
        "c0_lag_1",
        "c0_lag_2",
        "c0_lag_3",
    ]
    forecaster.predict(fh=[1, 2])


def test_pandas_covered_by_get_test_params():
    """sktime's ``check_estimator`` suite must exercise the new mode too.

    The suite instantiates every parameter set from ``get_test_params``, so at
    least one set needs ``input_type="pandas"``.
    """
    params = RecursiveTabularRegressionForecaster.get_test_params()
    params = params if isinstance(params, list) else [params]
    assert any(p.get("input_type") == "pandas" for p in params)


# =============================================================================
# Section B: regression guards. PASS at v0.38.4 and must KEEP passing.
# =============================================================================


@pytest.mark.parametrize("with_X", [False, True])
def test_unchanged_default_still_passes_numpy(with_X):
    """Without opting in, the estimator still receives a plain numpy array."""
    y, X = _data(with_X)
    forecaster = make_reduction(
        _SpyRegressor(), window_length=WINDOW_LENGTH, strategy="recursive"
    )
    forecaster.fit(y, X=X, fh=FH)
    forecaster.predict(fh=FH, X=X)

    est = forecaster.estimator_
    assert isinstance(est.fit_X_, np.ndarray)
    assert not hasattr(est, "feature_names_in_")
    assert all(isinstance(X_pred, np.ndarray) for X_pred in est.predict_Xs_)


def test_unchanged_global_pooling_feature_names():
    """Global pooling already yields ``"<var>_lag_<k>"``; the convention above."""
    y = _make_hierarchical(
        hierarchy_levels=(2,), min_timepoints=20, max_timepoints=20, random_state=0
    )
    forecaster = make_reduction(
        LinearRegression(),
        window_length=WINDOW_LENGTH,
        strategy="recursive",
        pooling="global",
    )
    forecaster.fit(y, fh=[1, 2])
    assert list(forecaster.estimator_.feature_names_in_) == [
        "c0_lag_1",
        "c0_lag_2",
        "c0_lag_3",
    ]


# =============================================================================
# Section C: extra checks for common ways people use the forecaster.
# =============================================================================


def test_pandas_set_params_turns_on_pandas_mode():
    """Turning on pandas mode with ``set_params`` works like passing it at init."""
    y, _ = _data(with_X=False)
    forecaster = RecursiveTabularRegressionForecaster(
        LinearRegression(), window_length=WINDOW_LENGTH
    )
    forecaster.set_params(input_type="pandas")
    forecaster.fit(y, fh=FH)
    assert set(forecaster.estimator_.feature_names_in_) == _expected_names(y, None)


def test_pandas_refit_updates_feature_names():
    """Refitting with a different X column gives names for the new column."""
    y, X = _data(with_X=True)
    forecaster = _recursive()

    forecaster.fit(y, X=X[["GNP"]], fh=FH)
    assert set(forecaster.estimator_.feature_names_in_) == _expected_names(
        y, X[["GNP"]]
    )

    forecaster.fit(y, X=X[["POP"]], fh=FH)
    assert set(forecaster.estimator_.feature_names_in_) == _expected_names(
        y, X[["POP"]]
    )


def test_pandas_update_then_predict_has_no_feature_name_warning():
    """After ``update`` with new data, predict still passes named columns."""
    y, _ = _data(with_X=False)
    forecaster = _recursive().fit(y.iloc[:-10], fh=FH)
    forecaster.update(y.iloc[-10:], update_params=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        forecaster.predict()
    assert not [w for w in caught if "feature names" in str(w.message)]


@pytest.mark.parametrize("window_length", [1, 5])
def test_pandas_one_name_per_lag(window_length):
    """The number of feature names follows ``window_length``."""
    y, _ = _data(with_X=False)
    forecaster = make_reduction(
        LinearRegression(),
        window_length=window_length,
        strategy="recursive",
        input_type="pandas",
    ).fit(y, fh=FH)
    names = forecaster.estimator_.feature_names_in_
    assert set(names) == _expected_names(y, None, window_length=window_length)
