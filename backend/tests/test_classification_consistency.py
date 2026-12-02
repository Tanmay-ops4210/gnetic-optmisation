import json
import os
import sys
import tempfile
import types
import unittest
import uuid

import numpy as np
import pandas as pd


def _install_sklearn_shim_if_missing():
    try:
        import sklearn  # noqa: F401
        import joblib  # noqa: F401
        return
    except ImportError:
        pass

    joblib_mod = types.ModuleType('joblib')
    joblib_mod.dump = lambda obj, path: open(path, 'wb').write(b'stub')
    joblib_mod.load = lambda path: {}
    sys.modules['joblib'] = joblib_mod

    sklearn_mod = types.ModuleType('sklearn')
    sys.modules['sklearn'] = sklearn_mod

    ms_mod = types.ModuleType('sklearn.model_selection')

    def train_test_split(*arrays, test_size=0.2, train_size=None, random_state=None, stratify=None):
        n = len(arrays[0])
        rng = np.random.RandomState(random_state)
        idx = np.arange(n)
        rng.shuffle(idx)
        n_test = int(round(n * test_size)) if train_size is None else n - int(train_size)
        n_test = max(1, min(n - 1, n_test))
        test_idx, train_idx = idx[:n_test], idx[n_test:]
        out = []
        for a in arrays:
            a_arr = np.asarray(a)
            out.append(a_arr[train_idx])
            out.append(a_arr[test_idx])
        return out

    class KFold:
        def __init__(self, n_splits=5, shuffle=False, random_state=None):
            self.n_splits = n_splits

        def split(self, X, y=None):
            n = len(X)
            idx = np.arange(n)
            folds = np.array_split(idx, self.n_splits)
            for i in range(self.n_splits):
                test_idx = folds[i]
                train_idx = np.concatenate([folds[j] for j in range(self.n_splits) if j != i])
                yield train_idx, test_idx

    metrics_mod = types.ModuleType('sklearn.metrics')
    metrics_mod.accuracy_score = lambda yt, yp: float(np.mean(np.asarray(yt) == np.asarray(yp)))

    def _prf(yt, yp, average='weighted', zero_division=0):
        yt, yp = np.asarray(yt), np.asarray(yp)
        classes = np.unique(yt)
        ps, rs, fs, ws = [], [], [], []
        for c in classes:
            tp = np.sum((yt == c) & (yp == c))
            fp = np.sum((yt != c) & (yp == c))
            fn = np.sum((yt == c) & (yp != c))
            p = tp / (tp + fp) if (tp + fp) > 0 else float(zero_division)
            r = tp / (tp + fn) if (tp + fn) > 0 else float(zero_division)
            f = 2 * p * r / (p + r) if (p + r) > 0 else float(zero_division)
            ps.append(p)
            rs.append(r)
            fs.append(f)
            ws.append(np.sum(yt == c))
        w = np.asarray(ws, dtype=float)
        if np.sum(w) == 0:
            return 0.0, 0.0, 0.0
        return (
            float(np.average(ps, weights=w)),
            float(np.average(rs, weights=w)),
            float(np.average(fs, weights=w)),
        )

    metrics_mod.precision_score = lambda yt, yp, average='weighted', zero_division=0: _prf(yt, yp, average, zero_division)[0]
    metrics_mod.recall_score = lambda yt, yp, average='weighted', zero_division=0: _prf(yt, yp, average, zero_division)[1]
    metrics_mod.f1_score = lambda yt, yp, average='weighted', zero_division=0: _prf(yt, yp, average, zero_division)[2]
    metrics_mod.mean_absolute_error = lambda yt, yp: float(np.mean(np.abs(np.asarray(yt) - np.asarray(yp))))
    metrics_mod.mean_squared_error = lambda yt, yp: float(np.mean((np.asarray(yt) - np.asarray(yp)) ** 2))
    metrics_mod.r2_score = lambda yt, yp: 1.0 - float(
        np.sum((np.asarray(yt) - np.asarray(yp)) ** 2) / max(1e-12, np.sum((np.asarray(yt) - np.mean(yt)) ** 2))
    )

    def _cm(yt, yp):
        classes = np.unique(np.concatenate([yt, yp]))
        m = np.zeros((len(classes), len(classes)), dtype=int)
        c2i = {c: i for i, c in enumerate(classes)}
        for a, b in zip(yt, yp):
            m[c2i[a], c2i[b]] += 1
        return m

    metrics_mod.confusion_matrix = _cm
    sys.modules['sklearn.metrics'] = metrics_mod

    def cross_val_score(estimator, X, y, cv=5, scoring='accuracy', n_jobs=1, error_score=np.nan):
        kf = cv if hasattr(cv, 'split') else KFold(n_splits=int(cv))
        scores = []
        for tr, te in kf.split(X, y):
            try:
                est = type(estimator)(**estimator.get_params())
                est.fit(X[tr], y[tr])
                pred = est.predict(X[te])
                if scoring == 'accuracy':
                    s = metrics_mod.accuracy_score(y[te], pred)
                elif scoring == 'f1_weighted':
                    s = metrics_mod.f1_score(y[te], pred, average='weighted', zero_division=0)
                elif scoring == 'precision_weighted':
                    s = metrics_mod.precision_score(y[te], pred, average='weighted', zero_division=0)
                elif scoring == 'recall_weighted':
                    s = metrics_mod.recall_score(y[te], pred, average='weighted', zero_division=0)
                else:
                    s = metrics_mod.accuracy_score(y[te], pred)
                scores.append(s)
            except Exception:
                if error_score == 'raise':
                    raise
                scores.append(np.nan)
        return np.array(scores)

    class _BaseSearch:
        def __init__(self, estimator, param_grid, n_iter=10, cv=5, scoring='accuracy', n_jobs=1, refit=True, random_state=None, return_train_score=False):
            self.estimator = estimator
            self.param_grid = param_grid
            self.n_iter = n_iter
            self.cv = cv
            self.scoring = scoring

        def fit(self, X, y):
            keys = list(self.param_grid.keys())
            combos = [
                {k: (self.param_grid[k][0] if isinstance(self.param_grid[k], list) else 1) for k in keys}
                for _ in range(min(self.n_iter, 4))
            ]
            results = []
            for p in combos:
                est = type(self.estimator)(**{**self.estimator.get_params(), **p})
                sc = float(np.nanmean(cross_val_score(est, X, y, cv=self.cv, scoring=self.scoring)))
                results.append(sc)
            best_i = int(np.argmax(results))
            self.best_params_ = combos[best_i]
            self.best_score_ = results[best_i]
            self.best_estimator_ = type(self.estimator)(**{**self.estimator.get_params(), **self.best_params_}).fit(X, y)
            self.cv_results_ = {'params': combos, 'mean_test_score': results}
            return self

    ms_mod.train_test_split = train_test_split
    ms_mod.KFold = KFold
    ms_mod.cross_val_score = cross_val_score
    ms_mod.GridSearchCV = _BaseSearch
    ms_mod.RandomizedSearchCV = _BaseSearch
    sys.modules['sklearn.model_selection'] = ms_mod

    prep_mod = types.ModuleType('sklearn.preprocessing')

    class LabelEncoder:
        def fit_transform(self, y):
            vals = list(dict.fromkeys(y))
            self.classes_ = np.array(sorted(vals))
            m = {v: i for i, v in enumerate(self.classes_)}
            return np.array([m[v] for v in y])

        def transform(self, y):
            m = {v: i for i, v in enumerate(self.classes_)}
            return np.array([m.get(v, 0) for v in y])

        def inverse_transform(self, y):
            return np.array([self.classes_[int(i)] for i in y])

    class StandardScaler:
        def fit_transform(self, X):
            X = np.asarray(X, dtype=float)
            self.mean_ = np.mean(X, axis=0)
            self.scale_ = np.where(np.std(X, axis=0) == 0, 1.0, np.std(X, axis=0))
            return (X - self.mean_) / self.scale_

        def transform(self, X):
            return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    prep_mod.LabelEncoder = LabelEncoder
    prep_mod.StandardScaler = StandardScaler
    sys.modules['sklearn.preprocessing'] = prep_mod

    imp_mod = types.ModuleType('sklearn.impute')

    class SimpleImputer:
        def __init__(self, strategy='median'):
            self.strategy = strategy

        def fit_transform(self, X):
            return np.asarray(X)

        def transform(self, X):
            return np.asarray(X)

    imp_mod.SimpleImputer = SimpleImputer
    sys.modules['sklearn.impute'] = imp_mod

    class _BaseClf:
        def __init__(self, **kwargs):
            self._params = kwargs

        def get_params(self, deep=True):
            return dict(self._params)

        def fit(self, X, y):
            vals, counts = np.unique(y, return_counts=True)
            self.majority_ = vals[int(np.argmax(counts))]
            self.classes_ = vals
            # Simple threshold on first feature when n_estimators > 120
            self.threshold_ = float(np.median(X[:, 0])) if X.shape[1] > 0 else 0.0
            return self

        def predict(self, X):
            n_est = self._params.get('n_estimators', 100)
            if n_est and int(n_est) > 120 and len(self.classes_) >= 2:
                return np.where(X[:, 0] >= self.threshold_, self.classes_[-1], self.classes_[0])
            return np.full(len(X), self.majority_)

    for mod_name, cls_names in [
        ('sklearn.linear_model', ['LogisticRegression', 'LinearRegression', 'Ridge']),
        ('sklearn.tree', ['DecisionTreeClassifier', 'DecisionTreeRegressor']),
        ('sklearn.ensemble', ['RandomForestClassifier', 'RandomForestRegressor', 'GradientBoostingClassifier', 'GradientBoostingRegressor']),
        ('sklearn.neighbors', ['KNeighborsClassifier']),
        ('sklearn.svm', ['SVC']),
    ]:
        m = types.ModuleType(mod_name)
        for cn in cls_names:
            setattr(m, cn, type(cn, (_BaseClf,), {}))
        sys.modules[mod_name] = m


_install_sklearn_shim_if_missing()

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO_DIR = os.path.abspath(os.path.join(BACKEND_DIR, '..'))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.api import routes
from app.database import db as db_mod
from app.ml.evaluation import get_cv_scorer
from app.optimization.genetic_algorithm import GeneticAlgorithm


class TestClassificationConsistency(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        db_mod.DB_PATH = os.path.join(self.tmpdir.name, 'test.db')
        db_mod._initialized = False
        routes.UPLOADS_DIR = os.path.join(self.tmpdir.name, 'uploads')
        routes.MODELS_DIR = os.path.join(self.tmpdir.name, 'models')
        os.makedirs(routes.UPLOADS_DIR, exist_ok=True)
        os.makedirs(routes.MODELS_DIR, exist_ok=True)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _run_student_optimization(self, metric='accuracy', opt_method='genetic'):
        ds_id = str(uuid.uuid4())
        fn = f'{ds_id}.csv'
        df = pd.read_csv(os.path.join(REPO_DIR, 'data', 'student_performance.csv'))
        df.to_csv(os.path.join(routes.UPLOADS_DIR, fn), index=False)

        db = db_mod.get_db()
        db.execute(
            'INSERT INTO datasets (id, filename, original_name, rows, cols, file_size, created_at) VALUES (?,?,?,?,?,?,?)',
            (ds_id, fn, 'student_performance.csv', len(df), len(df.columns), 1000, '2026-01-01T00:00:00')
        )
        opt_id = str(uuid.uuid4())
        cfg = {
            'dataset_id': ds_id,
            'target_column': 'FinalResult',
            'features': ['StudyHours', 'Attendance', 'PreviousMarks', 'Assignments', 'SleepHours', 'ExtracurricularActivities'],
            'problem_type': 'classification',
            'models': ['RandomForest', 'GradientBoosting'],
            'optimization_method': opt_method,
            'metric': metric,
            'population_size': 10,
            'generations': 5,
            'mutation_rate': 0.2,
            'crossover_rate': 0.8,
            'selection_method': 'tournament',
            'cv_folds': 3,
            'test_size': 0.2,
            'handle_missing': True,
            'encode_categorical': True,
            'standardize': True,
            'remove_duplicates': True,
        }
        db.execute(
            'INSERT INTO optimizations (id, dataset_id, status, config, created_at, updated_at) VALUES (?,?,?,?,?,?)',
            (opt_id, ds_id, 'pending', json.dumps(cfg), '2026-01-01T00:00:00', '2026-01-01T00:00:00')
        )
        db.commit()
        db.close()

        routes.optimization_states[opt_id] = routes._default_state(opt_id, cfg)
        routes.stop_flags[opt_id] = [False]
        routes.run_optimization(opt_id, cfg)

        db = db_mod.get_db()
        opt_row = db.execute('SELECT status, result FROM optimizations WHERE id=?', (opt_id,)).fetchone()
        hist_row = db.execute('SELECT * FROM history WHERE optimization_id=?', (opt_id,)).fetchone()
        db.close()
        return opt_id, opt_row['status'], json.loads(opt_row['result']), dict(hist_row)

    def test_metric_validation_and_normalization(self):
        self.assertEqual(routes.normalize_and_validate_metric('Accuracy', 'classification'), 'accuracy')
        self.assertEqual(routes.normalize_and_validate_metric(' F1 ', 'classification'), 'f1')
        self.assertEqual(get_cv_scorer('accuracy'), 'accuracy')
        self.assertEqual(get_cv_scorer('f1'), 'f1_weighted')
        with self.assertRaises(ValueError):
            routes.normalize_and_validate_metric('rmse', 'classification')
        with self.assertRaises(ValueError):
            get_cv_scorer('unknown_metric')

    def test_accuracy_workflow_consistency(self):
        opt_id, status, res, hist = self._run_student_optimization(metric='accuracy', opt_method='genetic')
        self.assertEqual(status, 'completed')
        self.assertEqual(res['metric'], 'accuracy')
        self.assertEqual(routes.optimization_states[opt_id]['metric'], 'accuracy')

        # Best score matches fitness history peak (since GA only, best >= baseline)
        hist_best = res['fitness_history'][-1]['best']
        self.assertGreaterEqual(res['best_score'], res['baseline_score'])
        self.assertEqual(round(res['best_score'], 6), round(max(res['baseline_score'], hist_best), 6))

        # Improvement is genuine percentage improvement
        expected_imp = routes.compute_improvement_pct(res['best_score'], res['baseline_score'], 'accuracy')
        self.assertEqual(res['improvement'], expected_imp)
        self.assertGreaterEqual(res['improvement'], 0.0)

        # Models tested = 2 baseline + 50 GA (10 init + 5*8 children) = 52
        self.assertEqual(res['models_tested'], 52)

        # Genuine duration (non-negative, matches history table)
        self.assertGreaterEqual(res['duration'], 0.0)
        self.assertEqual(hist['duration'], res['duration'])

    def test_f1_workflow_consistency(self):
        _, status, res, _ = self._run_student_optimization(metric='f1', opt_method='genetic+random')
        self.assertEqual(status, 'completed')
        self.assertEqual(res['metric'], 'f1')
        self.assertGreaterEqual(res['best_score'], res['baseline_score'])
        # Baseline (2) + GA (50) + Random Search (>0)
        self.assertGreater(res['models_tested'], 52)

    def test_failed_evaluations_not_counted(self):
        calls = {'n': 0}

        def flaky_fitness(model_name, params):
            calls['n'] += 1
            if calls['n'] % 2 == 0:
                raise RuntimeError('Simulated model failure')
            return 0.75

        registry = {'M': {'ga_space': {'x': (1, 10, 'int')}}}
        ga = GeneticAlgorithm(
            population_size=6,
            generations=2,
            mutation_rate=0.2,
            crossover_rate=0.8,
            selection_method='tournament',
            fitness_fn=flaky_fitness,
            model_names=['M'],
            model_registry=registry,
        )
        best = ga.run()
        self.assertIsNotNone(best)
        self.assertEqual(best.fitness, 0.75)
        self.assertGreater(ga.failed_evaluations, 0)
        self.assertEqual(len(ga.all_evaluated) + ga.failed_evaluations, calls['n'])
        self.assertTrue(all(e['score'] == 0.75 for e in ga.all_evaluated))

    def test_improvement_math_classification_and_regression(self):
        # Classification: 0.80 -> 0.85 is +6.25%
        self.assertEqual(routes.compute_improvement_pct(0.85, 0.80, 'accuracy'), 6.25)
        # Regression error metric (lower is better): 10.0 -> 8.0 is +20.0%
        self.assertEqual(routes.compute_improvement_pct(8.0, 10.0, 'rmse'), 20.0)
        # Equal scores -> 0.0%
        self.assertEqual(routes.compute_improvement_pct(0.5, 0.5, 'f1'), 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
