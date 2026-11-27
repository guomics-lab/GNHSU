from __future__ import annotations
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

def model_candidates(n_features: int) -> dict[str, object]:
    gamma = 1.0 / max(n_features, 1)
    models: dict[str, object] = {'ridge_std_a30': make_pipeline(StandardScaler(), Ridge(alpha=30)), 'ridge_std_a100': make_pipeline(StandardScaler(), Ridge(alpha=100)), 'ridge_std_a300': make_pipeline(StandardScaler(), Ridge(alpha=300)), 'ridge_std_a1000': make_pipeline(StandardScaler(), Ridge(alpha=1000)), 'enet_robust_a01_l02': make_pipeline(RobustScaler(), ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=10000, random_state=42)), 'enet_robust_a03_l02': make_pipeline(RobustScaler(), ElasticNet(alpha=0.3, l1_ratio=0.2, max_iter=10000, random_state=42))}
    if n_features <= 500:
        models['extra_trees'] = ExtraTreesRegressor(n_estimators=140, max_features=1.0, min_samples_leaf=6, random_state=42, n_jobs=4)
        models['gbrt_d2'] = GradientBoostingRegressor(n_estimators=180, learning_rate=0.02, max_depth=2, min_samples_leaf=10, random_state=42)
    if n_features <= 120:
        models['random_forest'] = RandomForestRegressor(n_estimators=160, max_features=1.0, min_samples_leaf=6, random_state=42, n_jobs=4)
    if n_features <= 220:
        models['svr_std_c3'] = make_pipeline(StandardScaler(), SVR(C=3.0, gamma='scale', epsilon=0.5))
        models['krr_rbf_a10'] = make_pipeline(StandardScaler(), KernelRidge(alpha=10.0, kernel='rbf', gamma=gamma))
    return models
