"""Предобработка и модели как в Прогноз_PM25.ipynb."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

BASE = ['pm25', 'latitude', 'longitude']
WEATHER_GROUPS = {
    'pressure_msl': ['pressure'],
    'wind_speed_100m': ['wind_speed_100m'],
    'shortwave_radiation': ['shortwave_radiation'],
    'cloud_cover_low': ['cloud_cover_low'],
    'soil_moisture_0_to_7cm': ['soil_moisture_0_to_7cm']
}
WEATHER_RAW = list(WEATHER_GROUPS)
WEATHER = [column for columns in WEATHER_GROUPS.values() for column in columns]
FEATURES = BASE + WEATHER
STATIC = ['latitude', 'longitude']
DYNAMIC = [name for name in FEATURES if name not in STATIC]
MODELS = ['Random Forest', 'Gradient Boosting', 'LSTM']
DEFAULT_BOUNDS = [55.5, 56.0, 37.5, 38.4]  # SOUTH, NORTH, WEST, EAST


def defaults(bounds=DEFAULT_BOUNDS):
    south, north, west, east = bounds
    zone = min(60, max(1, int(((west + east) / 2 + 180) // 6) + 1))
    epsg = (32600 if (south + north) / 2 >= 0 else 32700) + zone
    return dict(features=FEATURES.copy(), lookback=7, min_hours=18,
                dynamic_features=DYNAMIC.copy(), static_features=STATIC.copy(),
                flat_columns=flat_columns(), weather_groups=WEATHER_GROUPS,
                min_train_days=90, neighbor_k=3, idw_radius_m=15000,
                idw_power=2, bounds=list(bounds), crs_metric=f'EPSG:{epsg}',
                weather_model='era5', weather_grid_step_deg=0.25,
                export_interpolator='LINEAR', pm25_lower_limit=0.0, seed=42)


def metric_xy(frame, settings):
    from pyproj import Transformer
    project = Transformer.from_crs('EPSG:4326', settings['crs_metric'], always_xy=True)
    x, y = project.transform(frame['longitude'].to_numpy(), frame['latitude'].to_numpy())
    return np.column_stack([x, y])


def inside(frame, bounds):
    s, n, w, e = bounds
    return frame['latitude'].between(s, n) & frame['longitude'].between(w, e)


def clean_daily(raw, settings):
    daily = raw.copy()
    bad = daily['status'].eq('ok') & ~daily['pm25'].between(
        settings['pm25_lower_limit'], settings['pm25_upper_limit'])
    daily['pm25_original'] = daily['pm25'].where(bad)
    daily.loc[bad, 'pm25'] = np.nan
    daily.loc[bad, 'status'] = 'bad_data'
    return daily


def training_locations(raw, settings, valid_start):
    raw = raw.loc[inside(raw, settings['bounds'])].copy()
    train = raw[(raw['date'] < pd.Timestamp(valid_start)) & raw['status'].eq('ok')]
    if train.empty:
        raise ValueError('В обучающем периоде нет пригодных суточных измерений SDS011.')
    settings['pm25_upper_limit'] = float(train['pm25'].quantile(.995))
    daily = clean_daily(raw, settings)
    good = daily[daily['status'].eq('ok') & (daily['date'] < pd.Timestamp(valid_start))]
    locations = good.groupby('sensor_id').agg(latitude=('latitude', 'median'),
        longitude=('longitude', 'median'), train_days=('date', 'nunique')).reset_index()
    locations = locations[locations['train_days'] >= settings.get('min_train_days', 90)]
    if locations.empty:
        raise ValueError('Нет датчиков с минимум 90 пригодными днями в train. Увеличьте период или территорию.')
    return locations.reset_index(drop=True)


def prepare_panel(raw, locations, weather, start, end, settings):
    locations = locations[['sensor_id', 'latitude', 'longitude']].copy().sort_values('sensor_id')
    dates = pd.date_range(start, end, freq='D')
    daily = clean_daily(raw, settings)
    data = locations.merge(pd.DataFrame({'date': dates}), how='cross')
    daily = daily[['sensor_id', 'date', 'pm25', 'pm25_original']]
    data = data.merge(daily, on=['sensor_id', 'date'], how='left', validate='one_to_one')
    data = data.merge(weather[['sensor_id', 'date'] + WEATHER],
                      on=['sensor_id', 'date'], how='left', validate='one_to_one')
    data = data.sort_values(['sensor_id', 'date']).reset_index(drop=True)
    data['pm25_actual'] = data['pm25']
    data['neighbor_mean'] = np.nan
    data['neighbor_count'] = 0
    data['history_median'] = np.nan
    ids = locations['sensor_id'].to_numpy()
    xy = metric_xy(locations, settings)
    distance = cdist(xy, xy)
    series = data.pivot(index='date', columns='sensor_id', values='pm25_actual').sort_index()
    for i, sensor_id in enumerate(ids):
        near = pd.Series(distance[i], index=ids).drop(sensor_id).sort_values().index
        values = series[near]
        values = values.where(values.notna().cumsum(axis=1) <= settings['neighbor_k'])
        neighbor_mean = values.mean(axis=1)
        neighbor_count = values.count(axis=1)
        history = series[sensor_id].shift(1).rolling(settings['lookback'], min_periods=1).median()
        restored = pd.concat([history, neighbor_mean], axis=1).mean(axis=1)
        sensor_mask = data['sensor_id'] == sensor_id
        bad = sensor_mask & data['pm25_original'].notna() & data['pm25_actual'].isna()
        days = data.loc[sensor_mask, 'date']
        data.loc[sensor_mask, 'neighbor_mean'] = days.map(neighbor_mean)
        data.loc[sensor_mask, 'neighbor_count'] = days.map(neighbor_count)
        days_bad = data.loc[bad, 'date']
        data.loc[bad, 'history_median'] = days_bad.map(history)
        data.loc[bad, 'pm25'] = days_bad.map(restored)
    return data


def make_windows(data, settings):
    X, y, meta = [], [], []
    lookback = settings['lookback']
    for _, group in data.groupby('sensor_id'):
        group = group.sort_values('date')
        lags = [group[FEATURES].shift(lag).to_numpy(dtype='float32')
                for lag in range(lookback, 0, -1)]
        windows = np.stack(lags, axis=1)
        target = group['pm25_actual'].to_numpy(dtype='float32')
        mask = np.isfinite(target) & np.isfinite(windows).all(axis=(1, 2))
        X.append(windows[mask])
        y.append(target[mask])
        meta.append(group.loc[mask, ['sensor_id', 'date']])
    if not X or not sum(len(x) for x in X):
        raise ValueError('Нет полных семидневных окон с фактической целью.')
    return np.concatenate(X), np.concatenate(y), pd.concat(meta, ignore_index=True)


def forecast_windows(panel, target_day, settings):
    """В отличие от обучения, фактическое значение в целевые сутки НЕ требуется."""
    day = pd.Timestamp(target_day)
    days = pd.date_range(day - pd.Timedelta(days=settings['lookback']), day - pd.Timedelta(days=1))
    X, rows = [], []
    for _, group in panel.groupby('sensor_id'):
        last = group.set_index('date').reindex(days)
        arr = last[FEATURES].to_numpy(dtype='float32')
        if not np.isfinite(arr).all():
            continue
        row = group.iloc[0]
        X.append(arr)
        rows.append(dict(sensor_id=str(row.sensor_id), date=day,
                         latitude=row.latitude, longitude=row.longitude))
    if not X:
        raise ValueError('Нет датчиков с полными семью сутками PM2.5 и ERA5. Выберите другую дату; архив ERA5 публикуется с задержкой.')
    return np.asarray(X, dtype='float32'), pd.DataFrame(rows)


def flat_features(windows):
    dynamic = [FEATURES.index(name) for name in DYNAMIC]
    static = [FEATURES.index(name) for name in STATIC]
    flat = windows[:, :, dynamic].reshape(len(windows), -1)
    mean_7 = windows[:, :, FEATURES.index('pm25')].mean(axis=1)
    return np.column_stack([flat, windows[:, -1, static], mean_7])


def flat_columns(lookback=7):
    columns = [f'{name}_lag{lag}' for lag in range(lookback, 0, -1) for name in DYNAMIC]
    return columns + STATIC + ['pm25_mean_7']


def metrics(actual, prediction):
    return {'MAE': mean_absolute_error(actual, prediction),
            'RMSE': float(np.sqrt(mean_squared_error(actual, prediction))),
            'R²': r2_score(actual, prediction) if len(actual) >= 2 else np.nan}


def predict_windows(bundle, X):
    settings = bundle['settings']
    if not np.isfinite(X).all():
        raise ValueError('Во входных признаках остались пропуски или бесконечные значения.')
    if settings['model'] == 'Naive':
        return np.maximum(X[:, -1, FEATURES.index('pm25')], 0)
    if settings['model'] == 'LSTM':
        scalers = bundle['scalers']
        transformed = scalers['x_scaler'].transform(X.reshape(-1, len(FEATURES)))
        transformed = transformed.reshape(X.shape).astype('float32')
        output = bundle['model'].predict(transformed, verbose=0)
        return np.maximum(scalers['y_scaler'].inverse_transform(output).ravel(), 0)
    return np.maximum(bundle['model'].predict(flat_features(X)), 0)


def train_selected(data, locations, settings, name, valid_start, test_start, seed=42, notify=lambda x: None):
    X, y, meta = make_windows(data, settings)
    dates = meta['date']
    train = (dates < pd.Timestamp(valid_start)).to_numpy()
    val = ((dates >= pd.Timestamp(valid_start)) & (dates < pd.Timestamp(test_start))).to_numpy()
    test = (dates >= pd.Timestamp(test_start)).to_numpy()
    if min(train.sum(), val.sum(), test.sum()) < 2:
        raise ValueError(f'Недостаточно окон: train={train.sum()}, validation={val.sum()}, test={test.sum()}. Измените период или область.')
    settings['sample_counts'] = {
        split: {'windows': int(mask.sum()), 'days': int(dates[mask].nunique())}
        for split, mask in [('train', train), ('validation', val), ('test', test)]
    }
    settings.update(model=name, validation_start=str(valid_start), valid_start=str(valid_start),
                    test_start=str(test_start), seed=int(seed),
                    fill_values={name: float(np.median(X[train, :, i]))
                                 for i, name in enumerate(FEATURES)})
    bundle = dict(settings=settings.copy(), locations=locations.copy())
    notify(f'Окна: train {train.sum()}, validation {val.sum()}, test {test.sum()}. Обучение {name}…')
    if name == 'LSTM':
        from tensorflow import keras
        from tensorflow.keras import layers
        keras.utils.set_random_seed(seed)
        x_scaler = StandardScaler().fit(X[train].reshape(-1, len(FEATURES)))
        y_scaler = StandardScaler().fit(y[train].reshape(-1, 1))
        X_scaled = x_scaler.transform(X.reshape(-1, len(FEATURES))).reshape(X.shape).astype('float32')
        y_scaled = y_scaler.transform(y.reshape(-1, 1)).ravel().astype('float32')
        model = keras.Sequential([keras.Input(shape=(settings['lookback'], len(FEATURES))),
            layers.LSTM(16), layers.Dropout(.3), layers.Dense(8, activation='relu'), layers.Dense(1)])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=.0003), loss='mse')
        model.fit(X_scaled[train], y_scaled[train], validation_data=(X_scaled[val], y_scaled[val]),
                  epochs=20, batch_size=128, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
        bundle['scalers'] = {'x_scaler': x_scaler, 'y_scaler': y_scaler}
    else:
        model = (RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=3,
                                      random_state=seed, n_jobs=2) if name == 'Random Forest'
                 else GradientBoostingRegressor(n_estimators=200, learning_rate=.05, max_depth=3, random_state=seed))
        model.fit(flat_features(X[train]), y[train])
    bundle['model'] = model
    naive = X[:, -1, FEATURES.index('pm25')]
    results = {}
    for split, mask in [('validation', val), ('test', test)]:
        pred = predict_windows(bundle, X[mask])
        results[split] = pd.DataFrame({name: metrics(y[mask], pred),
                                      'Naive': metrics(y[mask], naive[mask])}).T
        if split == 'test':
            reference = meta.loc[mask].reset_index(drop=True).copy()
            reference['actual'] = y[mask]
            reference['prediction'] = pred
            reference['naive'] = naive[mask]
            reference['error'] = pred - y[mask]
            reference = reference.merge(locations[['sensor_id','latitude','longitude']], on='sensor_id')
    bundle.update(reference=reference, validation_metrics=results['validation'], test_metrics=results['test'])
    control_day = reference.groupby('date')['sensor_id'].nunique().idxmax()
    control_mask = test & dates.eq(control_day).to_numpy()
    control_ref = reference.set_index(['sensor_id', 'date'])['prediction']
    control_meta = meta.loc[control_mask]
    expected = control_ref.reindex(pd.MultiIndex.from_frame(control_meta[['sensor_id','date']])).to_numpy()
    bundle['control'] = dict(X=X[control_mask], prediction=expected,
                             date=np.array(str(control_day.date())),
                             sensor_id=control_meta['sensor_id'].astype(str).to_numpy(dtype=str))
    return bundle


def save_bundle(bundle, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    s = bundle['settings']
    if s['model'] == 'LSTM':
        bundle['model'].save(path / 'model.keras')
        joblib.dump(bundle['scalers'], path / 'scalers.joblib')
    elif s['model'] != 'Naive':
        joblib.dump(bundle['model'], path / 'model.joblib')
    (path / 'settings.json').write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
    bundle['locations'].to_csv(path / 'sensors_used.csv', index=False)
    bundle['reference'].to_csv(path / 'test_predictions.csv', index=False)
    for key in ['validation_metrics','test_metrics']:
        bundle[key].to_csv(path / f'{key}.csv')
    if 'control' in bundle:
        np.savez_compressed(path / 'control_input.npz', **bundle['control'])
    return path


def load_bundle(path):
    path = Path(path)
    settings = json.loads((path / 'settings.json').read_text(encoding='utf-8'))
    if settings['features'] != FEATURES or settings['lookback'] != 7:
        raise ValueError('Ожидаются 7 суток и 8 признаков нового ноутбука. Используйте новые артефакты.')
    if settings.get('flat_columns') != flat_columns():
        raise ValueError('Порядок входных столбцов модели не соответствует новому ноутбуку.')
    locations = pd.read_csv(path / 'sensors_used.csv', dtype={'sensor_id': str})
    bundle = dict(settings=settings, locations=locations, path=path)
    if settings['model'] == 'LSTM':
        from tensorflow import keras
        bundle['model'] = keras.models.load_model(path / 'model.keras', compile=False)
        bundle['scalers'] = joblib.load(path / 'scalers.joblib')
    elif settings['model'] != 'Naive':
        bundle['model'] = joblib.load(path / 'model.joblib')
        if bundle['model'].n_features_in_ != len(flat_columns()):
            raise ValueError('Сохранённая модель ожидает другой набор признаков. Повторно выполните ноутбук.')
    for key, filename in [('reference','test_predictions.csv'),('validation_metrics','validation_metrics.csv'),('test_metrics','test_metrics.csv')]:
        if (path / filename).exists():
            bundle[key] = (pd.read_csv(path / filename, parse_dates=['date'], dtype={'sensor_id': str})
                           if key == 'reference' else pd.read_csv(path / filename, index_col=0))
    return bundle


def interpolate(source_xy, values, query_xy, settings):
    distances = cdist(np.atleast_2d(query_xy), source_xy)
    values = np.asarray(values, dtype=float)
    results = np.full(len(distances), np.nan)
    for i, dist in enumerate(distances):
        order = np.argsort(dist)
        order = order[dist[order] <= settings['idw_radius_m']][:settings['neighbor_k']]
        if len(order) and dist[order[0]] < .001:
            results[i] = values[order[0]]
            continue
        if len(order) < 2:
            continue
        weights = 1 / dist[order] ** settings['idw_power']
        results[i] = np.average(values[order], weights=weights)
    return results


def make_grid(points, settings, column='prediction', cells=45):
    s, n, w, e = settings['bounds']
    lat_edges = np.linspace(s, n, cells + 1)
    lon_edges = np.linspace(w, e, cells + 1)
    lon, lat = np.meshgrid((lon_edges[:-1] + lon_edges[1:]) / 2,
                           (lat_edges[:-1] + lat_edges[1:]) / 2)
    grid = pd.DataFrame({'latitude': lat.ravel(), 'longitude': lon.ravel()})
    sources = points[np.isfinite(points[column])].reset_index(drop=True)
    grid['pm25'] = interpolate(metric_xy(sources, settings), sources[column],
                               metric_xy(grid, settings), settings)
    return grid, lat_edges, lon_edges
