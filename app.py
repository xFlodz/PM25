"""Streamlit: запрос прогноза и обучение на своей территории."""
import io
import json
import os
import uuid
import zipfile
import html
from pathlib import Path
from datetime import date, timedelta, datetime, timezone

import folium
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from branca.colormap import linear
from branca.element import Element
from folium.plugins import Draw
from streamlit_folium import st_folium

from core import (MODELS, DEFAULT_BOUNDS, defaults, prepare_panel, training_locations, forecast_windows,
                  predict_windows, train_selected, save_bundle, load_bundle, make_grid)
from sources import Sources

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get('PM25_ARTIFACTS_DIR', str(BASE_DIR / 'artifacts')))
CACHE = Path(os.environ.get('PM25_CACHE_DIR', str(BASE_DIR / '.data_cache')))
ESRI_CREDITS = '.'
st.set_page_config(page_title='Прогноз PM2.5', layout='wide', initial_sidebar_state='expanded')
st.markdown(f'<style>{(BASE_DIR / "style.css").read_text(encoding="utf-8")}</style>',
            unsafe_allow_html=True)


def map_style(m):
    m.get_root().header.add_child(Element("""
        <style>
        .leaflet-container {font: 13px Arial, sans-serif; background: #e7ebee;}
        .leaflet-control-layers, .leaflet-bar {
            border: 1px solid #c9d1da !important;
            border-radius: 3px !important;
            box-shadow: 0 1px 3px rgba(0,0,0,.15) !important;
        }
        .leaflet-control-layers-expanded {padding: 8px 10px;}
        .legend {background: #fff !important; padding: 4px 8px;
                 border: 1px solid #c9d1da; border-radius: 3px;}
        .leaflet-tooltip {border-radius: 3px; white-space: normal;}
        </style>
    """))

def map_base(bounds, notebook=False, draw_bounds=True):
    south, north, west, east = bounds
    m = folium.Map(
        location=[(south + north) / 2, (west + east) / 2],
        tiles=None, zoom_start=11 if notebook else 10,
        control_scale=not notebook,
        attribution_control=not notebook,
        zoom_snap=0.25 if notebook else 1
    )
    folium.TileLayer(
        'https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        name='Esri World Imagery', attr=ESRI_CREDITS, control=False
    ).add_to(m)
    bounds = [[south, west], [north, east]]
    if draw_bounds:
        folium.Rectangle(
            bounds, color='red' if notebook else '#A7D5FF',
            weight=3 if notebook else 2, fill=False
        ).add_to(m)
    if notebook:
        m.fit_bounds(bounds, padding=(12, 12))
    else:
        m.fit_bounds(bounds)
        map_style(m)
    return m


def forecast_map(points, settings, day, opacity):
    m = map_base(settings['bounds'], notebook=True)

    # Цветовая шкала только по прогнозу — как в блокноте.
    scale = linear.YlOrRd_09.scale(0, max(1., float(points['prediction'].max())))
    scale.caption = f'PM2.5 {day:%Y-%m-%d}'

    grid, lat_edges, lon_edges = make_grid(points, settings, 'prediction')
    # Одна GeoJSON-коллекция вместо тысяч отдельных объектов Folium.
    features = []
    for k, row in grid.iterrows():
        if not np.isfinite(row.pm25):
            continue
        i, j = divmod(k, len(lon_edges) - 1)
        x1, x2 = float(lon_edges[j]), float(lon_edges[j + 1])
        y1, y2 = float(lat_edges[i]), float(lat_edges[i + 1])
        features.append({
            'type': 'Feature',
            'geometry': {'type': 'Polygon', 'coordinates': [
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]
            ]},
            'properties': {'value': f'{row.pm25:.1f}', 'color': scale(row.pm25)}
        })
    if features:
        folium.GeoJson(
            {'type': 'FeatureCollection', 'features': features},
            control=False,
            style_function=lambda feature: {
                'stroke': False,
                'fillColor': feature['properties']['color'],
                'fillOpacity': opacity
            },
            tooltip=folium.GeoJsonTooltip(fields=['value'], aliases=['IDW:'])
        ).add_to(m)

    for row in points.itertuples():
        tip = f'{html.escape(str(row.sensor_id))}<br>Прогноз: {row.prediction:.1f}'
        actual = getattr(row, 'actual', np.nan)
        if np.isfinite(actual):
            tip += f'<br>Факт: {actual:.1f}'
        folium.CircleMarker(
            [row.latitude, row.longitude], radius=1,
            color='cyan', fill=True, tooltip=tip
        ).add_to(m)

    scale.add_to(m)
    return m, grid


def render_forecast_map(m, height):
    components.html(m.get_root().render(), height=height, scrolling=False)


def find_artifacts():
    paths=set()
    for root in [ARTIFACTS, BASE_DIR/'pm25_artifacts_simple', Path.cwd()/'pm25_artifacts_simple']:
        if (root/'settings.json').exists(): paths.add(root.resolve())
        if root.exists():
            paths.update(p.parent.resolve() for p in root.rglob('settings.json'))
    return sorted(paths,key=str)


def model_labels(paths):
    labels = {}
    primary = ARTIFACTS.resolve()
    for path in paths:
        try:
            settings = json.loads((path / 'settings.json').read_text(encoding='utf-8'))
            if path == primary:
                labels[path] = f"Базовая модель ({settings['model']})"
            else:
                labels[path] = settings.get('display_name') or f"{settings['model']} - {path.name}"
        except (OSError, ValueError, KeyError):
            labels[path] = path.name
    return labels


@st.cache_resource
def cached_bundle(path, signature):
    return load_bundle(Path(path))


def bundle_for(path):
    stamp=tuple(sorted((p.name,p.stat().st_mtime_ns) for p in Path(path).iterdir() if p.is_file()))
    return cached_bundle(str(path),stamp)


def get_forecast(bundle, day, status_slot):
    s = bundle['settings']
    locations = bundle['locations']
    day = pd.Timestamp(day)
    history_start = (day - pd.Timedelta(days=2 * s['lookback'])).date()
    input_start = (day - pd.Timedelta(days=s['lookback'])).date()
    end = (day - pd.Timedelta(days=1)).date()

    client = Sources(CACHE, fast=True)
    status_slot.info('Получаем данные SENSOTO...')
    raw = client.measurements(locations, history_start, end, s)
    status_slot.info('Получаем данные Open-Meteo...')
    weather = client.weather(locations, input_start, end, s)
    panel = prepare_panel(raw, locations, weather, history_start, end, s)
    X, points = forecast_windows(panel, day, s)
    points['prediction'] = predict_windows(bundle, X)

    # Если в ноутбуке есть факт на эту дату, показываем его только на карте.
    ref = bundle.get('reference')
    if ref is not None and 'actual' in ref:
        actual = ref.loc[ref.date.eq(day), ['sensor_id', 'actual']]
        points = points.merge(actual, on='sensor_id', how='left')
    return points, client.warnings


def metric_table(frame):
    names = {'selected': 'Выбранная модель', 'naive': 'Базовый прогноз',
             'Naive': 'Базовый прогноз'}
    display = (frame.rename(index=names, columns={'R2': 'R²'})[['MAE', 'RMSE', 'R²']]
               .rename_axis('Модель').reset_index())
    st.markdown(display.to_html(index=False, border=0, classes='metric-table',
                               float_format=lambda x: f'{x:.3f}', na_rep='—'),
                unsafe_allow_html=True)


def show_forecast(points, settings, day, archived=False):
    source = 'Прогноз' if archived else 'Прогноз'
    st.caption(f'{source} - {day:%d.%m.%Y} - {len(points)} датчиков')
    m, grid = forecast_map(points, settings, day, .60)
    render_forecast_map(m, height=640)
    if not grid.pm25.notna().any():
        st.warning('Недостаточно соседних датчиков для IDW. На карте показаны точки прогнозов.')


def forecast_page():
    st.title('Прогноз PM2.5', anchor=False)
    paths = find_artifacts()
    if not paths:
        st.info('Поместите модель в artifacts/ или обучите её в разделе «Обучение».')
        return
    # Модель, дата и кнопка находятся в одной строке.
    labels = model_labels(paths)
    primary = ARTIFACTS.resolve()
    date_col, model_col, button_col = st.columns([1.25, 1.4, 1], vertical_alignment='bottom')
    path = model_col.selectbox(
        'Модель', paths,
        index=paths.index(primary) if primary in paths else 0,
        format_func=labels.__getitem__,
        key='forecast_model'
    )
    try:
        bundle = bundle_for(path)
    except Exception as exc:
        st.error(f'Модель не удалось загрузить: {exc}')
        return

    settings = bundle['settings']
    ref = bundle.get('reference')
    first = pd.Timestamp(settings.get('test_start', settings['start'])).date()
    today = datetime.now(timezone.utc).date()
    suggested = (ref.groupby('date')['sensor_id'].nunique().idxmax().date()
                 if ref is not None and not ref.empty else first)
    last = max(today, suggested, first)

    day = date_col.date_input(
        'Дата прогноза', value=min(last, max(first, suggested)),
        min_value=first, max_value=last, key=f'date_{path}',
        format='DD.MM.YYYY'
    )
    submitted = button_col.button('Получить прогноз', type='primary',
                                  use_container_width=True)

    status_slot = st.empty()
    map_slot = st.empty()

    if submitted:
        st.session_state.pop('forecast_result', None)
        archive = ref.loc[ref.date.eq(pd.Timestamp(day))].copy() if ref is not None else pd.DataFrame()
        # Не заставляем ждать пустого экрана, если дата уже рассчитана в ноутбуке.
        # Архивная карта подписана и заменяется только после успешного нового расчёта.
        if not archive.empty:
            with map_slot.container():
                show_forecast(archive, settings, day, archived=True)
            st.session_state['forecast_result'] = (str(path), str(day), archive, True, None)
        try:
            points, warnings = get_forecast(bundle, day, status_slot)

            with map_slot.container():
                show_forecast(points, settings, day)

            warning = (
                'Прогноз построен по доступным данным. ' + ' '.join(warnings)
                if warnings else None
            )

            st.session_state['forecast_result'] = (
                str(path), str(day), points, False, warning
            )

            if warning:
                status_slot.warning(warning)
            else:
                status_slot.empty()
        except Exception as exc:
            message = f'Новый расчёт не выполнен: {exc}'
            if not archive.empty:
                message += ' На карте оставлен сохранённый прогноз.'
                st.session_state['forecast_result'] = (str(path), str(day), archive, True, message)
            status_slot.warning(message)
        return

    saved = st.session_state.get('forecast_result')
    if saved and saved[0] == str(path) and saved[1] == str(day):
        _, _, points, archived, warning = saved
        if warning:
            status_slot.warning(warning)
        with map_slot.container():
            show_forecast(points, settings, day, archived)


def bounds_from_drawings(drawings):
    """Границы последнего нарисованного прямоугольника, если он имеется."""
    for drawing in reversed(drawings or []):
        geometry = drawing.get('geometry', {})
        if geometry.get('type') != 'Polygon':
            continue
        coords = np.asarray(geometry['coordinates'][0], dtype=float)
        if coords.ndim != 2 or coords.shape[0] < 4 or coords.shape[1] < 2:
            continue
        return [
            float(coords[:, 1].min()), float(coords[:, 1].max()),
            float(coords[:, 0].min()), float(coords[:, 0].max())
        ]
    return None


def choose_bounds():
    st.subheader('Территория исследования', anchor=False)

    # DEFAULT_BOUNDS задаёт только начальное положение камеры, а не выбранную зону.
    m = map_base(DEFAULT_BOUNDS, draw_bounds=False)
    Draw(
        export=False,
        show_geometry_on_click=False,
        draw_options={
            'polyline': False, 'polygon': False, 'circle': False,
            'marker': False, 'circlemarker': False, 'rectangle': True
        },
        edit_options={'edit': True, 'remove': True}
    ).add_to(m)

    # Новый прямоугольник заменяет предыдущий до передачи списка в Streamlit.
    m.on(**{'draw:created': folium.JsCode("""
        function (event) {
            const drawings = window.drawnItems;
            if (!drawings) return;
            drawings.getLayers().forEach(function (layer) {
                if (layer !== event.layer) drawings.removeLayer(layer);
            });
        }
    """)})

    picked = st_folium(
        m, height=475, use_container_width=True,
        returned_objects=['all_drawings'], key='training_region_picker'
    )
    bounds = bounds_from_drawings(picked.get('all_drawings'))
    if bounds is not None:
        south, north, west, east = bounds
    return bounds


def training_page():
    st.title('Обучение модели', anchor=False)
    st.caption('Выберите область и модель')
    territory, params = st.columns([3, 2], gap='large')
    with territory:
        bounds = choose_bounds()
    # ERA5 — архив, поэтому оставляем 7 дней запаса от текущей даты UTC.
    end = datetime.now(timezone.utc).date() - timedelta(days=7)
    test_year = end.year if end >= date(end.year, 2, 1) else end.year - 1
    min_date = end - timedelta(days=6*366)
    with params:
        st.subheader('Параметры обучения', anchor=False)
        model = st.selectbox('Модель', MODELS)
        model_name = st.text_input('Название модели', max_chars=80,
                                   placeholder='введи название').strip()
        start = st.date_input('Начало обучения', date(test_year-4, 1, 1),
                              min_value=min_date, max_value=end, format='DD.MM.YYYY')
        valid = st.date_input('Начало валидации', date(test_year-1, 1, 1),
                              min_value=min_date, max_value=end, format='DD.MM.YYYY')
        test = st.date_input('Начало тестирования', date(test_year, 1, 1),
                             min_value=min_date, max_value=end, format='DD.MM.YYYY')
        st.caption(f'Конец периода {end:%d.%m.%Y}')
        submitted = st.button('Загрузить данные и обучить', type='primary',
                              use_container_width=True, disabled=bounds is None)

    status_line = st.empty()
    results_slot = st.empty()

    if submitted:
        # Немедленно убираем предыдущие результаты до долгих запросов.
        st.session_state.pop('trained', None)
        results_slot.empty()
        if bounds is None:
            st.error('Сначала выделите область на карте.')
            return
        s, n, w, e = bounds
        if not (-80 <= s < n <= 84 and -180 <= w < e <= 180 and n-s <= 3 and e-w <= 3):
            st.error('Задайте корректную компактную область (до 3° по каждой оси).')
            return
        if not model_name:
            st.error('Введите название модели.')
            return
        existing_names = {label.casefold() for label in model_labels(find_artifacts()).values()}
        if model_name.casefold() in existing_names | {'модель по умолчанию', '(модель по умолчанию)'}:
            st.error('Модель с таким названием уже есть. Выберите другое название.')
            return
        if not (start < valid < test <= end and (valid-start).days >= 90 and (end-start).days <= 6*366):
            st.error('Нужны последовательные периоды train, validation и test; train не менее 90 суток, общий период до 6 лет.')
            return
        client = None
        try:
            status_line.write('Получаем данные SENSOTO')
            settings=defaults(bounds)
            settings.update(start=str(start), end=str(end), display_name=model_name,
                            validation_start=str(valid), test_start=str(test))
            client=Sources(CACHE, notebook_paths=[
                BASE_DIR/'archive_daily.csv',
                BASE_DIR/'pm25_data',
                BASE_DIR.parent/'pm25_data'
            ])
            catalog=client.search(start,end,bounds)
            raw=client.measurements(catalog,start,end,settings)
            settings['sensoto_download_warnings'] = client.warnings.copy()
            loc=training_locations(raw,settings,valid)
            status_line.write('Получение данных open-meteo')
            weather=client.weather(loc,start,end,settings)
            status_line.write('Обучение модели')
            panel=prepare_panel(raw,loc,weather,start,end,settings)
            bundle=train_selected(panel,loc,settings,model,valid,test)
            out=ARTIFACTS/('region_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
            save_bundle(bundle,out)
            st.session_state['trained']=out
        except Exception as exc:
            if client is not None and client.warnings:
                st.warning('Часть данных SENSOTO недоступна. ' + ' '.join(client.warnings))
            st.error(f'Ошибка получения данных или обучения: {exc}')
        finally:
            status_line.empty()
    trained=st.session_state.get('trained')
    if trained:
        with results_slot.container():
            # Поддерживаем и состояние сессии предыдущей версии приложения.
            out = trained[0] if isinstance(trained, tuple) else trained
            bundle=bundle_for(out)
            warnings = bundle['settings'].get('sensoto_download_warnings', [])
            if warnings:
                counts = bundle['settings'].get('sample_counts', {})
                coverage = ' - '.join(f'{split}: {count["windows"]} окон за {count["days"]} суток'
                                      for split, count in counts.items())
                st.warning('Обучение выполнено по успешно полученным измерениям. '
                           'Неудачные выгрузки оставлены пропусками. ' + ' '.join(warnings) +
                           (f'\n\nИспользовано: {coverage}. Метрики рассчитаны по доступным окнам.' if coverage else ''))
            st.subheader('Качество модели', anchor=False)
            c1,c2=st.columns(2)
            with c1:
                st.subheader('Валидационная выборка', anchor=False)
                metric_table(bundle['validation_metrics'])
            with c2:
                st.subheader('Тестовая выборка', anchor=False)
                metric_table(bundle['test_metrics'])
            ref=bundle['reference']
            day=ref.groupby('date').sensor_id.nunique().idxmax()
            points=ref[ref.date.eq(day)].copy()
            m,grid=forecast_map(points,bundle['settings'],day.date(),.60)
            st.subheader('Карта результатов обучения', anchor=False)
            st.caption(f'Прогноз на {day:%d.%m.%Y}')
            render_forecast_map(m, height=560)
            archive=io.BytesIO()
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
                for p in out.iterdir():
                    if p.is_file(): z.write(p,p.name)
            st.download_button('Скачать обученную модель и результаты ZIP',archive.getvalue(),out.name+'.zip','application/zip')


with st.sidebar:
    st.markdown('### PM2.5')
    st.caption('Прогноз частиц в воздухе')
    st.divider()
    mode = st.radio('Раздел', ['Прогноз', 'Обучение'], label_visibility='collapsed')
    st.divider()
if mode == 'Прогноз':
    forecast_page()
else:
    training_page()
