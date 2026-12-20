"""Запросы к SENSOTO и Open-Meteo. Кэш по точным параметрам запроса."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout, as_completed
from collections import defaultdict, deque
import hashlib
import json
import time
import os
import tempfile
import numpy as np
import pandas as pd
from core import WEATHER, WEATHER_RAW, inside

SEARCH_URL = 'https://api.sensoto.io/v1/index/sensors/search'
EXPORT_URL = 'https://api.sensoto.io/v1/export/measurements'
WEATHER_URL = 'https://archive-api.open-meteo.com/v1/archive'
DAILY_COLUMNS = ['date','pm25','n_hours','status','sensor_id','latitude','longitude']

class Sources:
    def __init__(self, cache_dir, refresh=False, notify=lambda x: None, fast=False,
                 notebook_paths=()):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.notify = notify
        self.log = []
        self.fast = fast
        self.warnings = []
        self.notebook_paths = tuple(Path(p) for p in notebook_paths)

    def cache_path(self, method, url, payload):
        key = hashlib.sha256(json.dumps([method,url,payload], sort_keys=True).encode()).hexdigest()
        return self.cache / (key + '.bin')

    def notebook_daily(self, sensors, start, end, settings):
        """Переиспользуем суточный архив того же блокнота, если он имеется."""
        empty = pd.DataFrame(columns=DAILY_COLUMNS)
        if self.fast or self.refresh or settings['min_hours'] != 18 or settings.get('export_interpolator', 'LINEAR') != 'LINEAR':
            return empty
        files = set()
        for path in self.notebook_paths:
            if path.is_file() and path.name == 'archive_daily.csv':
                files.add(path.resolve())
            elif path.is_dir():
                files.update(p.resolve() for p in path.rglob('archive_daily.csv'))
        ids = sensors['sensor_id'].astype(str)
        best = empty
        for path in sorted(files):
            try:
                frame = pd.read_csv(path, usecols=DAILY_COLUMNS, dtype={'sensor_id': str},
                                    parse_dates=['date'])
                frame = frame[frame['sensor_id'].isin(ids) & frame['date'].between(start, end)]
                if frame.duplicated(['sensor_id', 'date']).any():
                    continue
                if not frame['status'].isin(['ok', 'low_coverage']).all():
                    continue
                if len(frame) > len(best):
                    best = frame
            except (OSError, ValueError, TypeError) as exc:
                print(f'Локальный архив пропущен: {path.name}: {exc}', flush=True)
        if not best.empty:
            print(f'В архиве блокнота найдено {len(best)} ранее полученных строк датчик–дата.', flush=True)
        return best

    def request(self, method, url, payload, kind, timeout=120, bulk=False):
        import requests
        training_sensoto = not self.fast and kind.startswith('SENSOTO')
        details = (f"{len(payload['sensors'])} датчиков, {payload['resampling']}"
                   if kind == 'SENSOTO export' else
                   str(payload.get('filters', {}).get('date_range', ''))
                   if kind == 'SENSOTO search' else '')
        path = self.cache_path(method, url, payload)
        diagnostic = training_sensoto and kind == 'SENSOTO export'
        if diagnostic and bulk:
            # Точные параметры для сравнения одного и того же запроса в Colab.
            diagnostic_path = self.cache / 'sensoto_last_bulk_payload.json'
            diagnostic_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'SENSOTO export: параметры общей выгрузки сохранены в {diagnostic_path.resolve()}', flush=True)
        cached = path.exists() and not self.refresh
        if cached:
            body = path.read_bytes()
            if training_sensoto:
                print(f'{kind}: из кэша ({details})', flush=True)
        else:
            # Общий запрос при обучении имеет такой же timeout, как в блокноте.
            # Прогноз и резервные короткие запросы сохраняют прежние ограничения.
            attempts = 1 if self.fast or training_sensoto else 3
            if diagnostic and bulk:
                limit = timeout
            else:
                limit = (8, min(timeout, 45)) if self.fast or training_sensoto else timeout
            started = time.monotonic()
            if training_sensoto:
                print(f'{kind}: отправлен запрос ({details}), timeout={limit}', flush=True)
            for attempt in range(attempts):
                phase = 'соединение / ожидание заголовков'
                downloaded = 0
                try:
                    kwargs = {'json': payload} if method == 'POST' else {'params': payload}
                    # stream=True позволяет различить ожидание ответа сервера
                    # и обрыв при передаче уже сформированного ZIP.
                    if diagnostic:
                        kwargs['stream'] = True
                    response = requests.request(method, url, **kwargs, timeout=limit)
                    if diagnostic:
                        with response:
                            print(f'{kind}: заголовки HTTP {response.status_code} за '
                                  f'{time.monotonic()-started:.1f} с; '
                                  f'Content-Length={response.headers.get("Content-Length", "не указан")}; '
                                  f'Content-Type={response.headers.get("Content-Type", "не указан")} '
                                  f'({details})', flush=True)
                            if response.status_code < 400:
                                phase = 'чтение архива'
                                content = bytearray()
                                for chunk in response.iter_content(chunk_size=65536):
                                    content.extend(chunk)
                                    downloaded = len(content)
                                body = bytes(content)
                                print(f'{kind}: архив получен, {downloaded/1024/1024:.2f} МБ '
                                      f'за {time.monotonic()-started:.1f} с ({details})', flush=True)
                except requests.exceptions.RequestException as exc:
                    if training_sensoto:
                        print(f'{kind}: {type(exc).__name__}: {exc!r}; '
                              f'через {time.monotonic()-started:.1f} с; этап: {phase}; '
                              f'получено {downloaded} байт ({details})', flush=True)
                        raise RuntimeError(f'{kind}: {type(exc).__name__}: {exc} '
                                           f'(этап: {phase}, получено {downloaded} байт).') from exc
                    if isinstance(exc, requests.exceptions.Timeout):
                        raise RuntimeError(f'{kind}: сервер не ответил вовремя. Повторите запрос позже.') from exc
                    raise
                if response.status_code not in (429, 502, 503, 504) or attempt == attempts - 1:
                    break
                self.notify(f'{kind}: временный лимит/сбой API, повтор через 60 секунд.')
                time.sleep(60)
            if training_sensoto and not diagnostic:
                print(f'{kind}: HTTP {response.status_code} за {time.monotonic()-started:.1f} с ({details})', flush=True)
            if (self.fast or training_sensoto) and response.status_code >= 400:
                raise RuntimeError(f'{kind}: API вернуло HTTP {response.status_code} ({details}).')
            response.raise_for_status()
            if not diagnostic:
                body = response.content
            # В кэш помещаем только ожидаемые форматы.
            if kind == 'SENSOTO export':
                with ZipFile(BytesIO(body)) as z:
                    for member in ('measurements.csv','devices.json','sensors.json'):
                        z.getinfo(member)
            else:
                json.loads(body)
            # Атомарное обновление кэша при параллельных запросах пользователей.
            with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as tmp:
                tmp.write(body)
            os.replace(tmp.name, path)
        self.log.append({'источник': kind, 'получено UTC':
                         datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec='seconds'),
                         'кэш': cached})
        return body

    def collect(self, jobs, fetch, label, parallel=False):
        """Отображаем число действительно завершённых выгрузок, включая кэш."""
        total = len(jobs)
        self.notify(f'{label}: 0/{total} получено…')
        if not self.fast and not parallel:
            parts = []
            for job in jobs:
                parts.append(fetch(job))
                self.notify(f'{label}: {len(parts)}/{total} получено')
            return parts

        if not self.fast:
            # Доступные интервалы сохраняем даже при отдельных сетевых
            # сбоях. Данные не дорисовываем: отсутствующие сутки останутся
            # пропусками, а модель проверит пригодность окон.
            parts = [None] * total
            pool = ThreadPoolExecutor(max_workers=3)
            futures = {pool.submit(fetch, job): i for i, job in enumerate(jobs)}
            received = 0
            errors = []
            deadline_reached = False
            try:
                for future in as_completed(futures, timeout=150):
                    try:
                        parts[futures[future]] = future.result()
                        received += 1
                    except Exception as exc:
                        errors.append(str(exc))
                    print(f'{label}: получено {received}/{total}, ошибок {len(errors)}', flush=True)
            except FuturesTimeout:
                deadline_reached = True
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            if received < total:
                warning = (f'{label}: получено {received} из {total} частей; '
                           f'{total-received} не использованы.')
                if deadline_reached:
                    warning += ' Истекло время ожидания выгрузки (150 секунд).'
                if errors:
                    warning += f' Первая ошибка: {errors[0]}'
                self.warnings.append(warning)
            return [part for part in parts if part is not None]

        # Запросы небольшими пачками параллельно; Streamlit обновляется
        # только из основного потока, не из сетевых потоков.
        parts = [None] * total
        errors = []
        received = 0
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(fetch, job): i for i, job in enumerate(jobs)}
            for done, future in enumerate(as_completed(futures), 1):
                try:
                    parts[futures[future]] = future.result()
                    received += 1
                except Exception as exc:
                    errors.append(str(exc))
                self.notify(f'{label}: {received}/{total} получено, завершено {done}/{total}')

        if errors:
            message = f'{label}: {len(errors)} из {total} запросов не выполнено. {errors[0]}'
            if not received:
                raise RuntimeError(message)
            self.warnings.append(message)
        return [part for part in parts if part is not None]


    def search(self, start, end, bounds):
        s,n,w,e = bounds
        payload = {'aggregation':'NONE',
          'fields':['device_code','elevation','forecast_offset','geometry','network_code',
                    'organization','phenomenon_code','sampl_interval','sensor_code','topic_code','value_aggregation'],
          'filters':{'date_range':{'min':str(start),'max':str(end)},'days_with_data':5,
                     'geo_bbox':{'top_left':{'lat':n,'lon':w},'bottom_right':{'lat':s,'lon':e}}}}
        self.notify('Поиск датчиков SENSOTO…')
        frame = pd.json_normalize(json.loads(self.request('POST', SEARCH_URL, payload, 'SENSOTO search',90)))
        if frame.empty:
            raise ValueError('SENSOTO не нашёл датчиков в выбранной области и периоде.')
        sensors = frame[(frame['organization']=='open') & (frame['network_code']=='luftdaten-info')
            & (frame['phenomenon_code']=='concentration_of_pm2_5_in_air')
            & frame['sensor_code'].str.upper().eq('P2') & frame['geometry.type'].eq('Point')].copy()
        sensors['longitude'] = sensors['geometry.coordinates'].str[0].astype(float)
        sensors['latitude'] = sensors['geometry.coordinates'].str[1].astype(float)
        sensors['sensor_id'] = sensors['device_code'].astype(str)
        sensors = sensors.loc[inside(sensors,bounds)].drop_duplicates('sensor_id').sort_values('sensor_id')
        if sensors.empty:
            raise ValueError('Нет подходящих каналов PM2.5 Sensor.Community.')
        return sensors[['sensor_id','latitude','longitude','network_code','organization']]

    def measurements(self, sensors, start, end, settings, batch_size=40):
        sensors = sensors.copy().sort_values('sensor_id').reset_index(drop=True)
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        hours = int((end-start).days+1)*24
        if hours <= 0 or sensors.empty:
            raise ValueError('Пустой период или список датчиков.')
        subsets = [sensors.iloc[offset:offset+batch_size]
                   for offset in range(0, len(sensors), batch_size)]

        # Прогноз запрашиваем небольшими пачками; для обучения разбиение
        # используется только при неудаче общей выгрузки.
        if self.fast:
            ranges = [(start, end)]
        else:
            step = pd.Timedelta(days=180)
            ranges = [(left, min(left + step - pd.Timedelta(days=1), end))
                      for left in pd.date_range(start, end, freq=step)]
        def make_payload(subset, left, right):
            # Соседние сутки нужны для интерполяции на границе частей.
            # После чтения оставляем только исходный диапазон этой части.
            query_start = max(start, left - pd.Timedelta(days=1))
            query_end = min(end, right + pd.Timedelta(days=1))
            query_hours = ((query_end - query_start).days + 1) * 24
            channels = [{'aggregation':'MEAN','device':str(row.sensor_id),
                         'interpolator':settings.get('export_interpolator','LINEAR'),
                         'network':getattr(row,'network_code','luftdaten-info'),
                         'organization':getattr(row,'organization','open'),'sensor':'P2'}
                        for row in subset.itertuples()]
            return dict(include_metadata=True,pivot=True,
                           resampling=f'R{query_hours}/{query_start:%Y-%m-%d}T00:00:00.000+00:00/PT1H',
                           sensors=channels)

        def finish(daily):
            daily = daily[daily['date'].between(start, end)
                          & daily['sensor_id'].isin(sensors['sensor_id'].astype(str))]
            if daily.duplicated(['sensor_id', 'date']).any():
                raise ValueError('В экспорте обнаружены повторяющиеся записи датчик–дата.')
            if daily.empty or not daily['status'].eq('ok').any():
                raise ValueError('Нет пригодных измерений SDS011 (не менее требуемого количества часов в сутки).')
            return daily

        # Сначала один запрос, как в блокноте: все датчики и весь период.
        # Никаких параллельных выгрузок, если этот запрос успешно выполнен.
        if not self.fast:
            payload = make_payload(sensors, start, end)
            self.notify('получаем данные sensoto')
            try:
                raw = self.request('POST', EXPORT_URL, payload, 'SENSOTO export',
                                   timeout=300, bulk=True)
                daily = parse_measurements(raw, settings['min_hours'])
            except Exception as exc:
                print(f'SENSOTO: общая выгрузка не выполнена: {exc}. '
                      'Переходим к резервной загрузке по частям.', flush=True)
            else:
                return finish(daily)

        # Сохраняем старое разбиение и ключи готовых 180-дневных архивов.
        # Только недостающие архивы запрашиваем более короткими интервалами.
        notebook = self.notebook_daily(sensors, start, end, settings)
        cached_parts = []
        jobs = []
        for subset in subsets:
            for left, right in ranges:
                payload = make_payload(subset, left, right)
                if self.fast or (not self.refresh and self.cache_path('POST', EXPORT_URL, payload).exists()):
                    jobs.append((subset, left, right))
                    continue
                available = notebook[notebook['sensor_id'].isin(subset['sensor_id'].astype(str))
                                     & notebook['date'].between(left, right)]
                if not available.empty:
                    cached_parts.append(available)
                days = pd.date_range(left, right)
                missing = defaultdict(list)
                for sensor_id in subset['sensor_id'].astype(str):
                    known = available.loc[available['sensor_id'].eq(sensor_id), 'date']
                    absent = days.difference(known)
                    if absent.empty:
                        continue
                    # Отдельные непрерывные интервалы, максимум по 60 суток.
                    breaks = np.flatnonzero(np.diff(absent.values) > np.timedelta64(1, 'D')) + 1
                    for segment in np.split(absent, breaks):
                        for offset in range(0, len(segment), 60):
                            period = segment[offset:offset+60]
                            missing[(period[0], period[-1])].append(sensor_id)
                for (a, b), ids in missing.items():
                    requested = subset[subset['sensor_id'].astype(str).isin(ids)]
                    # Не теряем и уже скачанные 60-суточные архивы. Новую
                    # историю получаем такими же короткими запросами, как
                    # прогноз: 12 основных суток + до двух суток перекрытия.
                    payload = make_payload(requested, a, b)
                    if not self.refresh and self.cache_path('POST', EXPORT_URL, payload).exists():
                        jobs.append((requested, a, b))
                        continue
                    short_step = pd.Timedelta(days=12)
                    for first in pd.date_range(a, b, freq=short_step):
                        last = min(first + short_step - pd.Timedelta(days=1), b)
                        jobs.append((requested, first, last))

        if not self.fast and settings.get('validation_start') and settings.get('test_start'):
            # Сначала обрабатываем кэш. Сетевые задачи чередуем между
            # обучением, валидацией и тестированием, чтобы при ограниченном
            # времени не скачать только начало обучающего периода.
            valid_start = pd.Timestamp(settings['validation_start'])
            test_start = pd.Timestamp(settings['test_start'])
            cached_jobs = []
            queues = [deque(), deque(), deque()]
            for job in sorted(jobs, key=lambda x: x[1]):
                subset, left, right = job
                if not self.refresh and self.cache_path('POST', EXPORT_URL, make_payload(subset, left, right)).exists():
                    cached_jobs.append(job)
                else:
                    split = 0 if left < valid_start else 1 if left < test_start else 2
                    queues[split].append(job)
            jobs = cached_jobs
            while any(queues):
                for split in (0, 0, 1, 2):
                    if queues[split]:
                        jobs.append(queues[split].popleft())

        def fetch(job):
            subset, left, right = job
            payload = make_payload(subset, left, right)
            raw = self.request('POST', EXPORT_URL, payload, 'SENSOTO export', 300 if self.fast else 120)
            daily = parse_measurements(raw, settings['min_hours'])
            return daily[daily['date'].between(left, right) &
                         daily['sensor_id'].isin(subset['sensor_id'].astype(str))]

        parts = cached_parts + self.collect(jobs, fetch, f'Измерения SENSOTO ({hours//24} суток)',
                                            parallel=not self.fast)
        if not parts:
            detail = self.warnings[-1] if self.warnings else 'Сервер не вернул измерения.'
            raise RuntimeError(f'Нет данных для обучения. {detail}')
        return finish(pd.concat(parts, ignore_index=True))

    def weather(self, locations, start, end, settings):
        points = locations[['sensor_id','latitude','longitude']].copy()
        step = settings.get('weather_grid_step_deg',.25)
        points['grid_lat'] = (points['latitude']/step).round()*step
        points['grid_lon'] = (points['longitude']/step).round()*step
        grid = points[['grid_lat','grid_lon']].drop_duplicates()
        def fetch(row):
            params = {'latitude':row.grid_lat,'longitude':row.grid_lon,
                'start_date':str(start),'end_date':str(end),'hourly':','.join(WEATHER_RAW),
                'models':settings.get('weather_model','era5'),'timezone':'GMT',
                'wind_speed_unit':'ms','cell_selection':'nearest','elevation':'nan'}
            payload = json.loads(self.request('GET',WEATHER_URL,params,'Open-Meteo ERA5'))
            if not payload.get('hourly'):
                raise ValueError('ERA5 не вернула часовые значения. Возможно, выбран слишком свежий период.')
            daily = aggregate_weather(pd.DataFrame(payload['hourly']))
            daily['grid_lat'] = row.grid_lat
            daily['grid_lon'] = row.grid_lon
            return daily

        parts = self.collect(list(grid.itertuples(index=False)), fetch, 'Погода ERA5')
        result = points.merge(pd.concat(parts,ignore_index=True),on=['grid_lat','grid_lon'],how='left')
        if result.empty or not result[WEATHER].notna().all(axis=1).any():
            raise ValueError('ERA5 не содержит полных суток за выбранный период.')
        return result[['sensor_id','date']+WEATHER]


def parse_measurements(raw, min_hours):
    with ZipFile(BytesIO(raw)) as z:
        devices = json.load(z.open('devices.json'))
        channels = json.load(z.open('sensors.json'))
        selected = []
        for channel,info in channels.items():
            device = devices[channel.rsplit('/',1)[0]]
            if device['name']=='SDS011' and info['phenomenon']['code']=='concentration_of_pm2_5_in_air':
                selected.append((channel,device))
        if not selected:
            return pd.DataFrame(columns=DAILY_COLUMNS)
        header = pd.read_csv(z.open('measurements.csv'), nrows=0).columns
        selected = [(channel, device) for channel, device in selected
                    if channel.replace('/', '.') + '_v' in header]
        if not selected:
            return pd.DataFrame(columns=DAILY_COLUMNS)
        columns = ['begin']+[channel.replace('/','.')+'_v' for channel,_ in selected]
        frame = pd.read_csv(z.open('measurements.csv'),usecols=columns)
    dates = pd.to_datetime(frame['begin'],utc=True).dt.tz_convert(None).dt.normalize()
    parts = []
    for channel,device in selected:
        values = pd.to_numeric(frame[channel.replace('/','.')+'_v'],errors='coerce')
        values = values.where(values.between(0,999.9))
        daily = pd.DataFrame({'date':dates,'pm25':values}).groupby('date')['pm25'].agg(['mean','count'])
        daily = daily.rename(columns={'mean':'pm25','count':'n_hours'}).reset_index()
        daily['pm25'] = daily['pm25'].where(daily['n_hours']>=min_hours)
        daily['status'] = np.where(daily['pm25'].notna(),'ok','low_coverage')
        daily['sensor_id'] = str(device['code'])
        daily['longitude'],daily['latitude'] = device['geometry']['coordinates'][:2]
        parts.append(daily)
    return pd.concat(parts,ignore_index=True)


def aggregate_weather(hourly):
    hourly = hourly.copy()
    hourly['date'] = pd.to_datetime(hourly['time'],utc=True).dt.tz_convert(None).dt.normalize()
    angle = np.deg2rad(pd.to_numeric(hourly['wind_direction_10m'],errors='coerce'))
    hourly['wind_sin'] = np.sin(angle)
    hourly['wind_cos'] = np.cos(angle)
    hourly = hourly.rename(columns={'temperature_2m':'temperature','relative_humidity_2m':'humidity',
                                    'pressure_msl':'pressure','wind_speed_10m':'wind_speed'})
    for column in WEATHER:
        hourly[column] = pd.to_numeric(hourly[column],errors='coerce')
    group = hourly.groupby('date')
    daily = group[WEATHER[:-1]].mean()
    daily['precipitation'] = group['precipitation'].sum(min_count=24)
    return daily.where(group[WEATHER].count() >= 24).reset_index()
