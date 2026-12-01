import geopandas as gpd
import shapely
import pyproj
import folium
import matplotlib.pyplot as plt
from src.WaterQualityPipelineExtended import WaterQualityPipelineExtended
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import os
import webbrowser
import ee

def load_sputnik_image():
    # 1. Инициализация Earth Engine
    ee.Authenticate()
    ee.Initialize(project='pugs-512215')

    # 2. Определяем область интереса (Екатеринбург)
    # Можно задать область прямоугольником
    # # lat1 56.6 lon1 60
    # # lat2 56.98 lon2 60.95
    # roi = ee.Geometry.Rectangle([56.6, 60, 56.98, 60.95])  # Екатеринбург
    # Можно задать через конкретные точки

    # 2. Период исследования
    DATE_START = '2025-06-01'
    DATE_END = '2025-08-01'

    # 3. Координаты треугольника (широта, долгота)
    pt1 = (56.923620, 60.746841)
    pt2 = (56.869242, 60.395965)
    pt3 = (56.732388, 60.608825)

    # # Создание полигона (долгота, широта)
    # roi = ee.Geometry.Polygon([[
    #     [pt1[1], pt1[0]],
    #     [pt2[1], pt2[0]],
    #     [pt3[1], pt3[0]],
    #     [pt1[1], pt1[0]]
    # ]], proj='EPSG:4326')

    # Находим границы по трём заданным точкам
    lats = [pt1[0], pt2[0], pt3[0]]
    lons = [pt1[1], pt2[1], pt3[1]]

    min_lat = min(lats)
    max_lat = max(lats)
    min_lon = min(lons)
    max_lon = max(lons)

    roi = ee.Geometry.Rectangle([
        min_lon,
        min_lat,
        max_lon,
        max_lat
    ], proj='EPSG:4326', geodesic=False)

    # 4. Получаем коллекцию Sentinel-2
    collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(roi)
        .filterDate(DATE_START, DATE_END)
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
    )

    size = collection.size().getInfo()
    print(f"Найдено снимков Sentinel-2: {size}")

    if size == 0:
        raise SystemExit("Снимки Sentinel-2 не найдены")

    # 5. Маскирование облаков и теней
    def mask_s2_clouds(img):
        scl = img.select('SCL')

        # Исключаем:
        # 0 - No data
        # 1 - Saturated / defective
        # 3 - Cloud shadows
        # 8 - Cloud medium probability
        # 9 - Cloud high probability
        # 10 - Thin cirrus
        # 11 - Snow / ice
        mask = (
            scl.neq(0)
            .And(scl.neq(1))
            .And(scl.neq(3))
            .And(scl.neq(8))
            .And(scl.neq(9))
            .And(scl.neq(10))
            .And(scl.neq(11))
        )

        return img.updateMask(mask).select(
            ['B4', 'B3', 'B2', 'B8', 'B11']
        )

    # Применяем маску ко всем снимкам
    collection_masked = collection.map(mask_s2_clouds)

    # 6. Создаём единый композит из всех снимков
    # median() выбирает медианное значение каждого пикселя
    image = collection_masked.median().clip(roi)

    print("Композит Sentinel-2 создан")

    # 7. Получаем проекцию исходного 10-метрового канала B4
    projection = (
        ee.Image(collection.first())
        .select('B4')
        .projection()
        .getInfo()
    )

    # 8. Получаем коллекцию Dynamic World
    dw_collection = (
        ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
        .filterBounds(roi)
        .filterDate(DATE_START, DATE_END)
        .select('label')
    )

    dw_size = dw_collection.size().getInfo()
    print(f"Найдено изображений Dynamic World: {dw_size}")

    if dw_size == 0:
        raise SystemExit("Изображения Dynamic World не найдены")

    # 9. Получаем наиболее часто встречающийся класс
    # за весь период исследования
    label = (
        dw_collection
        .reduce(ee.Reducer.mode())
        .rename('label')
        .unmask(255)
        .toByte()
        .clip(roi)
    )

    print("Композит Dynamic World создан")

    # 10. Формируем список экспортируемых изображений
    exports = {
        'Iset_ekb': image,
        'dynamic_world_label': label
    }

    # Прямоугольная рамка экспорта в проекции Sentinel-2.
    # Сами данные за пределами треугольника будут замаскированы.
    region = roi.bounds(1, projection['crs'])

    # 11. Экспорт GeoTIFF
    for name, export_image in exports.items():

        task = ee.batch.Export.image.toDrive(
            image=export_image,
            description=name,
            folder='gee_exports',
            fileNamePrefix=name,
            region=region,
            crs=projection['crs'],
            crsTransform=projection['transform'],
            fileFormat='GeoTIFF',
            maxPixels=1e9
        )

        task.start()
        print(f"Задача экспорта {name} запущена!")

    print("После завершения скачайте Iset_ekb и dynamic_world_label.tif в папку data/")


def task_1_2(pipeline: WaterQualityPipelineExtended):
    path_to_file = 'data/Iset_ekb.tif'
    pipeline.load_raster(path_to_file)

def task_2_1(pipeline: WaterQualityPipelineExtended):
    indices = pipeline.calculate_all_indices()
    for name, values in indices.items():
        print(f'{name}: min = {values.min():.3f}, max = {values.max():.3f}')

def task_3_1(pipeline: WaterQualityPipelineExtended):
    pipeline.create_water_sample_points(n_points=50)
    pipeline.points_gdf = gpd.read_file('data/water_points.geojson')

def task_3_2(pipeline: WaterQualityPipelineExtended):
    pipeline.plot_with_points()

def task_4_1(pipeline: WaterQualityPipelineExtended):
    if (pipeline.points_gdf is None) or len(pipeline.points_gdf) == 0:
        raise ValueError("points_gdf должен быть заполнен данными")
      
    features = ['NH4_mgL', 'PO4_mgL', 'pH']
    X = pipeline.points_gdf[features].values
    X_scaled = StandardScaler().fit_transform(X)
    optimal_eps = pipeline.find_optimal_eps_auto(X_scaled, min_samples=4)
    pipeline.clusters = DBSCAN(eps=optimal_eps, min_samples=4).fit_predict(X_scaled)
    pipeline.points_gdf['cluster'] = pipeline.clusters
    n_clusters = len(set(pipeline.clusters)) - (1 if -1 in pipeline.clusters else 0)
    print(f"Найдено {n_clusters} кластеров (eps={optimal_eps:.3f})")

def task_5(pipeline: WaterQualityPipelineExtended):
    pipeline.visualize_clusters_map(filename='class_data/clusters_map.html')
    os.makedirs('class_data', exist_ok=True)
    pipeline.points_gdf.to_file('class_data/points_with_clusters.geojson', driver='GeoJSON')
    print("\nТочки с кластерами сохранены: class_data/points_with_clusters.geojson")

def task_6_1(pipeline: WaterQualityPipelineExtended):
    pipeline.analyze_ndvi_anomalies(n_years=10, seed=42)
    print("\nИТОГОВАЯ СТАТИСТИКА")
    print("="*50)
    print(f"Всего точек проб: {len(pipeline.points_gdf)}")
    print(f"Средний NDVI: {pipeline.indices['NDVI'].mean():.3f}")
    print(f"Средний NDWI: {pipeline.indices['NDWI'].mean():.3f}")
    print(f"Средний NDBI: {pipeline.indices['NDBI'].mean():.3f}")
    print(f"Диапазон NH4: {pipeline.points_gdf['NH4_mgL'].min():.2f} - {pipeline.points_gdf['NH4_mgL'].max():.2f} мг/л")

def lb2_run():
    # load_sputnik_image()
    pipeline = WaterQualityPipelineExtended()
    task_1_2(pipeline)
    task_2_1(pipeline)
    task_3_1(pipeline)
    task_3_2(pipeline)
    task_4_1(pipeline)
    task_5(pipeline)
    task_6_1(pipeline)