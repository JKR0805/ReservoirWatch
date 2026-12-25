"""Extract reservoir water area and climate from Google Earth Engine.

build_exports returns tables to export with ee.batch.Export.table. Call ee.Initialize first.
Run clean_radar on each Sentinel-1 table after downloading it, with the Sentinel-2 table.
"""

import ee
import numpy as np
import pandas as pd

HYDROLAKES = "projects/sat-io/open-datasets/HydroLakes/lake_poly_v10"
BASINS = "WWF/HydroSHEDS/v1/Basins/hybas_8"
BUFFER_M = 200
MIN_COVERAGE = 0.9
CLEAR_SCL = [2, 4, 5, 6, 7]  # Excludes cloud, cloud shadow, cirrus, snow and bad pixels.
WATER_SCL = 6
MIN_JUMP = 0.02  # Radar jumps below this share of the area are never outliers.

# Orbit check in clean_radar, against optical water area.
MIN_CLEAR = 0.95
MAX_DAYS_APART = 5
MIN_PAIRS = 20
MIN_BEST_R = 0.5


def mosaic_by_key(collection, make_key, keep=()):
    """Merge scenes from the same pass, so a reservoir split across scenes counts once."""
    keyed = collection.map(lambda image: image.set("key", make_key(image)))

    def merge(key):
        scenes = keyed.filter(ee.Filter.eq("key", key))
        first = scenes.first()
        merged = scenes.mosaic().set("key", key, "date", first.date().format("YYYY-MM-dd"))
        return merged.copyProperties(first, list(keep))

    return ee.ImageCollection.fromImages(keyed.aggregate_array("key").distinct().map(merge))


def sum_area(image, region, scale):
    """Area in square metres where each band equals 1."""
    return image.multiply(ee.Image.pixelArea()).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=region, scale=scale, maxPixels=1e10, tileScale=4
    )


def otsu_threshold(histogram):
    """Threshold that best separates a histogram into two classes."""
    counts = ee.Array(ee.Dictionary(histogram).get("histogram"))
    means = ee.Array(ee.Dictionary(histogram).get("bucketMeans"))
    size = means.length().get([0])
    total = counts.reduce(ee.Reducer.sum(), [0]).get([0])
    weighted = means.multiply(counts).reduce(ee.Reducer.sum(), [0]).get([0])
    mean = weighted.divide(total)

    def between_class_variance(i):
        a_counts = counts.slice(0, 0, i)
        a_count = a_counts.reduce(ee.Reducer.sum(), [0]).get([0])
        a_sum = means.slice(0, 0, i).multiply(a_counts).reduce(ee.Reducer.sum(), [0]).get([0])
        a_mean = a_sum.divide(a_count)
        b_count = total.subtract(a_count)
        b_mean = weighted.subtract(a_sum).divide(b_count)
        return a_count.multiply(a_mean.subtract(mean).pow(2)).add(
            b_count.multiply(b_mean.subtract(mean).pow(2))
        )

    splits = ee.List.sequence(1, size.subtract(1))
    variances = ee.Array(splits.map(between_class_variance))
    best = variances.argmax().get(0)
    return means.get([ee.Number(best).add(1)])


def sentinel1_rows(region, start, end, scale):
    """Water area per radar pass. Run clean_radar on the exported table before using it."""
    scenes = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
    )
    passes = mosaic_by_key(
        scenes,
        lambda image: image.date()
        .format("YYYYMMdd")
        .cat("_")
        .cat(ee.Number(image.get("orbitNumber_start")).int().format("%d")),
        keep=["relativeOrbitNumber_start", "platform_number"],
    )
    region_area = region.area(1)

    def add_coverage(image):
        valid = sum_area(image.mask().rename("valid"), region, scale).getNumber("valid")
        return image.set("coverage", valid.divide(region_area))

    def measure(image):
        smooth = image.focalMedian(1, "square", "pixels").rename("VV")
        histogram = smooth.reduceRegion(
            reducer=ee.Reducer.histogram(255, 0.1),
            geometry=region,
            scale=scale,
            maxPixels=1e10,
            tileScale=4,
        ).get("VV")
        threshold = otsu_threshold(histogram)
        water = smooth.lt(ee.Image.constant(threshold)).rename("water")
        return ee.Feature(
            None,
            {
                "date": image.get("date"),
                "orbit": image.get("relativeOrbitNumber_start"),
                "platform": image.get("platform_number"),
                "coverage": image.get("coverage"),
                "threshold_db": threshold,
                "water_m2": sum_area(water, region, scale).get("water"),
            },
        )

    # Partial passes are dropped first: they mislead and can leave an empty histogram.
    full = passes.map(add_coverage).filter(ee.Filter.gte("coverage", MIN_COVERAGE))
    columns = ["date", "orbit", "platform", "coverage", "threshold_db", "water_m2"]
    return ee.FeatureCollection(full.map(measure)), columns


def sentinel2_rows(region, start, end, scale):
    """Water area and clear fraction per day.

    A clear pixel is water if MNDWI, NDWI or the Sentinel-2 scene classification says so.
    MNDWI alone misses open water when reflectance is recorded as zero or raised by glare.
    """
    scenes = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
        .select(["B3", "B8", "B11", "SCL"])
    )
    days = mosaic_by_key(scenes, lambda image: image.date().format("YYYYMMdd"))
    region_area = region.area(1)

    def measure(image):
        scl = image.select("SCL")
        clear = scl.remap(CLEAR_SCL, [1] * len(CLEAR_SCL), 0).rename("clear")
        # normalizedDifference masks negative inputs, so unmask before combining the tests.
        mndwi = image.normalizedDifference(["B3", "B11"]).unmask(0)
        ndwi = image.normalizedDifference(["B3", "B8"]).unmask(0)
        water = mndwi.gt(0).Or(ndwi.gt(0)).Or(scl.eq(WATER_SCL)).And(clear).rename("water")
        areas = sum_area(clear.addBands(water), region, scale)
        return ee.Feature(
            None,
            {
                "date": image.get("date"),
                "clear_fraction": areas.getNumber("clear").divide(region_area),
                "water_m2": areas.get("water"),
            },
        )

    return ee.FeatureCollection(days.map(measure)), ["date", "clear_fraction", "water_m2"]


def climate_rows(basin, start, end):
    """Daily basin means. ERA5-Land potential evaporation looks too high: use anomalies only."""
    def daily_means(asset, bands, scale):
        images = ee.ImageCollection(asset).filterDate(start, end).select(bands)

        def measure(image):
            means = image.reduceRegion(reducer=ee.Reducer.mean(), geometry=basin, scale=scale)
            return ee.Feature(None, means).set(
                "date", image.date().format("YYYY-MM-dd"), "dataset", asset
            )

        return ee.FeatureCollection(images.map(measure))

    era5_bands = ["temperature_2m", "total_precipitation_sum", "potential_evaporation_sum"]
    era5 = daily_means("ECMWF/ERA5_LAND/DAILY_AGGR", era5_bands, 11132)
    chirps = daily_means("UCSB-CHG/CHIRPS/DAILY", ["precipitation"], 5566)
    return era5.merge(chirps), ["date", "dataset", *era5_bands, "precipitation"]


def build_exports(reservoir, start, end, scale=20):
    """Return {source: (rows, columns)} for a reservoir with hylak_id, lon and lat."""
    lake = ee.Feature(
        ee.FeatureCollection(HYDROLAKES)
        .filter(ee.Filter.eq("Hylak_id", reservoir["hylak_id"]))
        .first()
    )
    region = lake.geometry().buffer(BUFFER_M, 30)
    gauge = ee.Geometry.Point([reservoir["lon"], reservoir["lat"]])
    basin = ee.Feature(ee.FeatureCollection(BASINS).filterBounds(gauge).first()).geometry()
    return {
        "sentinel1": sentinel1_rows(region, start, end, scale),
        "sentinel2": sentinel2_rows(region, start, end, scale),
        "climate": climate_rows(basin, start, end),
    }


def unreliable_orbits(passes, optical):
    """Orbits whose water area disagrees with clear optical images taken within a few days.

    Steep terrain can hide the water from one viewing direction. An orbit is unreliable if its
    correlation is less than half that of the best orbit. If no orbit agrees well, as at a lake
    with a nearly constant level, there is nothing to judge by and none are flagged.
    """
    optical = optical.assign(date=pd.to_datetime(optical["date"])).sort_values("date")
    optical = optical[optical["clear_fraction"] > MIN_CLEAR]
    pairs = pd.merge_asof(
        passes[["date", "orbit", "water_m2"]],
        optical[["date", "water_m2"]].rename(columns={"water_m2": "optical_m2"}),
        on="date",
        direction="nearest",
        tolerance=pd.Timedelta(days=MAX_DAYS_APART),
    ).dropna()
    agreement = {
        orbit: group["water_m2"].corr(group["optical_m2"])
        for orbit, group in pairs.groupby("orbit")
        if len(group) >= MIN_PAIRS
    }
    best = max(agreement.values(), default=0)
    if not best >= MIN_BEST_R:
        return []
    return [orbit for orbit, r in agreement.items() if r < best / 2]


def clean_radar(passes, optical=None, window=7, max_deviations=3.0):
    """Remove unreliable orbits, orbit offsets and outlying passes from a Sentinel-1 table.

    Pass the exported Sentinel-2 table as optical to check each orbit against it.

    Adds water_km2 (offset removed) and drops passes that jump away from their neighbours.
    Orbits view the reservoir from different angles, so each has its own bias. It is measured
    against the most frequent orbit on the same dates, not as a plain average, because orbits
    can cover different years. Gauge data is never used.
    """
    passes = passes.assign(date=pd.to_datetime(passes["date"])).sort_values("date")
    if optical is not None:
        passes = passes[~passes["orbit"].isin(unreliable_orbits(passes, optical))]
    area = passes["water_m2"] / 1e6

    days = (passes["date"] - passes["date"].min()).dt.days
    is_reference = passes["orbit"] == passes["orbit"].mode()[0]
    # NaN outside the reference orbit's dates, so those passes do not affect the offset.
    reference = np.interp(
        days, days[is_reference], area[is_reference], left=np.nan, right=np.nan
    )
    offset = (area - reference).groupby(passes["orbit"]).transform("median").fillna(0)
    area = area - offset

    jump = (area - area.rolling(window, center=True, min_periods=3).median()).abs()
    # 1.4826 turns a median absolute deviation into a standard deviation. The floor keeps small
    # jumps in smooth series, where the median deviation can be zero.
    limit = max(max_deviations * 1.4826 * jump.median(), MIN_JUMP * area.median())
    outlier = jump > limit  # False where there are too few passes to judge.
    return passes.assign(water_km2=area)[~outlier].reset_index(drop=True)
