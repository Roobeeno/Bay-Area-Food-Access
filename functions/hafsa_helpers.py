import pandas as pd
import geopandas as gpd
import numpy as np

def clean_census_types(
    df,
    rename_map,
    float_columns=("median_age", "avg_hh_size"),
    id_widths=None,
):
    cleaned_df = df.copy().rename(columns=rename_map)
    if id_widths is None:
        id_widths = {"geoid": 11, "county": 3, "state": 2, "tract": 6}

    acs_columns = [
        name
        for code, name in rename_map.items()
        if code != "NAME" and name in cleaned_df.columns
    ]

    for column in acs_columns:
        target_dtype = "float64" if column in float_columns else "Int64"
        cleaned_df[column] = pd.to_numeric(
            cleaned_df[column], errors="coerce"
        ).astype(target_dtype)

    for column, width in id_widths.items():
        cleaned_ids = (
            cleaned_df[column]
            .astype("string")
            .str.strip()
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            .str.replace(r"\.0$", "", regex=True)
        )

        valid_mask = cleaned_ids.str.fullmatch(r"\d{1," + str(width) + r"}", na=False)
        invalid_mask = cleaned_ids.notna() & ~valid_mask

        if invalid_mask.any():
            raise ValueError(
                "Invalid {} values: {}".format(
                    column, cleaned_ids[invalid_mask].head().tolist()
                )
            )

        cleaned_df[column] = cleaned_ids.str.zfill(width)

    return cleaned_df, acs_columns


def print_missing_counts(df, columns=None, label=None):
    if label is not None:
        print(label)
    subset = df[columns] if columns is not None else df
    missing_counts = subset.isna().sum()
    nonzero_missing = missing_counts[missing_counts > 0]
    if nonzero_missing.empty:
        print("No missing values.")
    else:
        print(nonzero_missing)


def summarize_columns(df, columns, include_info=False, label=None):
    if label is not None:
        print(label)
    if include_info:
        df.info()
    display(df[columns].describe())


def clean_sentinels(
    df,
    acs_columns,
    sentinel_threshold=-1e8,
    topcode_column="median_hh_income",
    topcode_value=250001,
):
    flagged_df = df.copy()
    acs_column_list = list(acs_columns)

    numeric_values = flagged_df[acs_column_list].astype("float64")
    is_sentinel = numeric_values < sentinel_threshold

    flagged_df["has_sentinel"] = is_sentinel.any(axis=1)

    if topcode_column is not None:
        flagged_df["income_topcoded"] = (
            flagged_df[topcode_column].eq(topcode_value).fillna(False)
        )

    clean_df = flagged_df.copy()
    clean_df[acs_column_list] = numeric_values.mask(is_sentinel)

    return flagged_df, clean_df


def estimate_missing_vehicles(
    df,
    vehicle_weights=None,
    target_column="aggregate_vehicles",
    household_column="total_hh",
    flag_column="vehicles_estimated",
):
    updated_df = df.copy()

    if vehicle_weights is None:
        vehicle_weights = {"hh_veh_1": 1, "hh_veh_2": 2, "hh_veh_3": 3, "hh_veh_4plus": 4}

    if not vehicle_weights:
        raise ValueError("vehicle_weights must not be empty.")

    vehicle_columns = list(vehicle_weights)
    estimated_vehicles = (
        updated_df[vehicle_columns]
        .mul(pd.Series(vehicle_weights), axis="columns")
        .sum(axis=1, min_count=len(vehicle_columns))
    )

    missing_vehicle_mask = (
        updated_df[target_column].isna()
        & estimated_vehicles.notna()
        & updated_df[household_column].gt(0)
    ).fillna(False)

    if flag_column in updated_df.columns:
        previous_flags = updated_df[flag_column].fillna(False).astype(bool)
    else:
        previous_flags = pd.Series(False, index=updated_df.index)

    updated_df[target_column] = updated_df[target_column].astype("float64")
    updated_df.loc[missing_vehicle_mask, target_column] = estimated_vehicles[
        missing_vehicle_mask
    ]
    updated_df[flag_column] = previous_flags | missing_vehicle_mask

    return updated_df


def prep_geography(
    df,
    county_names,
    geometry_column="geometry",
    county_column="county",
    name_column="county_name",
    source_crs="EPSG:4326",
    target_crs="EPSG:3310",
):
    geo_input = df.copy()

    if not isinstance(geo_input[geometry_column].dtype, gpd.array.GeometryDtype):
        geo_input[geometry_column] = gpd.GeoSeries.from_wkt(
            geo_input[geometry_column], index=geo_input.index
        )

    geo_df = gpd.GeoDataFrame(geo_input, geometry=geometry_column)

    if geo_df.crs is None:
        geo_df = geo_df.set_crs(source_crs)

    geo_df = geo_df.to_crs(target_crs)
    geo_df[name_column] = geo_df[county_column].map(county_names)

    return geo_df


def calculate_percentage(numerator, denominator):
    return 100 * numerator / denominator.where(denominator > 0)


def add_indicators(df, indicators):
    enriched_df = df.copy()

    for output_column, (numerator, denominator) in indicators.items():
        if isinstance(numerator, str):
            numerator_values = enriched_df[numerator]
        else:
            numerator_columns = list(numerator)
            if not numerator_columns:
                raise ValueError(
                    "No numerator columns supplied for {}.".format(output_column)
                )
            numerator_values = enriched_df[numerator_columns].sum(
                axis=1, min_count=len(numerator_columns)
            )

        enriched_df[output_column] = calculate_percentage(
            numerator_values, enriched_df[denominator]
        )

    return enriched_df


def flag_high_need_tracts(df, vehicle_column="pct_no_vehicle",
    snap_column="pct_snap",
    quantile_threshold=0.75):
    
    scored_df = df.copy()
    vehicle_cutoff = scored_df[vehicle_column].quantile(quantile_threshold)
    snap_cutoff = scored_df[snap_column].quantile(quantile_threshold)

    scored_df["high_need"] = (
        scored_df[vehicle_column] >= vehicle_cutoff
    ) & (scored_df[snap_column] >= snap_cutoff)
    scored_df["need_score"] = (
        scored_df[[vehicle_column, snap_column]].rank(pct=True).mean(axis=1)
    )

    return scored_df, vehicle_cutoff, snap_cutoff


def format_indicator_values(series, is_currency):
    return series.map(
        lambda value: "No data"
        if pd.isna(value) or value < 0
        else ("${:,.0f}".format(value) if is_currency else "{:.1f}%".format(value))
    )


def create_quantile_bins(series, is_currency, num_bins=5):
    step_size, prefix, suffix, divisor = (
        (10_000, "$", "k", 1000) if is_currency else (5, "", "%", 1)
    )
    numeric_series = pd.to_numeric(series, errors="coerce").where(
        lambda value: value >= 0
    )
    quantiles = np.quantile(
        numeric_series.dropna(), np.linspace(0, 1, num_bins + 1)[1:-1]
    )
    cutoffs = sorted(
        {
            float(np.round(quantile_value / step_size) * step_size)
            for quantile_value in quantiles
            if np.round(quantile_value / step_size) * step_size > 0
        }
    )
    lower_bounds = [0, *cutoffs]
    upper_bounds = [*cutoffs, None]
    labels = [
        "{}{:g}{}+".format(prefix, lower_bound / divisor, suffix)
        if upper_bound is None
        else "{}{:g}–{:g}{}".format(
            prefix, lower_bound / divisor, upper_bound / divisor, suffix
        )
        for lower_bound, upper_bound in zip(lower_bounds, upper_bounds)
    ]
    bin_indices = pd.cut(
        numeric_series, [0, *cutoffs, np.inf], right=False, labels=False
    ).fillna(-1)
    return bin_indices, labels


def build_discrete_colorscale(colors):
    num_colors = len(colors)
    return [
        pair
        for index, color in enumerate(colors)
        for pair in ([index / num_colors, color], [(index + 1) / num_colors, color])
    ]


def extract_polygon_coordinates(geometries):
    outlines = [
        polygon.exterior.xy
        for geometry in geometries
        for polygon in getattr(geometry, "geoms", [geometry])
    ]
    longitudes = [coord for lon_ring, _ in outlines for coord in [*lon_ring, None]]
    latitudes = [coord for _, lat_ring in outlines for coord in [*lat_ring, None]]
    return longitudes, latitudes