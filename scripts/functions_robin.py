"""Helper functions and configuration constants for the Bay Area Food Accessibility Analysis."""

import gc
import json
import os
import urllib.request
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyproj
import shapely
from IPython.display import display
from matplotlib.collections import LineCollection
from matplotlib.colors import SymLogNorm
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely.geometry import Point, box

try:
    import pandana as pdna
except ImportError:
    pdna = None

# ---- File paths ----
TRACTS_RAW_PATH = '../data/processed/selected_bay_tracts.csv'
TRACTS_CLEAN_PATH = '../data/processed/bay_tracts.csv'
STORES_RAW_PATH = '../data/processed/bay_food_places.csv'
CENSUS_PATH = '../data/processed/selected_census_data.csv'
PLACES_ZIP_PATH = '../data/processed/cb_2023_06_place_500k.zip'
PLACES_URL = 'https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_06_place_500k.zip'
TILES_DIR = Path('../data/tiles')

# ---- Analysis constants ----
MILE = 1609.344  # meters
WALK_DIST = 0.5 * MILE
DRIVE_DIST = 5 * MILE
GRID_SPACING = 100  # meters
K_NEAREST = 10

VEH_COLS = ['hh_veh_0', 'hh_veh_1', 'hh_veh_2', 'hh_veh_3', 'hh_veh_4plus']

NETWORK_RADIUS = {
    'walk': 10_000,
    'bike': 20_000,
    'drive': 50_000,
}

SPEEDS_MPS = {
    'walk': 1.3,     # ~2.9 mph
    'bike': 6.39,    # ~14.3 mph
    'drive': 15.65,  # ~35 mph
}

COUNTY_MAP = {
    '06001': 'Alameda',
    '06013': 'Contra Costa',
    '06075': 'San Francisco',
}

STORE_LABELS = {
    'all': 'All Stores',
    'liquor': 'Liquor',
    'convenience': 'Convenience',
    'grocery': 'Grocery',
}

MODE_LABELS_BUFFER = {
    'walk': 'Walking Distance',
    'drive': 'Driving Distance',
}

MODE_LABELS_NETWORK = {
    'walk': 'Walking',
    'bike': 'Biking',
    'drive': 'Driving',
}

# ---- Color scheme ----
RED_CMAP = 'viridis'
RED_CMAP_REV = 'viridis_r'
RED_DIV_CMAP = 'RdBu_r'

STORE_COLORS = {
    'liquor': 'crimson',
    'convenience': 'blue',
    'grocery': 'yellow',
}

NETWORK_COLORS = {
    'walk': '#2a9d8f',
    'bike': '#e9a03b',
    'drive': '#c0392b',
}

COUNTY_COLORS = {
    'Alameda': '#2a9d8f',
    'Contra Costa': '#e9a03b',
    'San Francisco': '#c0392b',
}

# ---- Interactive (Plotly) map settings ----
PLOTLY_SIMPLIFY_METERS = 30  # tract boundary simplification; smaller = sharper outlines but larger files

MAP_VIEWS = {
    'Bay Area': {'lat': 37.75, 'lon': -122.15, 'zoom': 8.3},
    'Oakland / Berkeley': {'lat': 37.835, 'lon': -122.27, 'zoom': 11.2},
    'San Francisco': {'lat': 37.76, 'lon': -122.44, 'zoom': 11.4},
}

# (menu label, column prefix, colorbar title); the column is prefix + K_NEAREST + '_' + store type
TIME_VIEWS = [
    ('Walking time', 'walk_avg_time_', 'Minutes'),
    ('Biking time', 'bike_avg_time_', 'Minutes'),
    ('Driving time', 'drive_avg_time_', 'Minutes'),
    ('Car-free gap (walk - drive)', 'car_free_time_gap_', 'Extra minutes per car-free household'),
    ('Tract-average penalty', 'car_free_time_penalty_', 'Extra minutes, averaged over all households'),
]


### HELPERS ###

def ensure_places_shapefile(places_zip_path=PLACES_ZIP_PATH):
    """Download Census places shapefile if not already saved locally."""
    if not os.path.exists(places_zip_path):
        urllib.request.urlretrieve(PLACES_URL, places_zip_path)


def _lookup_tract_towns(bay_meters, places_zip_path):
    """Spatially join tract representative points to Census places to get town names."""
    places = gpd.read_file(places_zip_path).to_crs(26910)[['NAME', 'geometry']]
    pts = bay_meters[['geoid', 'geometry']].copy()
    pts['geometry'] = pts.geometry.representative_point()
    town = gpd.sjoin(pts, places, predicate='within', how='left')[['geoid', 'NAME']]
    town = town.drop_duplicates('geoid').set_index('geoid')['NAME'].rename('town')
    return town.fillna('Unincorporated')


def _compute_vehicle_totals(df):
    """Return (total_households, ratio_0_vehicle) Series from household vehicle columns."""
    total_hh = df[VEH_COLS].sum(axis=1)
    ratio_0_veh = df['hh_veh_0'] / total_hh.replace(0, np.nan)
    return total_hh, ratio_0_veh


def _make_symlog_norm(values, q_low=0.05, q_high=0.98):
    """Build a SymLogNorm anchored at 0 with linthresh at the lower positive quantile."""
    pos = values[values > 0]
    return SymLogNorm(linthresh=pos.quantile(q_low), vmin=0, vmax=values.quantile(q_high))


def _make_dropdown(buttons, x_position):
    """Standard top-aligned Plotly dropdown menu dictionary."""
    return {
        'buttons': buttons,
        'direction': 'down',
        'x': x_position,
        'xanchor': 'left',
        'y': 1.0,
        'yanchor': 'bottom',
        'showactive': True,
    }


def _add_grey_base_layer(fig, geojson, ids, base_text):
    """Add a grey Choroplethmap base layer so tracts with missing values remain visible on hover."""
    fig.add_trace(go.Choroplethmap(
        geojson=geojson,
        locations=ids,
        z=[0] * len(ids),
        colorscale=[[0, 'lightgrey'], [1, 'lightgrey']],
        showscale=False,
        marker_line_width=0.3,
        marker_line_color='white',
        text=base_text.tolist(),
        hovertemplate='%{text}<extra></extra>',
    ))


def _finalize_plotly_map(fig, out_path, div_id, full_html=False, include_plotlyjs=False):
    """Apply shared responsive map layout, write HTML insert for GitHub Pages, and display."""
    start = MAP_VIEWS['Bay Area']
    fig.update_layout(
        map={'style': 'carto-positron', 'center': {'lat': start['lat'], 'lon': start['lon']}, 'zoom': start['zoom']},
        margin={'l': 0, 'r': 0, 't': 90, 'b': 0},
        autosize=True,
    )
    fig.write_html(
        out_path,
        full_html=full_html,
        include_plotlyjs=include_plotlyjs,
        div_id=div_id,
        default_width='100%',
        default_height='650px',
        config={'responsive': True},
    )
    fig.show()


### DATA LOADING AND PROCESSING ###

def load_csv_as_gdf(filepath, dtype=None, crs='EPSG:4326'):
    """Load a CSV with a WKT 'geometry' column into a GeoDataFrame."""
    df = pd.read_csv(filepath, dtype=dtype)
    geom = gpd.GeoSeries.from_wkt(df['geometry'])
    return gpd.GeoDataFrame(df, geometry=geom, crs=crs)


def filter_bay_tracts(tract_gdf):
    """Keep only San Francisco (excluding Farallon Islands), Contra Costa, and Alameda tracts."""
    mask = tract_gdf['geoid'].str[:5].isin(COUNTY_MAP) & (tract_gdf['geoid'] != '06075980401')
    return tract_gdf[mask].reset_index(drop=True)


def clean_and_classify_stores(stores_4326):
    """Filter operational food stores, fix known misclassifications, deduplicate, and split by category."""
    print('total number of stores read in: ', len(stores_4326))

    allowed_types = [
        'asian_grocery_store', 'grocery_store', 'convenience_store',
        'market', 'gas_station', 'deli', 'liquor_store', 'farmers_market',
        'drugstore', 'supermarket', 'health_food_store', 'food_store',
        'store', 'wholesaler', 'supplier', 'butcher_shop',
        'hypermarket', 'food',
    ]
    stores = stores_4326[stores_4326['primary_type'].isin(allowed_types)].copy()
    print('total number of stores after filtering: ', len(stores))

    unrelated_names = [
        'Natural Haven Co', 'Afikomen Judaica', 'Summer Solace Tallow',
        'Llewellyn Marine Supply, Inc', 'The Caviar Co.', "Mooney's",
        'Twisted Thistle Apothecary', "Dave's Gourmet",
    ]
    stores = stores[stores['business_status'] == 'OPERATIONAL']
    stores = stores[~stores['name'].str.lower().str.contains('smoke|vape|vitamin|cigar')]
    stores = stores[~stores['name'].isin(unrelated_names)]
    stores.loc[stores['name'].isin(["Sam's Club", 'Roxy Trading Inc']), 'primary_type'] = 'grocery_store'
    print('total number of stores after removal of unrelated types: ', len(stores))

    stores = stores.drop_duplicates(subset=['name', 'address'])
    print('total number of stores after deduplication: ', len(stores))

    ambiguous_types = ['deli', 'market', 'store', 'wholesaler']
    category_specs = {
        'liquor': (['liquor_store'], 'liquor_store'),
        'convenience': (['convenience_store', 'gas_station', 'drugstore'], 'convenience_store'),
        'grocery': ([
            'asian_grocery_store', 'grocery_store', 'farmers_market',
            'supermarket', 'health_food_store', 'food_store',
            'butcher_shop', 'hypermarket', 'food',
        ], 'grocery_store'),
    }

    classified = {'all': stores}
    for cat, (direct_types, search_type) in category_specs.items():
        mask = (
            stores['primary_type'].isin(direct_types)
            | (stores['primary_type'].isin(ambiguous_types) & (stores['primary_search_type'] == search_type))
        )
        classified[cat] = stores[mask].reset_index(drop=True)
        print(f'number of {cat} stores: ', len(classified[cat]))

    included = pd.concat([classified['grocery'], classified['convenience'], classified['liquor']], ignore_index=True)
    print('excluded?: ', len(stores) - len(included))
    check = pd.merge(stores, included, on='place_id', how='outer', indicator='merge_label')
    excluded = check[check['merge_label'] != 'both']
    print('excluded types?: ', excluded['primary_type_x'].unique())

    return classified


def build_sampling_grid(bay_meters, spacing):
    """Create a regular grid of points (in meters) clipped to Bay Area census tracts."""
    minx, miny, maxx, maxy = bay_meters.total_bounds
    x_coords = np.arange(minx, maxx, spacing)
    y_coords = np.arange(miny, maxy, spacing)
    points = [Point(x, y) for x in x_coords for y in y_coords]
    grid = gpd.GeoDataFrame({'geometry': points}, crs='EPSG:26910')
    grid = gpd.sjoin(grid, bay_meters, predicate='within')
    drop_cols = [c for c in ['index_right', 'Unnamed: 0'] if c in grid.columns]
    return grid.drop(columns=drop_cols)


def count_within(points, stores, radius):
    """For each point, count the stores inside a circle of `radius` meters around it."""
    stores_proj = stores.to_crs(points.crs)
    tree = cKDTree(np.c_[stores_proj.geometry.x, stores_proj.geometry.y])
    coords = np.c_[points.geometry.x, points.geometry.y]
    return tree.query_ball_point(coords, radius, return_length=True)


def build_top_bottom_table(combined, bay_meters, cols, places_zip_path, min_pop=500):
    """Return a styled table of the Top 5 and Lowest 5 tracts per store type and access mode."""
    tract_avg = combined.groupby('geoid')[cols].mean().replace([np.inf, -np.inf], np.nan)
    tract_info = combined.drop_duplicates('geoid').set_index('geoid')[['tract_name', 'total_pop']]
    tract_avg = tract_avg.join(tract_info)
    tract_avg['county'] = tract_avg.index.str[:5].map(COUNTY_MAP)
    tract_avg['tract'] = tract_avg['tract_name'].str.split(',').str[0]
    tract_avg = tract_avg.join(_lookup_tract_towns(bay_meters, places_zip_path))

    rows = []
    for col in cols:
        parts = col.split('_')
        mode, kind = parts[2], parts[3]
        pool = tract_avg[tract_avg['total_pop'] >= min_pop].dropna(subset=[col])
        for group, asc in [('Top 5', False), ('Lowest 5', True)]:
            sub = pool.sort_values(col, ascending=asc).head(5)
            for rank, (geoid, r) in enumerate(sub.iterrows(), start=1):
                rows.append({
                    'Store type': kind.title(),
                    'Access': mode.title(),
                    'Group': group,
                    'Rank': rank,
                    'Tract': r['tract'],
                    'County': r['county'],
                    'Town': r['town'],
                    'Population': int(r['total_pop']),
                    'Stores per 100 residents': r[col],
                    'GEOID': geoid,
                })

    table = pd.DataFrame(rows).set_index(['Store type', 'Access', 'Group', 'Rank'])
    return (
        table.style
        .format({'Stores per 100 residents': '{:.3f}', 'Population': '{:,}'})
        .background_gradient(subset=['Stores per 100 residents'], cmap=RED_CMAP)
        .set_caption('Top and lowest 5 tracts by stores per 100 residents')
        .set_table_styles([
            {'selector': 'caption', 'props': [('font-size', '16px'), ('font-weight', 'bold'), ('text-align', 'left')]},
            {'selector': 'th', 'props': [('text-align', 'left')]},
        ])
    )


def compute_tract_distances(mode, origins, store_sets, radius_meters, k):
    """Compute mean street-network distance (meters) to the k nearest stores per tract."""
    if pdna is None:
        raise ImportError('pandana is required for compute_tract_distances')
    nodes = pd.read_pickle(f'../data/{mode}_nodes.pkl')
    edges = pd.read_pickle(f'../data/{mode}_edges.pkl')
    net = pdna.Network(nodes['x'], nodes['y'], edges['u'], edges['v'], edges[['length']], twoway=False)

    origin_nodes = net.get_node_ids(origins.geometry.x.values, origins.geometry.y.values).values
    snap = np.hypot(
        origins.geometry.x.values - nodes.loc[origin_nodes, 'x'].values,
        origins.geometry.y.values - nodes.loc[origin_nodes, 'y'].values,
    )

    out = pd.DataFrame({'geoid': origins['geoid'].values})
    for name, df in store_sets.items():
        pts = df.to_crs(26910).geometry.representative_point()
        net.set_pois(name, radius_meters, k, pd.Series(pts.x.values), pd.Series(pts.y.values))
        d = net.nearest_pois(radius_meters, name, num_pois=k)
        d = d.where(d < radius_meters).loc[origin_nodes]
        col_name = f'{mode}_avg_dist_{k}_{name}'
        out[col_name] = np.where(d.notna().all(axis=1).values & (snap <= 500), d.mean(axis=1).values, np.nan)
        print(f'{mode} / {name}: done', flush=True)

    return out.groupby('geoid').mean()


def check_network_tile_coverage(bay_meters, modes, tile_size=10_000, tiles_dir=TILES_DIR):
    """Check which tracts are more than 500 m from any street node and whether their tile exists."""
    hull = shapely.union_all(bay_meters.geometry.values).convex_hull.buffer(1000)
    minx, miny, maxx, maxy = hull.bounds
    raw_tiles = [
        box(x, y, x + tile_size, y + tile_size)
        for x in np.arange(minx, maxx, tile_size)
        for y in np.arange(miny, maxy, tile_size)
    ]
    raw_tiles = [b for b in raw_tiles if b.buffer(500).intersects(hull)]

    rep = bay_meters.geometry.representative_point()
    for mode in modes:
        nodes = pd.read_pickle(f'../data/{mode}_nodes.pkl')
        dist, _ = cKDTree(nodes[['x', 'y']].to_numpy()).query(np.c_[rep.x, rep.y])
        far = dist > 500
        tile_ids = [next(i for i, b in enumerate(raw_tiles) if b.contains(p)) for p in rep[far]]
        bad = pd.DataFrame({'tile': tile_ids})
        bad['tile_file_exists'] = [(tiles_dir / f'{mode}_{i}.graphml').exists() for i in bad['tile']]
        print(f'\n{mode}: {int(far.sum())} of {len(rep)} tracts have no street within 500 m')
        print(bad.groupby(['tile', 'tile_file_exists']).size().to_string())


def add_car_free_metrics(base_gdf, census_vehicle, metric_name, k):
    """Merge vehicle data and compute the car-free gap and the tract-average penalty.

    gap     = walk - drive  (extra distance or time for a household without a car)
    penalty = share of households without a vehicle x gap  (the gap averaged over every household in the tract)
    """
    left = base_gdf.copy()
    right = census_vehicle.copy()
    left['geoid'] = left['geoid'].astype(str).str.zfill(11)
    right['geoid'] = right['geoid'].astype(str).str.zfill(11)
    merged = left.merge(right, on='geoid', how='left').reset_index(drop=True)

    merged['total_households'], merged['ratio_0_vehicle'] = _compute_vehicle_totals(merged)

    gap_cols, pen_cols = [], []
    for s in STORE_LABELS:
        walk_col = f'walk_avg_{metric_name}_{k}_{s}'
        drive_col = f'drive_avg_{metric_name}_{k}_{s}'
        gap_col = f'car_free_{metric_name}_gap_{k}_{s}'
        pen_col = f'car_free_{metric_name}_penalty_{k}_{s}'

        merged[gap_col] = merged[walk_col] - merged[drive_col]
        merged[pen_col] = merged['ratio_0_vehicle'] * merged[gap_col]

        gap_cols.append(gap_col)
        pen_cols.append(pen_col)

    return merged, gap_cols, pen_cols


def build_tract_info(bay_meters, census, places_zip_path):
    """Lookup table indexed by geoid: short tract name, county, town, population, and % households with no vehicle."""
    unique_census = census.drop_duplicates('geoid').set_index('geoid')
    info = unique_census[['tract_name', 'total_pop']].copy()
    info['tract'] = info['tract_name'].str.split(',').str[0]
    info['county'] = info.index.str[:5].map(COUNTY_MAP)
    info = info.join(_lookup_tract_towns(bay_meters, places_zip_path))

    _, ratio_0_veh = _compute_vehicle_totals(unique_census)
    info['pct_no_vehicle'] = 100 * ratio_0_veh

    return info[['tract', 'county', 'town', 'total_pop', 'pct_no_vehicle']]


def build_plotly_geojson(bay_meters, simplify_meters):
    """Simplified tract boundaries (lat/lon) as GeoJSON, with the geoid as each feature's id."""
    tracts = bay_meters[['geoid', 'geometry']].copy()
    tracts['geometry'] = tracts.geometry.simplify(simplify_meters)
    tracts = tracts.to_crs(4326).set_index('geoid')
    return json.loads(tracts.to_json())


def build_swamp_table(swamp_gdf, grid_gpd, tract_info):
    """Tract table for the interactive swamp map: ratios, average store counts per sample point, and tract info."""
    ratio_cols = ['food_swamp_walk_ratio', 'food_swamp_drive_ratio']
    count_cols = [
        f'stores_{mode}_{s}'
        for mode in ['walk', 'drive']
        for s in ['grocery', 'convenience', 'liquor']
    ]
    return (
        swamp_gdf.set_index('geoid')[ratio_cols]
        .join(grid_gpd.groupby('geoid')[count_cols].mean())
        .join(tract_info)
    )


def build_swamp_hover_data(swamp_table, mode):
    """Hover text fields for one layer (walk or drive) of the interactive swamp map."""
    cols = [
        'tract', 'town', 'county',
        f'food_swamp_{mode}_ratio',
        f'stores_{mode}_grocery', f'stores_{mode}_convenience', f'stores_{mode}_liquor',
        'total_pop', 'pct_no_vehicle',
    ]
    return swamp_table[cols].to_numpy(dtype=object).tolist()


def build_time_table(time_census_map, tract_info):
    """Tract table for the interactive time map: every travel-time and car-free column plus tract info."""
    keep = [f'{prefix}{K_NEAREST}_{s}' for _, prefix, _ in TIME_VIEWS for s in STORE_LABELS]
    return time_census_map.set_index('geoid')[keep].join(tract_info)


def build_time_hover_data(time_table, store_key):
    """Hover text fields for one store type of the interactive time map."""
    k = K_NEAREST
    data = pd.DataFrame({
        'tract': time_table['tract'],
        'town': time_table['town'],
        'county': time_table['county'],
        'store': STORE_LABELS[store_key],
        'walk': time_table[f'walk_avg_time_{k}_{store_key}'],
        'bike': time_table[f'bike_avg_time_{k}_{store_key}'],
        'drive': time_table[f'drive_avg_time_{k}_{store_key}'],
        'gap': time_table[f'car_free_time_gap_{k}_{store_key}'],
        'pct_no_vehicle': time_table['pct_no_vehicle'],
        'penalty': time_table[f'car_free_time_penalty_{k}_{store_key}'],
        'population': time_table['total_pop'],
    })
    return data.to_numpy(dtype=object).tolist()


### PLOTTING ###

def box_around(lon, lat, half_meters):
    """Return (xmin, xmax, ymin, ymax) in EPSG:26910 meters centered on (lon, lat)."""
    cx, cy = pyproj.Transformer.from_crs(4326, 26910, always_xy=True).transform(lon, lat)
    return (cx - half_meters, cx + half_meters, cy - half_meters, cy + half_meters)


def plot_store_types_map(bay_4326, store_dfs, out_path):
    """Plot liquor, convenience, and grocery store locations over Bay Area tracts."""
    ax = bay_4326.plot(color='lightgrey', edgecolor='white', linewidth=0.3, figsize=(10, 10))
    for key, label, alpha in [
        ('liquor', 'Liquor Stores', 0.7),
        ('convenience', 'Convenience Stores', 0.6),
        ('grocery', 'Grocery Stores', 0.7),
    ]:
        store_dfs[key].plot(ax=ax, markersize=2, color=STORE_COLORS[key], alpha=alpha, label=label)
    ax.set_title('Map of Store Types in SF and East Bay')
    ax.set_axis_off()
    ax.legend(loc='upper left', frameon=True)
    ax.figure.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_mode_store_grid(gdf, mode_dict, store_dict, col_prefix_fn, suptitle, cbar_template,
                         out_path, cmap=RED_CMAP, use_symlog=False):
    """Plot a (modes x store_types) choropleth grid with one shared colorbar per row."""
    nrows, ncols = len(mode_dict), len(store_dict)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))

    for row, (mode, mode_label) in enumerate(mode_dict.items()):
        row_cols = [col_prefix_fn(mode, s) for s in store_dict]
        allvals = gdf[row_cols].stack().dropna()
        allvals = allvals[np.isfinite(allvals)]

        norm = (
            _make_symlog_norm(allvals)
            if use_symlog
            else mpl.colors.Normalize(vmin=0, vmax=allvals.quantile(0.98))
        )

        for col, (s, store_label) in enumerate(store_dict.items()):
            ax = axes[row, col]
            gdf.plot(
                ax=ax,
                column=col_prefix_fn(mode, s),
                norm=norm,
                cmap=cmap,
                missing_kwds={'color': 'lightgrey'},
            )
            ax.set_title(f'{store_label}\n({mode_label})')
            ax.set_axis_off()

        fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=axes[row, :],
            shrink=0.8,
            pad=0.02,
            extend='max',
            label=cbar_template.replace('{mode}', mode_label.lower()),
        )

    fig.suptitle(suptitle, fontsize=16)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_food_swamp_maps(swamp_gdf, out_path):
    """Plot food swamp ratio across the full Bay Area plus Oakland/Berkeley and SF zooms."""
    views = {
        'Bay Area': None,
        'Oakland / Berkeley': box_around(-122.27, 37.835, 7000),
        'San Francisco': box_around(-122.44, 37.76, 7500),
    }
    swamp_cols = ['food_swamp_walk_ratio', 'food_swamp_drive_ratio']
    norm = _make_symlog_norm(swamp_gdf[swamp_cols].stack().dropna())

    fig, axes = plt.subplots(3, 2, figsize=(14, 21))
    for r, (view, lims) in enumerate(views.items()):
        for c, (mode, label) in enumerate(MODE_LABELS_BUFFER.items()):
            ax = axes[r, c]
            swamp_gdf.plot(
                ax=ax,
                column=f'food_swamp_{mode}_ratio',
                norm=norm,
                cmap=RED_CMAP,
                edgecolor='white' if lims else 'none',
                linewidth=0.3,
                missing_kwds={'color': 'lightgrey'},
            )
            if lims:
                ax.set_xlim(lims[:2])
                ax.set_ylim(lims[2:])
            ax.set_title(f'{view}\n({label})')
            ax.set_axis_off()

    fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=RED_CMAP),
        ax=axes,
        shrink=0.5,
        pad=0.02,
        extend='max',
        label='Food swamp ratio: grocery / (convenience + liquor)',
    )
    fig.suptitle('Food Swamp Ratio per Tract: Bay Area, Oakland/Berkeley, and San Francisco', fontsize=16, y=0.92)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.show()


def network_segments(nodes, edges, bbox=None):
    """Extract deduplicated street line segments (optionally clipped to bbox)."""
    xy = nodes[['x', 'y']].to_numpy()
    a = nodes.index.get_indexer(edges['u'])
    b = nodes.index.get_indexer(edges['v'])
    lo = np.minimum(a, b).astype('int64')
    hi = np.maximum(a, b).astype('int64')
    key = np.unique(lo * len(nodes) + hi)  # one line per street, not per direction
    lo, hi = key // len(nodes), key % len(nodes)
    segs = np.stack([xy[lo], xy[hi]], axis=1)
    if bbox:
        x0, x1, y0, y1 = bbox
        mask = (
            (segs[:, :, 0].min(1) > x0) & (segs[:, :, 0].max(1) < x1) &
            (segs[:, :, 1].min(1) > y0) & (segs[:, :, 1].max(1) < y1)
        )
        segs = segs[mask]
    return segs


def plot_street_networks(bay_meters, out_path):
    """Plot walk, bike, and drive street networks (full region and Berkeley/Oakland zoom)."""
    zoom = box_around(-122.27, 37.84, 4000)  # 8 km box around Berkeley/Oakland
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    for j, mode in enumerate(NETWORK_COLORS):
        nodes = pd.read_pickle(f'../data/{mode}_nodes.pkl')
        edges = pd.read_pickle(f'../data/{mode}_edges.pkl')
        for i, bbox in enumerate([None, zoom]):
            ax = axes[i, j]
            bay_meters.boundary.plot(ax=ax, color='lightgrey', linewidth=0.3)
            segs = network_segments(nodes, edges, bbox)
            lw = 0.15 if bbox is None else 0.4
            ax.add_collection(LineCollection(segs, linewidths=lw, colors=NETWORK_COLORS[mode]))
            if bbox:
                ax.set_xlim(bbox[0], bbox[1])
                ax.set_ylim(bbox[2], bbox[3])
            title = f'{mode.title()} network' + (' (Berkeley/Oakland zoom)' if bbox else '')
            ax.set_title(title)
            ax.set_aspect('equal')
            ax.set_axis_off()
        del nodes, edges
        gc.collect()

    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.show()


def plot_vehicle_impact_grid(gdf, row_specs, suptitle, out_path, diverging=False):
    """Plot 2x4 grid of Car-Ownership Advantage (row 0) and Car-Free Access Penalty (row 1)."""
    cmap = RED_DIV_CMAP if diverging else RED_CMAP
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    for row, (cols, row_title, cbar_label) in enumerate(row_specs):
        stacked = gdf[cols].stack().dropna()
        if diverging:
            vmin = min(stacked.quantile(0.02), -0.01)
            vmax = max(stacked.quantile(0.98), 0.01)
            norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
            extend = 'both'
        else:
            norm = mpl.colors.Normalize(vmin=0, vmax=stacked.quantile(0.98))
            extend = 'max'

        for col, (s, label) in enumerate(STORE_LABELS.items()):
            ax = axes[row, col]
            gdf.plot(
                ax=ax,
                column=cols[col],
                norm=norm,
                cmap=cmap,
                missing_kwds={'color': 'lightgrey'},
            )
            ax.set_title(f'{label}\n{row_title}')
            ax.set_axis_off()

        fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=axes[row, :],
            shrink=0.8,
            pad=0.02,
            extend=extend,
            label=cbar_label,
        )

    fig.suptitle(suptitle, fontsize=16, y=1.01)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_carfree_scatter(time_census_map, out_path, min_households=100, n_label=4):
    """Scatter of car-free share (x) vs. the car-free time gap (y), one panel per store type.

    Point size = number of zero-vehicle households, color = county. Dashed curves are lines of constant
    tract-average penalty (share x gap), the quantity mapped in the vehicle-impact figure.
    Displays a table of the top `n_label` highest-burden tracts per store type below the plot.
    """
    df = time_census_map[time_census_map['total_households'] >= min_households].copy()
    df['county'] = df['geoid'].str[:5].map(COUNTY_MAP)
    df['pct_no_car'] = 100 * df['ratio_0_vehicle']

    gap_cols = [f'car_free_time_gap_{K_NEAREST}_{s}' for s in STORE_LABELS]
    ymax = df[gap_cols].stack().quantile(0.995)

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5), sharex=True, sharey=True)
    rows = []

    for ax, (s, label), gap_col in zip(axes, STORE_LABELS.items(), gap_cols):
        sub = df.dropna(subset=[gap_col, 'pct_no_car'])

        # lines of constant penalty: penalty = share x gap, so gap = penalty / share
        xs = np.linspace(0.5, max(sub['pct_no_car'].max(), 1) * 1.05, 200)
        y_label = 0.3 * ymax
        for penalty in [1, 2, 4]:
            ax.plot(xs, penalty / (xs / 100), ls='--', lw=0.8, color='grey', zorder=1)
            ax.text(100 * penalty / y_label, y_label, f' {penalty} min',
                    fontsize=8, color='grey', va='center', ha='left')

        for county, color in COUNTY_COLORS.items():
            c = sub[sub['county'] == county]
            ax.scatter(c['pct_no_car'], c[gap_col], s=8 + c['hh_veh_0'] / 12, color=color, alpha=0.55,
                       edgecolor='white', linewidth=0.3, label=county, zorder=2)

        # collect the tracts with the most car-free household-minutes (zero-vehicle households x gap)
        burden = sub['hh_veh_0'] * sub[gap_col]
        for idx, r in sub.loc[burden.nlargest(n_label).index].iterrows():
            rows.append({
                'Store Type': label,
                'Tract': r['tract_name'].split(',')[0].replace('Census Tract ', 'CT '),
                'County': r['county'],
                'Zero-Vehicle HH': int(r['hh_veh_0']),
                'No Vehicle (%)': round(r['pct_no_car'], 1),
                'Car-Free Gap (min)': round(r[gap_col], 1),
                'Burden (HH-min)': round(burden.loc[idx], 1),
            })

        ax.set_ylim(0, ymax * 1.05)
        ax.set_title(label)
        ax.set_xlabel('Households with no vehicle (%)')
        ax.grid(alpha=0.2)

    axes[0].set_ylabel('Car-free gap: extra minutes on foot vs. driving\n(walk time - drive time, 10 nearest)')

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc='upper right', ncol=3, frameon=False, bbox_to_anchor=(0.99, 1.02))
    for handle in legend.legend_handles:
        handle.set_sizes([40])
    fig.suptitle('Who is stuck without a car? Car-free share vs. car-free time gap '
                 '(point size = zero-vehicle households)', fontsize=14, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.show()

    top_tracts = pd.DataFrame(rows)
    display(top_tracts)
    return top_tracts


def plot_swamp_vs_grocery_time(time_census_map, swamp_gdf, census, out_path, min_pop=500):
    """Scatter of food swamp ratio (buffer-based) vs. network travel time to grocery stores, walk and drive."""
    ratio_cols = ['food_swamp_walk_ratio', 'food_swamp_drive_ratio']
    df = time_census_map.merge(swamp_gdf[['geoid'] + ratio_cols], on='geoid', how='left')
    df = df.merge(census[['geoid', 'total_pop']], on='geoid', how='left')
    df = df[df['total_pop'] >= min_pop].copy()
    df['pct_no_car'] = 100 * df['ratio_0_vehicle']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    specs = [
        ('walk', 'Walking (0.5 mi buffer vs. walking time)'),
        ('drive', 'Driving (5 mi buffer vs. driving time)'),
    ]
    for ax, (mode, title) in zip(axes, specs):
        xcol = f'food_swamp_{mode}_ratio'
        ycol = f'{mode}_avg_time_{K_NEAREST}_grocery'
        sub = df.dropna(subset=[xcol, ycol, 'pct_no_car'])
        rho = spearmanr(sub[xcol], sub[ycol]).correlation

        points = ax.scatter(
            sub[xcol], sub[ycol], c=sub['pct_no_car'], cmap=RED_CMAP_REV,
            s=6 + sub['total_pop'] / 400, alpha=0.7, edgecolor='white', linewidth=0.3,
            vmin=0, vmax=sub['pct_no_car'].quantile(0.98),
        )
        if mode == 'walk':
            ax.set_xscale('symlog', linthresh=0.1)  # many zeros and a long right tail
            ticks = [0, 0.1, 0.25, 0.5, 1, 2, 4, 8]
            ax.set_xticks([t for t in ticks if t <= sub[xcol].max() * 1.5])
            ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.axvline(1, color='grey', ls='--', lw=0.8)
        median_time = sub[ycol].median()
        ax.axhline(median_time, color='grey', ls=':', lw=0.8)
        ax.text(0.98, median_time, 'median', transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=8, color='grey')
        ax.set_xlabel('Food swamp ratio: grocery / (convenience + liquor)   [1 = parity]')
        ax.set_ylabel(f'Avg {mode} time to 10 nearest grocery stores (min)')
        ax.set_title(f'{title}\nSpearman rho = {rho:.2f}, n = {len(sub)}')
        ax.grid(alpha=0.2)
        fig.colorbar(points, ax=ax, label='Households with no vehicle (%)', extend='max')

    fig.suptitle('Does the swamp ratio match what residents actually face? (point size = population)',
                 fontsize=14, y=1.03)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.show()


def map_view_menu(x_position):
    """Plotly dropdown that jumps the map to the Bay Area, Oakland/Berkeley, or San Francisco."""
    buttons = [
        {
            'label': name,
            'method': 'relayout',
            'args': [{'map.center.lat': view['lat'], 'map.center.lon': view['lon'], 'map.zoom': view['zoom']}],
        }
        for name, view in MAP_VIEWS.items()
    ]
    return _make_dropdown(buttons, x_position)


def plot_food_swamp_plotly(swamp_table, geojson, out_path, full_html=False, include_plotlyjs=False):
    """Interactive food swamp map: walking layer first, driving layer in a dropdown, plus zoom presets."""
    ids = swamp_table.index.tolist()

    # arcsinh acts like the symlog scale of the static maps: linear near zero, logarithmic above
    ratio_cols = ['food_swamp_walk_ratio', 'food_swamp_drive_ratio']
    allvals = swamp_table[ratio_cols].stack().dropna()
    linthresh = allvals[allvals > 0].quantile(0.05)
    vmax = allvals.quantile(0.98)
    zmax = float(np.arcsinh(vmax / linthresh))
    tick_values = [v for v in [0, 0.1, 0.25, 0.5, 1, 2, 4, 8] if v <= vmax]
    tick_positions = [float(np.arcsinh(v / linthresh)) for v in tick_values]
    tick_labels = [str(v) for v in tick_values]

    fig = go.Figure()
    base_text = swamp_table['tract'] + ', ' + swamp_table['town'] + '<br>No ratio: no convenience or liquor stores nearby'
    _add_grey_base_layer(fig, geojson, ids, base_text)

    for mode, buffer_text in [('walk', '0.5 mi'), ('drive', '5 mi')]:
        z = np.arcsinh(swamp_table[f'food_swamp_{mode}_ratio'] / linthresh)
        hover = (
            '<b>%{customdata[0]}</b><br>%{customdata[1]}, %{customdata[2]} County<br>'
            'Food swamp ratio: %{customdata[3]:.2f}<br>'
            f'Avg stores within {buffer_text} of a sample point:<br>'
            'grocery %{customdata[4]:.1f}, convenience %{customdata[5]:.1f}, liquor %{customdata[6]:.1f}<br>'
            'Population: %{customdata[7]:,.0f}<br>'
            'Households with no vehicle: %{customdata[8]:.1f}%<extra></extra>'
        )
        fig.add_trace(go.Choroplethmap(
            geojson=geojson,
            locations=ids,
            z=z.tolist(),
            customdata=build_swamp_hover_data(swamp_table, mode),
            hovertemplate=hover,
            coloraxis='coloraxis',
            marker_line_width=0.3,
            marker_line_color='white',
            visible=(mode == 'walk'),
        ))

    layer_menu = _make_dropdown([
        {'label': 'Walking (0.5 mi)', 'method': 'restyle', 'args': [{'visible': [True, True, False]}]},
        {'label': 'Driving (5 mi)', 'method': 'restyle', 'args': [{'visible': [True, False, True]}]},
    ], x_position=0.0)

    fig.update_layout(
        coloraxis={
            'colorscale': 'Viridis',
            'cmin': 0,
            'cmax': zmax,
            'colorbar': {
                'title': {'text': 'Food swamp ratio<br>grocery / (convenience + liquor)'},
                'tickvals': tick_positions,
                'ticktext': tick_labels,
            },
        },
        updatemenus=[layer_menu, map_view_menu(0.17)],
        title={'text': 'Food Swamp Ratio per Tract (hover for details, scroll to zoom)', 'x': 0.01},
    )
    _finalize_plotly_map(fig, out_path, div_id='food-swamp-map',
                         full_html=full_html, include_plotlyjs=include_plotlyjs)


def plot_time_toggle_plotly(time_table, geojson, out_path, full_html=False, include_plotlyjs=False):
    """Interactive travel-time map: store type and view (normal vs. car-free) toggle in dropdowns."""
    ids = time_table.index.tolist()
    k = K_NEAREST
    store_keys = list(STORE_LABELS.keys())
    first_store = store_keys[0]

    # one color range per view, shared by the four store types (clipped at the 98th percentile)
    zmax_per_view = [
        float(time_table[[f'{prefix}{k}_{s}' for s in store_keys]].stack().dropna().quantile(0.98))
        for _, prefix, _ in TIME_VIEWS
    ]

    hover = (
        '<b>%{customdata[0]}</b><br>%{customdata[1]}, %{customdata[2]} County<br>'
        'Store type: %{customdata[3]} (10 nearest)<br>'
        'Walk: %{customdata[4]:.1f} min | Bike: %{customdata[5]:.1f} min | Drive: %{customdata[6]:.1f} min<br>'
        'Car-free gap (walk - drive): %{customdata[7]:.1f} min<br>'
        'Households with no vehicle: %{customdata[8]:.1f}%<br>'
        'Tract-average penalty: %{customdata[9]:.1f} min<br>'
        'Population: %{customdata[10]:,.0f}<extra></extra>'
    )

    fig = go.Figure()
    base_text = time_table['tract'] + ', ' + time_table['town'] + '<br>No value: too few stores reachable'
    _add_grey_base_layer(fig, geojson, ids, base_text)

    # one trace per view; the store dropdown swaps the numbers, the view dropdown swaps the visible trace
    first_hover = build_time_hover_data(time_table, first_store)
    for i, (_, prefix, cbar_title) in enumerate(TIME_VIEWS):
        fig.add_trace(go.Choroplethmap(
            geojson=geojson,
            locations=ids,
            z=time_table[f'{prefix}{k}_{first_store}'].tolist(),
            customdata=first_hover,
            hovertemplate=hover,
            colorscale='Viridis',
            reversescale=True,
            zmin=0,
            zmax=zmax_per_view[i],
            colorbar={'title': {'text': cbar_title}},
            marker_line_width=0.3,
            marker_line_color='white',
            visible=(i == 0),
        ))
    view_traces = list(range(1, len(TIME_VIEWS) + 1))

    store_buttons = [
        {
            'label': STORE_LABELS[s],
            'method': 'restyle',
            'args': [
                {
                    'z': [time_table[f'{prefix}{k}_{s}'].tolist() for _, prefix, _ in TIME_VIEWS],
                    'customdata': [build_time_hover_data(time_table, s)] * len(TIME_VIEWS),
                },
                view_traces,
            ],
        }
        for s in store_keys
    ]

    view_buttons = [
        {
            'label': label,
            'method': 'restyle',
            'args': [{'visible': [True] + [j == i for j in range(len(TIME_VIEWS))]}],
        }
        for i, (label, _, _) in enumerate(TIME_VIEWS)
    ]

    fig.update_layout(
        updatemenus=[
            _make_dropdown(store_buttons, 0.0),
            _make_dropdown(view_buttons, 0.13),
            map_view_menu(0.40),
        ],
        title={'text': 'Average Travel Time to the 10 Nearest Stores (lower is better; yellow = shorter)', 'x': 0.01},
    )
    _finalize_plotly_map(fig, out_path, div_id='travel-time-map',
                         full_html=full_html, include_plotlyjs=include_plotlyjs)
