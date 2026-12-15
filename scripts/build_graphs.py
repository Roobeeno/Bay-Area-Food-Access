import gc, resource, sys, time
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely, osmnx as ox, pyproj
from shapely.geometry import box
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent          # Bay-Area-Food-Access/
DATA = ROOT / 'data'
TILES = DATA / 'tiles'
TILES.mkdir(exist_ok=True)
TILE = 10_000

bay = pd.read_csv(DATA / 'bay_tracts.csv', dtype={'geoid': str})
bay_meters = gpd.GeoDataFrame(bay, geometry=gpd.GeoSeries.from_wkt(bay['geometry']),
                              crs='EPSG:4326').to_crs(26910)
land = shapely.union_all(bay_meters.geometry.values)

def mem():                                   # peak memory of this script so far, MB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024

FAILED = []

def fetch(t, stem, mode, depth=0):
    """Graphs for polygon t (meters). On repeated failure, split into four pieces and recurse."""
    gpath, spath, epath = TILES / f'{stem}.graphml', TILES / f'{stem}.split', TILES / f'{stem}.empty'
    if gpath.exists():
        return [ox.load_graphml(gpath)]
    if epath.exists():
        return []
    if not spath.exists():
        poly = gpd.GeoSeries([t], crs=26910).to_crs(4326).iloc[0]
        for attempt in range(3):
            try:
                g = ox.graph_from_polygon(poly, network_type=mode, simplify=False,
                                          retain_all=True, truncate_by_edge=True)
                ox.save_graphml(g, gpath)
                return [g]
            except Exception as e:
                if isinstance(e, (ox._errors.InsufficientResponseError, ValueError)) and not t.intersects(land):
                    epath.touch()                       # open water with no roads: genuinely empty
                    return []
                print(f'{mode} {stem}: {type(e).__name__}, retry in {20 * 2**attempt}s', flush=True)
                time.sleep(20 * 2**attempt)
        if depth == 2:
            FAILED.append(stem)
            return []
        spath.touch()                                   # remember to go straight to the pieces next time
    x0, y0, x1, y1 = t.bounds
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    quads = [box(x0, y0, xm, ym), box(xm, y0, x1, ym), box(x0, ym, xm, y1), box(xm, ym, x1, y1)]
    return [g for k, q in enumerate(quads) for g in fetch(q.buffer(250), f'{stem}_{k}', mode, depth + 1)]

def get_tables(mode):
    npath, epath = DATA / f'{mode}_nodes.pkl', DATA / f'{mode}_edges.pkl'
    if epath.exists():
        return pd.read_pickle(npath), pd.read_pickle(epath)
    FAILED.clear()
    hull = shapely.union_all(bay_meters.geometry.values).convex_hull.buffer(1000)
    minx, miny, maxx, maxy = hull.bounds
    tiles = [box(x, y, x + TILE, y + TILE).buffer(500)
             for x in np.arange(minx, maxx, TILE) for y in np.arange(miny, maxy, TILE)]
    tiles = [t for t in tiles if t.intersects(hull)]

    N, E = [], []
    for i, t in enumerate(tiles):
        for g in fetch(t, f'{mode}_{i}', mode):
            N.append(pd.DataFrame([(n, d['x'], d['y']) for n, d in g.nodes(data=True)], columns=['id', 'x', 'y']))
            E.append(pd.DataFrame([(u, v, d['length']) for u, v, d in g.edges(data=True)], columns=['u', 'v', 'length']))
        gc.collect()
        print(f'{mode}: tile {i + 1}/{len(tiles)} done (peak {mem()} MB)', flush=True)
    if FAILED:
        raise RuntimeError(f'{mode}: {len(FAILED)} pieces failed {FAILED}. Nothing saved; rerun to retry them. '
                           f'If a piece is open water or islands, create data/tiles/<name>.empty to accept it.')

    nodes = pd.concat(N).drop_duplicates('id').set_index('id')
    edges = pd.concat(E).groupby(['u', 'v'], as_index=False)['length'].min()
    nodes['x'], nodes['y'] = pyproj.Transformer.from_crs(4326, 26910, always_xy=True).transform(
        nodes['x'].values, nodes['y'].values)
    idx = pd.Index(nodes.index)
    ui, vi = idx.get_indexer(edges['u']), idx.get_indexer(edges['v'])
    ok = (ui >= 0) & (vi >= 0)
    edges, ui, vi = edges[ok], ui[ok], vi[ok]
    _, lab = connected_components(coo_matrix((np.ones(len(ui)), (ui, vi)), shape=(len(idx),) * 2),
                                  directed=True, connection='strong')
    keep = np.bincount(lab)[lab] >= 500                 # drop tiny fragments only
    nodes, edges = nodes[keep], edges[keep[ui] & keep[vi]]
    nodes.to_pickle(npath)
    edges.to_pickle(epath)
    return nodes, edges

if __name__ == '__main__':
    for m in sys.argv[1:]:
        try:
            get_tables(m)
            print(f'{m} tables ready', flush=True)
        except RuntimeError as e:
            print(f'ERROR {e}', flush=True)             # move on to the next mode; rerun later for this one