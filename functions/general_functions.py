import pandas as pd
import geopandas as gpd

HISPANIC_TERMS = [
    "ahorro", "mercado", "tienda", "carniceria", "rancho",
    "tierra", "latina", "supermercado", "mexican", "chico",
]
EASTASIAN_TERMS = [
    "china", "h-mart", "asian", "chinese", "wing", "sheng",
    "tian", "kee", "h mart", "99 ranch", "filipino",
]
SOUTHASIAN_TERMS = [
    "india", "indian", "namaste", "bharat",
    "bazar", "nepal", "punjabi", "coconut hill",
]
SOUTHEASTASIAN_TERMS = [
    "thai", "viet", "vietnamese", "pho", "saigon", "filipino", "pinoy",
    "seafood city", "island pacific", "oriental", "burmese", "cambodian",
    "lao", "hmong", "indonesian", "malaysian", "singapore",
]
AFRICAN_TERMS = [
    "african", "ethiopian", "eritrean", "somali", "nigerian", "ghanaian",
    "kenyan", "senegal", "sengalese", "south african", "addis", "abyssinia",
    "habesha", "injera", "suya", "jollof", "west african", "east african",
    "mama africa", "kongo", "congo", "liberia", "cameroon", "togo", "benin",
]
HALAL_TERMS = [
    "halal", "zabiha", "halaal", "kabul", "afghan", "zamzam", "madni",
    "jazeera", "salam", "naseeb", "al-madina", "almadina", "bismillah",
    "tayyiba", "tayyib", "makkah", "madinah", "quraish", "sunnah",
    "mediterranean", "levant", "saj", "shawarma", "falafel", "kabob",
    "kebab", "persian", "iranian", "turkish", "bosnian", "somali",
]

FOOD_RETAIL_TYPES = {
    "grocery_store", "liquor_store", "convenience_store",
    "asian_grocery_store", "supermarket", "health_food_store",
    "farmers_market", "butcher_shop", "market", "wholesaler",
    "discount_supermarket", "hypermarket",
}
BORDERLINE_TYPES = {
    "deli", "halal_restaurant", "middle_eastern_restaurant",
    "korean_restaurant", "bakery", "general_store", "supplier",
    "discount_store",
}
FOOD_RETAIL_SIGNALS = {
    "grocery_store", "supermarket", "convenience_store",
    "asian_grocery_store", "health_food_store", "farmers_market",
    "butcher_shop", "halal_grocery_store", "liquor_store",
}

PREMIUM_NAMES = [
    "whole foods", "trader joe", "sprouts", "bristol farms", "erewhon",
    "mollie stone", "lunardi", "bi-rite", "berkeley bowl", "oliver",
    "piedmont", "market hall", "diablo foods", "andronico", "draeger",
]
BUDGET_NAMES = [
    "food maxx", "foodmaxx", "winco", "grocery outlet", "dollar tree",
    "dollar general", "family dollar", "smart & final", "smart and final",
    "food 4 less", "mexican produce", "super 99", "99 cent",
]

CULTURES = {
    "hispanic":        ("dist_hispanic_cultural",        "hispanic_tract"),
    "east_asian":      ("dist_east_asian_cultural",      "east_asian_tract"),
    "south_asian":     ("dist_south_asian_cultural",     "south_asian_tract"),
    "southeast_asian": ("dist_southeast_asian_cultural", "southeast_asian_tract"),
    "african":         ("dist_african_cultural",         "african_tract"),
    "muslim":          ("dist_muslim_cultural",          "muslim_est_tract"),
}


def is_food_retail(row):
    pt = str(row["primary_type"]).strip().lower()
    types_str = str(row["types"]).lower()
    types_set = {t.strip() for t in types_str.split(",") if t.strip()}
    if pt in FOOD_RETAIL_TYPES:
        return True
    if pt in BORDERLINE_TYPES and (types_set & FOOD_RETAIL_SIGNALS):
        return True
    return False


def name_matches(name, terms):
    if not isinstance(name, str):
        return False
    lowercase_name = name.lower()
    return any(term in lowercase_name for term in terms)


def classify_culture(row):
    tags = list(row["types"])
    tags.append(row["primary_type"])
    name = row["name"]
    return pd.Series({
        "hispanic":        name_matches(name, HISPANIC_TERMS),
        "east_asian":      name_matches(name, EASTASIAN_TERMS),
        "south_asian":     name_matches(name, SOUTHASIAN_TERMS),
        "southeast_asian": name_matches(name, SOUTHEASTASIAN_TERMS),
        "muslim":          name_matches(name, HALAL_TERMS),
        "african":         name_matches(name, AFRICAN_TERMS),
    })


def tract_distance(stores_types, gdf, colname):
    """Nearest store distance (meters) from each tract centroid."""
    centers = gpd.GeoDataFrame(
        {"geoid": gdf["geoid"].values},
        geometry=gdf["geometry_center"].values,
        crs=3310,
    )
    nearest = gpd.sjoin_nearest(
        centers[["geoid", "geometry"]],
        stores_types[["name", "geometry"]],
        how="left",
        max_distance=10000,
        distance_col="dist_m",
    )
    return (
        nearest.groupby("geoid")["dist_m"].min()
        .reindex(gdf["geoid"].values)
        .rename(colname)
    )


def _nearest_distance(row):
    dists = []
    for _, (dist_col, flag_col) in CULTURES.items():
        if flag_col not in row.index or dist_col not in row.index:
            continue
        d = row[dist_col]
        if bool(row[flag_col]) and pd.notna(d):
            dists.append(d)
    return min(dists) if dists else float("nan")


def _nearest_name(row):
    best, best_d = None, float("inf")
    for cult, (dist_col, flag_col) in CULTURES.items():
        if flag_col not in row.index or dist_col not in row.index:
            continue
        d = row[dist_col]
        if bool(row[flag_col]) and pd.notna(d) and d < best_d:
            best, best_d = cult, d
    return best


def price_tier(row):
    name = row["name"].lower()
    pt = str(row["primary_type"]).lower()
    if any(p in name for p in PREMIUM_NAMES):
        return "premium"
    if any(b in name for b in BUDGET_NAMES):
        return "budget"
    if pt == "discount_supermarket":
        return "budget"
    if pt == "health_food_store":
        return "premium"
    if pt == "supermarket":
        return "mid"
    if pt in ("grocery_store", "asian_grocery_store", "market"):
        return "mid"
    if pt in ("convenience_store", "liquor_store", "gas_station"):
        return "convenience"
    return "mid"