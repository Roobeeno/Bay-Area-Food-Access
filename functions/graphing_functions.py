from ipywidgets import Dropdown, Output, VBox
import json
import plotly.graph_objects as go
import matplotlib.pyplot as plt

MIN_QUALIFYING = 10

BASE_LAYOUT = dict(
    map=dict(
        style="carto-positron",
        center=dict(lat=37.8287, lon=-122.2800),
        zoom=10,
    ),
    margin=dict(l=0, r=0, t=30, b=0),
    height=600,
)

CULTURE_CFG = {
    "Hispanic":        ("hispanic_tract",        "dist_hispanic_cultural",        "hispanic"),
    "East Asian":      ("east_asian_tract",      "dist_east_asian_cultural",      "east_asian"),
    "South Asian":     ("south_asian_tract",     "dist_south_asian_cultural",     "south_asian"),
    "Southeast Asian": ("southeast_asian_tract", "dist_southeast_asian_cultural", "southeast_asian"),
    "African":         ("african_tract",         "dist_african_cultural",         "african"),
    "Muslim":          ("muslim_est_tract",      "dist_muslim_cultural",          "muslim"),
}

# functions/graphing_functions.py

def build_map(culture_name, bay_plot, stores_plot):
    flag_col, dist_col, store_flag = CULTURE_CFG[culture_name]
    fig = go.Figure(layout=BASE_LAYOUT)

    if dist_col not in bay_plot.columns:
        return fig  # nothing to plot

    n_qualifying = int(bay_plot[flag_col].sum()) if flag_col in bay_plot.columns else 0
    use_all = (
        flag_col is None
        or flag_col not in bay_plot.columns
        or n_qualifying < MIN_QUALIFYING
    )

    if use_all:
        tract_data = bay_plot[bay_plot[dist_col].notna()].copy()
    else:
        tract_data = bay_plot[bay_plot[flag_col] & bay_plot[dist_col].notna()].copy()

    tract_data = tract_data.drop(columns=["geometry_center"], errors="ignore")

    if len(tract_data) > 0:
        geojson = json.loads(tract_data.to_json())
        for feat in geojson["features"]:
            feat["id"] = feat["properties"].get("geoid")
        fig.add_trace(
            go.Choroplethmap(
                geojson=geojson,
                locations=tract_data["geoid"],
                z=tract_data[dist_col],
                featureidkey="id",
                coloraxis="coloraxis",
                marker_opacity=0.6,
                marker_line_width=0.5,
                marker_line_color="rgba(0,0,0,0.3)",
                name=f"{culture_name} tracts",
            )
        )

    culture_stores = stores_plot[stores_plot[store_flag]]
    if len(culture_stores) > 0:
        customdata = culture_stores.apply(
            lambda r: [
                r.get("name", ""),
                r.get("primary_type", ""),
                r.get("rating", "N/A"),
                r.get("address", ""),
            ],
            axis=1,
        ).tolist()
        fig.add_trace(
            go.Scattermap(
                lat=culture_stores["lat"],
                lon=culture_stores["lon"],
                mode="markers",
                marker=dict(size=8, color="darkred", opacity=0.85),
                text=culture_stores["name"],
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "<i>Type:</i> %{customdata[1]}<br>"
                    "<i>Rating:</i> %{customdata[2]}<br>"
                    "<i>Address:</i> %{customdata[3]}"
                    "<extra></extra>"
                ),
                name="Stores",
            )
        )
    return fig


def build_all_cultures_html(path="hello.html", bay_plot=None, stores_plot=None):
    if bay_plot is None or stores_plot is None:
        raise ValueError(
            "build_all_cultures_html requires bay_plot and stores_plot. "
        )  
    
    fig = go.Figure(layout=BASE_LAYOUT)
    culture_names = list(CULTURE_CFG.keys())
    ranges = {}
    for i, culture_name in enumerate(culture_names):
        sub = build_map(culture_name, bay_plot, stores_plot)
        start = len(fig.data)
        for tr in sub.data:
            tr.visible = (i == 0)
            fig.add_trace(tr)
        ranges[culture_name] = (start, len(fig.data))

    n_traces = len(fig.data)
    buttons = []
    for i, culture_name in enumerate(culture_names):
        start, end = ranges[culture_name]
        vis = [False] * n_traces
        for j in range(start, end):
            vis[j] = True
        buttons.append(dict(
            label=culture_name,
            method="update",
            args=[{"visible": vis}],
        ))

    fig.update_layout(
        coloraxis=dict(
            colorscale="YlOrRd",
            colorbar=dict(title="distance (m)", thickness=15, len=0.6),
        ),
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            showactive=True,
            x=0.0, xanchor="left",
            y=1.12, yanchor="top",
        )],
        uirevision="keep",
    )
    fig.write_html(path, include_plotlyjs="cdn")
    return fig
    
def on_change(change):
    with out:
        out.clear_output(wait=True)
        fig = build_map(change["new"])
        fig.show()

dropdown = Dropdown(options=list(CULTURE_CFG.keys()), value="Hispanic", description="Culture:")
dropdown.observe(on_change, names="value")


def draw_bar(bay_crs, threshold=1000, out_path=None):
    both = bay_crs.dropna(subset=["dist_nearest_cultural", "dist_any_store"]).copy()

    q1 = both[(both["dist_any_store"] <= threshold) & (both["dist_nearest_cultural"] <= threshold)]
    q2 = both[(both["dist_any_store"] <= threshold) & (both["dist_nearest_cultural"] >  threshold)]
    q3 = both[(both["dist_any_store"] >  threshold) & (both["dist_nearest_cultural"] <= threshold)]
    q4 = both[(both["dist_any_store"] >  threshold) & (both["dist_nearest_cultural"] >  threshold)]

    n = len(both)
    labels = [
        "Food-secure, \nculturally served",
        "Food-secure,\ncultural desert",
        "Food desert,\nculturally served",
        "Food desert,\ncultural desert",
    ]
    counts = [len(q1), len(q2), len(q3), len(q4)]
    pcts   = [c / n * 100 for c in counts]
    colors = ["#27ae60", "#c0392b", "#3498db", "#8e44ad"]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(labels, counts, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)

    for bar, c, p in zip(bars, counts, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + n * 0.01,
                f"{c}\n({p:.1f}%)",
                ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Number of census tracts", fontsize=12)
    ax.set_title(f"Cultural access vs. food desert — threshold = {threshold:,} m  (n = {n})",
                 fontsize=13)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="y", alpha=0.2)

    # emphasize Q2 (the key finding)
    bars[1].set_edgecolor("#922b21")
    bars[1].set_linewidth(2)

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"Threshold = {threshold:,} m  (n = {n})")