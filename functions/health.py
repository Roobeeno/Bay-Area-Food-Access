def make_wide(health_long, keys, indicator_names, value_column, suffix=""):
    wide = health_long.pivot(index=keys,
                             columns="measure",
                             values=value_column)
    wide.columns = [f"{indicator_names[col]}{suffix}" for col in wide.columns]

    return wide

import matplotlib.pyplot as plt
import seaborn as sns


def health_boxplot(data, column, title):
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=data, x="countyname", y=column)
    plt.xlabel("County")
    plt.ylabel("Estimated prevalence (%)")
    plt.title(title)
    plt.tight_layout()
    plt.show()

def correlation_heatmap(data, title, filename, figsize=(9, 5)):
    plt.figure(figsize=figsize)

    sns.heatmap(
        data,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        cbar_kws={"label": "Spearman Correlation"}
    )

    plt.title(title)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()