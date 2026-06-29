import argparse
from pathlib import Path

import pandas as pd


USERID = "userid"
ITEMID = "itemid"
RATING = "rating"
TS = "ts"
LABEL = "label"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data_exchange_center" / "offline" / "ml-1m" / "ratings.dat"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "analysis" / "outputs"


def load_ratings(data_path: Path) -> pd.DataFrame:
    return pd.read_csv(
        data_path,
        sep="::",
        engine="python",
        header=None,
        names=[USERID, ITEMID, RATING, TS],
    )


def add_implicit_label(ratings: pd.DataFrame) -> pd.DataFrame:
    ratings = ratings.copy()
    ratings[LABEL] = ratings[RATING].map(lambda rating: 1 if rating > 3 else 0)
    return ratings


def profile_data(ratings: pd.DataFrame) -> dict:
    user_behavior_counts = ratings.groupby(USERID).size()
    item_interaction_counts = ratings.groupby(ITEMID).size()
    label_counts = ratings[LABEL].value_counts().sort_index()

    return {
        "user_count": ratings[USERID].nunique(),
        "item_count": ratings[ITEMID].nunique(),
        "behavior_count": len(ratings),
        "label_counts": label_counts,
        "positive_count": int(label_counts.get(1, 0)),
        "negative_count": int(label_counts.get(0, 0)),
        "user_behavior_counts": user_behavior_counts,
        "item_interaction_counts": item_interaction_counts,
    }


def print_profile(profile: dict) -> None:
    positive_count = profile["positive_count"]
    negative_count = profile["negative_count"]
    total = positive_count + negative_count
    positive_ratio = positive_count / total if total else 0
    negative_ratio = negative_count / total if total else 0

    print("Data Profile")
    print(f"- 用户数: {profile['user_count']}")
    print(f"- item 数: {profile['item_count']}")
    print(f"- 行为数: {profile['behavior_count']}")
    print(
        "- 正负样本比例: "
        f"正样本={positive_count} ({positive_ratio:.4f}), "
        f"负样本={negative_count} ({negative_ratio:.4f}), "
        f"正:负={positive_count}:{negative_count}"
    )

    print("\n用户行为次数分布:")
    print(profile["user_behavior_counts"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))

    print("\nitem 被交互次数分布:")
    print(profile["item_interaction_counts"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))


def plot_profile(profile: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import seaborn as sns

        sns.set_theme(style="whitegrid")
        plotter = "seaborn"
    except ImportError:
        sns = None
        plotter = "matplotlib"

    import matplotlib.pyplot as plt

    label_counts = profile["label_counts"].rename(index={0: "negative", 1: "positive"})
    user_behavior_counts = profile["user_behavior_counts"]
    item_interaction_counts = profile["item_interaction_counts"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    if sns is not None:
        sns.barplot(x=label_counts.index.astype(str), y=label_counts.values, ax=axes[0])
        sns.histplot(user_behavior_counts, bins=50, ax=axes[1])
        sns.histplot(item_interaction_counts, bins=50, ax=axes[2])
    else:
        axes[0].bar(label_counts.index.astype(str), label_counts.values)
        axes[1].hist(user_behavior_counts, bins=50)
        axes[2].hist(item_interaction_counts, bins=50)

    axes[0].set_title("Positive / Negative Samples")
    axes[0].set_xlabel("label")
    axes[0].set_ylabel("count")

    axes[1].set_title("User Behavior Count Distribution")
    axes[1].set_xlabel("behavior count per user")
    axes[1].set_ylabel("user count")

    axes[2].set_title("Item Interaction Count Distribution")
    axes[2].set_xlabel("interaction count per item")
    axes[2].set_ylabel("item count")

    fig.tight_layout()
    output_path = output_dir / "data_profile.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"\n可视化完成: {output_path}")
    print(f"绘图库: {plotter}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile MovieLens behavior data.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH, help="ratings.dat path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="plot output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ratings = add_implicit_label(load_ratings(args.data_path))
    profile = profile_data(ratings)
    print_profile(profile)
    plot_profile(profile, args.output_dir)


if __name__ == "__main__":
    main()
