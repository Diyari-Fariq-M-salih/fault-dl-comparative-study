from collections import Counter

from src.data.loaders.cwru import build_phase1_dataset


def main() -> None:
    x, y, groups, meta = build_phase1_dataset(
        root_dir="data/raw/cwru_phase1_expanded",
        window_size=1024,
        stride=512,
        normalize=True,
    )

    print("X shape:", x.shape)
    print("y shape:", y.shape)
    print("groups shape:", groups.shape)
    print("label counts:", Counter(y.tolist()))
    print("group counts:", Counter(groups.tolist()))
    print("meta:")
    for item in meta:
        print(item)


if __name__ == "__main__":
    main()