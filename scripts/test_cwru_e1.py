from collections import Counter

from src.data.loaders.cwru import build_cwru_dataset


def main() -> None:
    x, y, groups, meta = build_cwru_dataset(
        experiment="e1",
        normal_dir="data/raw/cwru/normal",
        fault_dir="data/raw/cwru/12k_de_fault",
        window_size=1024,
        stride=1024,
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