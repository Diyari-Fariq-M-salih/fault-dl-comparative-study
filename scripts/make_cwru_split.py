from collections import defaultdict

from src.data.loaders.cwru import build_phase1_dataset


def main() -> None:
    x, y, groups, meta = build_phase1_dataset(
        root_dir="data/raw/cwru_phase1_expanded",
        window_size=1024,
        stride=512,
        normalize=True,
    )

    by_file = {}
    for item in meta:
        by_file[item["file_id"]] = item

    label_to_files = defaultdict(list)
    for item in meta:
        label_to_files[item["label_name"]].append(item["file_id"])

    print("Files by class:")
    for label_name, file_ids in label_to_files.items():
        print(f"  {label_name}: {sorted(file_ids)}")

    train_files = {"97", "105", "118", "130", "169", "185", "197"}
    test_files = {"209", "222", "234"}

    train_mask = [g in train_files for g in groups]
    test_mask = [g in test_files for g in groups]

    x_train = x[train_mask]
    y_train = y[train_mask]
    x_test = x[test_mask]
    y_test = y[test_mask]

    print("\nTrain shape:", x_train.shape, y_train.shape)
    print("Test shape:", x_test.shape, y_test.shape)

    print("\nTrain label counts:")
    from collections import Counter
    print(Counter(y_train.tolist()))

    print("Test label counts:")
    print(Counter(y_test.tolist()))


if __name__ == "__main__":
    main()