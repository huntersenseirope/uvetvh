"""Walk-forward splits with an embargo gap. Research only."""


def walk_forward_splits(n_dates, min_train=756, test_len=126, embargo=10, min_last_test=21):
    """Expanding-window splits over date positions 0..n_dates-1.

    train = everything up to (test_start - embargo); test = the next test_len days.
    The embargo (>= label horizon 5d + 1d delay) stops overlapping labels leaking.
    A shorter final fold keeps the most recent days instead of dropping them.
    Returns a list of (train_positions, test_positions) as range objects.
    """
    splits, start = [], min_train
    while start + test_len <= n_dates:
        splits.append((range(0, start - embargo), range(start, start + test_len)))
        start += test_len
    if n_dates - start >= min_last_test:
        splits.append((range(0, start - embargo), range(start, n_dates)))
    return splits
