import time
from contextlib import contextmanager


@contextmanager
def phase(name: str):
    print(f"\n🔷 Starting: {name}")
    start = time.time()
    yield
    print(f"✅ Done: {name} (⏱ {time.time() - start:.2f}s)")


def get_matched_sample_indices(df1, df2):
    """Find aligned sample indices across two datasets using SampleID.

    Args:
        df1 (pd.DataFrame): First dataset with SampleID.
        df2 (pd.DataFrame): Second dataset with SampleID or SampleID_y.

    Returns:
        Tuple[List[int], List[int]]: Indices for matched samples in df1 and df2.
    """
    if "SampleID_y" in df2.columns and "SampleID" not in df2.columns:
        print("🔶 Auto-renaming SampleID_y to SampleID in Tech 2 data")
        df2["SampleID"] = df2["SampleID_y"]

    ids1 = set(df1["SampleID"])
    ids2 = set(df2["SampleID"])
    matched_ids = sorted(ids1 & ids2)

    df1_sorted = df1.reset_index(drop=True)
    df2_sorted = df2.reset_index(drop=True)

    idx1 = df1_sorted[df1_sorted["SampleID"].isin(matched_ids)].index.tolist()
    idx2 = df2_sorted[df2_sorted["SampleID"].isin(matched_ids)].index.tolist()

    return idx1, idx2
