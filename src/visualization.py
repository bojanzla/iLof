import numpy as np
import pandas as pd


def get_top_wavenumbers_from_cca_overall(cca, grid, n_components=10, top_n=10,
                                         domain='tech1'):
    """
    Aggregates CCA weights across components and returns top contributing wavenumbers.

    Args:
        cca: trained CCA model (must have .x_weights_ and .y_weights_)
        grid: 1D numpy array of wavenumbers (same for both techs after grid alignment)
        n_components: number of CCA components to consider
        top_n: number of wavenumbers to return
        domain: "tech1" or "tech2" - whose weights to use (x_weights_ or y_weights_)

    Returns:
        pd.DataFrame with columns: Wavenumber, TotalAbsWeight, AvgAbsWeight
    """
    assert domain in ['tech1', 'tech2'], "domain must be 'tech1' or 'tech2'"

    weights = cca.x_weights_ if domain == 'tech1' else cca.y_weights_
    weights = weights[:, :n_components]

    abs_weights = np.abs(weights)
    total_abs = np.sum(abs_weights, axis=1)
    avg_abs = np.mean(abs_weights, axis=1)

    top_indices = np.argsort(total_abs)[::-1][:top_n]

    leaderboard = pd.DataFrame({
        "Wavenumber": grid[top_indices],
        "TotalAbsWeight": total_abs[top_indices],
        "AvgAbsWeight": avg_abs[top_indices]
    })

    return leaderboard
