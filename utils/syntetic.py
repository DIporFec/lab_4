import numpy as np
from scipy.stats import skewnorm


def generate_synthetic_series(
    real_series,
    seasonal_period=7,
    noise_scale=0.4,
    season_scale=0.3
):
    n = len(real_series)
    t = np.arange(n)

    mu = real_series.mean()

    trend_coef = np.polyfit(t, real_series.values, 1)[0]
    t_centered = t - t.mean()
    trend = trend_coef * t_centered

    season_amp = real_series.std() * season_scale
    seasonality = season_amp * np.sin(2 * np.pi * t / seasonal_period)

    noise_std = real_series.std() * noise_scale
    noise = skewnorm.rvs(
        a=real_series.skew(),
        scale=noise_std,
        size=n
    )

    return mu + trend + seasonality + noise
