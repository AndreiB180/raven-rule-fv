"""Small CPU helpers shared by the stats_e*.py scripts (numpy / pandas / scipy only)."""
import os
import zlib

import numpy as np
from scipy import stats

LP = [f"lp{d}" for d in range(10)]
B = 2000
MODELS = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "Meta-Llama-3.1-8B", "Mistral-7B-v0.3"]
SHORT = {"Qwen2.5-0.5B": "0.5B", "Qwen2.5-1.5B": "1.5B", "Qwen2.5-3B": "3B", "Qwen2.5-7B": "7B", "Qwen2.5-14B": "14B", "Qwen2.5-32B": "32B",
         "Meta-Llama-3.1-8B": "Llama-8B", "Mistral-7B-v0.3": "Mistral-7B"}
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def rng_for(*parts):
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def add_metrics(df):
    """correct (answer is the top digit and the top-1 token is a digit), margin (log P answer - best other digit)."""
    lp = df[LP].to_numpy()
    ans = df.answer.to_numpy().astype(int)
    own = lp[np.arange(len(df)), ans]
    oth = lp.copy()
    oth[np.arange(len(df)), ans] = -np.inf
    df["margin"] = own - oth.max(axis=1)
    df["pred"] = lp.argmax(1)
    df["correct"] = (df.margin > 0) & df.top_is_digit.astype(bool)
    return df


def boot_mean(x, *seed):
    """mean and 95% bootstrap interval of a 1-d array (items)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    r = rng_for(*seed)
    bs = x[r.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def sign_p(d):
    """exact two-sided sign test on paired differences (ties dropped); for 0/1 outcomes this is exact McNemar."""
    d = np.asarray(d, float)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return 1.0 if pos + neg == 0 else stats.binomtest(pos, pos + neg, 0.5).pvalue


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def pct(x):
    return "–" if x != x else f"{100 * x:.0f}%"


def ci(m, lo, hi, scale=100, nd=0, plus=True):
    if m != m:
        return "–"
    f = f"{{:{'+' if plus else ''}.{nd}f}}"
    return f"{f.format(scale * m)} [{f.format(scale * lo)}, {f.format(scale * hi)}]"


def fp(p):
    return "–" if p != p else ("< 0.001" if p < 0.001 else f"{p:.3f}")
