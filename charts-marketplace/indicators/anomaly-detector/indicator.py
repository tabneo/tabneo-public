from tn_scripting import *
import numpy as np
from sklearn.ensemble import IsolationForest

indicator("Anomaly Detector", overlay=False)

length = input.int(14, "Feature Length", minval=5, maxval=50)
train_window = input.int(100, "Training Window", minval=50, maxval=200)
contamination = input.float(0.05, "Contamination", minval=0.01, maxval=0.2, step=0.01)

src = np.array(close, dtype=float)
hi = np.array(high, dtype=float)
lo = np.array(low, dtype=float)
vol = np.array(volume, dtype=float)
n = len(src)

# Features
ret = np.zeros(n)
for i in range(1, n):
    ret[i] = (src[i] - src[i - 1]) / max(src[i - 1], 1e-10) * 100

atr_vals = np.array(ta.atr(high, low, close, length), dtype=float)
vol_sma = np.array(ta.sma(volume, length), dtype=float)
vol_ratio = np.where(vol_sma > 0, vol / vol_sma, 1.0)

body_ratio = np.abs(src - np.array(open, dtype=float)) / np.where(hi - lo > 0, hi - lo, 1)
range_norm = (hi - lo) / np.where(atr_vals > 0, atr_vals, 1)

anomaly_score = np.zeros(n)
is_anomaly = np.zeros(n, dtype=bool)
features = np.column_stack([ret, vol_ratio, body_ratio, range_norm])

# A forest per bar is too slow in a browser: one is fitted per block of about BLOCK bars, on the bars before the
# block, and only the latest MAX_BARS are scored. Blocks are fixed to the clock, not to the number of bars loaded,
# so a new bar never refits the past.
BLOCK = 30
MAX_BARS = 1000
stamps = np.array(time, dtype=float)
span = BLOCK * np.median(np.diff(stamps)) if n > 1 else 1.0
edges = [0] + [i for i in range(1, n) if stamps[i] // span != stamps[i - 1] // span] + [n]

for first, end in zip(edges[:-1], edges[1:]):
    if first < train_window + length + 5 or end <= n - MAX_BARS:
        continue
    past = features[first - train_window:first]
    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=25)
    iso.fit(past)
    # 0-100 against the range of the bars it was fitted on (higher = more anomalous), so later bars change nothing
    seen = -iso.decision_function(past)
    scores = -iso.decision_function(features[first:end])
    spread = max(seen.max() - seen.min(), 1e-10)
    anomaly_score[first:end] = np.clip((scores - seen.min()) / spread * 100, 0, 100)
    is_anomaly[first:end] = iso.predict(features[first:end]) == -1

alert_level = anomaly_score > 70

plot(anomaly_score.tolist(), title="Anomaly Score", color="#ff5252", linewidth=2)
hline(70, title="Alert Level", color="#ff9800", linestyle="dashed")
hline(30, title="Normal", color="#4CAF50", linestyle="dashed")
bgcolor(alert_level.tolist(), color="rgba(255,82,82,0.10)")
plotshape(is_anomaly.tolist(), title="Anomaly Detected", style="triangledown",
          location="belowbar", color="#ff5252")
