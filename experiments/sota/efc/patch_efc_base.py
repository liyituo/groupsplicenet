from pathlib import Path

path = Path("/root/autodl-tmp/PGE-ProtoNet/sota3_20261119_1611_EFC/efc/_base.py")
text = path.read_text(encoding="utf-8")
old = "    def fit(self, X):\n        self.X_ = X\n"
new = (
    "    def fit(self, X):\n"
    "        if (not isinstance(X, np.ndarray)) or (not X.flags.writeable) or (not X.flags.c_contiguous):\n"
    "            X = np.array(X, dtype=np.int64, copy=True, order=\"C\")\n"
    "        self.X_ = X\n"
)
if old not in text:
    raise SystemExit("fit pattern missing")
path.write_text(text.replace(old, new, 1), encoding="utf-8")
print("base patched")
