from pathlib import Path

path = Path("/root/autodl-tmp/PGE-ProtoNet/sota3_20261119_1611_EFC/efc/_energyclassifier.py")
text = path.read_text(encoding="utf-8")
replacements = {
    "X = self.preprocessor_.fit_transform(X).astype(\"int64\")":
        "X = np.array(self.preprocessor_.fit_transform(X), dtype=np.int64, copy=True, order=\"C\")",
    "X = self.preprocessor_.transform(X).astype(\"int64\")":
        "X = np.array(self.preprocessor_.transform(X), dtype=np.int64, copy=True, order=\"C\")",
}
for old, new in replacements.items():
    if old not in text:
        raise SystemExit(f"missing pattern: {old}")
    text = text.replace(old, new, 1)
path.write_text(text, encoding="utf-8")
print("patched")
