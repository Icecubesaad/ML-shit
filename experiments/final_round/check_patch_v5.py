"""Report which exact-match keys in patch_final_v5.py are missing."""
import ast
from pathlib import Path

src = Path("experiments/final_round/patch_final_v5.py").read_text(encoding="utf-8")
s = Path("scripts/94_build_full_paper.py").read_text(encoding="utf-8")
tree = ast.parse(src)
for i, node in enumerate(ast.walk(tree)):
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "rep":
        try:
            old = ast.literal_eval(node.args[0])
        except Exception:
            continue
        print(i, s.count(old), repr(old[:110]))
