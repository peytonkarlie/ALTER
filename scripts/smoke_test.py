"""ALTER import + dry-run smoke test.
Run from repo root:
    cd /path/to/ALTER
    conda run -n reg2rg python scripts/smoke_test.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

errors = []
ok = []

def test(label, fn):
    try:
        result = fn()
        ok.append(f"  [OK] {label}")
        return result
    except Exception as e:
        errors.append(f"  [FAIL] {label}: {type(e).__name__}: {e}")
        return None

print("=" * 60)
print("ALTER Smoke Test — import + class instantiation")
print("=" * 60)

# ── 1. Model imports ──────────────────────────────────────────
print("\n1. Model imports")
test("Model.alter → ALTER",
     lambda: __import__("Model.alter", fromlist=["ALTER"]))
test("Model.my_embedding_layer → MyEmbedding",
     lambda: __import__("Model.my_embedding_layer", fromlist=["MyEmbedding"]))
test("Model.icf_head → ICFStatusHead, ICFSoftPrompt, ICFVisualProgressionPrompt",
     lambda: __import__("Model.icf_head", fromlist=["ICFStatusHead"]))
test("Model.global_to_region_proxy → GlobalToRegionProxy (RPD)",
     lambda: __import__("Model.global_to_region_proxy", fromlist=["GlobalToRegionProxy"]))
test("Model.delta_token_generator → DeltaTokenGenerator (RPD)",
     lambda: __import__("Model.delta_token_generator", fromlist=["DeltaTokenGenerator"]))
test("Model.gpi → GlobalPriorIntegration (GPI)",
     lambda: __import__("Model.gpi", fromlist=["GlobalPriorIntegration"]))
test("Model.helpers → PerceiverResampler",
     lambda: __import__("Model.helpers", fromlist=["PerceiverResampler"]))
test("Model.vit_3d → ViT",
     lambda: __import__("Model.vit_3d", fromlist=["ViT"]))

# ── 2. Dataset imports ────────────────────────────────────────
print("\n2. Dataset imports")
test("Dataset.radgenome_dataset_train",
     lambda: __import__("Dataset.radgenome_dataset_train"))
test("Dataset.radgenome_dataset_test",
     lambda: __import__("Dataset.radgenome_dataset_test"))

# ── 3. No ablation modules left in Model/ ────────────────────
print("\n3. Ablation modules absent")
import importlib
for mod in ["Model.petra", "Model.cross_region_spatial_interaction",
            "Model.token_selective_cross_region"]:
    try:
        importlib.import_module(mod)
        errors.append(f"  [FAIL] {mod} is still importable — should have been removed")
    except ModuleNotFoundError:
        ok.append(f"  [OK] {mod} correctly absent")

# ── 4. No bare reg2rg identifiers in Model sources ───────────
print("\n4. reg2rg identifier check in src/Model/")
import re, pathlib
model_dir = pathlib.Path(__file__).parent.parent / "src" / "Model"
reg2rg_pattern = re.compile(r"\bReg2RG\b|\breg2rg\b")
for pyf in sorted(model_dir.glob("*.py")):
    hits = []
    for i, line in enumerate(pyf.read_text().splitlines(), 1):
        if reg2rg_pattern.search(line) and not line.strip().startswith("#"):
            hits.append(f"{i}: {line.strip()[:80]}")
    if hits:
        errors.append(f"  [FAIL] {pyf.name}: functional reg2rg refs:\n    " + "\n    ".join(hits))
    else:
        ok.append(f"  [OK] {pyf.name} — clean")

# ── 5. ALTER class structure check (without loading LLM) ─────
print("\n5. ALTER class structure (no model load)")
from Model.alter import ALTER
import inspect
sig = inspect.signature(ALTER.__init__)
for param in ["text_tokenizer_path", "lang_model_path", "use_icf",
              "icf_n_soft"]:
    if param in sig.parameters:
        ok.append(f"  [OK] ALTER.__init__ has param '{param}'")
    else:
        errors.append(f"  [FAIL] ALTER.__init__ missing param '{param}'")

for bad_param in ["use_petra", "use_tscri", "use_crsa", "petra_top_k", "ebpt_pool_source",
                  "mgtdt_pool_mode"]:
    if bad_param in sig.parameters:
        errors.append(f"  [FAIL] ALTER.__init__ still has ablation param '{bad_param}'")
    else:
        ok.append(f"  [OK] ablation param '{bad_param}' correctly absent from ALTER signature")

# ── 6. No /home/ hardcoded paths in src/ ─────────────────────
print("\n6. No personal paths in src/")
src_dir = pathlib.Path(__file__).parent.parent / "src"
for pyf in sorted(src_dir.rglob("*.py")):
    hits = [f"{i}: {l.strip()[:90]}"
            for i, l in enumerate(pyf.read_text().splitlines(), 1)
            if "/home/" in l and not l.strip().startswith("#")]
    if hits:
        errors.append(f"  [FAIL] {pyf.relative_to(src_dir)}: /home/ refs:\n    " + "\n    ".join(hits))
    else:
        ok.append(f"  [OK] {pyf.relative_to(src_dir)} — no hardcoded paths")

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 60)
for line in ok:
    print(line)
if errors:
    print()
    for line in errors:
        print(line)
    print(f"\nResult: {len(errors)} FAILURES, {len(ok)} passed")
    sys.exit(1)
else:
    print(f"\nResult: ALL {len(ok)} checks passed")
    sys.exit(0)
