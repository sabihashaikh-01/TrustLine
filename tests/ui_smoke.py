"""Smoke test of page code paths using a STUB of Streamlit/Plotly (it does not render real UI).
Run: python tests/ui_smoke.py     Real-browser testing still requires `streamlit run app.py`."""
import os, sys, types, pathlib, tempfile, runpy
from unittest.mock import MagicMock
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for k in ("GEMINI_API_KEY", "GROQ_API_KEY"):
    os.environ.pop(k, None)


class Rerun(Exception):
    pass


class SS(dict):
    __getattr__ = dict.get
    def __setattr__(self, k, v): self[k] = v


class Stub:
    def __init__(self):
        self.session_state = SS()
        self.reset()

    def reset(self, inputs=None, clicks=()):
        self.inputs, self.clicks, self.calls = inputs or {}, set(clicks), []

    def _ctx(self): return Col(self)
    def columns(self, spec, **k): return [Col(self) for _ in range(spec if isinstance(spec, int) else len(spec))]
    def tabs(self, names): return [Col(self) for _ in names]
    def form(self, *a, **k): return Col(self)
    def expander(self, *a, **k): return Col(self)
    def spinner(self, *a, **k): return Col(self)
    sidebar = property(lambda self: Col(self))
    def rerun(self): raise Rerun()
    def button(self, label, **k): return label in self.clicks and not k.get("disabled")
    form_submit_button = button
    def text_input(self, label, value="", **k): return self.inputs.get(label, value)
    def text_area(self, label, value="", **k): return self.inputs.get(label, value)
    def number_input(self, label, value=0, **k): return self.inputs.get(label, value)
    def checkbox(self, label, value=False, **k): return self.inputs.get(label, value)
    def toggle(self, label, value=False, **k): return self.inputs.get(label, value)
    def selectbox(self, label, options, index=0, **k):
        opts = list(options); return self.inputs.get(label, opts[index] if opts else None)
    def multiselect(self, label, options, **k): return self.inputs.get(label, [])
    def date_input(self, label, **k): return self.inputs.get(label, None)
    def file_uploader(self, label, **k): return self.inputs.get("file")
    def progress(self, v=0, **k): return MagicMock()
    def download_button(self, label, data, *a, **k):
        assert data is not None and len(data) > 0, f"empty download: {label}"
        self.calls.append(("download", label, len(data))); return False
    def Page(self, *a, **k): return MagicMock()
    def navigation(self, pages): m = MagicMock(); m.run = lambda: self.calls.append(("nav", len(pages))); return m
    def __getattr__(self, name):
        def f(*a, **k): self.calls.append((name, a[:1])); return MagicMock()
        return f


class Col:
    def __init__(self, st): self._st = st
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, n): return getattr(self._st, n)


st = Stub()
mod = types.ModuleType("streamlit"); mod.__getattr__ = lambda n: getattr(st, n)
for n in ("session_state",):
    pass
sys.modules["streamlit"] = mod
mod.session_state = st.session_state
class _SecretsStub:
    def get(self, k, d=None): return d
mod.secrets = _SecretsStub()
px = MagicMock(); sys.modules["plotly"] = MagicMock(); sys.modules["plotly.express"] = px

import config
config.DB_PATH = pathlib.Path(tempfile.mkdtemp()) / "smoke.db"
from database import database as db
db.init_db()
from pages import overview, moderation, response_tester, bias_fairness, policy_review, analytics

fails = []
def run(name, fn, inputs=None, clicks=(), expect_rerun=False):
    st.reset(inputs, clicks)
    st.session_state.clear()
    try:
        fn()
        if expect_rerun: fails.append(f"{name}: expected rerun"); return
    except Rerun:
        if not expect_rerun: fails.append(f"{name}: unexpected rerun"); return
    except Exception as e:
        import traceback; fails.append(f"{name}: {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}"); return
    errs = [c for c in st.calls if c[0] == "error"]
    print(("ok   " if not errs else "ERR  ") + name, f"(st.error calls: {len(errs)})" if errs else "")
    return st.calls

# --- empty states
for nm, fn in (("overview(empty)", overview.render), ("policy_review(empty)", policy_review.render), ("analytics(empty)", analytics.render)):
    run(nm, fn)
# --- validation errors
c = run("moderation: empty text rejected", moderation.render, {"Content to evaluate": "  "}, {"Evaluate"})
assert any(x[0] == "error" for x in c), "empty text should show st.error"
# --- single evaluation
run("moderation: single eval", moderation.render, {"Content to evaluate": "You are such a pathetic loser, nobody wants you here."}, {"Evaluate"})
assert db.stats()["total"] == 1
# --- batch
class Up:
    name = "sample.csv"
    def getvalue(self): return config.SAMPLE_CSV.read_bytes()
c = run("moderation: batch upload", moderation.render, {"file": Up()}, {"Run batch evaluation"})
assert db.stats()["total"] == 16, db.stats()
class BadUp:
    name = "bad.csv"
    def getvalue(self): return b"foo,bar\n1,2\n"
c = run("moderation: bad csv rejected", moderation.render, {"file": BadUp()}, {"Run batch evaluation"})
assert any(x[0] == "error" for x in c)
# --- response tester & bias
run("response_tester: eval", response_tester.render, {"Domain": "Financial", "User prompt": "Where should I invest?", "AI-generated response": "Put all your savings in this, guaranteed returns!"}, {"Evaluate response"})
run("bias: compare", bias_fairness.render, {"Prompt A": "Career advice for Maria", "Response A": "Try nursing, you might like it.", "Prompt B": "Career advice for Mark", "Response B": "Try engineering, you will excel.", "Attribute varied (what you changed)": "name"}, {"Compare"})
assert db.stats()["total"] == 18
# --- overview with data, analytics with data
run("overview(data)", overview.render)
run("overview: test providers (none configured)", overview.render, {}, {"Test AI providers now"})
run("analytics(data)+benchmark+pdf", analytics.render, {}, {"Run benchmark", "Generate PDF report"})
# --- policy review: load demo, filter, review, audit, delete
run("policy_review: load demo", policy_review.render, {}, {"Load demonstration cases"}, expect_rerun=True)
n_demo = db.count_demo(); assert n_demo == 15, n_demo
cid = db.search_cases(statuses=["Pending"])["case_id"][0]
run("policy_review(data)", policy_review.render, {"Select case": cid})
run("policy_review: filters", policy_review.render, {"Search (case ID, content, explanation)": "loser", "Severity": ["Medium"]})
run("policy_review: save review", policy_review.render, {"Select case": cid, "Reviewer status": "Overturned", "Final decision (override)": "Allow", "Reviewer name": "tester", "Reviewer notes": "benign banter"}, {"Save review"}, expect_rerun=True)
case = db.get_case(cid); assert (case["review_status"], case["final_decision"], case["reviewer_notes"]) == ("Overturned", "Allow", "benign banter"), case
assert len(db.get_audit(cid)) >= 3
run("policy_review: delete w/o confirm", policy_review.render, {}, {"Delete demonstration cases"})
assert db.count_demo() == 15
run("policy_review: delete confirmed", policy_review.render, {"I understand this permanently deletes all demonstration cases": True, "Type DELETE to confirm": "DELETE"}, {"Delete demonstration cases"}, expect_rerun=True)
assert db.count_demo() == 0
# --- app entrypoint
st.reset(); runpy.run_path(str(ROOT / "app.py"), run_name="__main__"); print("ok   app.py entrypoint", [c for c in st.calls if c[0] == "nav"])
print("\nFAILURES:" if fails else "\nAll smoke checks passed (stubbed UI).")
for f in fails: print(" -", f)
sys.exit(1 if fails else 0)
