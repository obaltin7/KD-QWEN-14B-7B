"""Tests of the revision additions (CPU): ce_weight, chat-template flag, flexible_v2, run comparison,
entropy, epoch checkpoints, and the RunPod stop client (HTTP mocked)."""

import importlib.util
import json
import math
import sys

import pytest
import torch
import torch.nn.functional as F
import yaml

from kdq.answer import extract_flexible, extract_flexible_v2, truncate_generation_v2
from kdq.config import DEFAULT_CONFIG, REPO_ROOT
from kdq.distill import LossSpec, collate, combine_losses, micro_losses, save_checkpoint
from kdq.entropy import aggregate, gsm8k_batch_stats, sums, token_stats, with_means
from kdq.evaluation import compare_runs, score_records, summarize, write_scored
from kdq.prompts import build_chat_prompt, build_prompt

sys.path.insert(0, str(REPO_ROOT / "tests"))
from test_distill import PAIRS, fake_rows, make_models, make_tokenizer, wrap_lora  # noqa: E402
from kdq.distill import build_examples  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- ce_weight -----------------------------------------------------------------------------------

def old_combine(m, kd, hidden, alpha, beta, n_pred, n_ans):
    """The loss exactly as implemented before the revision (prereg-v1.0)."""
    if kd:
        loss = ((1 - alpha) * m["ce_sum"] + alpha * m["kl_sum"]) / n_pred
    else:
        loss = m["ce_sum"] / n_pred
    if hidden:
        loss = loss + beta * m["feat_sum"] / max(1, n_ans)
    return loss


def spec(kd, hidden, **kw):
    return LossSpec(kd=kd, hidden=hidden, tau=2.0, alpha=0.5, beta=1.0, vocab_cut=10, pairs=PAIRS, **kw)


def test_ce_weight_leaves_s1_s2_s3_bit_identical_and_halves_s1h():
    torch.manual_seed(0)
    for _ in range(20):
        m = {k: torch.rand((), dtype=torch.float32) * 50 for k in ("ce_sum", "kl_sum", "feat_sum")}
        n_pred, n_ans = int(torch.randint(1, 500, ())), int(torch.randint(1, 500, ()))
        for kd, hidden in ((False, False), (True, False), (True, True)):
            new = combine_losses(m, spec(kd, hidden), n_pred, n_ans)
            assert torch.equal(new, old_combine(m, kd, hidden, 0.5, 1.0, n_pred, n_ans))     # bit-identical
        s1 = combine_losses(m, spec(False, False), n_pred, n_ans)
        s1h = combine_losses(m, spec(False, False, ce_weight=0.5), n_pred, n_ans)
        assert torch.equal(s1h, 0.5 * s1) and float(s1h) == pytest.approx(0.5 * float(m["ce_sum"]) / n_pred)
    assert LossSpec(kd=False, hidden=False, tau=2.0, alpha=0.5, beta=1.0, vocab_cut=10, pairs=PAIRS).ce_weight == 1.0


def test_config_s1h_and_loss_spec():
    tcfg = yaml.safe_load(open(DEFAULT_CONFIG, encoding="utf-8"))["train"]
    assert tcfg["configs"]["S1"] == {"ce": True, "kd": False, "hidden": False}             # frozen entries untouched
    assert tcfg["configs"]["S2"] == {"ce": True, "kd": True, "hidden": False}
    assert tcfg["configs"]["S3"] == {"ce": True, "kd": True, "hidden": True}
    assert tcfg["configs"]["S1h"] == {"ce": True, "kd": False, "hidden": False, "ce_weight": 0.5}
    assert tcfg["lr"] == 0.0001 and tcfg["epochs"] == 2
    train = load_script("train")
    assert [train.loss_spec(tcfg, c).ce_weight for c in ("S1", "S2", "S3", "S1h")] == [1.0, 1.0, 1.0, 0.5]
    s1, s1h = train.loss_spec(tcfg, "S1"), train.loss_spec(tcfg, "S1h")
    assert (s1h.kd, s1h.hidden, s1h.tau, s1h.alpha, s1h.vocab_cut) == (s1.kd, s1.hidden, s1.tau, s1.alpha, s1.vocab_cut)
    bad = {**tcfg, "configs": {"X": {"ce": True, "kd": True, "hidden": False, "ce_weight": 0.5}}}
    with pytest.raises(SystemExit):
        train.loss_spec(bad, "X")


def test_s1h_gradient_is_half_of_s1():
    rows = fake_rows(4)
    tok = make_tokenizer(rows)
    exs, _ = build_examples(rows, tok, 64, tok.eos_token_id)
    student, _ = make_models(len(tok) + 8)
    student = wrap_lora(student, grad_ckpt=False).eval()
    batch = collate(exs, 0)
    grads = []
    for w in (1.0, 0.5):
        sp = LossSpec(kd=False, hidden=False, tau=2.0, alpha=0.5, beta=1.0, vocab_cut=len(tok), pairs=PAIRS, ce_weight=w)
        student.zero_grad()
        m = micro_losses(student, None, batch, sp, None)
        combine_losses(m, sp, m["n_pred"], 1).backward()
        grads.append(torch.cat([p.grad.flatten() for p in student.parameters() if p.grad is not None]))
    assert grads[0].abs().sum() > 0 and torch.allclose(grads[1], 0.5 * grads[0], rtol=1e-5, atol=1e-8)


# --- prompts / chat template -----------------------------------------------------------------------

class FakeChatTok:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert tokenize is False and add_generation_prompt is True
        assert messages == [{"role": "user", "content": messages[0]["content"]}]      # one user turn, no system message
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"


def test_plain_prompt_unchanged_and_chat_prompt_separate():
    q = "Tom has 2 apples and buys 3. How many? "
    assert build_prompt(q) == "Question: Tom has 2 apples and buys 3. How many?\nAnswer:"     # pre-registered format
    assert build_prompt(q).encode() == b"Question: Tom has 2 apples and buys 3. How many?\nAnswer:"
    chat = build_chat_prompt(FakeChatTok(), q)
    assert chat == "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
    assert "Question:" not in chat


def test_eval_gsm8k_flags_default_off():
    src = (REPO_ROOT / "scripts" / "eval_gsm8k.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--chat-template", action="store_true"' in src
    assert 'ap.add_argument("--flex-v2", action="store_true"' in src
    assert "prompts = [build_prompt(r[\"question\"], shots) for r in rows]" in src           # default path
    ev = load_script("eval_gsm8k")

    class A:
        model, shots, engine, limit, adapter, chat_template = "student_instruct", 0, "vllm", None, None, False
    cfg = {"eval": {"split": "test", "out_dir": "results/day1/eval"}}
    assert ev.default_out(cfg, A, "test").name == "student_instruct_0shot_vllm"           # name unchanged


def test_default_scoring_output_unchanged_without_flag(tmp_path):
    raw = [{"idx": 0, "gold": "24", "generation": " So \\boxed{24} Question: Tom has 99 apples", "n_gen_tokens": 5,
            "finish_reason": "stop"}]
    plain = score_records(raw)
    assert not any("v2" in k for k in plain[0]) and plain[0]["pred_flexible"] == "99"       # pre-registered rule
    s = write_scored(tmp_path / "a", raw, {"x": 1})
    assert not any("v2" in k for k in s) and s["accuracy_flexible"] == 0.0
    both = score_records(raw, flex_v2=True)
    assert {k: v for k, v in both[0].items() if "v2" not in k} == plain[0]                  # v2 only adds fields
    assert both[0]["pred_flexible_v2"] == "24" and both[0]["correct_flexible_v2"] is True
    s2 = write_scored(tmp_path / "b", raw, {"x": 1}, flex_v2=True)
    assert s2["accuracy_flexible"] == 0.0 and s2["accuracy_flexible_v2"] == 1.0 and s2["n_flexible_v2_differs"] == 1
    assert summarize(both) == summarize(plain)


# --- flexible_v2 --------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, v2, v1", [
    (r" 3*8=24. So \boxed{24} Question: Tom has 99 apples", "24", "99"),          # in-line fabricated question
    (r" The answer is \boxed{24}. Then 7 more words", "24", "7"),                 # \boxed after "answer is"
    (r" x \boxed{24\text{ apples}} and 5 more [Question] 9 pears", "24", "9"),
    (r" Thus \[ \boxed{\$1,200} \] in total.", "1200", "1200"),
    (r" total 1\,250 so \boxed{1\,250} dollars 3", "1250", "3"),
    (" 2+2=4\n#### 4 Question: 7+7?\n#### 14", "4", "4"),                          # "####" first
    (" The answer is 18. Problem: Sam has 5", "18", "18"),                        # "answer is" before the rest
    (" **Final Answer:** 42 dollars. Step 3 again", "42", "3"),
    (" Answer: 12\nBut wait. Answer: 15 dogs and 3 cats", "15", "3"),             # last "Answer:"
    (r" Answer: 7 and \boxed{8} then 9", "8", "9"),                               # \boxed before "Answer:"
    (" To answer the question: 5+5 = 10", "10", "10"),                            # prose, not a marker
    ("Question: restated? It is 7", "7", "7"),                                     # marker at the very start ignored
    (" 5 apples\nQ: next 9", "5", "5"),                                            # line-start rule kept
    (r" \boxed{\text{none}} so 3", "3", "3"),                                      # box without a number falls through
    (" no digits here", None, None),
])
def test_extract_flexible_v2(text, v2, v1):
    assert extract_flexible_v2(text)[0] == v2
    assert extract_flexible(text)[0] == v1                                         # pre-registered rule untouched


def test_truncate_v2_cut_positions():
    t = " a 5 Question: b 6"
    assert truncate_generation_v2(t) == (" a 5 ", 5)
    assert truncate_generation_v2(" plain 5") == (" plain 5", None)
    assert extract_flexible_v2("")[0] is None and extract_flexible_v2(None) == (None, None)
    assert extract_flexible_v2(" \\boxed{" + "9" * 40 + "} 3")[0] is None           # invalid number: step decides


# --- compare_eval_runs ---------------------------------------------------------------------------------

def rec(idx, gen, pred, ok, strict=None, v2=None):
    r = {"idx": idx, "generation": gen, "pred_flexible": pred, "correct_flexible": ok,
         "pred_strict": strict, "correct_strict": bool(strict) and ok}
    if v2 is not None:
        r.update({"pred_flexible_v2": v2[0], "correct_flexible_v2": v2[1]})
    return r


def test_compare_runs_counts():
    a = [rec(0, "x", "1", True), rec(1, "y", "2", False), rec(2, "z", "3", True), rec(3, "w", "4", True), rec(9, "q", "0", True)]
    b = [rec(0, "x", "1", True), rec(1, "y2", "5", False), rec(2, "z", "3", False), rec(3, "w ", "4", True), rec(7, "q", "0", True)]
    r = compare_runs(a, b)
    assert (r["n_a"], r["n_b"], r["n_paired"]) == (5, 5, 4)
    f = r["flexible"]
    assert f["correct_agreement"] == 0.75 and f["pred_agreement"] == 0.75
    assert f["accuracy_a"] == 0.75 and f["accuracy_b"] == 0.5 and f["accuracy_diff_points"] == pytest.approx(25.0)
    assert (f["only_a_correct"], f["only_b_correct"]) == (1, 0)
    assert r["text_exact_match"] == 0.5 and r["n_text_differs"] == 2                  # trailing space counts
    assert "flexible_v2" not in r and "strict" in r
    a2 = [rec(0, "x", "1", True, v2=("1", True)), rec(1, "y", "2", False, v2=("3", True))]
    b2 = [rec(0, "x", "1", True, v2=("1", True)), rec(1, "y", "2", False, v2=("2", False))]
    r2 = compare_runs(a2, b2)
    assert r2["flexible"]["correct_agreement"] == 1.0 and r2["flexible_v2"]["correct_agreement"] == 0.5
    assert r2["flexible_v2"]["accuracy_diff_points"] == pytest.approx(50.0)
    assert compare_runs(a, [rec(100, "x", "1", True)])["n_paired"] == 0


def test_compare_script_cli(tmp_path):
    cmp_ = load_script("compare_eval_runs")
    pa, pb, out = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "o" / "rep.json"
    pa.write_text("\n".join(json.dumps(rec(i, "g", "1", True)) for i in range(3)) + "\n", encoding="utf-8")
    pb.write_text("\n".join(json.dumps(rec(i, "g", "1", i != 1)) for i in range(3)) + "\n", encoding="utf-8")
    sys.argv = ["compare_eval_runs.py", str(pa), str(pb), "--out", str(out)]
    assert cmp_.main() == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["n_paired"] == 3 and r["flexible"]["correct_agreement"] == pytest.approx(2 / 3) and r["text_exact_match"] == 1.0


# --- entropy ------------------------------------------------------------------------------------------

def test_entropy_known_distributions():
    V, cut = 12, 8
    uniform = torch.zeros(1, V)
    onehot = torch.full((1, V), -1e4)
    onehot[0, 3] = 0.0
    two = torch.full((1, V), -1e4)
    two[0, 1], two[0, 2] = math.log(0.25), math.log(0.75)
    st = token_stats(torch.cat([uniform, onehot, two]), torch.tensor([0, 3, 2]), cut)
    assert st["entropy"].dtype == torch.float32
    assert st["entropy"].tolist() == pytest.approx([math.log(cut), 0.0, -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))], abs=1e-5)
    assert st["nll_cut"].tolist() == pytest.approx([math.log(cut), 0.0, -math.log(0.75)], abs=1e-5)
    assert float(st["nll_full"][0]) == pytest.approx(math.log(V), abs=1e-5)        # full vocabulary: includes padding rows


def test_entropy_ignores_padding_logits_and_matches_bf16_input():
    torch.manual_seed(0)
    x = torch.randn(700, 20)                      # > CHUNK rows: exercises the chunked path
    t = torch.randint(0, 15, (700,))
    a = token_stats(x, t, 15)
    y = x.clone()
    y[:, 15:] = 30.0                              # corrupt the rows beyond the real vocabulary
    b = token_stats(y, t, 15)
    assert torch.allclose(a["entropy"], b["entropy"]) and torch.allclose(a["nll_cut"], b["nll_cut"])
    assert not torch.allclose(a["nll_full"], b["nll_full"])
    ref = -(F.softmax(x[:, :15], -1) * F.log_softmax(x[:, :15], -1)).sum(-1)
    assert torch.allclose(a["entropy"], ref, atol=1e-5)
    assert torch.allclose(a["nll_cut"], F.cross_entropy(x[:, :15], t, reduction="none"), atol=1e-5)
    c = token_stats(x.to(torch.bfloat16), t, 15)   # bf16 logits are cast to fp32 before the softmax
    assert c["entropy"].dtype == torch.float32 and torch.allclose(c["entropy"], ref, atol=0.05)
    with pytest.raises(ValueError):
        token_stats(x, torch.full((700,), 16), 15)


def test_entropy_aggregate_token_weighted():
    r1 = with_means({"n_tokens": 1, "entropy_sum": 2.0, "nll_cut_sum": 1.0, "nll_sum": 1.0})
    r2 = with_means({"n_tokens": 3, "entropy_sum": 3.0, "nll_cut_sum": 6.0, "nll_sum": 9.0})
    a = aggregate([r1, r2, {"n_tokens": 5, "error": "boom"}])
    assert a["n_records"] == 3 and a["n_errors"] == 1 and a["n_tokens"] == 4
    assert a["entropy_mean"] == pytest.approx(5 / 4) and a["entropy_mean_per_record"] == pytest.approx(1.5)
    assert a["ppl"] == pytest.approx(math.exp(10 / 4)) and a["ppl_cut"] == pytest.approx(math.exp(7 / 4))
    assert sums({"entropy": torch.ones(3), "nll_cut": torch.ones(3), "nll_full": torch.ones(3)})["n_tokens"] == 3


def test_gsm8k_entropy_nll_equals_training_ce():
    rows = fake_rows(6)
    tok = make_tokenizer(rows)
    cut = len(tok)
    exs, _ = build_examples(rows, tok, 64, tok.eos_token_id)
    student, _ = make_models(cut + 8)
    student = wrap_lora(student, grad_ckpt=False).eval()
    batch = collate(exs, 0)
    recs = gsm8k_batch_stats(student, batch, cut)
    sp = LossSpec(kd=False, hidden=False, tau=2.0, alpha=0.5, beta=1.0, vocab_cut=cut, pairs=PAIRS)
    with torch.no_grad():
        m = micro_losses(student, None, batch, sp, None)
    assert sum(r["n_tokens"] for r in recs) == m["n_pred"]
    assert sum(r["nll_cut_sum"] for r in recs) == pytest.approx(float(m["ce_sum"]), rel=1e-5)
    assert all(0 < r["entropy_mean"] <= math.log(cut) + 1e-4 for r in recs)
    alone = gsm8k_batch_stats(student, collate(exs[:1], 0), cut)[0]                 # padding does not leak in
    assert alone["entropy_sum"] == pytest.approx(recs[0]["entropy_sum"], rel=1e-4)


# --- epoch checkpoint is a loadable adapter ---------------------------------------------------------------

def test_epoch_checkpoint_adapter_loads_like_final_adapter(tmp_path):
    from peft import PeftModel

    rows = fake_rows(4)
    tok = make_tokenizer(rows)
    student, _ = make_models(len(tok) + 8)
    student = wrap_lora(student, grad_ckpt=False)
    with torch.no_grad():
        for n, p in student.named_parameters():
            if "lora_B" in n:
                p.add_(0.05)
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    save_checkpoint(tmp_path / "checkpoints" / "step5", student, None, opt, sched, 5)
    ad = tmp_path / "checkpoints" / "step5" / "adapter"
    assert (ad / "adapter_config.json").exists() and (ad / "adapter_model.safetensors").exists()
    base, _ = make_models(len(tok) + 8)
    loaded = PeftModel.from_pretrained(base, str(ad)).eval()
    ids = torch.tensor([[3, 4, 5, 6]])
    with torch.no_grad():
        assert torch.allclose(loaded(input_ids=ids).logits, student.eval()(input_ids=ids).logits, atol=1e-5)


# --- stop_pod (HTTP mocked) -------------------------------------------------------------------------------

KEY = "rpa_SECRETKEY123"


def fake_runpod(calls, working=("graphql-apikey",), stop_ok=True):
    """http() replacement: `working` request paths are authorised, the others answer 401."""
    def http(method, url, key, bearer, body=None):
        assert key == KEY
        calls.append((method, url.split("?")[0], bearer, body))
        if "/graphql" in url:
            m = "graphql-bearer" if bearer else "graphql-apikey"
            if m not in working:
                return 401, '{"errors": [{"message": "Unauthorized"}]}'
            q = body["query"]
            if "myself" in q:
                return 200, '{"data": {"myself": {"pods": [{"id": "p1", "name": "n", "desiredStatus": "RUNNING"}], "clientBalance": 10.0, "currentSpendPerHr": 1.5}}}'
            if "sahte-test-123" in q:
                return 200, '{"errors": [{"message": "pod not found to stop"}], "data": {"podStop": null}}'
            if "podStop" in q and stop_ok:
                return 200, '{"data": {"podStop": {"id": "pod-real", "desiredStatus": "EXITED"}}}'
            return 200, '{"errors": [{"message": "Something went wrong"}]}'
        m = "rest-v1" if "/v1" in url else "rest-v2"
        if m not in working:
            return (0, "URLError: name resolution") if m == "rest-v1" else (401, '{"title": "Unauthorized", "status": 401}')
        if method == "GET" and url.endswith("/pods"):
            return 200, '{"pods": []}'
        if "sahte-test-123" in url:
            return 404, '{"title": "Not Found", "status": 404, "detail": "resource not found"}'
        if method == "POST":
            return 200, '{"id": "pod-real", "status": "EXITED"}'
        return 200, '{"id": "pod-real", "status": "EXITED"}'
    return http


@pytest.fixture()
def sp(monkeypatch, tmp_path):
    mod = load_script("stop_pod")
    monkeypatch.setenv("REVISION_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("POD_STOP_METHOD", raising=False)
    monkeypatch.setenv("KDQ_STOP_RETRY_S", "0")
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


def test_stop_pod_classify_and_redact(sp):
    assert sp.classify(401, "") == "auth" and sp.classify(200, '{"errors":[{"message":"Unauthorized"}]}') == "auth"
    assert sp.classify(404, "") == "not_found" and sp.classify(200, "Pod not found") == "not_found"
    assert sp.classify(400, 'Syntax Error: Expected Name, found "}"') == "syntax"
    assert sp.classify(200, 'Cannot query field "podStopp" on type "Mutation"') == "syntax"
    assert sp.classify(0, "URLError") == "network" and sp.classify(500, "oops") == "other"
    red = sp.redact(f"GET https://api.runpod.io/graphql?api_key={KEY} failed, key {KEY}", KEY)
    assert KEY not in red and "api_key=***" in red


@pytest.mark.parametrize("working", [("graphql-bearer",), ("graphql-apikey",), ("rest-v1",), ("rest-v2",)])
def test_selftest_finds_working_path_and_stop_uses_it(sp, monkeypatch, capsys, working):
    calls = []
    monkeypatch.setattr(sp, "http", fake_runpod(calls, working))
    res = sp.selftest(KEY)
    assert res["read_ok"] and res["stop_ok"] and res["working"] == working[0]
    assert [m for m, v in res["methods"].items() if v["stop_ok"]] == list(working)
    assert sp.state_file().read_text().strip() == working[0] and sp.ordered_methods()[0] == working[0]
    out = capsys.readouterr().out
    assert "OKUMA: GEÇTİ" in out and "DURDURMA İSTEĞİ: GEÇTİ" in out and KEY not in out
    calls.clear()
    assert sp.stop(KEY, "pod-real") is True
    assert len(calls) == 1                                           # the recorded path is tried first and succeeds
    assert KEY not in capsys.readouterr().out


def test_selftest_fails_on_unauthorized_key(sp, monkeypatch, capsys):
    monkeypatch.setattr(sp, "http", fake_runpod([], working=()))
    res = sp.selftest(KEY)
    assert not res["read_ok"] and not res["stop_ok"] and res["working"] is None and not sp.state_file().exists()
    out = capsys.readouterr().out
    assert "OKUMA: KALDI" in out and "DURDURMA İSTEĞİ: KALDI" in out


def test_selftest_fails_on_syntax_error(sp, monkeypatch):
    def http(method, url, key, bearer, body=None):
        if "/graphql" in url and "myself" in body["query"]:
            return 200, '{"data": {"myself": {"pods": []}}}'
        if "/graphql" in url:
            return 400, '{"errors": [{"message": "Syntax Error: Unexpected Name"}]}'
        return 0, "URLError"
    monkeypatch.setattr(sp, "http", http)
    res = sp.selftest(KEY, write_state=False)
    assert res["read_ok"] and not res["stop_ok"] and res["methods"]["graphql-bearer"]["stop_kind"] == "syntax"


def test_stop_requires_exited_and_retries_three_rounds(sp, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(sp, "http", fake_runpod(calls, working=("graphql-bearer", "graphql-apikey"), stop_ok=False))
    assert sp.stop(KEY, "pod-real") is False
    posts = [c for c in calls if c[0] == "POST"]
    assert len(posts) == 3 * len(sp.METHODS)                        # 3 rounds over every path
    out = capsys.readouterr().out
    assert "HATA: pod durdurulamadı" in out and KEY not in out


def test_stop_pod_main_env_handling(sp, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["stop_pod.py"])
    monkeypatch.delenv("POD_STOP_KEY", raising=False)
    assert sp.main() == 2
    monkeypatch.setenv("POD_STOP_KEY", KEY)
    monkeypatch.setenv("NO_STOP", "1")
    assert sp.main() == 0 and "NO_STOP=1" in capsys.readouterr().out
    monkeypatch.delenv("NO_STOP")
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    assert sp.main() == 2
    monkeypatch.setenv("RUNPOD_POD_ID", "pod-real")
    monkeypatch.setattr(sp, "http", fake_runpod([], working=("rest-v2",)))
    assert sp.main() == 0
    assert KEY not in capsys.readouterr().out
    b = sp.balance(KEY, "pod-real")
    assert b["balance_usd"] is None and b["pod_cost_per_hr_usd"] is None    # graphql unauthorised here: best effort


def test_no_secret_values_or_xtrace_in_scripts():
    for name in ("revision_lib.sh", "run_revision.sh", "night_revision.sh"):
        src = (REPO_ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "set -x" not in src and "xtrace" not in src
        for line in src.splitlines():
            if "echo" in line or "log " in line:
                assert "$POD_STOP_KEY" not in line and "${POD_STOP_KEY" not in line
                assert "$GH_PAT" not in line or "password=${GH_PAT}" in line     # only inside the credential helper


# --- eval_entropy glue: same windows / tokens / NLL as eval_general (CPU stand-in for the model wrapper) ---

class FakeLM:
    """CPU stand-in for eval_general.LM with a tiny Qwen2 model."""

    def __init__(self, model, tok):
        self.torch, self.model, self.tok, self.pad_id, self.max_length = torch, model.eval(), tok, 0, 4096

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def forward_last(self, seqs, keep):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s)
            mask[i, L - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            return self.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=keep).logits

    def empty_cache(self):
        pass


def test_eval_entropy_wikitext_matches_eval_general_and_gsm8k_runs():
    general, ent = load_script("eval_general"), load_script("eval_entropy")
    rows = fake_rows(8)
    tok = make_tokenizer(rows)
    cut = len(tok)
    student, _ = make_models(cut + 8)
    lm = FakeLM(student, tok)
    texts = [r["question"] + " " + r["answer"].replace("\n", " ") for r in rows] * 3
    ref, info_ref, _ = general.run_wikitext(lm, texts, 32, 8, 4, None)            # the perplexity code of results/general
    got, info, _ = ent.run_wikitext(lm, texts, 32, 8, 4, None, cut)
    assert info == info_ref and len(got) == len(ref) > 3
    for g, r in zip(got, ref):
        assert (g["window"], g["begin"], g["end"], g["score_from"], g["n_tokens"]) == \
               (r["window"], r["begin"], r["end"], r["score_from"], r["n_tokens"])
        assert g["nll_sum"] == pytest.approx(r["nll_sum"], rel=1e-5)             # same tokens, same full-vocabulary NLL
        assert 0 < g["entropy_mean"] <= math.log(cut) + 1e-4
    from kdq.general import perplexity
    assert aggregate(got)["ppl"] == pytest.approx(perplexity(ref)["ppl"], rel=1e-6)
    assert aggregate(got)["n_tokens"] == perplexity(ref)["n_tokens"] == info["text_tokens"] - 1
    assert len(ent.run_wikitext(lm, texts, 32, 8, 4, 2, cut)[0]) == 2             # --limit-windows

    recs, _ = ent.run_gsm8k(lm, rows, 64, tok.eos_token_id, 0, 4, cut)
    assert [r["idx"] for r in recs] == list(range(8)) and all(r["error"] is None and r["n_tokens"] > 0 for r in recs)
    exs, _ = build_examples(rows, tok, 64, tok.eos_token_id)
    sp_ = LossSpec(kd=False, hidden=False, tau=2.0, alpha=0.5, beta=1.0, vocab_cut=cut, pairs=PAIRS)
    with torch.no_grad():
        m = micro_losses(student, None, collate(exs, 0), sp_, None)
    assert sum(r["nll_cut_sum"] for r in recs) == pytest.approx(float(m["ce_sum"]), rel=1e-4)
    assert sum(r["n_tokens"] for r in recs) == m["n_pred"]
