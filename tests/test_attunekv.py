import math
import pathlib
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import grader
from data import extract_answer
from methods.attunekv import MultiEdge, _gather_mask_logical, execute_gather, probe1_scores, select, spliced_upto_last, suffix_row_scores
from methods.executor import Receiver, attunekv_receiver, dense_masked_receiver, reuse_floor_receiver, sender_forward
from methods.handoff import parse_arm
from models import cat_kv, dense_prefill, forward_tokens, seq_len, shift_positions

VOCAB, N_LAYERS = 97, 6


def test_named_methods_and_parameters():
    a = parse_arm("attunekv")
    assert (a.reuse, a.b, a.rho, a.query, a.recompute, a.dense_first) == (True, 0.10, 0.50, "probe1", True, False)
    assert parse_arm("dense").reuse is False and parse_arm("direct_reuse").b == 0.0
    assert parse_arm("recompute_only").rho is None and parse_arm("retention_only").recompute is False
    assert parse_arm("dense_retention").dense_first is True
    c = parse_arm("attunekv@b=0.2,rho=0.75,query=tail_all")
    assert (c.b, c.rho, c.query) == (0.2, 0.75, "tail_all")
    for bad in ("other", "dense@b=0.1", "attunekv@rho=0", "attunekv@query=middle", "attunekv@x=1"):
        with pytest.raises(ValueError):
            parse_arm(bad)


def test_selection_rule():
    torch.manual_seed(0)
    sizes = [40, 60, 100]
    n = sum(sizes)
    score, ret = torch.rand(n), torch.rand(n)
    sel = select(score, sizes, b=0.10, rho=0.50, retention_score=ret)
    assert len(sel["R"]) == math.ceil(0.10 * n) and set(sel["R"].tolist()) <= set(sel["U"].tolist())
    assert math.ceil(0.50 * n) <= len(sel["U"]) <= math.ceil(0.50 * n) + len(sel["R"])
    assert set(sel["R"].tolist()) == set(torch.topk(score, len(sel["R"])).indices.tolist())
    assert select(score, sizes, b=0.0, rho=None)["U"].tolist() == list(range(n))
    logical = torch.tensor([0, 1, 4, 5, 9])
    mask, visible = _gather_mask_logical(logical, torch.tensor([4, 9]), torch.float32, "cpu")
    assert (mask[0, 0] == 0)[1].tolist() == [True, True, False, True, False, True, True] and visible == 8


def test_removal_score_is_the_exact_single_token_removal_effect():
    torch.manual_seed(1)
    n, d = 37, 16
    logits, v = torch.randn(n), torch.randn(n, d)
    a = torch.softmax(logits, dim=-1)
    o = a @ v
    for i in (0, 19, n - 1):
        keep = [j for j in range(n) if j != i]
        o_del = torch.softmax(logits[keep], dim=-1) @ v[keep]
        assert torch.allclose((o_del - o).norm(), a[i] / (1 - a[i]) * (v[i] - o).norm(), atol=1e-6)


def test_grading():
    assert extract_answer("gsm8k", "The answer is 1e3") == "1e3" and grader.check_correctness("1e3", "1000")
    marker = pathlib.Path(tempfile.gettempdir()) / "attunekv_grader_marker"
    marker.unlink(missing_ok=True)
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('x') or 5"
    assert grader.check_correctness(payload, "5") is False and not marker.exists()


@pytest.fixture(scope="module")
def model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=N_LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg._attn_implementation = "sdpa"
    return LlamaForCausalLM(cfg).eval()


def _edge(model, sizes, gap=2, n_prefix=6, n_tail=5, seed=2):
    g = torch.Generator().manual_seed(seed)
    rand = lambda n: torch.randint(0, VOCAB, (1, n), generator=g)
    parts, spans, pos, msgs = [rand(n_prefix)], [], n_prefix, []
    for i, n in enumerate(sizes):
        if i:
            parts.append(rand(gap)); pos += gap
        msgs.append(rand(n)); parts.append(msgs[-1]); spans.append((pos, pos + n)); pos += n
    parts.append(rand(n_tail))
    r_ids = torch.cat(parts, dim=1)
    kvs = [sender_forward(model, rand(4 + 3 * i), m) for i, m in enumerate(msgs)]
    state = dense_prefill(model, r_ids[:, :spans[0][0]])[0]
    for (s, _e), kv in zip(spans, kvs):
        if s > seq_len(state):
            _, state = forward_tokens(model, state, r_ids[:, seq_len(state):s], seq_len(state), logits_rows=1)
        state = cat_kv([state, shift_positions(kv, s, model)])
    return Receiver(model, r_ids, spans, kvs), MultiEdge(receiver_ids=r_ids, spans=tuple(spans), state_kv=state, msg_kv_local=tuple(kvs))


def test_executor_matches_dense_and_the_harness(model):
    rc, medge = _edge(model, (31, 27))
    torch.testing.assert_close(dense_masked_receiver(rc)[0], dense_prefill(model, medge.receiver_ids)[1], atol=1e-4, rtol=1e-4)
    rc, medge = _edge(model, (31, 27))
    ref = execute_gather(model, medge, torch.empty(0, dtype=torch.long), torch.arange(medge.n_msg))
    torch.testing.assert_close(reuse_floor_receiver(rc)[0], ref["logits_last"].float(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("query", ["probe1", "tail_all"])
def test_attunekv_executor_matches_the_harness(model, query):
    rc, medge = _edge(model, (31, 27))
    scorer = probe1_scores if query == "probe1" else suffix_row_scores
    rows, diag_ref = scorer(model, medge, spliced_upto_last(medge, model), removal_scores=True)
    score, removal = rows.mean(dim=0), diag_ref["removal"]
    removal = removal.mean(dim=0) if removal.dim() == 2 else removal
    sel = select(score, medge.sizes, b=0.10, rho=0.50, retention_score=removal)
    ref = execute_gather(model, medge, sel["R"], sel["U"])
    logits, diag = attunekv_receiver(rc, probe_rows=1 if query == "probe1" else 5, b=0.10, rho=0.50)
    torch.testing.assert_close(diag["score"].cpu(), score.float(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(diag["retention_score"].cpu(), removal.float(), atol=1e-5, rtol=1e-4)
    assert diag["R"].tolist() == sel["R"].tolist() and diag["U"].tolist() == sel["U"].tolist()
    torch.testing.assert_close(logits, ref["logits_last"].float(), atol=1e-4, rtol=1e-4)
    assert diag["cache_rows_after"] == ref["cache_rows"]


def test_span_positions_and_mask_selection():
    from methods.executor import _span_positions, attunekv_select
    spans, total = [(3, 9), (11, 20), (20, 24)], 30
    is_msg = torch.zeros(total, dtype=torch.bool)
    for s, e in spans:
        is_msg[s:e] = True
    msg, head_blank = _span_positions(spans, "cpu")
    assert torch.equal(msg, torch.nonzero(is_msg).flatten())
    assert torch.equal(head_blank, torch.nonzero(~is_msg[:24]).flatten())
    torch.manual_seed(3)
    sizes = [e - s for s, e in spans]
    score, ret = torch.rand(sum(sizes)), torch.rand(sum(sizes))
    for sc in (score, torch.zeros_like(score)):
        r_idx, u_idx = attunekv_select(sc, sizes, retention_score=ret)
        r_m, u_mask = attunekv_select(sc, sizes, retention_score=ret, as_mask=True)
        assert torch.equal(r_idx, r_m) and torch.equal(u_idx, torch.nonzero(u_mask).flatten())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels run on CUDA")
def test_fused_removal_scores_match_the_grouped_form():
    from methods import executor
    from methods.fused_removal import removal_signals
    torch.manual_seed(4)
    n_heads, n_kv, width, hd = 32, 8, 1500, 128
    p = torch.softmax(torch.randn(n_heads, 1, width, device="cuda") * 3, dim=-1)
    values = torch.randn(1, n_kv, width + 37, hd, device="cuda", dtype=torch.bfloat16)[:, :, :width]
    cols = torch.cat([torch.arange(7, 600, device="cuda"), torch.arange(640, 1400, device="cuda")])
    ref = executor._removal_signals(p, values, cols, n_heads)
    got = removal_signals(p[:, 0], values[0], cols, n_heads)
    for r, g in zip(ref, got):
        assert g.shape == r.shape
        torch.testing.assert_close(g, r, atol=1e-5, rtol=1e-4)
