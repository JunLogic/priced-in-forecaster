"""Distillation targets, losses and the value head on toy tensors."""

import math

import pytest

from implied.distill import targets as T

torch = pytest.importorskip("torch")
from implied.distill import losses as L  # noqa: E402


def test_answer_text_and_parse_roundtrip():
    assert T.answer_text(0.372) == "0.37" and T.answer_text(0.0) == "0.01" and T.answer_text(1.0) == "0.99"
    assert T.parse_answer("0.37") == 0.37 and T.parse_answer(" .5 ") == 0.5 and T.parse_answer("1") == 0.99
    assert T.parse_answer("0") == 0.01
    for bad in ("", "about 0.4", "0.4 because", "37%", "1.5", None, '{"k01": 0.4}'):
        assert T.parse_answer(bad) is None
    for p in (0.01, 0.1, 0.25, 0.5, 0.99):
        assert T.parse_answer(T.answer_text(p)) == pytest.approx(p)


def test_soft_target_is_clipped():
    assert T.soft_target(0.0) == T.SOFT_EPS and T.soft_target(1.0) == 1 - T.SOFT_EPS and T.soft_target(0.4) == 0.4


def test_soft_label_loss_is_bernoulli_cross_entropy():
    y, q = torch.tensor([0.2, 0.7]), torch.tensor([0.3, 0.6])
    expect = -(y * q.log() + (1 - y) * (1 - q).log()).mean()
    got = L.soft_label_loss(torch.logit(q), y)
    assert got.item() == pytest.approx(expect.item(), abs=1e-6)


def test_soft_label_kl_is_zero_at_the_target_and_positive_elsewhere():
    y = torch.tensor([0.2, 0.7, 0.05])
    assert L.soft_label_kl(torch.logit(y), y).abs().max().item() < 1e-5
    assert (L.soft_label_kl(torch.logit(y) + 0.5, y) > 0).all()
    # same value as the project's loss function
    from implied.forecaster.reward import kl
    q = torch.tensor([0.4, 0.4, 0.4])
    got = L.soft_label_kl(torch.logit(q), y)
    assert [round(float(g), 5) for g in got] == [round(kl(float(a), 0.4), 5) for a in y]


def test_soft_label_loss_gradient_points_toward_the_target():
    logit = torch.tensor([0.0], requires_grad=True)
    L.soft_label_loss(logit, torch.tensor([0.9])).backward()
    assert logit.grad.item() < 0  # raising the logit lowers the loss
    logit = torch.tensor([0.0], requires_grad=True)
    L.soft_label_loss(logit, torch.tensor([0.1])).backward()
    assert logit.grad.item() > 0


def test_value_head_starts_at_b_and_moves_with_the_hidden_state():
    head = L.ValueHead(4)
    h, b = torch.randn(3, 4), torch.tensor([0.1, 0.25, 0.6])
    assert torch.sigmoid(head(h, b)).tolist() == pytest.approx(b.tolist(), abs=1e-6)
    with torch.no_grad():
        head.linear.weight.fill_(0.5)
    assert not torch.allclose(torch.sigmoid(head(h, b)), b)
    free = L.ValueHead(4, anchor=False)
    assert torch.sigmoid(free(h, b)).tolist() == pytest.approx([0.5] * 3, abs=1e-6)


def test_answer_token_loss_counts_only_answer_positions():
    # vocabulary 5, sequence of 6; the answer is tokens 4 and 5 ("0.37"-like), the rest is prompt
    torch.manual_seed(0)
    V, T_ = 5, 6
    labels = torch.tensor([[-100, -100, -100, -100, 2, 3]])
    logits = torch.randn(1, T_, V)
    hidden = torch.randn(1, T_, 3)
    states, targets = L.select_answer_positions(hidden, labels)
    assert targets.tolist() == [2, 3] and torch.equal(states, hidden[0, 3:5])
    # logits at positions 3 and 4 predict tokens 4 and 5
    manual = torch.nn.functional.cross_entropy(logits[0, [3, 4]], torch.tensor([2, 3]))
    assert L.masked_answer_loss(logits[0, [3, 4]], targets).item() == pytest.approx(manual.item())
    # changing a prompt position's logits changes nothing: only answer positions are selected
    other = hidden.clone()
    other[0, 0] += 10
    assert torch.equal(L.select_answer_positions(other, labels)[0], states)


def test_answer_token_loss_is_zero_for_a_perfect_model_and_rejects_empty_rows():
    logits = torch.full((2, 4), -50.0)
    logits[0, 1] = logits[1, 3] = 50.0
    assert L.masked_answer_loss(logits, torch.tensor([1, 3])).item() < 1e-6
    with pytest.raises(ValueError):
        L.masked_answer_loss(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))
    assert L.masked_answer_loss(torch.zeros(1, 4), torch.tensor([0])).item() == pytest.approx(math.log(4))
