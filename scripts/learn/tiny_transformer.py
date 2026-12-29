"""A language model from nothing, in one file.

This is the network of the page DEMO/how_a_model_learns.html, and the numbers on the page come from this code. Read it beside
the page. It is the same kind of machine as the big models (a "transformer"), about five thousand times smaller than our Qwen.

What it does: it sees the beginning of a question title, such as "Will the Fe", and gives every symbol of its alphabet a
probability of coming next. That is all it ever does. Writing a title means asking it again and again, one letter at a time.

Try it (a few minutes without a graphics card):

    python scripts/learn/tiny_transformer.py --titles E:/priced-in-pc/model_data/learn/titles.json --steps 1000
"""

from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

END = 0  # symbol number 0 marks the start and the end of a title


# 1. LETTERS BECOME NUMBERS ------------------------------------------------------------------------------------------------

class Alphabet:
    """Gives every symbol a number. A network can only calculate, so "Will" has to become something like [48, 60, 63, 63]."""

    def __init__(self, symbols: str):
        self.symbols = symbols  # symbols[0] is the start/end mark
        self.number = {s: i for i, s in enumerate(symbols)}

    def encode(self, title: str) -> list[int]:
        return [self.number[s] for s in title]

    def decode(self, numbers) -> str:
        return "".join(self.symbols[int(i)] for i in numbers)

    def __len__(self) -> int:
        return len(self.symbols)


# 2. THE NETWORK -----------------------------------------------------------------------------------------------------------

class Attention(nn.Module):
    """Lets every letter look back at the letters before it and collect what is useful.

    Each position sends out a question (query), and holds up a label (key) and a message (value). Where a question matches a
    label, the message comes through. Several "heads" do this side by side, so that one can watch the last letter while
    another watches the beginning of the word.
    """

    def __init__(self, width: int, heads: int, drop: float):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.join = nn.Linear(width, width, bias=False)
        self.drop = drop

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        titles, length, width = x.shape
        size = width // self.heads

        def split(y):  # one set of numbers per head
            return y.view(titles, length, self.heads, size).transpose(1, 2)

        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        match = q @ k.transpose(-2, -1) / math.sqrt(size)  # how well does each question fit each label?
        # A letter may not look at letters that come after it. That would be reading the answer.
        future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)
        share = match.masked_fill(future, float("-inf")).softmax(-1)  # shares of attention: each row adds up to 1
        mixed = F.dropout(share, self.drop, self.training) @ v
        return self.join(mixed.transpose(1, 2).reshape(titles, length, width)), share


class Layer(nn.Module):
    """One round of thinking: first look around (attention), then work on what was found (two multiplications)."""

    def __init__(self, width: int, heads: int, drop: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)  # keeps the numbers at a sensible size
        self.attention = Attention(width, heads, drop)
        self.norm2 = nn.LayerNorm(width)
        self.widen = nn.Linear(width, 4 * width)
        self.narrow = nn.Linear(4 * width, width)
        self.drop = drop

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        found, share = self.attention(self.norm1(x))
        x = x + F.dropout(found, self.drop, self.training)  # "x +": each layer adds a correction and keeps the rest
        # relu sets negative numbers to 0. Without a bend like this, all layers together would be one single multiplication.
        worked = self.narrow(F.relu(self.widen(self.norm2(x))))
        return x + F.dropout(worked, self.drop, self.training), share


class TinyTransformer(nn.Module):
    def __init__(self, symbols: int, width: int = 96, heads: int = 4, layers: int = 3, longest: int = 96, drop: float = 0.2):
        super().__init__()
        self.shape = dict(symbols=symbols, width=width, heads=heads, layers=layers, longest=longest, drop=drop)
        self.letter = nn.Embedding(symbols, width)  # a list of `width` numbers for every symbol
        self.place = nn.Embedding(longest, width)  # and one for every position, so that order matters
        self.layers = nn.ModuleList(Layer(width, heads, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, symbols, bias=False)  # back from numbers to one score per symbol
        # Here is the "nothing" that everything starts from: every weight is a small random number.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def look(self, numbers: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The last inner numbers for every position, and who looked at whom."""
        x = self.letter(numbers) + self.place(torch.arange(numbers.shape[1], device=numbers.device))
        shares = []
        for layer in self.layers:
            x, share = layer(x)
            shares.append(share)
        return self.norm(x), shares

    def forward(self, numbers: torch.Tensor) -> torch.Tensor:
        """One score per symbol for the next letter, at every position. Higher means more likely."""
        return self.output(self.look(numbers)[0])


# 3. WHAT A GUESS COSTS ----------------------------------------------------------------------------------------------------

def make_batch(titles: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """What the network sees, and what comes next. The second is the first moved by one letter: the text is its own teacher."""
    longest = max(len(t) for t in titles) + 1
    seen = torch.zeros(len(titles), longest, dtype=torch.long)
    comes_next = torch.full((len(titles), longest), -100)  # -100 means "nothing to guess here" (titles have different lengths)
    for row, t in enumerate(titles):
        seen[row, : len(t) + 1] = torch.tensor([END] + t)
        comes_next[row, : len(t) + 1] = torch.tensor(t + [END])
    return seen, comes_next


def loss_of(scores: torch.Tensor, comes_next: torch.Tensor) -> torch.Tensor:
    """The average surprise: minus the logarithm of the probability that the true next letter had been given."""
    log_p = scores.log_softmax(-1)
    asked = comes_next != -100
    return -log_p[asked].gather(-1, comes_next[asked].unsqueeze(-1)).mean()


# 4. LEARNING --------------------------------------------------------------------------------------------------------------

def learning_rate(step: int, steps: int, top: float) -> float:
    """How big the steps are: a short run-up, then slowly smaller, so that the network settles."""
    if step < 50:
        return top * (step + 1) / 50
    return top * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - 50) / max(1, steps - 50))))


def train(net: TinyTransformer, titles: list[list[int]], steps: int, batch: int = 64, top_rate: float = 2e-3, seed: int = 0,
          start: int = 0, optimiser=None, each_step=None):
    """The whole of learning: guess, measure the cost, find every weight's slope, move every weight a little downhill, repeat.

    `each_step(step, loss)` is called after every step; the page's film is recorded there.
    """
    device = next(net.parameters()).device
    # Adam is plain downhill walking with one addition: it gives every weight its own step size, from its recent slopes.
    optimiser = optimiser or torch.optim.AdamW(net.parameters(), lr=top_rate, weight_decay=0.05, betas=(0.9, 0.99))
    for step in range(start, steps):
        pick = torch.Generator().manual_seed(seed * 1_000_003 + step)  # the titles of step n depend only on n
        chosen = torch.randint(len(titles), (batch,), generator=pick).tolist()
        seen, comes_next = (t.to(device) for t in make_batch([titles[i] for i in chosen]))
        net.train()
        loss = loss_of(net(seen), comes_next)  # guess every next letter, and measure the cost
        optimiser.zero_grad()
        loss.backward()  # the slope of the cost for every single weight (the chain rule, done by PyTorch)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # no single step may be wild
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, steps, top_rate)
        optimiser.step()  # one step downhill
        if each_step:
            each_step(step + 1, loss, optimiser)
    return net


@torch.no_grad()
def average_loss(net: TinyTransformer, titles: list[list[int]], batch: int = 256) -> float:
    """The cost per letter over a whole list of titles, with nothing blanked out and nothing learned."""
    net.eval()
    device, total, letters = next(net.parameters()).device, 0.0, 0
    for i in range(0, len(titles), batch):
        seen, comes_next = (t.to(device) for t in make_batch(titles[i: i + batch]))
        n = int((comes_next != -100).sum())
        total += float(loss_of(net(seen), comes_next)) * n
        letters += n
    return total / letters


# 5. WRITING ---------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def write(net: TinyTransformer, how_many: int, temperature: float = 0.8, seed: int = 0, begin: list[int] | None = None) -> list[list[int]]:
    """Write titles: ask for the next letter, throw the dice with those probabilities, add the letter, ask again.

    A temperature below 1 makes likely letters a bit more likely, so that the network takes fewer wild chances.
    The dice are thrown in a fixed order (`seed`), so networks of different ages get the same luck.
    """
    net.eval()
    device, longest = next(net.parameters()).device, net.shape["longest"]
    dice = torch.rand(how_many, longest, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).to(device)
    text = torch.tensor([[END] + (begin or [])] * how_many, device=device)
    finished = torch.zeros(how_many, dtype=torch.bool, device=device)
    while text.shape[1] < longest and not bool(finished.all()):
        p = (net(text)[:, -1].double() / temperature).softmax(-1)
        letter = (p.cumsum(-1) < dice[:, text.shape[1] - 1: text.shape[1]]).sum(-1).clamp(max=p.shape[-1] - 1)
        letter[finished] = END
        finished |= letter == END
        text = torch.cat([text, letter[:, None]], dim=1)
    titles = []
    for row in text[:, 1:].tolist():
        titles.append(row[: row.index(END)] if END in row else row)
    return titles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    with open(a.titles, encoding="utf-8") as f:
        data = json.load(f)
    alphabet = Alphabet(data["alphabet"])
    learn = [alphabet.encode(r["title"]) for r in data["train"]]
    held_out = [alphabet.encode(r["title"]) for r in data["held_out"]]
    torch.manual_seed(0)
    net = TinyTransformer(len(alphabet)).to("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{sum(p.numel() for p in net.parameters()):,} weights, all random. It writes: {alphabet.decode(write(net, 1)[0])!r}")

    def report(step, loss, _):
        if step in (10, 30, 100, 300) or step % 500 == 0:
            print(f"step {step:5d}  loss {float(loss):.3f}  held-out {average_loss(net, held_out):.3f}  "
                  f"{alphabet.decode(write(net, 1, seed=step)[0])!r}", flush=True)

    train(net, learn, a.steps, each_step=report)


if __name__ == "__main__":
    main()
