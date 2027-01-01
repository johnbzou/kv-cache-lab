"""Draws the page from a recorded run. Every number comes from the run, the model or results/."""

import base64
import struct
import zlib
from html import escape
from pathlib import Path

import torch

from app.prompts import SETS

CSS = Path(__file__).with_name("style.css")
PX = 400 / 3072  # tensors in the center are drawn to scale: the widest, F = 3072, is 400px


def made(part, func, name=None):
    return [e for e in part if e["func"] == func and name in (None, e["name"])]


def split(events, n):
    per = len(events) // n
    return [events[i * per:(i + 1) * per] for i in range(n)]


def dims(t):
    return "x".join(map(str, t.shape))


def size(b):
    return f"{b / 2**20:.0f} MB" if b >= 10 * 2**20 else f"{b / 2**20:.1f} MB" if b >= 2**20 else f"{b / 2**10:.0f} KB"


def picture(weights_LM):
    """Attention weights as a tiny grey image: white is 1, black is 0."""
    rows = b"".join(b"\0" + bytes(row) for row in (255 * weights_LM).round().to(torch.uint8).tolist())
    h, w = weights_LM.shape

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


# --- center: what is inside the part you clicked ------------------------------
DOWN = '<div class="down"></div>'


def code(e):
    return f'<div class="code"><span>{escape(e["code"])}</span><small>{dims(e["value"])}</small></div>'


def tensor(label, n, width, cuts=1):
    """A tensor as n token rows, drawn to scale, cut into heads if asked."""
    r = 9 if n <= 12 else 4 if n <= 30 else 2  # height of a row
    lines = "".join(f'<i style="left:{100 * c / cuts:.2f}%"></i>' for c in range(1, cuts))
    return f'<span class="tensor"><span class="sheet" style="width:{width * PX:.0f}px;--r:{r}px;height:{n * r}px">{lines}</span><small>{label}</small></span>'


def lookup(labels, rows, total, table, out):
    """Each token points at its real row in the table."""
    n, H = len(rows), 260
    step, every = H / n, -(-n // 16)  # too many labels would overlap
    svg = "".join(
        f'<text x="0" y="{step * (i + .5) + 4:.0f}">{t if i % every == 0 else ""}</text><path d="M128 {step * (i + .5):.1f}L220 {H * r / total:.1f}H320"/>' for i, (t, r) in enumerate(zip(labels, rows)))
    return f"""<svg viewBox="0 -6 440 {H + 30}" class="lookup"><rect x="220" y="0" width="100" height="{H}"/>{svg}
<text x="332" y="10">row 0</text><text x="332" y="{H}">row {total - 1}</text><text x="220" y="{H + 20}">{table}</text></svg>{DOWN}{out}"""


def growth(title, attention, plain, L, words):
    """With a cache: what one block saves. `plain` is the same block in the same pass of the run without a cache."""
    a, p = ({e["name"]: e["value"] for e in events} for events in (attention, plain))
    k, v = a["k_BHMA"], a["v_BHMA"]
    M = k.shape[2]
    old, each = M - L, (k.nbytes + v.nbytes) // M
    # recomputed: the run without a cache worked out what the cache already had, and got the same numbers
    again = [all(torch.allclose(p[name][:, :, c], a[name][:, :, c], rtol=1e-3, atol=1e-3) for name in ("k_BHMA", "v_BHMA")) for c in range(old)] + [False] * L
    pair = lambda kind: f'<i class="{kind}"></i>' * 2
    rows = "".join(f'<span class="word">{w}</span>{pair("again" if again[c] else "new")}<span></span>{pair("saved" if c < old else "new")}' for c, w in enumerate(words))
    if M > 30:
        block = lambda kind, count: f'<i class="{kind}" style="height:{max(3 * count, 4)}px"></i>' * 2
        named = lambda count, w: f'<span class="word">{w if count == 1 else f"{count}"}</span>'
        rows = (f'{named(old, words[0])}{block("again" if all(again[:old]) else "new", old)}<span></span>{block("saved", old)}' if old else "") + f'{named(L, words[-1])}{block("new", L)}<span></span>{block("new", L)}'
    names = "<small>key</small><small>value</small>"
    update = next(e for e in attention if "cache.update(" in e["code"])
    return f"""<h2>KV cache of {title} <b>{size(M * each)}</b></h2>{code(update)}
<div class="rows"><span></span><b class="two">without cache</b><span></span><b class="two">with cache</b>
<span></span><small class="two">{sum(again)} recomputed</small><span></span><small class="two">{old} saved</small>
<span></span>{names}<span></span>{names}{rows}</div>
<div class="key"><span><i class="again"></i>recomputed</span><span><i></i>saved</span><span><i class="new"></i>being processed now</span></div>"""


def block_inside(title, block, attention, mlp, n, D, F):
    a = {e["name"]: e for e in attention}
    H = a["q_BHLA"]["value"].shape[1]
    ln1, attn_out, added, ln2, mlp_out, out = block
    three = "".join(tensor(t, n, D) for t in "qkv")
    cut = "".join(tensor(t, n, D, H) for t in "qkv")
    heads = "".join(f'<img src="{picture(w)}" alt="head {h}" title="head {h}">' for h, w in enumerate(a["attn_softmax_BHLM"]["value"][0], 1))
    return f"""<h2>{title}</h2>
{tensor("x_BLD", n, D)}
<div class="res">{code(ln1)}{DOWN}
<details open><summary>attention</summary>
{code(a["self.attn(x)"])}{tensor("q, k and v side by side: 3 x " + str(D) + " = " + str(3 * D), n, 3 * D, 3)}{DOWN}
{code(a["q_BLD"])}<div class="side">{three}</div>{DOWN}
{code(a["q_BHLA"])}{code(a["k_BHMA"])}{code(a["v_BHMA"])}<div class="side">{cut}</div><small>cut into {H} heads</small>{DOWN}
{code(a["attn_scores_BHLM"])}{code(a["masked_scores_BHLM"])}{code(a["attn_softmax_BHLM"])}
<div class="heads">{heads}</div><small>{H} heads at once. row: token asking, column: token looked at</small>{DOWN}
{code(a["out_BHLA"])}{code(a["out_BLD"])}{code(a["output_BLD"])}
</details></div>
<div class="plus"><b>+</b>{code(added)}</div>{DOWN}
<div class="res">{code(ln2)}{DOWN}
<details><summary>MLP</summary>
{code(mlp[0])}{tensor("x_BLF", n, F)}{DOWN}{code(mlp[1])}{DOWN}{code(mlp[2])}{tensor("output_BLD", n, D)}
</details></div>
<div class="plus"><b>+</b>{code(out)}</div>"""


# --- right: speed and memory --------------------------------------------------
def speed(saved, prompt, way, group=None):
    """Time per token, one way. With a cache, the run without one is drawn behind it, dashed."""
    count = saved["settings"]["new_tokens"] if saved else 200
    form = f"""<form method="post" action="/measure"><input type="hidden" name="prompt" value="{escape(prompt)}"><input type="hidden" name="cache" value="{int(way == "with")}">{f'<input type="hidden" name="pick" value="{group["key"]}.{group["r"]}">' if group else ""}
<input class="type" id="tokens-{way}" name="tokens" type="number" min="10" max="500" value="{count}" required><label for="tokens-{way}">tokens</label><button>measure both{f", all {len(group['tokens'])} requests" if group and len(group["tokens"]) > 1 else ""}</button></form>"""
    if group and len(group["tokens"]) > 1:
        rows = ""
        for r, (n, d) in enumerate(zip(group["tokens"], group["saved"]), 1):
            w = d["ways"].get(way) if d else None
            rows += f'<span>{r}</span><span>{n}</span>' + (f'<span>{w["ttft"]:.1f}</span><span>{w["itl"]:.1f}</span>' if w else "<span>-</span><span>-</span>")
        form = f'<div class="table"><small>request</small><small>prompt tokens</small><small>TTFT ms</small><small>ITL ms</small>{rows}</div>{form}'
    title = "<h2>time to make each token <b>ms</b></h2>"
    if not saved or way not in saved["ways"]:
        return f"{title}<p><small>not measured yet</small></p>{form}"
    shown, plain = saved["ways"][way], saved["ways"]["without"]
    ms, first = shown["ms"], saved["settings"]["prompt_tokens"]
    W, H, top = 420, 130, max(ms + plain["ms"])  # the same scale both ways
    went_in = lambda i: first + i if way == "without" else first if i == 0 else 1
    x = lambda i: i * W / (len(ms) - 1)
    y = lambda v: H - v * (H - 8) / top
    line = lambda values: " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    hits = "".join(f'<rect x="{x(i) - W / len(ms) / 2:.1f}" y="0" width="{W / len(ms):.2f}" height="{H}"><title>token {i + 1}: {v:.1f} ms, {went_in(i)} in</title></rect>' for i, v in enumerate(ms))
    behind = f'<polyline class="behind without" points="{line(plain["ms"])}"/>' if way == "with" else ""
    return f"""{title}
<div class="big"><div title="time to first token"><b>{shown["ttft"]:.1f}</b>ms, TTFT</div><div title="inter-token latency: the gap between one token and the next, so the first token is not in it"><b>{shown["itl"]:.1f}</b>ms, average ITL</div><div><b>{1000 * len(ms) / sum(ms):.0f}</b>tokens/s</div></div>
<div class="ends"><span>{top:.0f} ms</span></div>
<svg viewBox="0 -2 {W} {H + 4}" class="line" role="img" aria-label="Milliseconds per token {way} cache, from token 1 to token {len(ms)}"><path class="axis" d="M0 {H}H{W}"/>{behind}<polyline class="{way}" points="{line(ms)}"/><g class="hits">{hits}</g></svg>
<div class="ends"><span>token 1<br>L {went_in(0)}</span><span>token {len(ms)}<br>L {went_in(len(ms) - 1)}</span></div>
<p><small>{escape(prompt if len(prompt) < 60 else prompt[:57] + "...")} | {saved["machine"]} {saved["device"]}, median of {saved["settings"]["repeats"]} runs, {saved["date"][:10]}</small></p>
{form}"""


def math(rows, sign, like):
    """The same three steps everywhere: count the numbers, times bytes per number, equals the size."""
    count = 1 if sign == "x" else 0
    for v, _ in rows:
        count = count * v if sign == "x" else count + v
    wide, kind = like.element_size(), str(like.dtype).removeprefix("torch.")
    lines = "".join(f'<b>{sign + " " if i else ""}{v:,}</b><span>{what}</span>' for i, (v, what) in enumerate(rows))
    return f"""<div class="math">{lines}<b class="sum">= {count:,}</b><span class="sum">numbers</span>
<b>x {wide}</b><span>bytes per number ({kind})</span><b class="sum">= {count * wide:,}</b><span class="sum">bytes = {size(count * wide)}</span></div>"""


def keys_values(part, joined=False):
    """Every k and v of one pass: tables x H x tokens x A. The ones computed, or the ones the cache gave back."""
    return torch.stack([e["value"][0] for e in part if e["name"] in ("k_BHMA", "v_BHMA") and ("cache.update(" in e["code"]) == joined])


def work(passes):
    """Speed: compares every computed k and v with the earlier passes, to see which were computed again."""
    seen, cols, total, new = None, "", 0, 0
    most = made(passes[-1], "CausalSelfAttention.forward", "attn_softmax_BHLM")[0]["value"].shape[-1]  # both ways share a scale
    for k, part in enumerate(passes, 1):
        now = keys_values(part)
        L = now.shape[2]
        start = made(part, "CausalSelfAttention.forward", "attn_softmax_BHLM")[0]["value"].shape[-1] - L
        same = 0
        if seen is not None:
            old = seen[:, :, start:]
            same = torch.isclose(now[:, :, :old.shape[2]], old, rtol=1e-3, atol=1e-3).all(-1).all(1).all(0).sum().item()
        seen = now if seen is None else torch.cat([seen[:, :, :start], now], dim=2)
        total, new = total + L, new + L - same
        squares = "".join(f'<i class="{"again" if c < same else "new"}"></i>' for c in range(L))
        if most > 12:
            high = lambda count: max(count * 120 / most, 3)
            squares = "".join(f'<i class="{kind}" style="height:{high(count):.0f}px"></i>' for kind, count in (("again", same), ("new", L - same)) if count)
        cols += f'<div title="pass {k}: {L - same} new, {same} recomputed"><div class="pile">{squares}</div><span>{L}</span><span class="mark k{k}"></span></div>'
    return f"""<h2>tokens computed in each pass <b>{new} new, {total - new} recomputed</b></h2><div class="piles">{cols}</div>
<div class="key"><span><i class="new"></i>new</span><span><i class="again"></i>recomputed: same result as before</span></div>"""


def cache(passes, group=None):
    """Memory: what the cache really holds after each pass, all blocks together."""
    layers, before, had = "", 0, 0
    for k, part in enumerate(passes, 1):
        now = keys_values(part, joined=True)
        T, H, M, A = now.shape
        layers += f"""<div class="k{k}"><h2>after pass {k}, {M} tokens <b>{size(now.nbytes)}</b></h2><div class="math"><b>{size(before)}</b><span>already in the cache</span>
<b>+ {size(now.nbytes - before)}</b><span>added in this pass: {M - had} token{'s' * (M - had > 1)} x {size(now.nbytes // M)}</span><b class="sum">= {size(now.nbytes)}</b><span class="sum">kept for the next pass</span></div></div>"""
        before, had = now.nbytes, M
    one = math([(T // 2, "blocks (layers)"), (H, "heads in each block"), (A, "numbers per head"), (2, "one key and one value")], "x", now)
    return f"""<section><h2>1 token <b>{size(now.nbytes // M)}</b></h2>{one}</section>{together(group)}
<section class="layers">{layers}</section>"""


def weights(model):
    part = {"MLP": ".mlp.", "attention": ".attn.", "token table": "tok_emb", "position table": "pos_emb", "norms": "ln"}
    total, shapes = dict.fromkeys(part, 0), {k: [] for k in part}
    for key, p in model.named_parameters():
        which = next(k for k, mark in part.items() if mark in key)
        total[which] += p.nbytes
        if not key.startswith("blocks.") or key.startswith("blocks.0."):  # one block stands for all
            shapes[which].append(("" if key.startswith("blocks.") else "outside ") + dims(p))
    wide, B = p.element_size(), len(model.blocks)
    rows, parts = "", []
    for k, b in total.items():
        inside = [s for s in shapes[k] if not s.startswith("outside ")]
        outside = [s.removeprefix("outside ") for s in shapes[k] if s.startswith("outside ")]
        terms = ([f"{B} blocks x ({' + '.join(inside)})"] if inside else []) + outside
        parts.append((b // wide, k))
        rows += f'<span>{k}</span><span class="track"><i style="width:{max(100 * b / max(total.values()), .4):.1f}%"></i></span><span class="num">{size(b)}</span><small class="how">{" + ".join(terms)} = {b // wide:,}</small>'
    return f"""<section><h2>weights, always loaded <b>{size(sum(total.values()))}</b></h2>
<div class="bars">{rows}</div>{math(parts, "+", p)}</section>"""


# --- the page -----------------------------------------------------------------
def columns(events, model, tokenizer, prompt, plain=None):
    """Left and center of one recorded run, one layer per pass. `plain`: the passes without a cache, to compare with."""
    def word(i):
        return escape(tokenizer.decode([i]).strip(" ").replace("\n", "↵")) or "␣"

    passes, current = [], []
    for e in events:  # each pass ends when generate() grows ids_BL
        current.append(e)
        if e["func"] == "generate" and e["name"] == "ids_BL":
            passes.append(current)
            current = []

    K, start = len(passes), passes[0][-1]["value"].shape[1] - 1
    left = center = ""
    for k, part in enumerate(passes, 1):
        grown = made(part, "generate", "ids_BL")[0]
        ids = grown["value"][0].tolist()[:-1]
        n, words = len(ids), [word(i) for i in ids]
        gpt = made(part, "GPT.forward")
        tok, pos, x = gpt[:3]
        final, logits = gpt[-2:]
        last, best = made(part, "generate", "next_token_BV")[0], made(part, "generate", "best_token")[0]
        outs = made(part, "Block.forward", "output_BLD")
        B, (_, L, D) = len(outs), x["value"].shape
        cached, fed = any("cache.update(" in e["code"] for e in part), ids[n - L:]  # fed: what really went in
        V, P = model.tok_emb.weight.shape[0], model.pos_emb.weight.shape[0]
        F = made(part, "MLP.forward", "x_BLF")[0]["value"].shape[-1]
        shown = list(range(n)) if n <= 12 else [0, 1, 2, None, n - 4, n - 3, n - 2, n - 1]
        lane = lambda first: '<div class="lanes">' + "".join("<i></i>" if (c or 0) >= first else "<i class=gone></i>" for c in shown) + "</div>"
        lanes, one = lane(n - L), lane(n - 1)
        tail = lambda first, last: ("… " if last - first > 25 else "") + escape(tokenizer.decode(ids[max(first, last - 25):last]))  # a long text shows its end

        # left: the architecture. a solid box opens in the center, a dashed one does not
        t = iter(range(100))
        box = lambda opens, name, shape: f'<label class="part f{next(t)}" for="o-{opens}"><span>{name}</span><small>{shape}</small></label>'
        flat = lambda name, shape: f'<div class="part flat f{next(t)}"><span>{name}</span><small>{shape}</small></div>'
        drawing = f'<div class="text">{tail(0, n)}</div><div class="down"></div>'
        drawing += box("ids", *((f"{L} token{'s' * (L > 1)} in, {n - L} in the cache", f"new_BL 1x{L}") if cached else (f"{n} tokens", f"ids_BL 1x{n}")))
        drawing += '<div class="lanes chips">' + "".join(f'<span{" class=new" if k > 1 and c == n - 1 else ""}>{f"+{n - 7}" if c is None else words[c]}</span>' for c in shown) + "</div>" + lanes
        drawing += box("tok", "token table", f"{V}x{D}") + lanes
        drawing += box("pos", "+ position table", f"{P}x{D}") + lanes
        drawing += box("add", "embedding", f"x_BLD {dims(x['value'])}") + lanes
        for b, e in enumerate(outs, 1):
            drawing += box(f"b{b}", f"block {b}", f"BLD {dims(e['value'])}") + lanes
        drawing += flat("norm", f"BLD {dims(final['value'])}") + lanes
        drawing += box("head", "scores", f"BLV {dims(logits['value'])}") + one
        drawing += flat(f"pick: {word(best['value'].item())}", dims(best["value"])) + DOWN
        fresh = escape(tokenizer.decode([best["value"].item()]))
        space = " " * (len(fresh) - len(fresh.lstrip(" ")))  # keep the white box off the space
        made_so_far = "".join(f"<b>{escape(tokenizer.decode([i]))}</b>" for i in ids[start:])
        drawing += f'<div class="text out">{tail(0, start)}{made_so_far}{space}<b class="fresh">{fresh.lstrip(" ")}</b></div>'
        slots = next(t)
        left += f'<div class="k{k}">{drawing}</div>\n'

        # center: one view per box
        top = last["value"][0].softmax(-1).topk(5)
        scale = top.values[0].item()
        bars = "".join(f'<span{" class=pick" if i == best["value"].item() else ""}>{word(i)}</span><span class="track"><i style="width:{100 * p / scale:.0f}%"></i></span><span class="num">{p:.1%}</span>' for p, i in zip(top.values.tolist(), top.indices.tolist()))
        views = {
            "ids": '<h2>tokenizer</h2><div class="cut">' + "".join(f'<span><b>{escape(tokenizer.decode([i])).replace(" ", "␣")}</b><small>{i}</small></span>' for i in fed) + "</div>",
            "tok": "<h2>token table</h2>" + lookup([f"{word(i)} {i}" for i in fed], fed, V, f"{V} x {D}", code(tok) + tensor("tok_BLD", L, D)),
            "pos": "<h2>position table</h2>" + lookup([f"position {i}" for i in range(n - L, n)], range(n - L, n), P, f"{P} x {D}", code(pos) + tensor("pos_LD", L, D)),
            "add": f'<h2>embedding</h2><div class="side">{tensor("tok_BLD", L, D)}<b>+</b>{tensor("pos_LD", L, D)}<b>=</b>{tensor("x_BLD", L, D)}</div>{code(x)}',
            "head": f'<h2>scores</h2>{code(final)}{tensor("x_BLD", L, D)}{DOWN}{code(logits)}<small>every token gets {V:,} scores</small>{DOWN}{code(last)}<small>only the last token is used. its top 5:</small><div class="bars">{bars}</div>{DOWN}{code(best)}',
        }
        whole = zip(split(made(part, "Block.forward"), B), split(made(part, "CausalSelfAttention.forward"), B), split(made(part, "MLP.forward"), B))
        for b, (bl, at, ml) in enumerate(whole, 1):
            views[f"b{b}"] = growth(f"block {b}", at, split(made(plain[k - 1], "CausalSelfAttention.forward"), B)[b - 1], L, words) if cached else block_inside(f"block {b}", bl, at, ml, L, D, F)
        center += f'<div class="k{k}">' + "".join(f'<div class="view v-{key}">{v}</div>' for key, v in views.items()) + "</div>\n"

    return passes, left, center, slots, views


def picker():
    """The full screen of prompts. Each one is a button of the prompt form, so the cache choice comes along."""
    def option(key):
        title, tests, tokens = SETS[key]
        bars = "".join(f'<i style="width:{2 * n}px"></i>' for n in tokens)
        count = f"{tokens[0]} tokens" if len(tokens) == 1 else f"{len(tokens)} requests: {', '.join(map(str, tokens))} tokens"
        return f'<button form="ask" name="pick" value="{key}"><b>{title}</b><span>{count}</span><span class="lengths">{bars}</span><small>{tests}</small></button>'
    one, many = ("".join(option(key) for key in SETS if (len(SETS[key][2]) > 1) == several) for several in (False, True))
    return f"""<div id="pick" popover><div class="top"><b>select prompt</b><button type="button" popovertarget="pick" popovertargetaction="hide">close</button></div>
<h2>one request</h2><div class="options">{one}</div><h2>multiple requests, one after another</h2><div class="options">{many}</div></div>
"""


def requests(group):
    """Which request of the set the page is showing."""
    if not group or len(group["tokens"]) == 1:
        return ""
    buttons = "".join(f'<button form="ask" name="pick" value="{group["key"]}.{r}"{" class=on" if r == group["r"] else ""}>{r}: {n} tokens</button>' for r, n in enumerate(group["tokens"], 1))
    return f'<div class="requests"><span>{SETS[group["key"]][0]}, one after another</span>{buttons}</div>'


def together(group):
    """Memory: the caches of every request in the set."""
    if not group or not group["caches"]:
        return ""
    total = sum(b for _, b in group["caches"])
    rows = "".join(f'<b>{"+ " if r > 1 else ""}{size(b)}</b><span>request {r}, {M} tokens</span>' for r, (M, b) in enumerate(group["caches"], 1))
    return f'<section><h2>all {len(group["caches"])} requests, after the last pass <b>{size(total)}</b></h2><div class="math">{rows}<b class="sum">= {size(total)}</b><span class="sum">if all stay in memory</span></div></section>'


def render(runs, model, tokenizer, typed, prompt, note, saved, with_cache=False, group=None):
    plain, left0, center0, slots, views = columns(runs[0], model, tokenizer, prompt)
    kept, left1, center1, _, _ = columns(runs[1], model, tokenizer, prompt, plain)
    K = len(plain)
    radios = "".join(f'<input class="off" type="radio" name="p" id="p{k}"{"" if k else " checked"} aria-label="{f"pass {k}" if k else "play"}">' for k in range(K + 1))
    radios += "".join(f'<input class="off" type="radio" name="o" id="o-{key}"{" checked" if key == "b1" else ""} aria-label="open {key}">' for key in views)
    # these two belong to the prompt form, so a new prompt keeps the choice
    radios += "".join(f'<input class="off" type="radio" name="cache" value="{c}" form="ask" id="c{c}"{" checked" if c == with_cache else ""} aria-label="{name}">' for c, name in enumerate(("without cache", "with cache")))
    radios += '<input class="off" type="radio" name="p" id="hold" aria-label="pause">'
    buttons = '<label for="p0">▶</label><label for="hold">❚❚</label>' + "".join(f'<label for="p{k}">{k}</label>' for k in range(1, K + 1))
    # Enter in the prompt box presses the first button of the form, so an unseen one comes first. without it, Enter would pick "short prompt"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPT-2</title><style>{CSS.read_text()}{switches(K, slots, views)}</style></head>
<body>{radios}
<header><form action="/" id="ask"><input class="type" name="prompt" value="{escape(typed)}" aria-label="prompt" autocomplete="off" spellcheck="false"><button class="off" tabindex="-1" aria-label="run this prompt"></button><button type="button" popovertarget="pick">select prompt</button></form><span>{note}</span><nav><label for="c0">without cache</label><label for="c1">with cache</label></nav><nav>{buttons}</nav></header>
{picker()}{requests(group)}<main><div class="layers model c0">{left0}</div><div class="layers model c1">{left1}</div><div class="layers center c0">{center0}</div><div class="layers center c1">{center1}</div>
<div class="perf"><h1>SPEED</h1><section class="c0">{speed(saved, prompt, "without", group)}</section><section class="c1">{speed(saved, prompt, "with", group)}</section><section class="c0">{work(plain)}</section><section class="c1">{work(kept)}</section>
<h1>MEMORY</h1>{weights(model)}<h1 class="c1">KV CACHE</h1><div class="perf c1">{cache(kept, group)}</div></div></main>
</body></html>
"""


def switches(K, slots, views, seconds=6):
    """Opening, choosing a pass and running, all in CSS."""
    css = ""
    off, on = "background:var(--bg);color:var(--fg)", "background:var(--fg);color:var(--bg)"
    for t in range(slots):  # the white box moves one part at a time
        a, z = 90 * t / slots, 90 * (t + 1) / slots
        css += f"@keyframes f{t}{{0%{{{off}}}{a:.2f}%{{{on}}}{z:.2f}%{{{off}}}}}.model .f{t}{{animation-name:f{t}}}"
    css += "@keyframes fresh{0%{visibility:hidden}90%{visibility:inherit}}"
    for k in range(1, K + 1):
        a, z = 100 * (k - 1) / K, 100 * k / K
        css += f"#p{k}:checked~main .k{k}{{visibility:visible}}"
        css += f"#p{k}:checked~main .model .k{k} :is(.part,.fresh){{animation-duration:3s}}"
        css += f"@keyframes k{k}{{0%{{visibility:{'visible' if k == 1 else 'hidden'}}}{a:.3f}%{{visibility:visible}}{z:.3f}%{{visibility:{'visible' if k == K else 'hidden'}}}}}"
        css += f":is(#p0,#hold):checked~main .k{k}{{animation:k{k} {seconds * K}s step-end forwards}}"
    css += f":is(#p0,#hold):checked~main .model :is(.part,.fresh){{animation-duration:{seconds}s;animation-iteration-count:{K}}}"
    css += "#hold:checked~main *{animation-play-state:paused!important}"
    css += f"#p0:checked~header label[for=p0],#p0:not(:checked)~header label[for=hold]{{display:none}}#p0:checked~header label[for=hold]{{{on}}}"
    css += ":is(#p0,#hold):focus-visible~header label:is([for=p0],[for=hold]){outline:2px solid var(--fg);outline-offset:2px}"
    for k in range(1, K + 1):
        css += f"#p{k}:checked~header label[for=p{k}]{{{on}}}#p{k}:focus-visible~header label[for=p{k}]{{outline:2px solid var(--fg);outline-offset:2px}}"
    for c, other in ("01", "10"):  # everything that differs is hidden as one, so a playing run restarts in step
        css += f"#c{c}:checked~main .c{other}{{display:none}}"
        css += f"#c{c}:checked~header label[for=c{c}]{{{on}}}#c{c}:focus-visible~header label[for=c{c}]{{outline:2px solid var(--fg);outline-offset:2px}}"
    for key in views:
        css += f"#o-{key}:checked~main .v-{key}{{display:block}}#o-{key}:checked~main label[for=o-{key}]{{outline:3px solid var(--fg)}}"
    return css + f"@media (prefers-reduced-motion:reduce){{main *{{animation:none!important}}:is(#p0,#hold):checked~main .k{K}{{visibility:visible}}}}"
