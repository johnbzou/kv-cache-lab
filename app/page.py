"""Draws the page from a recorded run. Every number comes from the run, the model or results/."""

import base64
import struct
import zlib
from html import escape
from pathlib import Path

import torch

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
    rows = b"".join(b"\0" + bytes(round(255 * w) for w in row) for row in weights_LM.tolist())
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
    lines = "".join(f'<i style="left:{100 * c / cuts:.2f}%"></i>' for c in range(1, cuts))
    return f'<span class="tensor"><span class="sheet" style="width:{width * PX:.0f}px;height:{n * 9}px">{lines}</span><small>{label}</small></span>'


def lookup(labels, rows, total, table, out):
    """Each token points at its real row in the table."""
    n, H = len(rows), 260
    step = H / n
    svg = "".join(
        f'<text x="0" y="{step * (i + .5) + 4:.0f}">{t}</text><path d="M128 {step * (i + .5):.1f}L220 {H * r / total:.1f}H320"/>' for i, (t, r) in enumerate(zip(labels, rows)))
    return f"""<svg viewBox="0 -6 440 {H + 30}" class="lookup"><rect x="220" y="0" width="100" height="{H}"/>{svg}
<text x="332" y="10">row 0</text><text x="332" y="{H}">row {total - 1}</text><text x="220" y="{H + 20}">{table}</text></svg>{DOWN}{out}"""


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
def speed(saved, prompt):
    count = saved["settings"]["new_tokens"] if saved else 200
    form = f"""<form method="post" action="/measure"><input type="hidden" name="prompt" value="{escape(prompt)}">
<input class="type" id="tokens" name="tokens" type="number" min="10" max="500" value="{count}" required><label for="tokens">tokens</label><button>measure</button></form>"""
    if not saved:
        return f'<section><h2>time to make each token <b>ms</b></h2>{form}</section>'
    ms, first = saved["median"], saved["settings"]["prompt_tokens"]
    W, H, top = 420, 130, max(ms)
    x = lambda i: i * W / (len(ms) - 1)
    y = lambda v: H - v * (H - 8) / top
    line = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(ms))
    hits = "".join(f'<rect x="{x(i) - W / len(ms) / 2:.1f}" y="0" width="{W / len(ms):.2f}" height="{H}"><title>token {i + 1}: {v:.1f} ms, {first + i} tokens in</title></rect>' for i, v in enumerate(ms))
    return f"""<section><h2>time to make each token <b>ms</b></h2>
<div class="big"><div><b>{saved["first"]:.1f}</b>ms, first 5</div><div><b>{saved["last"]:.1f}</b>ms, last 5</div><div><b>{saved["last"] / saved["first"]:.1f}x</b>slower</div><div><b>{1000 * len(ms) / sum(ms):.0f}</b>tokens/s</div></div>
<div class="ends"><span>{top:.0f} ms</span></div>
<svg viewBox="0 -2 {W} {H + 4}" class="line" role="img" aria-label="Milliseconds per token, from token 1 to token {len(ms)}"><path class="axis" d="M0 {H}H{W}"/><polyline points="{line}"/><g class="hits">{hits}</g></svg>
<div class="ends"><span>token 1<br>L {first}</span><span>token {len(ms)}<br>L {first + len(ms) - 1}</span></div>
<p><small>{escape(saved["settings"]["prompt"])} | {saved["machine"]} {saved["device"]}, median of {saved["settings"]["repeats"]} runs, {saved["date"][:10]}</small></p>
{form}</section>"""


def math(rows, sign, like):
    """The same three steps everywhere: count the numbers, times bytes per number, equals the size."""
    count = 1 if sign == "x" else 0
    for v, _ in rows:
        count = count * v if sign == "x" else count + v
    wide, kind = like.element_size(), str(like.dtype).removeprefix("torch.")
    lines = "".join(f'<b>{sign + " " if i else ""}{v:,}</b><span>{what}</span>' for i, (v, what) in enumerate(rows))
    return f"""<div class="math">{lines}<b class="sum">= {count:,}</b><span class="sum">numbers</span>
<b>x {wide}</b><span>bytes per number ({kind})</span><b class="sum">= {count * wide:,}</b><span class="sum">bytes = {size(count * wide)}</span></div>"""


def keys_values(part):
    """Every k and v of one pass: tables x H x M x A."""
    return torch.stack([e["value"][0] for e in part if e["name"] in ("k_BHMA", "v_BHMA")])


def work(passes):
    """Speed: compares every k and v with the pass before, to see which tokens were computed again."""
    before, cols, total, new = None, "", 0, 0
    for k, part in enumerate(passes, 1):
        now = keys_values(part)
        M, same = now.shape[2], 0
        if before is not None:
            old = before.shape[2]
            same = torch.isclose(now[:, :, :old], before, rtol=1e-3, atol=1e-3).all(-1).all(1).all(0).sum().item()
        before, total, new = now, total + M, new + M - same
        squares = "".join(f'<i class="{"again" if c < same else "new"}"></i>' for c in range(M))
        cols += f'<div title="pass {k}: {M - same} new, {same} recomputed"><div class="pile">{squares}</div><span>{M}</span><span class="mark k{k}"></span></div>'
    return f"""<section><h2>tokens computed in each pass <b>{new} new, {total - new} recomputed</b></h2><div class="piles">{cols}</div>
<div class="key"><span><i class="new"></i>new</span><span><i class="again"></i>recomputed: same result as before</span></div></section>"""


def cache(passes):
    """Memory: what the keys and values of each pass would take if they were kept."""
    layers = ""
    for k, part in enumerate(passes, 1):
        now = keys_values(part)
        T, H, M, A = now.shape
        layers += f'<div class="k{k}"><h2>if we stored all {M} tokens in pass {k} <b>{size(now.nbytes)}</b></h2>{math([(M, "tokens"), (now[:, :, 0].numel(), "numbers per token")], "x", now)}</div>'
    one = math([(T // 2, "blocks (layers)"), (H, "heads in each block"), (A, "numbers per head"), (2, "one key and one value")], "x", now)
    return f"""<section><h2>keys and values, 1 token <b>{size(now.nbytes // M)}</b></h2><p><small>thrown away after use. a KV cache would keep them</small></p>{one}</section>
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
def render(events, model, tokenizer, typed, prompt, note, saved):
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
        n = len(ids)
        gpt = made(part, "GPT.forward")
        tok, pos, x = gpt[:3]
        final, logits = gpt[-2:]
        last, best = made(part, "generate", "next_token_BV")[0], made(part, "generate", "best_token")[0]
        outs = made(part, "Block.forward", "output_BLD")
        B, D = len(outs), x["value"].shape[-1]
        V, P = model.tok_emb.weight.shape[0], model.pos_emb.weight.shape[0]
        F = made(part, "MLP.forward", "x_BLF")[0]["value"].shape[-1]
        lanes = f'<div class="lanes">{"<i></i>" * n}</div>'
        one = f'<div class="lanes">{"<i class=gone></i>" * (n - 1)}<i></i></div>'

        # left: the architecture. a solid box opens in the center, a dashed one does not
        t = iter(range(100))
        box = lambda opens, name, shape: f'<label class="part f{next(t)}" for="o-{opens}"><span>{name}</span><small>{shape}</small></label>'
        flat = lambda name, shape: f'<div class="part flat f{next(t)}"><span>{name}</span><small>{shape}</small></div>'
        drawing = f'<div class="text">{escape(prompt) if k == 1 else escape(tokenizer.decode(ids))}</div><div class="down"></div>'
        drawing += box("ids", f"{n} tokens", f"ids_BL 1x{n}")
        drawing += '<div class="lanes chips">' + "".join(f'<span{" class=new" if k > 1 and c == n - 1 else ""}>{word(i)}</span>' for c, i in enumerate(ids)) + "</div>" + lanes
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
        drawing += f'<div class="text out">{escape(tokenizer.decode(ids[:start]))}{made_so_far}{space}<b class="fresh">{fresh.lstrip(" ")}</b></div>'
        slots = next(t)
        left += f'<div class="k{k}">{drawing}</div>\n'

        # center: one view per box
        top = last["value"][0].softmax(-1).topk(5)
        scale = top.values[0].item()
        bars = "".join(f'<span{" class=pick" if i == best["value"].item() else ""}>{word(i)}</span><span class="track"><i style="width:{100 * p / scale:.0f}%"></i></span><span class="num">{p:.1%}</span>' for p, i in zip(top.values.tolist(), top.indices.tolist()))
        views = {
            "ids": '<h2>tokenizer</h2><div class="cut">' + "".join(f'<span><b>{escape(tokenizer.decode([i])).replace(" ", "␣")}</b><small>{i}</small></span>' for i in ids) + "</div>",
            "tok": "<h2>token table</h2>" + lookup([f"{word(i)} {i}" for i in ids], ids, V, f"{V} x {D}", code(tok) + tensor("tok_BLD", n, D)),
            "pos": "<h2>position table</h2>" + lookup([f"position {i}" for i in range(n)], range(n), P, f"{P} x {D}", code(pos) + tensor("pos_LD", n, D)),
            "add": f'<h2>embedding</h2><div class="side">{tensor("tok_BLD", n, D)}<b>+</b>{tensor("pos_LD", n, D)}<b>=</b>{tensor("x_BLD", n, D)}</div>{code(x)}',
            "head": f'<h2>scores</h2>{code(final)}{tensor("x_BLD", n, D)}{DOWN}{code(logits)}<small>every token gets {V:,} scores</small>{DOWN}{code(last)}<small>only the last token is used. its top 5:</small><div class="bars">{bars}</div>{DOWN}{code(best)}',
        }
        whole = zip(split(made(part, "Block.forward"), B), split(made(part, "CausalSelfAttention.forward"), B), split(made(part, "MLP.forward"), B))
        for b, (bl, at, ml) in enumerate(whole, 1):
            views[f"b{b}"] = block_inside(f"block {b}", bl, at, ml, n, D, F)
        center += f'<div class="k{k}">' + "".join(f'<div class="view v-{key}">{v}</div>' for key, v in views.items()) + "</div>\n"

    radios = "".join(f'<input class="off" type="radio" name="p" id="p{k}"{"" if k else " checked"} aria-label="{f"pass {k}" if k else "play"}">' for k in range(K + 1))
    radios += "".join(f'<input class="off" type="radio" name="o" id="o-{key}"{" checked" if key == "b1" else ""} aria-label="open {key}">' for key in views)
    buttons = '<label for="p0">▶</label>' + "".join(f'<label for="p{k}">{k}</label>' for k in range(1, K + 1))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPT-2</title><style>{CSS.read_text()}{switches(K, slots, views)}</style></head>
<body>{radios}
<header><form action="/"><input class="type" name="prompt" value="{escape(typed)}" aria-label="prompt" autocomplete="off" spellcheck="false"><button>run</button></form><span>{note}</span><nav>{buttons}</nav></header>
<main><div class="layers model">{left}</div><div class="layers center">{center}</div>
<div class="perf"><h1>SPEED</h1>{speed(saved, prompt)}{work(passes)}<h1>MEMORY</h1>{weights(model)}{cache(passes)}</div></main>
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
        css += f"#p0:checked~main .k{k}{{animation:k{k} {seconds * K}s step-end forwards}}"
    css += f"#p0:checked~main .model :is(.part,.fresh){{animation-duration:{seconds}s;animation-iteration-count:{K}}}"
    for k in range(K + 1):
        css += f"#p{k}:checked~header label[for=p{k}]{{{on}}}#p{k}:focus-visible~header label[for=p{k}]{{outline:2px solid var(--fg);outline-offset:2px}}"
    for key in views:
        css += f"#o-{key}:checked~main .v-{key}{{display:block}}#o-{key}:checked~main label[for=o-{key}]{{outline:3px solid var(--fg)}}"
    return css + f"@media (prefers-reduced-motion:reduce){{main *{{animation:none!important}}#p0:checked~main .k{K}{{visibility:visible}}}}"
