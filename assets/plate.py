"""Shared look for the illustrated plates. Palette taken from the fox footage."""
import base64
import html
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
MEDIA, OUT = HERE / "media", HERE / "plates"
C = dict(bg="#15130f", panel="#201d17", ink="#f7f1e6", sub="#bcb2a2", line="#3d382e",
         enc="#5fb0ff", pred="#ff8a4a", tgt="#3fd6b0", llm="#b3a4ff", bad="#ff7272", good="#9bd861", warn="#f2c14e")


def uri(name):
    p = MEDIA / name
    return f"data:image/{'png' if p.suffix == '.png' else 'jpeg'};base64,{base64.b64encode(p.read_bytes()).decode()}"


def css():
    f = pathlib.Path(__file__).parent / "fonts"
    faces = "".join(f"@font-face{{font-family:LF;font-weight:{w};src:url(data:font/woff2;base64,"
                    f"{base64.b64encode((f / f'lf{w}.woff2').read_bytes()).decode()})}}" for w in (400, 600, 800) if (f / f"lf{w}.woff2").exists())
    v = ";".join(f"--{k}:{x}" for k, x in C.items())
    return faces + f""":root{{{v}}}*{{box-sizing:border-box}}
body{{margin:0;background:#888;font:400 19px/1.4 LF,Inter,sans-serif;color:var(--ink)}}
.plate{{position:relative;width:1200px;padding:44px 48px;background:var(--bg);overflow:hidden}}
h1{{font:800 38px/1.12 LF,Inter,sans-serif;margin:0 0 8px;letter-spacing:-.4px}}
.lead{{color:var(--sub);font-size:20px;margin:0 0 30px;max-width:920px}}
h2{{font:800 23px/1.2 LF,Inter,sans-serif;margin:0 0 6px}}
.s{{color:var(--sub);font-size:17px}} .c{{text-align:center}} b{{font-weight:600}}
.row{{display:flex;align-items:center;gap:22px}} .im{{border-radius:8px;background-size:cover;flex:none}}
.enc{{color:var(--enc)}}.pred{{color:var(--pred)}}.tgt{{color:var(--tgt)}}.llm{{color:var(--llm)}}.bad{{color:var(--bad)}}.good{{color:var(--good)}}.warn{{color:var(--warn)}}
"""


def strip(name, i, n, size, extra="", tag=""):
    """Frame i of an n-frame horizontal strip."""
    return (f'<div class="im" style="width:{size}px;height:{size}px;background-image:var(--{name});'
            f'background-size:{n * 100}% 100%;background-position:{100 * i / (n - 1):.4f}% 0;{extra}">{tag}</div>')


def media(*names):
    return ":root{" + ";".join(f"--{n.split('.')[0].replace('_', '-')}:url({uri(n)})" for n in names) + "}"


def arrow(w=54, color="sub", label=""):
    t = f'<div class="s c" style="font-size:15px;margin-bottom:2px">{label}</div>' if label else ""
    return (f'<div style="flex:none">{t}<svg width="{w}" height="18" viewBox="0 0 {w} 18" style="display:block"><path d="M1 9H{w-10}" stroke="var(--{color})" '
            f'stroke-width="2.6"/><path d="M{w-13} 2.5 L{w-1} 9 L{w-13} 15.5z" fill="var(--{color})"/></svg></div>')


def net(role, w=120, h=120, label="", sub="", flip=False, lock=False, n=6):
    """A network drawn as a stack of glowing glass layers that narrows towards its output."""
    s = ""
    for k in range(n):
        t = k / (n - 1)
        t2 = 1 - t if flip else t
        hh = h * (1 - .46 * t2)
        x = 8 + t * (w - 40)
        y = (h - hh) / 2 + 8
        s += (f'<path d="M{x:.1f} {y+9:.1f} L{x+17:.1f} {y:.1f} V{y+hh-9:.1f} L{x:.1f} {y+hh:.1f}z" fill="url(#g{role})" '
              f'stroke="var(--{role})" stroke-width="1.6" opacity="{.62 + .38 * t:.2f}"/>')
    if lock:
        s += (f'<g transform="translate({w-34},{h-16})"><rect width="26" height="20" rx="4" fill="var(--ink)"/>'
              f'<path d="M6 0v-6a7 7 0 0 1 14 0v6" fill="none" stroke="var(--ink)" stroke-width="3.4"/></g>')
    lab = f'<div class="c" style="margin-top:2px;line-height:1.2"><b style="font-size:18px">{label}</b><div class="s" style="font-size:15px">{sub}</div></div>' if label else ""
    return (f'<div style="flex:none;width:{max(w, 120)}px"><svg width="{w}" height="{h+16}" viewBox="0 0 {w} {h+16}" style="display:block;margin:auto"><defs>'
            f'<linearGradient id="g{role}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="var(--{role})" stop-opacity=".62"/>'
            f'<stop offset="1" stop-color="var(--{role})" stop-opacity=".12"/></linearGradient></defs>{s}</svg>{lab}</div>')


def vec(role, n=9, seed=1, cell=13, w=20, label=""):
    """A latent vector: a column of cells with differing brightness."""
    c = "".join(f'<div style="height:{cell}px;margin-bottom:2px;border-radius:2px;background:var(--{role});opacity:{.18 + .82 * abs(math.sin(seed * 3.7 + i * 2.3)):.2f}"></div>' for i in range(n))
    lab = f'<div class="s c" style="font-size:15px;white-space:nowrap;margin:4px -40px 0">{label}</div>' if label else ""
    return f'<div style="width:{w}px;flex:none">{c}{lab}</div>'


def page(plates, extra=""):
    return f"<!DOCTYPE html><meta charset=utf-8><style>{css()}{extra}</style>" + "".join(f'<div class="plate" id="{k}" style="{st}">{b}</div>' for k, (b, st) in plates.items())


esc = html.escape
