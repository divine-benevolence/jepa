"""Tiny SVG helper. Every diagram is written once and saved in a light and a dark version."""
import pathlib
from html import escape

OUT = pathlib.Path(__file__).parent / "figures"
FONT = "Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# One colour per ROLE, the same in every figure of the repository.
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", sub="#5d5d5d", line="#c9c9c9", soft="#f4f4f2",
                  enc="#257de0", enc_bg="#e4effc", pred="#f47230", pred_bg="#fdebe1",
                  tgt="#00957a", tgt_bg="#dcf5ef", llm="#6a4ce2", llm_bg="#ebe7fc",
                  bad="#d03334", bad_bg="#fce4e4", good="#008a17", good_bg="#e0f3e3",
                  warn="#a86f00", warn_bg="#fdf0d2"),
    "dark": dict(bg="#0d1117", ink="#efefef", sub="#a9afb7", line="#3d444d", soft="#161b22",
                 enc="#338ced", enc_bg="#12283f", pred="#e76624", pred_bg="#3a2113",
                 tgt="#00a888", tgt_bg="#0c2f29", llm="#9887ef", llm_bg="#262046",
                 bad="#eb6263", bad_bg="#3d1a1c", good="#3cc152", good_bg="#122d18",
                 warn="#e2a52b", warn_bg="#35280c"),
}


class Fig:
    def __init__(self, w, h, title):
        self.w, self.h, self.title, self.parts = w, h, title, []

    def rect(self, x, y, w, h, fill="soft", stroke=None, r=8, sw=1.5, dash=None, op=1):
        s = f' stroke="{{{stroke}}}" stroke-width="{sw}"' if stroke else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        f = f"{{{fill}}}" if fill != "none" else "none"
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}"{s}{d} opacity="{op}"/>')

    def text(self, x, y, s, size=14, fill="ink", weight=400, anchor="start", lh=1.32, italic=False, mono=False):
        lines = s.split("\n")
        st = ' font-style="italic"' if italic else ""
        if mono:
            st += ' font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"'
        spans = "".join(f'<tspan x="{x}" dy="{0 if i == 0 else round(size * lh, 1)}">{escape(l)}</tspan>'
                        for i, l in enumerate(lines))
        spans = spans.replace("{", "{{").replace("}", "}}")
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                          f'text-anchor="{anchor}" fill="{{{fill}}}"{st}>{spans}</text>')

    def box(self, x, y, w, h, label, sub=None, role="enc", size=15, subsize=12, r=8, dash=None):
        """A labelled block, tinted by role, text centred."""
        self.rect(x, y, w, h, f"{role}_bg", role, r, dash=dash)
        n, m = label.count("\n") + 1, (sub.count("\n") + 1 if sub else 0)
        total = n * size * 1.25 + (m * subsize * 1.3 + 3 if m else 0)
        ty = y + (h - total) / 2 + size * 0.95
        self.text(x + w / 2, round(ty, 1), label, size, "ink", 600, "middle", 1.25)
        if sub:
            self.text(x + w / 2, round(ty + n * size * 1.25 + 1, 1), sub, subsize, "sub", 400, "middle", 1.3)

    def plain(self, x, y, w, h, label, sub=None, size=14, subsize=12, r=8):
        self.rect(x, y, w, h, "soft", "line", r, 1.2)
        n, m = label.count("\n") + 1, (sub.count("\n") + 1 if sub else 0)
        total = n * size * 1.25 + (m * subsize * 1.3 + 3 if m else 0)
        ty = y + (h - total) / 2 + size * 0.95
        self.text(x + w / 2, round(ty, 1), label, size, "ink", 600, "middle", 1.25)
        if sub:
            self.text(x + w / 2, round(ty + n * size * 1.25 + 1, 1), sub, subsize, "sub", 400, "middle", 1.3)

    def arrow(self, pts, color="sub", sw=1.8, dash=None, head=True):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#a-{color})"' if head else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{{{color}}}" stroke-width="{sw}"{da}{m} stroke-linejoin="round"/>')

    def curve(self, d, color="sub", sw=1.8, dash=None, head=True, fill="none", op=1):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#a-{color})"' if head else ""
        f = f"{{{fill}}}" if fill != "none" else "none"
        self.parts.append(f'<path d="{d}" fill="{f}" stroke="{{{color}}}" stroke-width="{sw}"{da}{m} opacity="{op}"/>')

    def circle(self, x, y, r, fill="enc", stroke=None, sw=1.5, op=1):
        s = f' stroke="{{{stroke}}}" stroke-width="{sw}"' if stroke else ""
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{{{fill}}}"{s} opacity="{op}"/>')

    def vec(self, x, y, n=6, role="enc", cell=11, vals=None, horizontal=False):
        """A latent vector drawn as a strip of cells with varying opacity."""
        vals = vals or [.95, .35, .7, .2, .85, .5, .3, .75]
        for i in range(n):
            xx, yy = (x + i * cell, y) if horizontal else (x, y + i * cell)
            self.parts.append(f'<rect x="{xx}" y="{yy}" width="{cell}" height="{cell}" fill="{{{role}}}" '
                              f'opacity="{vals[i % len(vals)]}" stroke="{{bg}}" stroke-width="1"/>')

    def save(self, name):
        OUT.mkdir(exist_ok=True)
        for theme, c in THEMES.items():
            marks = "".join(f'<marker id="a-{k}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" '
                            f'markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c[k]}"/></marker>'
                            for k in ("sub", "enc", "pred", "tgt", "llm", "bad", "good", "ink", "warn"))
            body = "\n".join(self.parts).format(**c)
            (OUT / f"{name}-{theme}.svg").write_text(
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
                f'font-family="{FONT}" role="img" aria-label="{escape(self.title)}"><title>{escape(self.title)}</title>'
                f'<defs>{marks}</defs><rect width="100%" height="100%" fill="{c["bg"]}"/>\n{body}\n</svg>\n')
