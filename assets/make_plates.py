"""Builds the illustrated plates:  python assets/make_plates.py  ->  assets/plates.html
Then  node assets/render_plates.js  turns each plate into a PNG in assets/plates/."""
import json
import math
import random

from plate import C, HERE, arrow, media, net, page, strip, uri, vec

R = random.Random(3)
P = {}
fr = lambda i, s, e="", t="": strip("fox-frames", i, 32, s, e, t)
co = lambda i, s, e="", t="": strip("fox-colours", i, 16, s, e, t)
de = lambda i, s, e="", t="": strip("fox-detector", i, 16, s, e, t)
cat = lambda s, e="", t="": f'<div class="im" style="position:relative;width:{s}px;height:{s}px;background-image:var(--cat);{e}">{t}</div>'
tag = lambda t: f'<div class="s c" style="font-size:16px;margin-top:6px">{t}</div>'
grid = lambda n=16, a=.16: f"background-blend-mode:normal;"


def lines(size, n, col="rgba(255,255,255,.22)"):
    return (f'<div style="position:absolute;inset:0;background-image:linear-gradient({col} 1px,transparent 1px),linear-gradient(90deg,{col} 1px,transparent 1px);'
            f'background-size:{size/n}px {size/n}px"></div>')


def blocks(size, n, bs, style):
    k = size / n
    return "".join(f'<div style="position:absolute;left:{c*k}px;top:{r*k}px;width:{w*k}px;height:{h*k}px;{style}"></div>' for r, c, h, w in bs)


# ------------------------------------------------------------------ 1. the big comparison
lane = lambda col, name, what, body, score: f'''<div style="display:grid;grid-template-columns:172px minmax(0,1fr) 216px;gap:18px;align-items:center;padding:22px 0;border-top:2px solid var(--line)">
<div><h2 class="{col}">{name}</h2><div class="s">{what}</div></div><div class="row" style="gap:14px">{body}</div><div><div class="s" style="font-size:16px">Scored on</div><b style="font-size:20px;line-height:1.25;display:block">{score}</b></div></div>'''
words = "".join(f'<span style="background:#2c2740;border:1.5px solid var(--llm);border-radius:7px;padding:7px 11px;font-weight:600">{w}</span>' for w in ["The", "fox", "crouches", "and"])
bars = "".join(f'<div style="display:flex;align-items:center;gap:9px;margin:4px 0"><div style="height:17px;width:{int(150*p)+4}px;background:var(--llm);border-radius:3px"></div><span style="font-size:17px">{w}</span></div>' for w, p in [("jumps", .58), ("waits", .23), ("runs", .11), ("sleeps", .02)])
P["compare"] = (f'''<h1>A fox crouches. What happens next?</h1><p class="lead">Three kinds of AI answer the same question. They differ in what they must predict.</p>
<div style="display:flex;gap:10px;margin-bottom:26px">{"".join(fr(i,212) for i in (0,5,8,10))}<div style="position:relative;width:212px;height:212px;border-radius:8px;overflow:hidden">{fr(13,300,"filter:blur(24px) brightness(.55);margin:-44px")}<div style="position:absolute;inset:0;display:grid;place-items:center;font:800 100px LF">?</div></div></div>
{lane("llm","Language model","predicts the next word",f'<div style="display:flex;gap:6px;flex-wrap:wrap;width:226px">{words}</div>{arrow(40)}{net("llm",112,96)}{arrow(40)}<div>{bars}</div>',"The exact word")}
{lane("warn","Video generator","predicts the next picture",f'{fr(10,128)}{arrow(40)}{net("warn",112,96)}{arrow(40)}{fr(13,150,"filter:contrast(1.05)")}',"Every pixel, every blade of grass")}
{lane("pred","JEPA","predicts the next state",f'<div class="row" style="gap:9px">{fr(10,118)}{arrow(28)}{net("enc",92,92).replace("width:120px","width:92px")}{co(5,104)}{arrow(28)}{net("pred",92,92).replace("width:120px","width:92px")}{co(6,104)}</div>',"The meaning. Grass may wave as it likes")}
<div class="s" style="border-top:2px solid var(--line);padding-top:16px;font-size:16px">Word probabilities are invented, and the right-hand pictures show the correct answers, not model output. The coloured maps are real V-JEPA 2 features of these frames.</div>''', "")

# ------------------------------------------------------------------ 2. three families
S = 150
hid = [(2, 9, 5, 4), (8, 2, 4, 6)]
dark = "background:var(--bg);outline:1.5px solid var(--line)"
fam = lambda n, col, t, ex, body, txt: f'<div style="background:var(--panel);border-radius:16px;padding:24px 22px"><div style="font:800 23px LF" class="{col}">{t}</div><div class="s" style="font-size:16px;margin-bottom:18px">{ex}</div><div style="height:404px;display:flex;flex-direction:column;align-items:center;justify-content:space-between">{body}</div><p style="font-size:18px;margin:18px 0 0">{txt}</p></div>'
down = '<svg width="20" height="26"><path d="M10 0V17" stroke="var(--sub)" stroke-width="2.6"/><path d="M3 14 L10 26 L17 14z" fill="var(--sub)"/></svg>'
two = lambda a, b: f'<div style="display:flex;gap:26px;align-items:center;justify-content:center">{a}{b}</div>'
v = lambda r, s: vec(r, 6, s, 11, 26)
P["families"] = (f'''<h1>Three ways to learn from pictures without labels</h1><p class="lead">All start from the same photo. The difference is where the score is computed.</p>
<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px">
{fam(1,"tgt","Match two views","SimCLR, DINO, CLIP",two(cat(S,"background-size:170%;background-position:20% 10%"),cat(S,"background-size:150%;background-position:90% 60%;filter:saturate(.2) contrast(1.2)"))+two(down,down)+two(net("enc",104,70),net("enc",104,70))+two(v("enc",2),v("enc",2.05))+'<b class="tgt">must be the same</b>',"Learns what stays the same when a picture is cropped or recoloured. A person must choose those changes.")}
{fam(2,"warn","Rebuild the picture","MAE, video diffusion",two(cat(S,"",blocks(S,14,hid,dark)),"")+down+net("warn",120,70)+down+cat(S,"filter:blur(1.6px) contrast(.95)")+'<b class="warn">must match every pixel</b>',"Learns to reproduce everything, whiskers and noise included. Much effort goes into detail nobody needs.")}
{fam(3,"pred","Predict the meaning","I-JEPA, V-JEPA, LeWorldModel",two(cat(S,"",blocks(S,14,hid,dark)),cat(S,"",blocks(S,14,hid,"border:3px solid var(--tgt);border-radius:4px")))+two(down,down)+two(net("enc",104,70),net("tgt",104,70))+two(f'<div class="row" style="gap:8px">{v("enc",1)}{arrow(26,"pred")}{v("pred",3)}</div>',v("tgt",3.08))+'<b class="pred">must mean the same</b>',"Learns what the hidden part means. Can cheat by giving everything the same meaning, so it needs a guard.")}
</div>''', "")

# ------------------------------------------------------------------ 3. real V-JEPA 2
idx = [0, 3, 5, 6, 7, 8, 11, 15]
sz = 130
lab = lambda t, s: f'<div style="width:100%;margin:16px 0 8px"><b style="font-size:20px">{t}</b> <span class="s">{s}</span></div>'
P["sees"] = (f'''<h1>What a real JEPA makes of a pouncing fox</h1><p class="lead">Meta's V-JEPA 2, trained on unlabelled video. Nobody ever told it what a fox is.</p>
{lab("The video","about four seconds")}<div style="display:flex;gap:9px">{"".join(fr(2*i,sz) for i in idx)}</div>
{lab("What the model stores","similar meaning, similar colour")}<div style="display:flex;gap:9px">{"".join(co(i,sz) for i in idx)}</div>
{lab("A tiny detector reading it","one linear layer that only studied the standing fox")}<div style="display:flex;gap:9px">{"".join(de(i,sz,"outline:3px solid var(--enc);outline-offset:-3px" if i<5 else "") for i in idx)}</div>
<div style="display:flex;gap:9px;margin-top:10px;font-size:17px"><div style="width:{2*sz+9}px" class="enc c"><b>studied these moments</b></div><div class="c" style="flex:1"><b>never saw these: the leap, the dive, the landing</b></div></div>
<div class="s" style="margin-top:22px;font-size:15.5px">Features smoothed over 16 shifted passes. Footage: Lubo Ondrasko, CC BY 3.0, cropped.</div>''', "")

if (HERE / "media/horse_colours.jpg").exists():
    ho = lambda n, i, s: strip(n, i, 8, s)
    P["horse"] = (f'''<h1>The same model, shown a horse from 1887</h1><p class="lead">Grainy, black and white, and nothing like its training videos. Horse and rider still separate from the background.</p>
<div style="display:flex;gap:12px">{"".join(ho("horse-frames",i,211) for i in (0,2,3,5,7))}</div><div style="display:flex;gap:12px;margin-top:12px">{"".join(ho("horse-colours",i,211) for i in (0,2,3,5,7))}</div>
<div class="s" style="margin-top:20px;font-size:15.5px">Photographs: Eadweard Muybridge, public domain. Features: V-JEPA 2 ViT-L, smoothed over 16 shifted passes.</div>''', "")

# ------------------------------------------------------------------ 4. masks
n = 14
cells = [(r, c) for r in range(n) for c in range(n)]
rnd = R.sample(cells, int(.6 * n * n))
tb = [(1, 1, 6, 6), (1, 8, 5, 5), (8, 2, 5, 6), (7, 9, 6, 5)]
inn = lambda r, c: any(a <= r < a + h and b <= c < b + w for a, b, h, w in tb)
B = 330
P["masks"] = (f'''<h1>What you hide decides what is learned</h1><p class="lead">Same photo, same network, same training time. Only the shape of the holes changes. Score: ImageNet with 1% of the labels.</p>
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:28px">
<div>{cat(B,"",lines(B,n))}<h2 style="margin-top:16px">The photo</h2><div class="s">cut into {n} × {n} tiles here</div></div>
<div>{cat(B,"",blocks(B,n,[(r,c,1,1) for r,c in rnd],"background:var(--bg)")+lines(B,n,"rgba(255,255,255,.08)"))}<h2 style="margin-top:16px" class="bad">Random holes: 17.6%</h2><div class="s">Easy to patch by copying the fur next door</div></div>
<div>{cat(B,"",blocks(B,n,[(r,c,1,1) for r,c in cells if inn(r,c)],"background:var(--bg)")+blocks(B,n,tb,"border:3px solid var(--pred);border-radius:5px")+lines(B,n,"rgba(255,255,255,.08)"))}<h2 style="margin-top:16px" class="good">Large blocks: 54.2%</h2><div class="s">You must understand “cat” to fill them</div></div></div>
<div class="s" style="margin-top:22px;font-size:15.5px">Scores from the I-JEPA paper, table 6 (ViT-B/16, 300 epochs). Photo: Chelsea, by Stefan van der Walt, CC0.</div>''', "")


# ------------------------------------------------------------------ 5. video cube + anatomy
def cube(size=190, frames=(0, 4, 8, 11, 13, 15), gap=26, mask=None, ang=-34):
    s = ""
    for k, i in enumerate(reversed(frames)):
        z = -(len(frames) - 1 - k) * gap
        inner = blocks(size, 16, mask, "background:rgba(21,19,15,.94);outline:1px solid var(--pred)") if mask else ""
        s += f'<div style="position:absolute;inset:0;transform:translateZ({z}px)">{fr(i,size,"position:absolute;box-shadow:0 0 0 1px rgba(255,255,255,.28)",inner + lines(size,8,"rgba(255,255,255,.16)"))}</div>'
    return f'<div style="width:{size+int(gap*len(frames)*.62)}px;height:{size+40}px;perspective:1300px;flex:none"><div style="position:relative;width:{size}px;height:{size}px;margin:20px 0 0 {int(gap*len(frames)*.10)}px;transform-style:preserve-3d;transform:rotateX(-8deg) rotateY({ang}deg)">{s}</div></div>'


tube = [(4, 1, 7, 7), (9, 9, 5, 6)]
P["anatomy"] = (f'''<h1>One clip through V-JEPA 2, with real sizes</h1><p class="lead">ViT-g, the 1-billion-parameter version, during training.</p>
<div style="position:relative;height:700px">
<div style="position:absolute;left:0;top:0">{cube(200)}<div class="c" style="width:230px;margin-top:6px"><b>16 frames</b><div class="s" style="font-size:16px">256 × 256 pixels<br>3.1 million numbers</div></div></div>
<div style="position:absolute;left:330px;top:106px">{arrow(64,"sub")}</div>
<div style="position:absolute;left:414px;top:0;width:232px"><div style="display:grid;grid-template-columns:repeat(8,1fr);gap:4px;margin-top:22px">{"".join(f'<div style="aspect-ratio:1;border-radius:3px;background-image:var(--fox-frames);background-size:{32*800}% 800%;background-position:{100*(12*8+c)/(32*8-1):.3f}% {100*r/7:.2f}%"></div>' for r in range(8) for c in range(8))}</div><div class="c" style="margin-top:14px"><b>2,048 small cubes</b><div class="s" style="font-size:16px">2 frames × 16 × 16 pixels,<br>each becomes 1,408 numbers</div></div></div>
<div style="position:absolute;left:666px;top:106px">{arrow(70,"tgt")}</div><div class="s" style="position:absolute;left:660px;top:70px;font-size:16px;width:90px;text-align:center">all cubes</div>
<div style="position:absolute;left:756px;top:22px">{net("tgt",170,178,"Teacher encoder","slow copy, no gradient",n=8)}</div>
<div style="position:absolute;left:944px;top:106px">{arrow(40,"tgt")}</div><div style="position:absolute;left:996px;top:38px">{co(6,108,"border-radius:6px")}{tag("the answer")}</div>
<svg style="position:absolute;left:520px;top:352px" width="30" height="60"><path d="M12 0V44" stroke="var(--enc)" stroke-width="2.6"/><path d="M4 40 L12 56 L20 40z" fill="var(--enc)"/></svg><div class="s" style="position:absolute;left:552px;top:366px;font-size:16px">hide most of them</div>
<div style="position:absolute;left:434px;top:424px">{fr(12,176,"position:relative",blocks(176,16,tube,"background:var(--bg);outline:2px solid var(--pred)")+lines(176,16,"rgba(255,255,255,.12)"))}{tag("only the visible cubes")}</div>
<div style="position:absolute;left:290px;top:372px;width:130px;text-align:right"></div>
<div style="position:absolute;left:626px;top:504px">{arrow(34,"enc")}</div>
<div style="position:absolute;left:664px;top:424px">{net("enc",160,166,"Encoder","40 layers, 1 B weights",n=8)}</div>
<div style="position:absolute;left:836px;top:504px">{arrow(30,"pred")}</div>
<div style="position:absolute;left:868px;top:456px">{net("pred",124,108,"Predictor","22 M weights")}</div>
<div style="position:absolute;left:996px;top:452px">{co(6,108,"border-radius:6px;filter:blur(3px)")}{tag("its guess")}</div>
<svg style="position:absolute;left:1034px;top:186px" width="34" height="258"><path d="M16 14V244" stroke="var(--ink)" stroke-width="2.6"/><path d="M8 16 L16 0 L24 16zM8 242 L16 258 L24 242z" fill="var(--ink)"/></svg><b style="position:absolute;left:916px;top:270px;width:112px;text-align:right;line-height:1.2">compare hidden cubes only</b>
<div style="position:absolute;left:0;top:424px;width:300px;background:var(--panel);border-radius:14px;padding:20px 22px"><b class="pred">The predictor is told</b><div style="font-size:18px;margin-top:4px">“What is at time 6, row 4, column 2?” It gets only the address, never the picture.</div></div>
</div><div style="background:var(--panel);border-radius:14px;padding:18px 24px;font-size:19px">After training you keep <b class="enc">one encoder</b>. The teacher and usually the predictor are thrown away.</div>''', "")

# ------------------------------------------------------------------ 6. attention patterns
def attn(kind, n=24, px=250):
    k, s = px / n, ""
    for r in range(n):
        for c in range(n):
            f = 4
            on = {"causal": c <= r, "full": True, "block": c // f <= r // f}[kind]
            col = {"causal": "llm", "full": "enc", "block": "pred"}[kind]
            s += f'<rect x="{c*k:.1f}" y="{r*k:.1f}" width="{k-1:.1f}" height="{k-1:.1f}" rx="1.5" fill="var(--{col if on else "line"})" opacity="{(.95 - .5*abs(r-c)/n) if on else .45:.2f}"/>'
    return f'<svg width="{px}" height="{px}">{s}</svg>'


P["attention"] = (f'''<h1>Who may look at whom</h1><p class="lead">The layers are the same as in an LLM. The wiring is not. Each row is one token. Lit squares are the tokens it may look at.</p>
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:34px">
<div>{attn("causal")}<h2 class="llm" style="margin-top:16px">Language model</h2><p style="margin:0;font-size:18px">Each word sees only earlier words. It must run again for every new word, with a growing memory.</p></div>
<div>{attn("full")}<h2 class="enc" style="margin-top:16px">JEPA encoder</h2><p style="margin:0;font-size:18px">Every patch sees every patch, forwards and backwards in time. One pass and done.</p></div>
<div>{attn("block")}<h2 class="pred" style="margin-top:16px">World-model predictor</h2><p style="margin:0;font-size:18px">Patches of one frame see each other and all earlier frames. Never the future. It runs once per imagined step.</p></div></div>''', "")

# ------------------------------------------------------------------ 7. guards, with real lab clouds
RES = HERE.parent / "lab/results"


def cloud(m, px=226, role="ink"):
    r = json.loads((RES / f"collapse_{m}.json").read_text())[0]
    pts = "".join(f'<circle cx="{px/2+x*px/8.8:.1f}" cy="{px/2+y*px/8.8:.1f}" r="3.1" fill="hsl({24+190*(1-p[0]):.0f} 92% 64%)" opacity=".9"/>' for (x, y), p in zip(r["frames"][-1]["xy"], r["pos"]))
    return f'<svg width="{px}" height="{px}" style="background:#0e0d0a;border-radius:12px;display:block">{pts}</svg>'


g = lambda m, t, col, u, txt: f'<div>{cloud(m)}<h2 class="{col}" style="margin-top:14px">{t}</h2><div class="s" style="font-size:15.5px;min-height:46px">{u}</div><p style="font-size:17.5px;margin:8px 0 0">{txt}</p></div>'
P["guards"] = (f'''<h1>Collapse, and three ways to stop it</h1><p class="lead">Real results from our lab. Each dot is one picture, placed where the model put it. All four squares have the same scale.</p>
<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:26px">
{g("none","No guard","bad","","All 300 pictures share one point. The model cheats, and its score is the best of all four.")}
{g("ema","Slow teacher","tgt","I-JEPA, V-JEPA 1, 2, 2.1","Copy the answers from an older, slower version of yourself. Works at huge scale. Hard to explain.")}
{g("vicreg","Spread rule","enc","PLDM, EB-JEPA","Punish a narrow or lopsided cloud. Simple parts, but several weights to tune.")}
{g("sigreg","Shape rule (SIGReg)","pred","LeJEPA, LeWorldModel, H-JEPA","Ask for a round, bell-shaped cloud. One weight to tune. Is round always right?")}</div>
<div style="background:var(--panel);border-radius:14px;padding:18px 24px;margin-top:28px;font-size:18.5px"><b class="llm">A fourth way: borrow your eyes.</b> Freeze an encoder that is already trained (DINO-WM, V-JEPA 2-AC). It cannot collapse because it cannot change. It also cannot learn anything new.</div>''', "")

# ------------------------------------------------------------------ 8. type cards
def ty(key, col, title, sub, body, foot, align="center"):
    P[key] = (f'<div style="display:flex;justify-content:space-between;align-items:baseline"><h1 class="{col}" style="font-size:34px">{title}</h1><div class="s" style="font-size:19px">{sub}</div></div><div class="row" style="justify-content:space-between;align-items:{align};margin:20px 0 16px;gap:14px">{body}</div><div style="font-size:19px;border-top:2px solid var(--line);padding-top:14px">{foot}</div>', "padding:34px 44px")


q = 210
ty("type-a", "enc", "I-JEPA", "hidden: blocks of a picture",
   f'<div>{cat(q,"",blocks(q,n,[(r,c,1,1) for r,c in cells if inn(r,c)],"background:var(--bg)")+lines(q,n,"rgba(255,255,255,.1)"))}{tag("visible part")}</div>{arrow(40,"enc")}{net("enc",130,130,"Encoder")}{arrow(40,"pred","+ address")}{net("pred",110,100,"Predictor")}<div style="display:flex;gap:9px">{vec("pred",10,3)}{vec("pred",10,5)}{vec("pred",10,8)}{vec("pred",10,1.4)}</div><b style="font-size:30px">≈</b><div style="display:flex;gap:9px">{vec("tgt",10,3.05)}{vec("tgt",10,5.05)}{vec("tgt",10,8.04)}{vec("tgt",10,1.43)}</div><div>{cat(q,"",blocks(q,n,tb,"border:3px solid var(--tgt);border-radius:5px"))}{tag("the teacher sees it all")}</div>',
   "Four hidden blocks, four guesses. Each guess is a description, never a picture.")
ty("type-b", "enc", "V-JEPA", "hidden: tubes through space and time",
   f'<div>{cube(200,mask=[(3,2,8,6),(6,10,7,5)])}</div>{arrow(44,"enc")}{net("enc",140,140,"Encoder","visible cubes")}{arrow(44,"pred","+ address")}{net("pred",120,108,"Predictor","")}<div><div style="display:grid;grid-template-columns:repeat(3,92px);gap:7px">{"".join(co(i,92) for i in (2,5,6,7,9,14))}</div>{tag("states of the hidden cubes")}</div>',
   "The same spot is hidden in every frame, so the model cannot peek at a moment earlier.")
crop = lambda s, z, x, y: cat(s, f"background-size:{z}%;background-position:{x}% {y}%")
gs = "".join(f'<circle cx="{110+R.gauss(0,34):.1f}" cy="{110+R.gauss(0,34):.1f}" r="3" fill="var(--pred)" opacity=".75"/>' for _ in range(420))
ty("type-c", "pred", "LeJEPA and LeVJEPA", "no teacher, no predictor, no tricks",
   f'<div style="display:flex;gap:12px;align-items:center">{cat(178)}<div style="display:grid;grid-template-columns:repeat(2,84px);gap:10px">{crop(84,330,30,20)}{crop(84,300,85,35)}{crop(84,340,45,75)}{crop(84,320,10,60)}</div></div>{arrow(50,"enc")}{net("enc",150,140,"One encoder","for every view")}{arrow(50,"pred")}<div class="c" style="width:200px"><b>Rule 1</b><div class="s">all views of one photo land close together</div></div><div><svg width="220" height="220" style="background:#0e0d0a;border-radius:12px">{gs}<circle cx="110" cy="110" r="78" fill="none" stroke="var(--ink)" stroke-dasharray="5 6" opacity=".6"/></svg><div class="c" style="margin-top:6px"><b>Rule 2</b><div class="s">the whole cloud is round</div></div></div>',
   "Two rules and one weight between them. That is the entire recipe.")
arm = lambda a, b, col, op=1: (lambda x1, y1: f'<g opacity="{op}" stroke="var(--{col})" stroke-width="13" stroke-linecap="round" fill="none"><path d="M46 190 L{x1:.0f} {y1:.0f} L{x1+76*math.cos(b):.0f} {y1+76*math.sin(b):.0f}"/><circle cx="{x1:.0f}" cy="{y1:.0f}" r="5" fill="var(--bg)" stroke-width="5"/></g>')(46 + 92 * math.cos(a), 190 + 92 * math.sin(a))
scene = lambda *arms: f'<svg width="220" height="220" style="background:linear-gradient(#2b2720 0 86%,#3f382c 86%);border-radius:10px">{"".join(arms)}<rect x="24" y="186" width="44" height="14" rx="3" fill="var(--sub)"/><rect x="166" y="158" width="30" height="32" rx="4" fill="var(--warn)"/></svg>'
ty("type-d", "pred", "V-JEPA 2-AC", "hidden: the next moment, given an action",
   f'<div>{scene(arm(-1.75,-.55,"ink"))}{tag("now")}</div>{arrow(34,"enc")}{net("enc",130,130,"V-JEPA 2","frozen",lock=True)}{arrow(34,"pred")}<div class="c"><div style="background:var(--panel);border:2px solid var(--pred);border-radius:10px;padding:9px 15px;margin-bottom:8px"><b class="pred">action</b><br><span class="s" style="font-size:15px">7 numbers: move,<br>rotate, grip</span></div>{net("pred",130,104,"New predictor","300 M weights")}</div>{arrow(34,"pred")}<div>{scene(arm(-1.75,-.55,"ink",.16),arm(-1.1,.1,"pred",.55),arm(-.95,.42,"pred"))}{tag("the state it imagines")}</div>',
   "Seeing was learned from a million hours of video. Acting was added with 62 hours of robot recordings.")
gridz = lambda k, s, col: f'<div style="display:grid;grid-template-columns:repeat({k},1fr);gap:2px;width:{s}px;height:{s}px">' + "".join(f'<div style="background:var(--{col});border-radius:1px;opacity:{.15+.85*abs(math.sin(i*1.7+i//k*.9)):.2f}"></div>' for i in range(k * k)) + "</div>"
sm = lambda t, col, e, z, l, d: f'<div style="flex:1;background:var(--panel);border-radius:14px;padding:18px 20px"><b class="{col}" style="font-size:22px">{t}</b><div class="row" style="gap:12px;margin:14px 0;height:128px">{e}{arrow(26,"sub")}<div style="display:grid;place-items:center;width:112px;height:112px">{z}</div></div><b style="font-size:17.5px">{l}</b><div class="s" style="font-size:16px">{d}</div></div>'
ty("type-e", "pred", "Small world models", "seeing and acting in one compact network",
   sm("DINO-WM", "llm", net("llm", 104, 100, lock=True), gridz(14, 112, "llm"), "State: a grid of patches", "Borrowed, frozen eyes. Rich detail, slow to plan.") +
   sm("PLDM", "enc", net("enc", 104, 100), gridz(5, 74, "enc"), "State: a compact code", "Trains its own eyes. Six loss weights to balance.") +
   sm("LeWorldModel", "pred", net("pred", 104, 100), vec("pred", 9, 2.2, 10, 24), "State: one list of 192 numbers", "Trains its own eyes. One loss weight. Fast."),
   "The smaller the state, the more futures you can imagine per second, and the less detail you keep.", "stretch")
sent = [("“It is hunting a mouse.”", 172, 84, 1), ("“The fox pounces on prey.”", 158, 112, 1), ("“It sleeps in the grass.”", 60, 200, 0), ("“A car drives past.”", 280, 32, 0)]
dots = "".join(f'<circle cx="{x}" cy="{y}" r="{8 if k else 6}" fill="var(--{"tgt" if k else "sub"})"/><text x="{212 if k else x+13}" y="{y+6}" font-size="15.5" fill="var(--{"ink" if k else "sub"})">{t}</text>' for t, x, y, k in sent)
ty("type-g", "tgt", "VL-JEPA", "predicts the meaning of the answer",
   f'<div>{fr(14,170)}<div style="background:var(--panel);border-radius:10px;padding:10px 14px;margin-top:10px;width:170px;font-size:17px">“What is the fox doing?”</div></div>{arrow(40,"enc")}{net("enc",120,120,"V-JEPA 2","frozen eyes",lock=True)}{arrow(34,"pred")}{net("pred",130,124,"Predictor","8 Llama layers")}{arrow(40,"pred")}<div><svg width="452" height="230" style="background:#0e0d0a;border-radius:12px">{dots}<circle cx="165" cy="98" r="36" fill="none" stroke="var(--pred)" stroke-width="3" stroke-dasharray="6 5"/><path d="M8 98H124" stroke="var(--pred)" stroke-width="2.6"/></svg>{tag("a map of possible answers (illustration)")}</div>',
   "Two sentences with different words but the same meaning sit side by side. Both count as right.")
box = lambda t, col: f'<div style="background:var(--panel);border:2px solid var(--{col});border-radius:12px;padding:14px 18px;width:300px;font-size:18px">{t}</div>'
ty("type-h", "llm", "JEPA inside an LLM", "a second score next to “guess the next word”",
   f'<div>{box("<b>In words</b><br>a line that starts with “dog” or “cat”","llm")}<div style="height:16px"></div>{box("<b>In code</b><br><span style=font-family:monospace>^(dog|cat).*</span>","tgt")}</div>{arrow(44,"llm")}{net("llm",160,170,"Ordinary LLM","")}{arrow(44,"llm")}<div style="display:flex;flex-direction:column;gap:20px"><div class="row" style="gap:16px">{vec("llm",6,3,12,26)}{arrow(40,"pred","predict")}{vec("pred",6,4,12,26)}<b style="font-size:28px">≈</b>{vec("tgt",6,4.05,12,26)}</div><div><b class="pred">New:</b> the state after the words must<br>predict the state after the code</div><div><b class="llm">Kept:</b> next-word prediction</div></div>',
   "Works only when two versions of the same meaning exist. Evidence so far is mixed.")


# ------------------------------------------------------------------ 9. hierarchy as stacked mazes
def maze(path, col, w=330, r=0, lab=""):
    walls = [(60, 0, 60, 190), (130, 90, 130, 330), (200, 0, 200, 230), (268, 110, 268, 330)]
    s = "".join(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="#6b6250" stroke-width="13"/>' for a, b, c, d in walls)
    s += f'<polyline points="{" ".join(f"{x},{y}" for x, y in path)}" fill="none" stroke="var(--{col})" stroke-width="{5 if r else 4}" stroke-dasharray="{"" if len(path) > 12 else "9 8"}"/>'
    s += "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="var(--{col})"/>' for x, y in path)
    return f'<svg width="{w}" height="{w}" viewBox="0 0 330 330" style="background:#26221a;border:2px solid var(--{col});border-radius:10px">{s}<path d="M306 24 l5 11 12 1-9 8 3 12-11-7-11 7 3-12-9-8 12-1z" fill="var(--warn)"/></svg>'


coarse = [(28, 300), (96, 220), (96, 42), (165, 42), (165, 280), (234, 280), (234, 62), (305, 45)]


def dense(pts, k):
    out = []
    for (a, b), (c, d) in zip(pts, pts[1:]):
        out += [(a + (c - a) * i / k + R.uniform(-4, 4), b + (d - b) * i / k + R.uniform(-4, 4)) for i in range(k)]
    return [(round(x, 1), round(y, 1)) for x, y in out + [pts[-1]]]


tilt = lambda s, y: f'<div style="position:absolute;left:20px;top:{y}px;transform:perspective(1500px) rotateX(52deg) rotateZ(-24deg);filter:drop-shadow(0 22px 18px rgba(0,0,0,.55))">{s}</div>'
txt = lambda y, col, t, d: f'<div style="position:absolute;left:560px;top:{y}px;width:540px"><h2 class="{col}">{t}</h2><div style="font-size:19px">{d}</div></div>'
P["hierarchy"] = (f'''<h1>H-JEPA: choose the route, then the steps</h1><p class="lead">Three world models stacked. Each one looks further ahead and cares about less detail than the one below.</p>
<div style="position:relative;height:700px">{tilt(maze(dense(coarse,7),"pred",r=4),370)}{tilt(maze(dense(coarse,2),"enc",r=7),165)}{tilt(maze(coarse[::2]+[coarse[-1]],"tgt",r=11),-40)}
{txt(70,"tgt","Level 3: the trip","Long strides. It only knows where the body is in the maze. Its first stop becomes the goal of level 2.")}
{txt(268,"enc","Level 2: the corners","Medium strides. Its first stop becomes the goal of level 1.")}
{txt(440,"pred","Level 1: the footsteps","Real movements, legs and all. It never has to think further than the next stop.")}
<div style="position:absolute;left:560px;top:590px;display:flex;gap:40px"><div><div style="font:800 44px LF" class="bad">18%</div><div class="s">one level</div></div><div><div style="font:800 44px LF" class="good">73%</div><div class="s">three levels, success in Visual AntMaze</div></div></div></div>
<div class="s" style="font-size:15.5px">Maze and paths are an illustration. Success rates from the H-JEPA paper, in simulation.</div>''', "")

# ------------------------------------------------------------------ 10. coin flip
if (RES / "two_futures.json").exists():
    T = json.loads((RES / "two_futures.json").read_text())

    def px(a, s=196):
        k = s / 32
        r = "".join(f'<rect x="{c*k:.2f}" y="{i*k:.2f}" width="{k+.3:.2f}" height="{k+.3:.2f}" fill="var(--pred)" opacity="{x:.2f}"/>' for i, row in enumerate(a) for c, x in enumerate(row) if x > .02)
        return f'<svg width="{s}" height="{s}" style="background:#0e0d0a;border-radius:10px;display:block">{r}</svg>'
    J, Z = T["jepa"]["images"], T["frozen"]["images"]
    col = lambda im, t, c="": f'<div>{px(im, 178)}<div class="c {c}" style="font-size:16.5px;margin-top:8px;width:178px;line-height:1.25">{t}</div></div>'
    P["two-futures"] = (f'''<h1>Asked to imagine a coin flip</h1><p class="lead">A dot jumps up and, by pure chance, left or right. Nothing beforehand says which. What does a world model expect?</p>
<div class="row" style="gap:26px;margin-bottom:28px">{col(J["before"],"before the jump")}<div style="margin-bottom:30px">{arrow(56)}</div>{col(J["left"],"either this")}{col(J["right"],"or this")}</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:22px">
<div style="background:var(--panel);border-radius:16px;padding:22px 24px"><h2 class="enc">Encoder frozen: it blends the two</h2><div class="row" style="gap:18px;margin:14px 0;align-items:flex-start">{col(Z["seen"],"looking at the real result")}{col(Z["imagined"],"what it imagined","pred")}</div><div style="font-size:18px">The eyes see left and right clearly, but the single prediction lands exactly in the middle, on a future that never happens.</div></div>
<div style="background:var(--panel);border-radius:16px;padding:22px 24px"><h2 class="pred">JEPA trained end to end: it forgets the coin</h2><div class="row" style="gap:18px;margin:14px 0;align-items:flex-start">{col(J["seen"],"looking at the real result")}{col(J["imagined"],"what it imagined","pred")}</div><div style="font-size:18px">Its eyes learned to ignore what cannot be predicted. Left and right now look the same to it, even with the result in full view. Height is kept perfectly.</div></div></div>
<div class="s" style="margin-top:22px;font-size:15.5px">Real output of lab/06_two_futures.py. A decoder trained afterwards turns states into pictures, for viewing only.</div>''', "")

# ------------------------------------------------------------------ 11. timeline
ev = [("vis", 2022.45, "JEPA proposed", "tgt", 3, 1), ("I", 2023.05, "I-JEPA", "enc", 0, 1), ("", 2024.1, "V-JEPA", "enc", 0, 0), ("", 2024.85, "DINO-WM", "pred", 1, 0), ("", 2025.13, "PLDM", "pred", 1, 0),
      ("", 2025.45, "V-JEPA 2", "enc", 0, 1), ("", 2025.47, "V-JEPA 2-AC", "pred", 1, 1), ("", 2025.69, "LLM-JEPA", "llm", 2, 0), ("", 2025.86, "LeJEPA", "tgt", 3, 1), ("", 2025.95, "VL-JEPA", "llm", 2, 1),
      ("", 2026.2, "V-JEPA 2.1", "enc", 0, 1), ("", 2026.2, "LeWorldModel", "pred", 1, 1), ("", 2026.4, "Identifiability proof", "tgt", 3, 0), ("", 2026.57, "INTACT", "pred", 1, 0), ("", 2026.65, "LeVJEPA", "enc", 0, 0),
      ("", 2026.76, "H-JEPA", "pred", 1, 1), ("", 2026.88, "SADL", "tgt", 3, 0)]
kn = [(2022, 0), (2023, .1), (2024, .2), (2025, .32), (2026, .56), (2027, 1)]


def tx(t):
    for (a, p), (b, r) in zip(kn, kn[1:]):
        if a <= t <= b:
            return 176 + 910 * (p + (r - p) * (t - a) / (b - a))


names = [("Seeing", "enc"), ("Acting", "pred"), ("Language", "llm"), ("Theory", "tgt")]
tl = ""
for i, (nm, col) in enumerate(names):
    y = 40 + i * 118
    tl += f'<rect x="150" y="{y}" width="954" height="100" rx="12" fill="var(--panel)"/><text x="0" y="{y+58}" font-size="24" font-weight="800" fill="var(--{col})">{nm}</text>'
tl += "".join(f'<line x1="{tx(y):.0f}" y1="34" x2="{tx(y):.0f}" y2="500" stroke="var(--line)" stroke-width="2"/><text x="{tx(y)+6:.0f}" y="524" font-size="19" font-weight="600" fill="var(--sub)">{y}</text>' for y in range(2022, 2027))
last = {}
for _, t, nm, col, ln, big in ev:
    x, up = tx(t), last.get(ln, 1) == 0
    last[ln] = 1 if up else 0
    y = 40 + ln * 118 + (34 if not up else 72)
    end = x > 960
    tl += f'<circle cx="{x:.0f}" cy="{y}" r="{9 if big else 6}" fill="var(--{col})"/><text x="{x + (-15 if end else 15):.0f}" y="{y+6}" font-size="{19 if big else 17}" font-weight="{800 if big else 400}" text-anchor="{"end" if end else "start"}" fill="var(--ink)">{nm}</text>'
sx = tx(2026.95)
tl += f'<line x1="{sx:.0f}" y1="26" x2="{sx:.0f}" y2="506" stroke="var(--bad)" stroke-width="3" stroke-dasharray="7 6"/><text x="1104" y="18" text-anchor="end" font-size="18" font-weight="600" fill="var(--bad)">13 Dec 2026: “I’ve completely solved JEPA”</text>'
P["timeline"] = (f'<h1>From one idea to a family in four years</h1><p class="lead">First public posting of each model. The last year is stretched, because most of the story happened there.</p><svg width="1104" height="534" font-family="LF">{tl}</svg>', "")

# ------------------------------------------------------------------ 12. solved
rows = [("The model no longer cheats", "good", "Largely handled", "Several guards work. SADL reports 0 collapsed runs out of 10, down from half.", .85), ("Its inner map is provably right", "warn", "Partly", "Proven for worlds with bell-curve statistics. Counterexamples exist elsewhere.", .5),
        ("Bigger is predictably better", "warn", "Partly", "First scaling laws, up to 1 billion parameters.", .5), ("It plans long tasks", "warn", "Partly", "A maze task went from 18% to 73% in simulation. Real robots lag behind.", .4),
        ("It imagines several futures", "bad", "Open", "Most models still average them into one.", .15), ("It handles language and reasoning", "bad", "Open", "Mixed results, and theory explains why text is hard.", .15), ("It is a product you can buy", "bad", "Open", "Nothing comparable to a chat assistant exists.", .05)]
P["solved"] = ('<h1>“Solved” could mean seven different things</h1><p class="lead">Our reading of the published evidence on 29 December 2026. Bar length is a judgement, not a measurement.</p>' + "".join(
    f'<div style="display:grid;grid-template-columns:330px 250px 1fr;gap:26px;align-items:center;padding:15px 0;border-top:2px solid var(--line)"><b style="font-size:21px;line-height:1.2">{a}</b><div><div style="height:15px;border-radius:8px;background:var(--line)"><div style="height:15px;border-radius:8px;width:{int(100*w)}%;background:var(--{c})"></div></div><div class="{c}" style="font-weight:600;font-size:17px;margin-top:5px">{l}</div></div><div style="font-size:18.5px">{d}</div></div>' for a, c, l, d, w in rows), "")

# ------------------------------------------------------------------ 13. learning path
lv = [("Beginner", "enc", "No maths", "What is it, and what does it see?", ["1 What JEPA is", "2 What a real JEPA sees", "3 JEPA versus LLMs"]), ("Intermediate", "tgt", "You know what a neural network is", "How is it built, trained, tested?", ["4 Architecture", "5 Training", "6 Every type, one by one", "7 Evaluation"]),
      ("Advanced", "pred", "Some linear algebra", "Why does it work, and when not?", ["8 Planning", "9 Theory", "10 Drawbacks"]), ("In practice", "llm", "Decisions for your team", "Should we use it?", ["11 Devices", "12 Labs and state of the art", "13 The “solved” claim", "14 The missing pieces"])]
P["path"] = ('<h1>Your route, from easy to hard</h1><p class="lead">Fourteen short chapters in four levels. Stop at any level and you still have a complete picture.</p><div style="display:grid;grid-template-columns:repeat(4,1fr);gap:18px;align-items:end">' + "".join(
    f'<div><div style="background:linear-gradient(180deg,color-mix(in srgb,var(--{c}) 24%,var(--bg)),var(--panel));border-top:6px solid var(--{c});border-radius:14px;padding:22px 20px;height:{h}px;display:flex;flex-direction:column"><div class="{c}" style="font:800 27px LF">{t}</div><div class="s" style="font-size:16px">{need}</div><b style="font-size:20px;line-height:1.2;margin:14px 0 14px">{qn}</b>{"".join(f"<div style=font-size:17.5px;padding:5px_0>{x}</div>".replace("_"," ") for x in ch)}</div></div>'
    for (t, c, need, qn, ch), h in zip(lv, (318, 352, 386, 420))) + "</div>", "")

import sys
if "webp" in sys.argv:
    from PIL import Image
    for f in (HERE / "plates").glob("*.png"):
        Image.open(f).convert("RGB").save(f.with_suffix(".webp"), quality=90, method=6)
        f.unlink()
    raise SystemExit

names_ = ["fox_frames.jpg", "fox_colours.jpg", "fox_detector.jpg", "cat.jpg"] + (["horse_frames.jpg", "horse_colours.jpg"] if "horse" in P else [])
(HERE / "plates.html").write_text(page(P, media(*names_)))
print(len(P), "plates")
