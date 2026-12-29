---
title: Sources & Further Reading
dek: Everything this guide was built from, how much of each was read, and the pages that rely on it.
wide: true
bodyclass: no-terms
---
{% assign groups = site.data.sources | group_by_exp: "x", "x[1].kind" %}
{% for g in groups %}
## {{ g.name }}

<ul class="srcs">
{% for x in g.items %}{% assign id = x[0] %}{% assign s = x[1] %}<li><a href="{{ s.url }}">{{ s.title }}</a>{% if s.by %} <span>{{ s.by }}{% if s.year %}, {{ s.year }}{% endif %}</span>{% endif %}{% if s.note %} <em>{{ s.note }}</em>{% endif %}<small>{% for p in site.data.nav %}{% for it in p.pages %}{% assign u = it.url | append: '.html' %}{% for pg in site.pages %}{% if pg.url == u and pg.src contains id %}<a href="{{ it.url | relative_url }}">{{ it.title }}</a> {% endif %}{% endfor %}{% endfor %}{% endfor %}</small></li>
{% endfor %}</ul>
{% endfor %}

## How this guide was checked

Facts about papers come from the papers, read through the mirror at Hugging Face. The note behind each entry says how much of it was read. Model sizes come from the model files. Lab results come from the code in the [lab folder](https://github.com/divine-benevolence/jepa/tree/main/lab), and the raw numbers lie beside it. News is the least certain part. Everything was collected up to 29 December 2026.

## Places where sources disagree

| Topic | Disagreement | What this guide does |
|---|---|---|
| LeWorldModel size | 15 M in the paper, 18 M in the converted checkpoint's card | Says both |
| LeWorldModel planning time | "Under one second" in its own paper, 1.48 s in INTACT's comparison | Says both |
| INTACT success rate | 95.33% and 95.61% in different versions | Says "about 95%" |
| Number of JEPA papers | 4,400 (LeCun, as reported), about 440 (a survey page), 176 (our title search) | They count different things: mentions, papers about JEPA, papers with JEPA in the title |
