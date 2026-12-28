---
permalink: /
title: "About Me"
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

{% include base_path %}


I am a Ph.D. student at the College of Computing and Data Science (CCDS), Nanyang Technological University (NTU), supervised by Prof. Ke Yiping and Prof. Wei Ying. My research interests lie at the intersection of Adaptive Generative Reasoning and Reinforcement Learning, specifically applied to addressing data scarcity and computational bottlenecks in molecular retrosynthesis and material discovery.

Selected research
======

{% assign highlights = site.publications | where: "category", "conferences" | sort: "date" | reverse %}
{% for paper in highlights %}{% if paper.short_name %}
* [**{{ paper.short_name }}**]({{ base_path }}{{ paper.url }}) · *{{ paper.conference }}*<br>
  {{ paper.excerpt }}
{% endif %}{% endfor %}

[All publications]({{ base_path }}/publications/)

Education
======
* Ph.D in CCDS, NTU Singapore, 2028 (expected)
  * Supervised by Prof. Ke Yiping and Prof. Wei Ying.
* B.Eng. in Electric and Electronic Engineering, NTU, 2021 (Honours with Highest Distinction)

Work experience
======

* Spring 2020: Algorithm Engineer Intern
  * Huawei Shield Lab
  * Research topic: ensemble-based adversarial defence

* Summer 2019: Data Scientist Intern
  * Shopee
  * Duties included: AutoML pipeline, conditional banner generation.

  
<!-- Skills
======
* Skill 1
* Skill 2
  * Sub-skill 2.1
  * Sub-skill 2.2
  * Sub-skill 2.3
* Skill 3 -->

<!-- Publications
======
  <ul>{% for post in site.publications reversed %}
    {% include archive-single-cv.html %}
  {% endfor %}</ul> -->
  
<!-- Talks
======
  <ul>{% for post in site.talks reversed %}
    {% include archive-single-talk-cv.html  %}
  {% endfor %}</ul>
  
Teaching
======
  <ul>{% for post in site.teaching reversed %}
    {% include archive-single-cv.html %}
  {% endfor %}</ul> -->
  
Service
======

* Reviewer, AAAI 2025
* Reviewer, ICML 2026 (**Gold Reviewer**)
* NTU Da Vinci 3D Printing and Robomaster Club Vice President, AY19-21


Awards
======

* Runner-up, NTU Excellence in Teaching Award, AY25-26


Others
======

Gym-goer, cyclist, gamer

currently SBD@350kg