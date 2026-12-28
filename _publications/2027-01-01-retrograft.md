---
title: "Verifier-Guided Multi-Scale Repair for LLM-Based Retrosynthesis Planning"
collection: publications
category: conferences
permalink: /publication/2027-retrograft
excerpt: "When a synthesis plan fails, should we revise the whole route or repair a single branch?"
venue: "AAAI Conference on Artificial Intelligence (AAAI)"
date: 2027-01-01
short_name: RetroGraft
conference: AAAI 2027
---

[Read the paper](https://arxiv.org/abs/2612.17986)

## Intuition

A synthesis plan can fail in two very different ways. If an early reaction fails verification, replacing it may change every intermediate that follows. If all reactions pass but one starting material is unavailable, the rest of the plan may already be useful. We wanted the type of failure to determine how much of the plan the model rewrites.

## Method

RetroGraft keeps one route and gives the language model a limited budget to revise it using feedback from a reaction verifier. During this phase, the model can change several reactions together.

When that budget runs out, any route with an unresolved reaction fails. If all reactions pass, each unavailable starting material becomes a smaller planning problem. We attach verified solutions to the corresponding branches and check the complete route again. This requires no additional model training.

## Results

On Hard190, RetroGraft solved **88.4%** of targets on average over three runs. AOT* solved 58.4% and LLM-Syn-Planner solved 40.0% with the same generator, verifier, stock list, and two-million-token cap per target.

Here, success means the route passed the template checks and ended in available materials. A route can meet both conditions and still be difficult to carry out in the lab.

## Outlook

A stronger verifier could reject a route that passes our current checks. I’d like to measure two effects separately. How many existing routes survive stricter checks? How many rejected routes can the model recover when it receives that feedback during planning?
