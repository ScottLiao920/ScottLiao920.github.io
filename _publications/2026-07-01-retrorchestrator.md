---
title: "RetrOrchestrator: A Multi-Step Retrosynthesis Agent Dynamically Orchestrating Single-Step Transition Models"
collection: publications
category: conferences
permalink: /publication/2026-retrorchestrator
excerpt: "Which molecule should a planner work on next, and which reaction model should it ask?"
date: 2026-07-01
venue: "International Conference on Machine Learning (ICML)"
short_name: RetrOrchestrator
conference: ICML 2026
citation: '<strong>Chang Liao</strong>, Luotian Yuan, Yiping Ke, Ying Wei. (2026). &quot;RetrOrchestrator: A Multi-Step Retrosynthesis Agent Dynamically Orchestrating Single-Step Transition Models.&quot; <i>International Conference on Machine Learning (ICML)</i>.'
---

[Read the paper](https://proceedings.mlr.press/v306/chang26g.html) · [Code](https://github.com/ScottLiao920/verl-retro-agent)

## Intuition

A retrosynthesis planner works backward from a target molecule to starting materials we can buy. At each step, a reaction model proposes ways to break a molecule into precursors. If that model misses a useful reaction, even a very good search algorithm may never see the branch it needs.

Different models miss different reactions. That gives the planner a second decision at every step. Which model is most likely to help with this particular molecule?

## Method

RetrOrchestrator treats each single-step reaction model as a tool. A 1.5B-parameter language model looks at the current route, chooses an unresolved molecule, and selects a tool to propose precursors. The proposals influence what it tries next.

We train the planner with scaffold-aware reinforcement learning. Grouping training examples by their core chemical structures lets the planner compare decisions on related molecules, while step-level feedback helps assign credit along a route.

## Results

On Retro*-190, RetrOrchestrator found routes for **94.21%** of targets. The strongest non-LLM router in our comparison reached **82.63%**. On the out-of-distribution PDB-600 benchmark, RetrOrchestrator solved **68.83%**, compared with 53.83% for Retro* with an ensemble.

## Outlook

What happens when a new reaction model becomes available after training? I’d like to see whether a planner can learn where the new tool helps from a handful of trial calls, then use it effectively on unfamiliar molecular structures.
