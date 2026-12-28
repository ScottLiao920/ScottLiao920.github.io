---
title: "SKILL²: Continually Improving How Agents Learn Skills from Experience"
collection: publications
category: conferences
permalink: /publication/2027-skill-squared
excerpt: "Can an agent improve the way it writes new skills from experience?"
venue: "International Conference on Learning Representations (ICLR)"
date: 2027-01-01
short_name: SKILL²
conference: ICLR 2027
---

*Co-first author*

## Intuition

Suppose an agent finds a mug in a kitchen cabinet. It could remember “open the upper cabinet,” or it could learn to check likely storage locations before searching the whole room. One instruction depends on this kitchen. The other might help in a new one. What determines which lesson the agent writes down?

## Method

We give the agent a persistent set of instructions for learning from past attempts. We call it a *MetaSkill*. It tells the agent which experiences to select, how to describe a procedure, when it applies, and how to combine it with existing skills.

Execution feedback helps revise these instructions and resolve conflicts. We then generate fresh skills with the revised instructions and test them. Both the model writing the skills and the model using them stay frozen. Regenerating skills lets us check whether the learning procedure itself improved.

## Results

Across four benchmarks and two model scales, SKILL² improved on the strongest baseline by **5.00 percentage points** on average. On ALFWorld with Qwen3-8B, success rose from **62.77% to 75.55%**.

## Outlook

How far can a MetaSkill travel? I’d like to learn one in a household simulator and test it on a web task, giving the agent fresh examples from the new domain while leaving its instructions for learning unchanged. That would help separate general advice about learning from habits specific to one environment.
