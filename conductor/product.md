# Product Definition: Spot the Glitch

## Vision & Problem Statement
Manual visual Quality Assurance (QA) is one of the most expensive bottlenecks in modern video game production. While unit tests verify deterministic gameplay logic, visual rendering defects—such as **3D mesh clipping**, **broken skeletal T-poses**, **missing magenta checkerboard textures**, and **corrupted HUD/UI overlays**—traditionally require human playtesters.

**Spot the Glitch** is an empirical benchmarking framework and two-tier Automated Visual QA Test Oracle built by **CS 440 Group 2** at Colorado State University, targeting submission to the **ICSE 2027 UISE Workshop**.

## Research Questions
1. **RQ1 (Detection Competence vs. Labeled Data Efficiency):** How do zero-shot and few-shot Vision-Language Models (VLMs) compare against a lightweight, zero-API-cost CLIP linear-probe baseline trained on small labeled data splits (`5%`, `10%`, `20%`, `50%`)?
2. **RQ2 (Economic & Alert-Fatigue Viability):** What is the cost-accuracy Pareto frontier (`$ USD per 1,000 images`) between cloud VLMs and local CLIP linear probes, and can the system maintain $\text{False Positive Rate (FPR)} < 5\%$ to prevent developer alert fatigue?
3. **RQ3 (Failure Taxonomy Breakdown):** Across which of the 4 glitch taxonomy categories (**Clipping**, **Animation/Pose**, **Texture**, **UI/HUD**) do VLMs struggle most, and does Reference-Based paired prompting (RefGlitch style) mitigate those failures?

## Team Roster (CS 440 Group 2)
- **David Jablonski** (`@denizin42`, `david.jablonski@colostate.edu`)
- **James Richardson** (`@RichardsonJC`, `james.richardson@colostate.edu`)
- **Chris Mills** (`@chris-mills03`, `143140115+chris-mills03@users.noreply.github.com`)
