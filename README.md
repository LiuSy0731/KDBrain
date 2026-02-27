# Exploring Subnetwork Interactions in Heterogeneous Brain Network via Prior-Informed Graph Learning (KD-Brain)

This repository contains the official implementation of **KD-Brain**, a prior-informed graph learning framework for modeling subnetwork interactions in heterogeneous brain networks from fMRI data.

KD-Brain integrates semantic priors and clinical knowledge into Transformer-based interaction learning, enabling biologically plausible modeling of functional pathways under limited medical data settings.  
The framework introduces a **Semantic-Conditioned Interaction mechanism** and a **Pathology-Consistent Constraint** to guide the learning of subnetwork interactions for mental disorder diagnosis (e.g., ASD, BD, MDD).

---

## Framework Overview

The overall architecture of **KD-Brain** is illustrated below.

<p align="center">
  <img src="figures/framework.png" width="80%">
</p>

The framework consists of three key components:

1. **Spatial Encoder**  
   Extracts intra-subnetwork topological representations from heterogeneous brain networks.

2. **Subnetwork Semantic Interaction Learning (SSIL)**  
   Injects disorder-specific semantic priors into the attention query to guide interaction learning between functional subnetworks.

3. **Pathology-Consistent Constraint (PMC)**  
   Aligns the learned subnetwork interaction distributions with clinically derived priors to improve biological plausibility and generalization.

---

## Contact

The paper is currently under peer review.  
After the review process is completed, we will release:

- Full source code
- Detailed documentation
- Contact information

Thank you for your interest in our work.
