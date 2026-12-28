# Hydrogel Microneedle PK Model (`hydrogel-microneedle-pk-model`)

Python simulation of transdermal **Enoxaparin** (low-molecular-weight heparin) delivery using **PCL** and **PVA/PEG hydrogel** microneedles, developed for pediatric oncology patients (GRAACC) as a 2nd-semester Biomedical Engineering PBL project at **Faculdade Israelita de Ciências da Saúde Albert Einstein (FICSAE)**.

## Overview

Traditional subcutaneous injections of enoxaparin can be painful and stressful for pediatric patients undergoing oncology treatment. This repository models a minimally invasive alternative using hydrogel-forming microneedles designed to swell upon skin insertion and release the drug in a controlled manner.

The model simulates:
- **1D / 2D cylindrical diffusion** through the hydrogel matrix and skin layers using finite-difference methods (FDM).
- **Hydrogel swelling dynamics** informed by experimental laboratory swelling data.
- **Pharmacokinetic (PK) profile** estimation with customizable patch geometry and pediatric patient parameters.
- **Monte Carlo sensitivity analysis** to evaluate variability in drug release and plasma concentration.

## Materials & System Architecture

- **Structural Backing / Base:** Polycaprolactone (PCL)
- **Hydrogel Matrix:** Polyvinyl alcohol (PVA) / Polyethylene glycol (PEG)
- **Active Pharmaceutical Ingredient (API):** Enoxaparin (Clexane®)

## Tech Stack

- **Python 3.x**
- `numpy` — numerical arrays and finite-difference grids
- `scipy` (`scipy.integrate`) — ODE solving and numerical integration
- `matplotlib` — diffusion profiles, PK curves, and Monte Carlo visualizations
- `openpyxl` — parameter import and result export (when applicable)

## Getting Started

### 1. Clone the repository
```bash
git clone [https://github.com/cuca_vi/hydrogel-microneedle-pk-model.git](https://github.com/cuca_vi/hydrogel-microneedle-pk-model.git)
cd hydrogel-microneedle-pk-model
