# Theoretical Background

## Physics-Informed Neural Networks (PINNs)

PINNs embed governing physical laws into neural network training by adding PDE residuals to the loss function:

```
L_total = L_data + λ_physics * L_physics
```

where `L_physics` penalizes violations of known physical constraints.

## Multi-Scale Modeling

### Mesoscale (Aggregate-Mastic Interface)
- **XFEM**: Extended Finite Element Method for crack propagation
- **CZM**: Cohesive Zone Model for interface fracture
- **Viscoelasticity**: Generalized Maxwell (Prony series)

### Macroscale (Pavement Structure)
- **VECD**: Viscoelastic Continuum Damage (Schapery's theory)
- **Layered Elastic Theory**: For stress-strain response

### Coupling
Damage state variable `S` transfers from meso to macro via learned coupling coefficient `α_coupling`.

## Thermodynamic Consistency

The dissipation inequality ensures energy consistency:

```
D = σ:ε̇^p - (∂Ψ/∂S)Ṡ ≥ 0
```

Hard enforcement via ReLU penalty in loss function.

## GradNorm

Adaptive loss balancing using gradient magnitudes:

```
L_total = Σ_i w_i(t) * L_i(t)
```

where `w_i(t)` are updated based on relative gradient norms and training progress.
