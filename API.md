# API Reference

## Models

### MesoSurrogateNetwork

```python
from mesopinn_pave.models import MesoSurrogateNetwork

model = MesoSurrogateNetwork(config)
output = model(x_meso)  # [batch, 3]
```

**Parameters:**
- `config`: Dictionary with keys `meso_input_dim`, `meso_output_dim`, `meso_hidden`

**Input:** `[batch_size, 5]` — [temperature, loading_rate, binder_pg, air_voids, gradation]

**Output:** `[batch_size, 3]` — [peak_stress, fracture_energy, crack_opening]

---

### MacroResponseNetwork

```python
from mesopinn_pave.models import MacroResponseNetwork

model = MacroResponseNetwork(config)
output, intermediate = model(x_macro)
```

**Parameters:**
- `config`: Dictionary with keys `macro_input_dim`, `macro_output_dim`, `macro_hidden`

**Input:** `[batch_size, 7]` — [thickness, base_stiffness, subgrade_modulus, esals, climate_zone, age, meso_damage_S]

**Output:** 
- `output`: `[batch_size, 4]` — [max_tensile_strain, deflection_basin, damage_rate, pci]
- `intermediate`: `[batch_size, intermediate_dim]` — Features for coupling

---

### MesoPINN_Pave

```python
from mesopinn_pave.models import MesoPINN_Pave

model = MesoPINN_Pave(config)
meso_out, macro_out, coupling = model(x_meso, x_macro)
```

**Methods:**
- `forward(x_meso, x_macro)`: Forward pass
- `compute_physics_loss(...)`: Compute physics-informed loss components

---

## Training

### GradNorm

```python
from mesopinn_pave.training import GradNorm

gradnorm = GradNorm(model, alpha=1.5, lr=1e-2)
new_weights = gradnorm.update_weights(losses, epoch)
```

---

## Evaluation

### compute_metrics

```python
from mesopinn_pave.evaluation import compute_metrics

metrics = compute_metrics(y_true, y_pred)
# Returns: {'r2': ..., 'mae': ..., 'rmse': ..., 'mape': ...}
```
