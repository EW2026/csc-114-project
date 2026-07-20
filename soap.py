"""
soap.py -- SOAP optimizer as a native Keras 3 optimizer (torch backend).

WHY THIS EXISTS. The reseed experiment proved Muon's F18 collapse is INITIALIZATION roulette:
the same fold's F18 recall swung ~8pt (0.767 fold1 / 0.686 fold2 at seed 42 -> 0.680 / 0.716 at
seed 1) with nothing changed but the weight init. Overall CV was identical (0.826/0.826), so the
instability is surgical to the bottleneck class. Muon approximates the Shampoo preconditioner
CHEAPLY (Newton-Schulz orthogonalization); SOAP maintains the actual preconditioner EIGENBASIS and
runs Adam inside it -- the principled version of the same second-order idea, and the standard fix
for exactly this kind of preconditioner-driven instability. If SOAP flattens the per-fold F18
swing, we get a trustworthy Muon-family leg for the ensemble instead of a coin flip.

Reference: Vyas et al., "SOAP: Improving and Stabilizing Shampoo using Adam" (2024),
github.com/nikhilvyas/SOAP. This is a faithful port of that algorithm to the Keras 3 optimizer API.

ROUTING (deliberately identical to keras.optimizers.Muon so the A/B isolates the update rule, not
which tensors it touches): EXACTLY-2D tensors (Dense/attention kernels) are preconditioned in their
eigenbasis; everything else -- conv kernels (rank 4), biases and norm gains/LayerScale (rank <=1) --
falls back to plain Adam, matching Muon's "orthogonalize 2D, AdamW the rest" split. Decoupled weight
decay is left to the base Optimizer (applied before update_step, honoring exclude_from_weight_decay),
exactly as AdamW and Muon rely on it -- so the rank-based no-decay exclusion in train.py covers SOAP
unchanged.

Torch-backend only: the eigenbasis refresh reads self.iterations as a Python int to branch, which
assumes eager execution. This project is KERAS_BACKEND=torch throughout, where the optimizer runs
eagerly, so that holds.
"""

from __future__ import annotations

import keras
from keras import ops


class SOAP(keras.optimizers.Optimizer):
    """SOAP: Adam in the eigenbasis of the Shampoo preconditioner.

    Args mirror Adam where they overlap. SOAP-specific:
      precondition_frequency: recompute the eigenbasis every N steps (eigh is the expensive op, so
          it is amortized; between refreshes the basis is fixed and moments accumulate in it).
      max_precond_dim: a 2-D tensor whose larger side exceeds this falls back to Adam, so a huge
          matrix never triggers an intractable eigendecomposition. convnext_tiny's widest Dense is
          768x3072, well under the default, so every 2-D tensor is preconditioned.

    Betas default to SOAP's canonical (0.95, 0.95). Like Muon's Moonlight scaling, SOAP updates are
    Adam-magnitude, so it uses Adam-scale learning rates -- the SAME lr handed to adam/muon makes a
    controlled comparison.
    """

    def __init__(
        self,
        learning_rate=1e-3,
        beta_1=0.95,
        beta_2=0.95,
        epsilon=1e-8,
        weight_decay=None,
        precondition_frequency=10,
        max_precond_dim=10000,
        name="soap",
        **kwargs,
    ):
        super().__init__(
            learning_rate=learning_rate, weight_decay=weight_decay, name=name, **kwargs
        )
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.precondition_frequency = int(precondition_frequency)
        self.max_precond_dim = int(max_precond_dim)

    def build(self, var_list):
        if self.built:
            return
        super().build(var_list)
        # Adam moments for every variable (for SOAP tensors these live IN the eigenbasis).
        self._exp_avg = []
        self._exp_avg_sq = []
        # Per-tensor Shampoo state, aligned by variable index; None for Adam-fallback tensors.
        self._gg_l, self._gg_r = [], []   # factor covariances  G G^T (d0xd0),  G^T G (d1xd1)
        self._q_l, self._q_r = [], []      # their eigenbases; start at identity == plain Adam
        self._is_soap = []
        ident = keras.initializers.Identity()
        for var in var_list:
            self._exp_avg.append(self.add_variable_from_reference(var, "exp_avg"))
            self._exp_avg_sq.append(self.add_variable_from_reference(var, "exp_avg_sq"))
            shape = var.shape
            use = (
                len(shape) == 2
                and min(shape) >= 2
                and max(shape) <= self.max_precond_dim
            )
            if use:
                d0, d1 = int(shape[0]), int(shape[1])
                self._gg_l.append(self.add_variable((d0, d0), initializer="zeros", name="gg_l"))
                self._gg_r.append(self.add_variable((d1, d1), initializer="zeros", name="gg_r"))
                self._q_l.append(self.add_variable((d0, d0), initializer=ident, name="q_l"))
                self._q_r.append(self.add_variable((d1, d1), initializer=ident, name="q_r"))
            else:
                self._gg_l.append(None)
                self._gg_r.append(None)
                self._q_l.append(None)
                self._q_r.append(None)
            self._is_soap.append(use)

    def update_step(self, gradient, variable, learning_rate):
        idx = self._get_variable_index(variable)
        dtype = variable.dtype
        lr = ops.cast(learning_rate, dtype)
        g = ops.cast(gradient, dtype)
        b1 = ops.cast(self.beta_1, dtype)
        b2 = ops.cast(self.beta_2, dtype)
        local_step = ops.cast(self.iterations + 1, dtype)
        bias_c1 = 1.0 - ops.power(b1, local_step)
        bias_c2 = 1.0 - ops.power(b2, local_step)
        # Adam's bias-corrected step size (SOAP uses the identical schedule).
        alpha = ops.divide(ops.multiply(lr, ops.sqrt(bias_c2)), bias_c1)

        m = self._exp_avg[idx]
        v = self._exp_avg_sq[idx]

        if not self._is_soap[idx]:
            # ---- plain Adam (byte-for-byte keras.optimizers.Adam) for rank!=2 tensors ----
            self.assign_add(m, ops.multiply(ops.subtract(g, m), 1 - self.beta_1))
            self.assign_add(v, ops.multiply(ops.subtract(ops.square(g), v), 1 - self.beta_2))
            self.assign_sub(
                variable,
                ops.divide(ops.multiply(m, alpha), ops.add(ops.sqrt(v), self.epsilon)),
            )
            return

        # ---- SOAP: Adam inside the current preconditioner eigenbasis ----
        Ql, Qr = self._q_l[idx], self._q_r[idx]
        Gl, Gr = self._gg_l[idx], self._gg_r[idx]

        # project the gradient into the eigenbasis:  g' = Ql^T g Qr
        gp = ops.matmul(ops.matmul(ops.transpose(Ql), g), Qr)
        # Adam moments accumulate the PROJECTED gradient (they live in the eigenbasis)
        self.assign_add(m, ops.multiply(ops.subtract(gp, m), 1 - self.beta_1))
        self.assign_add(v, ops.multiply(ops.subtract(ops.square(gp), v), 1 - self.beta_2))
        norm_gp = ops.divide(m, ops.add(ops.sqrt(v), self.epsilon))
        # rotate the normalized update back to the standard basis:  Ql g'' Qr^T
        norm_g = ops.matmul(ops.matmul(Ql, norm_gp), ops.transpose(Qr))
        self.assign_sub(variable, ops.multiply(alpha, norm_g))

        # update the factor covariances (EMA with beta_2 == shampoo_beta=-1 in the reference)
        self.assign(Gl, ops.add(ops.multiply(b2, Gl),
                                ops.multiply(1 - b2, ops.matmul(g, ops.transpose(g)))))
        self.assign(Gr, ops.add(ops.multiply(b2, Gr),
                                ops.multiply(1 - b2, ops.matmul(ops.transpose(g), g))))

        # periodic eigenbasis refresh. iterations is shared across variables and read eagerly
        # (torch backend) as a Python int purely to branch -- no tensor ever depends on it.
        cur = int(ops.convert_to_numpy(self.iterations))
        if self.precondition_frequency > 0 and cur > 0 and cur % self.precondition_frequency == 0:
            self._refresh(idx)

    def _refresh(self, idx):
        """Recompute the eigenbasis from the factor covariances and carry exp_avg into it.

        exp_avg is stored in the OLD eigenbasis, so it must be rotated: project it back to the
        standard basis with the old Q, then into the new basis with the fresh Q. (exp_avg_sq is
        left in place, as in the reference -- with beta_2=0.95 and a 10-step cadence the eigenbasis
        drifts slowly enough that the second-moment mismatch washes out.)
        """
        Ql, Qr = self._q_l[idx], self._q_r[idx]
        Gl, Gr = self._gg_l[idx], self._gg_r[idx]
        m = self._exp_avg[idx]

        m_std = ops.matmul(ops.matmul(Ql, m), ops.transpose(Qr))
        # symmetrize before eigh -- G G^T is symmetric in exact arithmetic, but fp accumulation
        # drifts, and eigh assumes symmetry (reads one triangle).
        Gl_s = ops.multiply(0.5, ops.add(Gl, ops.transpose(Gl)))
        Gr_s = ops.multiply(0.5, ops.add(Gr, ops.transpose(Gr)))
        _, new_Ql = ops.linalg.eigh(Gl_s)
        _, new_Qr = ops.linalg.eigh(Gr_s)
        self.assign(Ql, new_Ql)
        self.assign(Qr, new_Qr)
        self.assign(m, ops.matmul(ops.matmul(ops.transpose(new_Ql), m_std), new_Qr))

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "beta_1": self.beta_1,
                "beta_2": self.beta_2,
                "epsilon": self.epsilon,
                "precondition_frequency": self.precondition_frequency,
                "max_precond_dim": self.max_precond_dim,
            }
        )
        return config
