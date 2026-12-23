import torch
import pyro
import pyro.distributions as dist


class Template:
    """
    Pyro-agnostic utilities and canonical transition definitions.
    """

    MASK = torch.tensor([
        [ False,  True,  True,  True,  True,  True,  True,  True ],
        [ False, False, False,  True,  True,  True,  True,  True ],
        [ False, False, False, False,  True,  True,  True,  True ],
        [ False, False, False, False, False,  True,  True,  True ],
        [ False, False, False, False, False, False,  True,  True ],
        [ False, False, False, False, False, False, False,  True ],
        [ False, False, False, False, False, False, False, False ],
        [  True,  True,  True,  True,  True,  True,  True, False ],
    ])

    DEMO_PROBS = torch.tensor([
        [1.000, 0.000, 0.000, 0.00, 0.00, 0.00, 0.00, 0.0],
        [0.015, 0.980, 0.005, 0.00, 0.00, 0.00, 0.00, 0.0],
        [0.025, 0.325, 0.050, 0.60, 0.00, 0.00, 0.00, 0.0],
        [0.020, 0.340, 0.000, 0.04, 0.60, 0.00, 0.00, 0.0],
        [0.015, 0.355, 0.000, 0.00, 0.03, 0.60, 0.00, 0.0],
        [0.010, 0.370, 0.000, 0.00, 0.00, 0.02, 0.60, 0.0],
        [0.005, 0.385, 0.000, 0.00, 0.00, 0.00, 0.01, 0.6],
        [0.000, 0.000, 0.000, 0.00, 0.00, 0.00, 0.00, 1.0],
    ])

    @staticmethod
    def probs_to_logits(probs: torch.Tensor) -> torch.Tensor:
        """
        Convert probabilities to logits, applying the mask.
        """
        logits = torch.log(probs.clamp(min=1e-8))
        return logits.masked_fill(Template.MASK.to(logits.device), float("-inf"))

    @staticmethod
    def apply_mask(logits: torch.Tensor) -> torch.Tensor:
        """
        Apply the canonical mask to logits, automatically matching device.
        """
        return logits.masked_fill(Template.MASK.to(logits.device), float("-inf"))

    @staticmethod
    def batch_logits(logits: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Expand logits to a batch dimension.
        """
        return logits.unsqueeze(0).expand(batch_size, -1, -1)

# Compute DEMO_LOGITS after the class is fully defined
Template.DEMO_LOGITS = Template.probs_to_logits(Template.DEMO_PROBS)


class TransitionMatrixProvider:
    """
    Abstract interface for supplying transition matrix logits.
    """
    def get_logits(self, batch_size, device, is_guide=False):
        raise NotImplementedError


class DemoTransition(TransitionMatrixProvider):
    def get_logits(self, batch_id, batch_idx, batch_size, device, num_timesteps=None, is_guide=False):
        return Template.batch_logits(
            Template.DEMO_LOGITS.to(device),
            batch_size
        )


class ExternalTransition(TransitionMatrixProvider):
    """
    logits may be:
      - (8, 8)
      - (batch, 8, 8)
    """

    def __init__(self, logits):
        self.logits = logits

    def get_logits(self, batch_id, batch_idx, batch_size, device, num_timesteps=None, is_guide=False):
        logits = Template.apply_mask(self.logits.to(device))
        if logits.dim() == 2:
            return logits.unsqueeze(0).expand(batch_size, -1, -1)
        return logits


class LearnedTransition(TransitionMatrixProvider):
    """
    Hierarchical Bayesian learned transition matrix with deterministic global baseline.
    Uses fixed global logits + loan-level stochastic offsets scaled by exposure.
    
    Structure:
        global_logits = pyro.param (deterministic, no uncertainty)
        loan_offsets[i] ~ Normal(0, offset_scale * sqrt(T_i))
        final_logits[i] = global_logits + loan_offsets[i]
    
    Where T_i is the number of observed timesteps for loan i.
    This creates adaptive regularization based on data availability:
        - Long loans (high T_i) → loose prior → larger offsets allowed
        - Short loans (low T_i) → tight prior → small offsets
    """

    def __init__(self, name, init_logits=None, trainable=True, offset_scale=0.1, total_size=None):
        self.name = name
        
        # Store UNMASKED logits for initialization (mask applied only at output)
        if init_logits is not None:
            self.init_logits_unmasked = init_logits.clone()
            self.init_logits_unmasked[torch.isinf(self.init_logits_unmasked)] = 0.0
        else:
            self.init_logits_unmasked = None
            
        self.trainable = trainable
        self.offset_scale = offset_scale
        self.total_size = total_size
        self._global_logits_cache = None
    
    def sample_global(self, device, is_guide=False):
        """
        Get global transition matrix as a deterministic parameter (no sampling).
        Called once per SVI step, outside plate context.
        """
        flat_init = self.init_logits_unmasked.flatten().to(device).detach()
        n_logits = len(flat_init)
        
        # Global logits are now deterministic - just a regular parameter
        self._global_logits_cache = pyro.param(
            f"{self.name}_global_logits",
            flat_init.clone()
        )
        
        if not self.trainable:
            self._global_logits_cache = self._global_logits_cache.detach()
        
        return self._global_logits_cache

    def get_logits(self, batch_id, batch_idx, batch_size, device, num_timesteps=None, is_guide=False):
        """
        Sample loan-level offsets and combine with global baseline.
        Must be called inside plate context after sample_global().
        
        Args:
            num_timesteps: Number of observed timesteps per loan (batch_size,)
                          Used to scale offset prior: longer loans → looser prior
        """
        n_logits = len(self._global_logits_cache)
        
        # Sample loan-level offsets (inside plate context)
        if is_guide:
            # Variational posterior - parameters for all loans, subsample for current batch
            offset_loc_q_all = pyro.param(
                f"{self.name}_offset_loc_q",
                torch.zeros(self.total_size, n_logits, device=device)
            )
            offset_scale_q_all = pyro.param(
                f"{self.name}_offset_scale_q",
                1e-4 * torch.ones(self.total_size, n_logits, device=device),
                constraint=dist.constraints.positive
            )
            loan_offsets_flat = pyro.sample(
                f"{self.name}_offsets",
                dist.Normal(offset_loc_q_all[batch_idx], offset_scale_q_all[batch_idx]).to_event(1)
            )
        else:
            # Prior with exposure scaling: σ * sqrt(T_i)
            # Long loans (high T) → loose prior, Short loans (low T) → tight prior
            scale = self.offset_scale * torch.sqrt(num_timesteps.float())
            loan_offsets_flat = pyro.sample(
                f"{self.name}_offsets",
                dist.Normal(
                    torch.zeros(n_logits, device=device),
                    scale.unsqueeze(-1)
                ).to_event(1)
            )

        if not self.trainable:
            loan_offsets_flat = loan_offsets_flat.detach()

        # Combine global + loan-specific offsets
        logits_flat = self._global_logits_cache.unsqueeze(0) + loan_offsets_flat
        tmat = logits_flat.view(-1, 8, 8)
        
        # Apply mask only at the end
        return Template.apply_mask(tmat)


class TrainedTransition(TransitionMatrixProvider):
    """
    Transition matrices for loans the model was trained on. Offsets are drawn from
    each loan's trained posterior, selected by `batch_idx`, whereas LearnedTransition
    in the model draws them from the prior.
    """

    def __init__(self, name):
        self.name = name

    def get_logits(self, batch_id, batch_idx, batch_size, device, num_timesteps=None, is_guide=False):
        params = pyro.get_param_store()
        global_logits = params[f"{self.name}_global_logits"].detach().to(device)
        loc = params[f"{self.name}_offset_loc_q"].detach()[batch_idx].to(device)
        scale = params[f"{self.name}_offset_scale_q"].detach()[batch_idx].to(device)
        logits = global_logits + torch.normal(loc, scale)
        return Template.apply_mask(logits.view(-1, 8, 8))
