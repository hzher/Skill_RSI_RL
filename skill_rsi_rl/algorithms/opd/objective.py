"""Exact reverse KL on one decision's unpadded, legal option support."""


def action_loss(student, teacher, reference=None, coefficient=0.0):
    """Use normalized log probabilities. Return the objective and the plain KL."""
    import torch

    if student.ndim != 1 or student.shape != teacher.shape or student.numel() < 2:
        raise ValueError("expected matching vectors over at least two options")
    teacher = teacher.detach()
    probabilities = student.exp()
    kl = torch.dot(probabilities, student - teacher)
    loss = kl
    if reference is not None:
        if reference.shape != student.shape:
            raise ValueError("reference support mismatch")
        # Eq. 17 of arXiv:2611.30325v2. The projection is fixed for the entire group.
        loss = kl - float(coefficient) * torch.dot(probabilities, teacher - reference.detach())
    elif coefficient:
        raise ValueError("extrapolation requires a reference")
    if not torch.isfinite(loss):
        raise ValueError("non-finite distillation objective")
    return loss, kl.detach()
