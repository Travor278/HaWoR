import torch


def _expand_index(index: torch.Tensor, src: torch.Tensor, dim: int) -> torch.Tensor:
    index = index.to(device=src.device, dtype=torch.long)
    if index.dim() == 1:
        shape = [1] * src.dim()
        shape[dim] = index.numel()
        index = index.view(shape)
    return index.expand_as(src)


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim: int = -1, dim_size: int | None = None) -> torch.Tensor:
    dim = dim % src.dim()
    index = _expand_index(index, src, dim)
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() else 0

    out_shape = list(src.shape)
    out_shape[dim] = dim_size
    out = src.new_zeros(out_shape)
    return out.scatter_add_(dim, index, src)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int = -1, dim_size: int | None = None) -> torch.Tensor:
    total = scatter_sum(src, index, dim=dim, dim_size=dim_size)
    count = scatter_sum(torch.ones_like(src), index, dim=dim, dim_size=dim_size)
    return total / count.clamp_min(1)
