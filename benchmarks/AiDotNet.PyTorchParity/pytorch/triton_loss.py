"""Mean cross-entropy as one Triton kernel: log-softmax, loss and gradient in a single pass per row, where PyTorch launches
separate kernels for log_softmax, nll_loss and their backwards."""
import torch
import triton
import triton.language as tl


@triton.jit
def _cross_entropy_kernel(logits, targets, losses, gradient, classes, scale, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    source = logits + row * classes
    destination = gradient + row * classes
    offsets = tl.arange(0, BLOCK)

    largest = tl.full((), float("-inf"), tl.float32)
    for start in range(0, classes, BLOCK):
        index = start + offsets
        block = tl.load(source + index, mask=index < classes, other=float("-inf")).to(tl.float32)
        largest = tl.maximum(largest, tl.max(block, axis=0))
    total = tl.zeros((), tl.float32)
    for start in range(0, classes, BLOCK):
        index = start + offsets
        block = tl.load(source + index, mask=index < classes, other=float("-inf")).to(tl.float32)
        total += tl.sum(tl.exp(block - largest), axis=0)

    target = tl.load(targets + row)
    chosen = tl.load(source + target).to(tl.float32)
    tl.store(losses + row, tl.log(total) + largest - chosen)
    for start in range(0, classes, BLOCK):
        index = start + offsets
        block = tl.load(source + index, mask=index < classes, other=float("-inf")).to(tl.float32)
        value = tl.exp(block - largest) / total - tl.where(index == target, 1.0, 0.0)
        tl.store(destination + index, value * scale, mask=index < classes)


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        rows, classes = logits.shape
        losses = torch.empty(rows, device=logits.device, dtype=torch.float32)
        gradient = torch.empty_like(logits)
        block = min(1024, triton.next_power_of_2(classes))
        _cross_entropy_kernel[(rows,)](logits, targets, losses, gradient, classes, 1.0 / rows, BLOCK=block)
        ctx.save_for_backward(gradient)
        return losses.mean()

    @staticmethod
    def backward(ctx, grad_output):
        (gradient,) = ctx.saved_tensors
        return gradient * grad_output, None


def cross_entropy(logits, targets):
    """F.cross_entropy(logits, targets) for CUDA logits [rows, classes] and a class index per row."""
    return _CrossEntropy.apply(logits.contiguous(), targets)


def verify(device, tolerance=1e-5):
    """Raise unless loss and gradient equal PyTorch's, below, at and above the kernel's block size."""
    generator = torch.Generator(device=device).manual_seed(7)
    for rows, classes in ((64, 10), (33, 1024), (17, 2500)):
        logits = 8 * torch.randn(rows, classes, device=device, generator=generator)
        targets = torch.randint(0, classes, (rows,), device=device, generator=generator)
        results = []
        for loss_function in (torch.nn.functional.cross_entropy, cross_entropy):
            leaf = logits.clone().requires_grad_()
            loss = loss_function(leaf, targets)
            (3 * loss).backward()
            results.append((loss.detach(), leaf.grad))
        for name, expected, actual in zip(("loss", "gradient"), *results):
            difference = (expected - actual).abs().max().item()
            if not difference <= tolerance * max(1.0, expected.abs().max().item()):
                raise RuntimeError(f"The Triton cross-entropy's {name} differs from PyTorch's by {difference} at {rows}x{classes}.")
