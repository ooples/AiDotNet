using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using PrecisionMode = AiDotNet.Tensors.Engines.Gpu.PrecisionMode;

namespace AiDotNet.MixedPrecision;

/// <summary>
/// Mixed precision run as PyTorch's <c>torch.autocast</c> runs it: the FP32 master weights stay as they are, and every
/// matrix product of the step's forward and backward (matmul, linear, convolution) rounds its operands to the low
/// precision and accumulates in FP32. Bias adds, activations, normalizations, reductions, the loss and the optimizer
/// stay FP32. The fused compiled step (<see cref="Training.FusedTrainingSession{T}"/>) and the eager tape steps open the
/// same scope, so both paths cast the same products and give the same results up to FP32 accumulation order.
/// </summary>
/// <remarks>
/// <para>On a GPU engine the scope is <see cref="DirectGpuTensorEngine.EnterMatMulAutocast(PrecisionMode, AiDotNet.Tensors.Engines.Gpu.MatMulAutocastMode)"/>
/// (FP16 or BF16). On the CPU engine it is <see cref="CpuEngine.EnterCpuMatMulAutocast(PrecisionMode)"/>, which
/// multiplies in BF16 only, as <c>torch.autocast(device_type="cpu")</c> does by default: both operands of each product
/// are rounded to BF16 (round to nearest even), so every partial product is the exact BF16 x BF16 product, summed in
/// FP32; each backward product also rounds its incoming gradient. The CPU engine has no FP16 product kernel, so FP16 on
/// the CPU has no autocast scope (see <see cref="Unavailable"/>): its eager step rounds the working weights to FP16
/// instead, and the fused step declines it rather than multiply in FP32 while reporting FP16.</para>
/// <para>Unlike PyTorch, a product's result is stored in FP32, not FP16/BF16, and so are the pointwise ops and gradients
/// that follow it.</para>
/// </remarks>
internal static class MixedPrecisionAutocast
{
    /// <summary>The precision <paramref name="config"/>'s matrix products multiply in, or null when it has none (FP8).</summary>
    internal static PrecisionMode? MatMulPrecision(MixedPrecisionConfig config) => config.PrecisionType switch
    {
        Enums.MixedPrecisionType.FP16 => PrecisionMode.Float16,
        Enums.MixedPrecisionType.BF16 => PrecisionMode.BFloat16,
        _ => null,
    };

    /// <summary>
    /// Opens the matmul autocast scope of <paramref name="context"/> on the current engine (its precision and, on a GPU,
    /// <see cref="MixedPrecisionConfig.MatMulAutocastMode"/>), or returns null when the engine cannot multiply in that
    /// precision (<see cref="Unavailable"/> says why).
    /// </summary>
    internal static IDisposable? TryEnter(MixedPrecisionContext context)
    {
        if (MatMulPrecision(context.Config) is not { } precision) return null;
        var engine = AiDotNetEngine.Current;
        if (engine is DirectGpuTensorEngine gpu)
            return gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.IGemmAutocastBackend
                ? gpu.EnterMatMulAutocast(precision, context.Config.MatMulAutocastMode)
                : null;
        return precision == PrecisionMode.BFloat16 && HostEngine(engine) is { } cpu
            ? cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16)
            : null;
    }

    /// <summary>
    /// Why <see cref="TryEnter"/> opens no scope for <paramref name="config"/> on the current engine, or null when it does.
    /// </summary>
    internal static string? Unavailable(MixedPrecisionConfig config)
    {
        if (MatMulPrecision(config) is not { } precision)
            return $"mixed precision {config.PrecisionType} has no matmul autocast (FP16 and BF16 do)";
        var engine = AiDotNetEngine.Current;
        if (engine is DirectGpuTensorEngine gpu)
            return gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.IGemmAutocastBackend
                ? null
                : "this GPU backend has no matmul autocast";
        if (HostEngine(engine) is null)
            return $"the {engine.GetType().Name} engine has no matmul autocast";
        return precision == PrecisionMode.BFloat16
            ? null
            : "the CPU engine's matmul autocast multiplies in BF16 only (FP16 products have no CPU kernel)";
    }

    /// <summary>
    /// The configuration <c>ConfigureMixedPrecision()</c> without an argument enables on the current engine: FP16 with
    /// dynamic loss scaling (the library default) where the engine multiplies in FP16, as on a GPU; otherwise BF16
    /// without loss scaling where the engine multiplies in BF16, as on the CPU, where
    /// <c>torch.autocast(device_type="cpu")</c> defaults to BF16 too (BF16 keeps FP32's exponent range, so no gradient
    /// underflows and no loss scale is needed). An engine with neither keeps the library default. A configuration passed
    /// explicitly is always used as given: that is how an expert opts out of this choice.
    /// </summary>
    internal static MixedPrecisionConfig DefaultConfig()
    {
        var fp16 = new MixedPrecisionConfig();
        if (Unavailable(fp16) is null) return fp16;
        var bf16 = MixedPrecisionConfig.ForBF16();
        return Unavailable(bf16) is null ? bf16 : fp16;
    }

    // The host CPU engine behind the current engine, or null when it is not one.
    private static CpuEngine? HostEngine(IEngine engine)
        => engine is not DirectGpuTensorEngine && engine.TryGet<CpuEngine>(out var cpu) && cpu is { SupportsGpu: false }
            ? cpu
            : null;
}

/// <summary>
/// The working-weight snapshots of an eager mixed-precision step that autocasts its products instead of rounding its
/// weights: there is nothing to restore, and restoring the master weights closes the step's autocast scope, so the
/// optimizer update runs outside it, as PyTorch's does.
/// </summary>
internal sealed class AutocastWorkingWeights : List<float[]>, IDisposable
{
    private IDisposable? _scope;

    internal AutocastWorkingWeights(IDisposable scope) => _scope = scope;

    /// <summary>Closes the autocast scope. Idempotent.</summary>
    public void Dispose() => System.Threading.Interlocked.Exchange(ref _scope, null)?.Dispose();
}
