using AiDotNet.ActivationFunctions;
using AiDotNet.Engines;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides centralized helper methods for applying activation functions with optimal performance.
/// Uses Engine methods (GPU/SIMD) for known activation types, falls back to standard activation otherwise.
/// </summary>
/// <remarks>
/// This class consolidates activation type-checking logic in one place, following DRY (Don't Repeat Yourself)
/// and SOLID principles. All layers should use these methods instead of duplicating if-else chains.
/// </remarks>
public static class ActivationHelper
{
    /// <summary>
    /// The exact GELU, <c>x · Φ(x) = ½ x erfc(−x / √2)</c>, as PyTorch's <c>F.gelu</c> computes it by default.
    /// </summary>
    /// <remarks><see cref="IEngine.GELU{T}"/> is the tanh approximation, which differs by up to about 1e-3; models
    /// matched to a PyTorch reference use this form.</remarks>
    internal static Tensor<T> ExactGelu<T>(Tensor<T> x, IEngine engine)
    {
        if (ExactGELUActivation<T>.TryActivateCpu(x, engine, out var fast))
            return fast;

        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorMultiplyScalar(
            engine.TensorMultiply(x, engine.TensorErfc(engine.TensorMultiplyScalar(x, ops.FromDouble(-1 / Math.Sqrt(2))))),
            ops.FromDouble(0.5));
    }

    /// <summary>
    /// Applies a vector activation function to a tensor using Engine methods when possible.
    /// </summary>
    /// <typeparam name="T">The numeric type (float, double, etc.).</typeparam>
    /// <param name="activation">The vector activation function to apply.</param>
    /// <param name="input">The input tensor to activate.</param>
    /// <param name="engine">The engine to use for optimized operations.</param>
    /// <returns>The activated tensor, or input unchanged if activation is null.</returns>
    public static Tensor<T> ApplyActivation<T>(IVectorActivationFunction<T>? activation, Tensor<T> input, IEngine engine)
    {
        if (activation == null)
            return input;

        // Use Engine methods for optimized activations (CPU SIMD / GPU kernels)
        if (activation is TanhActivation<T>)
            return engine.Tanh(input);
        else if (activation is SigmoidActivation<T>)
            return engine.Sigmoid(input);
        else if (activation is ReLUActivation<T>)
            return engine.ReLU(input);
        else if (activation is GELUActivation<T>)
            return engine.GELU(input);
        else if (activation is MishActivation<T>)
            return engine.Mish(input);
        else if (activation is SwishActivation<T> || activation is SiLUActivation<T>)
            return engine.Swish(input);
        else if (activation is ELUActivation<T>)
            return engine.ELU(input);
        else
            // Fall back to activation function for custom types
            return activation.Activate(input);
    }

    /// <summary>
    /// Applies a scalar (element-wise) activation function to a tensor, routing known
    /// activations through tape-connected Engine kernels and falling back to the
    /// activation's own <see cref="IActivationFunction{T}.Activate(Tensor{T})"/> for
    /// custom types. This is the single dispatch point for element-wise activations so
    /// individual layers don't each re-implement the engine mapping.
    /// </summary>
    public static Tensor<T> ApplyActivation<T>(IActivationFunction<T>? activation, Tensor<T> input, IEngine engine)
    {
        if (activation == null)
            return input;

        // Identity is a no-op: return the input tensor unchanged. This both avoids an
        // allocation/element-wise copy AND preserves GPU residency — the fall-through
        // activation.Activate(input) rebuilds the tensor on the host, which silently
        // de-residents a buffer and breaks CUDA-graph capture for layers (e.g. diffusion
        // Conv with IdentityActivation) whose inference fast path runs ApplyActivation.
        if (activation is IdentityActivation<T>)
            return input;

        // Use Engine methods for optimized activations (CPU SIMD / GPU kernels);
        // these are tape-connected so gradients flow through the activation.
        if (activation is TanhActivation<T>)
            return engine.Tanh(input);
        else if (activation is SigmoidActivation<T>)
            return engine.Sigmoid(input);
        else if (activation is ReLUActivation<T>)
            return engine.ReLU(input);
        else if (activation is GELUActivation<T>)
            return engine.GELU(input);
        else if (activation is MishActivation<T>)
            return engine.Mish(input);
        else if (activation is SwishActivation<T> || activation is SiLUActivation<T>)
            return engine.Swish(input);
        else if (activation is ELUActivation<T>)
            return engine.ELU(input);
        else
            // Fall back to the activation's own tensor application for custom types.
            return activation.Activate(input);
    }

    /// <summary>
    /// Applies a vector activation function to a vector using Engine methods when possible.
    /// </summary>
    /// <typeparam name="T">The numeric type (float, double, etc.).</typeparam>
    /// <param name="activation">The vector activation function to apply.</param>
    /// <param name="input">The input vector to activate.</param>
    /// <param name="engine">The engine to use for optimized operations.</param>
    /// <returns>The activated vector, or input unchanged if activation is null.</returns>
    public static Vector<T> ApplyActivation<T>(IVectorActivationFunction<T>? activation, Vector<T> input, IEngine engine)
    {
        if (activation == null)
            return input;

        // Use Engine methods for optimized activations (CPU SIMD / GPU kernels)
        if (activation is TanhActivation<T>)
            return engine.Tanh(input);
        else if (activation is SigmoidActivation<T>)
            return engine.Sigmoid(input);
        else if (activation is ReLUActivation<T>)
            return engine.ReLU(input);
        else if (activation is GELUActivation<T>)
            return engine.GELU(input);
        else if (activation is MishActivation<T>)
            return engine.Mish(input);
        else if (activation is SwishActivation<T> || activation is SiLUActivation<T>)
            return engine.Swish(input);
        else if (activation is ELUActivation<T>)
            return engine.ELU(input);
        else
            // Fall back to activation function for custom types
            return activation.Activate(input);
    }
}
