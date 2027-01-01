using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Provides additional, optional parameter blocks for serialization that are not part of <see cref="ILayer{T}.ParameterCount"/>.
/// </summary>
/// <typeparam name="T">Numeric type for the layer.</typeparam>
/// <remarks>
/// This exists to support layers where <see cref="ILayer{T}.ParameterCount"/> intentionally reflects trainable parameters
/// (e.g., frozen base weights in LoRA adapters) but full model serialization/cloning must still preserve non-trainable state.
/// </remarks>
internal interface ILayerSerializationExtras<T>
{
    int ExtraParameterCount { get; }

    Vector<T> GetExtraParameters();

    void SetExtraParameters(Vector<T> extraParameters);
}

/// <summary>
/// The extra state of the replaceable layers inside a composite layer, laid end to end. A network asks only its
/// top-level layers for extras, so a block whose projections carry adapters hands over the adapters' frozen weights.
/// </summary>
internal static class NestedSerializationExtras
{
    internal static int Count<T>(IEnumerable<ILayer<T>?> children)
        => children.OfType<ILayerSerializationExtras<T>>().Sum(child => child.ExtraParameterCount);

    /// <summary>Whether the values of <paramref name="inner"/> are part of this extra state.</summary>
    internal static bool Include<T>(IEnumerable<ILayer<T>?> children, object inner)
        => children.OfType<AiDotNet.Serialization.INestedLayerState>().Any(child => child.ExtrasInclude(inner));

    internal static Vector<T> Get<T>(IEnumerable<ILayer<T>?> children)
    {
        var parts = children.OfType<ILayerSerializationExtras<T>>().Select(child => child.GetExtraParameters()).ToList();
        var all = new Vector<T>(parts.Sum(part => part.Length));
        int offset = 0;
        foreach (var part in parts)
        {
            part.AsSpan().CopyTo(all.AsWritableSpan().Slice(offset, part.Length));
            offset += part.Length;
        }

        return all;
    }

    internal static void Set<T>(IEnumerable<ILayer<T>?> children, Vector<T> extraParameters)
    {
        var parts = children.OfType<ILayerSerializationExtras<T>>().ToList();
        int expected = parts.Sum(child => child.ExtraParameterCount);
        if (extraParameters.Length != expected)
            throw new InvalidOperationException($"Expected {expected} extra parameters for the layers in this block, but got {extraParameters.Length}.");

        int offset = 0;
        foreach (var child in parts)
        {
            int count = child.ExtraParameterCount;
            if (count > 0) child.SetExtraParameters(extraParameters.GetSubVector(offset, count));
            offset += count;
        }
    }
}

