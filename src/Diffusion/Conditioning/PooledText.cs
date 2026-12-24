using System.Runtime.CompilerServices;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// The pooled text that belongs to a sequence of text states. A noise predictor gets one conditioning tensor, the sequence;
/// networks that also read a pooled text find it here.
/// </summary>
/// <remarks>The link is to the tensor object: a copy, reshape or concatenation of the sequence has no pooled text.</remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class PooledText<T>
{
    private static readonly ConditionalWeakTable<Tensor<T>, Tensor<T>> Pooled = new();

    /// <summary>Records <paramref name="pooled"/>, <c>[batch, width]</c>, as the pooled text of <paramref name="sequence"/>.</summary>
    public static void Attach(Tensor<T> sequence, Tensor<T> pooled)
    {
        Pooled.Remove(sequence);
        Pooled.Add(sequence, pooled);
    }

    /// <summary>The pooled text of <paramref name="sequence"/>, or null when it has none.</summary>
    public static Tensor<T>? For(Tensor<T> sequence) => Pooled.TryGetValue(sequence, out var pooled) ? pooled : null;
}
