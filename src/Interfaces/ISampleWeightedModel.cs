namespace AiDotNet.Interfaces;

/// <summary>A model whose training can weigh each row.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <typeparam name="TInput">The input type.</typeparam>
/// <typeparam name="TOutput">The target type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A row with weight 2 counts as much as two identical rows; a row with weight 0 is
/// ignored. Use weights when some examples are more reliable or more important than others.</para>
/// </remarks>
public interface ISampleWeightedModel<T, TInput, TOutput>
{
    /// <summary>Gets whether this model can use sample weights.</summary>
    bool SupportsSampleWeights { get; }

    /// <summary>Trains the model with one weight per row.</summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets.</param>
    /// <param name="sampleWeights">One finite weight per row, not all of them zero.</param>
    /// <exception cref="NotSupportedException"><see cref="SupportsSampleWeights"/> is false.</exception>
    /// <exception cref="ArgumentException">
    /// The number of weights is wrong, or a weight is NaN, infinite, or negative in a model that rejects negative weights.
    /// </exception>
    void Train(TInput x, TOutput y, Vector<T> sampleWeights);
}
