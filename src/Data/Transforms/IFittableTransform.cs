namespace AiDotNet.Data.Transforms;

/// <summary>
/// A transform that learns something from data before it can be applied, such as the mean of each feature.
/// </summary>
/// <typeparam name="TInput">The input type.</typeparam>
/// <typeparam name="TOutput">The output type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Learn from the training rows only. A transform that has also seen the test rows makes a
/// model look better than it is. <c>AiModelBuilder</c> and <c>TransformedDataLoader.Split</c> take care of that when they
/// are given a transform that has not been fitted yet.</para>
/// </remarks>
public interface IFittableTransform<in TInput, out TOutput> : ITransform<TInput, TOutput>
{
    /// <summary>Whether the transform can be applied. A transform created with finished statistics is fitted.</summary>
    bool IsFitted { get; }

    /// <summary>Learns from samples and returns the fitted transform; this one is left as it is.</summary>
    /// <param name="samples">The training samples.</param>
    /// <returns>A transform that can be applied.</returns>
    ITransform<TInput, TOutput> Fit(IReadOnlyList<TInput> samples);
}
