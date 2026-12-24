using AiDotNet.Kernels;

namespace AiDotNet.Interfaces;

/// <summary>
/// A kernel whose parameters, such as a length scale, can be learned from data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A kernel has settings that decide what counts as similar. A model that knows how the similarity changes
/// with each setting can find the settings that fit the data best, so that you don't have to guess them. Implement this interface
/// for a kernel of your own to have its settings learned too; with only <see cref="IKernelFunction{T}"/> they stay as you give
/// them.
/// </para>
/// </remarks>
public interface ITrainableKernel<T> : IKernelFunction<T>
{
    /// <summary>
    /// The parameters with their present values, always in the same order.
    /// </summary>
    IReadOnlyList<KernelParameter> Parameters { get; }

    /// <summary>
    /// The same kernel with other parameter values. This kernel doesn't change.
    /// </summary>
    /// <param name="values">A value for each entry of <see cref="Parameters"/>.</param>
    /// <returns>The new kernel.</returns>
    ITrainableKernel<T> WithParameters(IReadOnlyList<double> values);

    /// <summary>
    /// Adds <paramref name="weight"/> times the derivative of the kernel value with respect to each parameter.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <param name="weight">The factor of the derivatives.</param>
    /// <param name="gradients">An entry for each of <see cref="Parameters"/>, to which the results are added.</param>
    void AddGradients(Vector<T> x1, Vector<T> x2, T weight, double[] gradients);
}
