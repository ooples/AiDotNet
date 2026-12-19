using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Interfaces;

/// <summary>
/// A parameter source that is not a full model but can still stream its parameters as chunks, so a model that
/// registers it can read and restore it without building one flat <see cref="Vector{T}"/>.
/// </summary>
/// <remarks>
/// <see cref="IParameterSource{T}.GetParameters"/> is bounded by <see cref="int.MaxValue"/> elements; a component
/// whose <see cref="IParameterSource{T}.ParameterCount"/> (a <see cref="long"/>) exceeds that, such as a ControlNet
/// copying a foundation-scale transformer's blocks, can only travel through this streaming path.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal interface IStreamingParameterSource<T> : IParameterSource<T>
{
    /// <summary>The parameters as chunks, in the order of <see cref="IParameterSource{T}.GetParameters"/>.</summary>
    IEnumerable<Tensor<T>> GetParameterChunks();

    /// <summary>Restores the parameters from chunks laid out as <see cref="GetParameterChunks"/> yields them.</summary>
    void SetParameterChunks(IEnumerable<Tensor<T>> chunks);
}
