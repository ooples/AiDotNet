using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Models.Parameters;

/// <summary>
/// A parameter source that leaves some of its persistent tensors out of its parameter vector, such as the running
/// statistics of batch norms whose scale and shift it exposes alone.
/// </summary>
/// <remarks>
/// A saved or copied model answers with these tensors, so the model that owns the source saves them beside the vector.
/// A source whose vector already carries its buffers, as every <c>LayerBase</c>'s does, does not implement this.
/// </remarks>
/// <typeparam name="T">The numeric type of the tensors.</typeparam>
internal interface INonParameterBufferSource<T>
{
    /// <summary>The live tensors, in a fixed order.</summary>
    IEnumerable<Tensor<T>> NonParameterBuffers();
}
