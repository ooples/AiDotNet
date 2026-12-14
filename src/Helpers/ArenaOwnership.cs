using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// Gives long-lived model state storage of its own, outside any <c>TensorArena</c>.
/// </summary>
/// <remarks>
/// <para>
/// An engine op run while a caller's <c>TensorArena</c> is active rents its result from that arena, which hands the
/// same array to a later rent after <c>Reset</c> or <c>Dispose</c>. Fitted state, constants and bases assigned such a
/// result are silently overwritten by whatever runs next. Building them under <c>TensorArena.Suspend()</c> keeps most
/// ops off the arena, but an op that draws its result from the engine's tensor cache can still be handed a buffer
/// the arena has issued; copying the final value into a fresh array is the guarantee.
/// </para>
/// <para><b>For Beginners:</b> use this on a value the model keeps after the call that computed it returns.</para>
/// </remarks>
internal static class ArenaOwnership
{
    /// <summary>A copy of <paramref name="tensor"/> backed by a plain array that no arena or cache owns.</summary>
    internal static Tensor<T> Owned<T>(Tensor<T> tensor)
    {
        var shape = new int[tensor.Rank];
        for (int i = 0; i < shape.Length; i++)
            shape[i] = tensor.Shape[i];
        // ToArray materializes any lazy or device result into a fresh array, never arena-routed.
        return new Tensor<T>(tensor.ToArray(), shape);
    }

    /// <summary><see cref="Owned{T}(Tensor{T})"/>, passing null through.</summary>
    internal static Tensor<T>? OwnedOrNull<T>(Tensor<T>? tensor) => tensor is null ? null : Owned(tensor);
}
