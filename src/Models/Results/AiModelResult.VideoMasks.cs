using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Models.Results;

/// <summary>
/// Partial class that follows marked regions through a video on <see cref="AiModelResult{T, TInput, TOutput}"/>.
/// </summary>
public partial class AiModelResult<T, TInput, TOutput>
{
    /// <summary>
    /// Follows one or more marked regions through a video.
    /// </summary>
    /// <param name="frames">The video, <c>[frames, channels, height, width]</c>. It is prepared like the input of
    /// <see cref="Predict(TInput)"/>.</param>
    /// <param name="mask">The region in one frame, <c>[height, width]</c>, or several, <c>[objects, height, width]</c>. Values
    /// above 0.5 belong to the region.</param>
    /// <param name="maskFrame">The frame the mask belongs to, counted from 0. SAM2, SAM21, MedSAM2 and EfficientTAM follow the
    /// region from there in both directions; the other models accept only the first frame.</param>
    /// <returns>Zeros and ones, <c>[frames, height, width]</c> or <c>[frames, objects, height, width]</c>. The frame the mask
    /// belongs to keeps that mask.</returns>
    /// <exception cref="NotSupportedException">The model cannot follow a region, or not from that frame.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Mark an object in one frame of a video, and the model marks the same object in all the
    /// others.</para>
    /// </remarks>
    public Tensor<T> PropagateMask(Tensor<T> frames, Tensor<T> mask, int maskFrame = 0)
    {
        if (frames is null) throw new ArgumentNullException(nameof(frames));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (Model is null) throw new InvalidOperationException("Model is not initialized.");
        if (Model is not IVideoMaskPropagation<T> follower)
            throw new NotSupportedException($"{Model.GetType().Name} cannot follow a marked region through a video. Use a model that implements IVideoMaskPropagation, such as SAM2, DEVA or UniVSTModel.");
        var prepared = PreprocessingInfo?.IsFitted == true && (object)frames is TInput input
            && (object?)PreprocessingInfo.TransformFeatures(input) is Tensor<T> transformed ? transformed : frames;
        return follower.PropagateMask(prepared, mask, maskFrame);
    }
}
