namespace AiDotNet.Interfaces;

/// <summary>
/// Implemented by models that follow a marked region through a video.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// One call takes the whole video and leaves no state behind. To feed frames one at a time, correct a mask on the way or read
/// confidences, use <see cref="IVideoSegmentation{T}"/>, which keeps track of its objects between calls.
/// </para>
/// <para><b>For Beginners:</b> Mark an object in one frame, for example a dog, and the model marks the same dog in the other
/// frames.</para>
/// </remarks>
public interface IVideoMaskPropagation<T>
{
    /// <summary>Follows one or more marked regions through a video.</summary>
    /// <param name="frames">The video, <c>[frames, channels, height, width]</c>, with values as the model was trained on.</param>
    /// <param name="mask">
    /// The region in one frame, <c>[height, width]</c>, or several, <c>[objects, height, width]</c>. Values above 0.5 belong to
    /// the region.
    /// </param>
    /// <param name="maskFrame">
    /// The frame <paramref name="mask"/> belongs to, counted from 0. Models of the SAM 2 family follow the region from there in
    /// both directions; the others accept only the first frame.
    /// </param>
    /// <returns>
    /// Zeros and ones, <c>[frames, height, width]</c> or <c>[frames, objects, height, width]</c>. The frame the mask belongs to
    /// keeps that mask.
    /// </returns>
    /// <exception cref="NotSupportedException">The model only follows a region from the first frame.</exception>
    Tensor<T> PropagateMask(Tensor<T> frames, Tensor<T> mask, int maskFrame = 0);
}
