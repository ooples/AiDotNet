namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// A batch of point clouds with a caption each, for training that sets every cloud against the other captions of its batch.
/// </summary>
/// <remarks><b>For Beginners:</b> The model learns which caption belongs to which cloud, so a batch needs at least two pairs, and
/// larger batches teach more.</remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="PointClouds">The clouds, each <c>[points, 6]</c>: position and color.</param>
/// <param name="Captions">The caption of each cloud.</param>
public sealed record PointTextBatch<T>(IReadOnlyList<Tensor<T>> PointClouds, IReadOnlyList<string> Captions);
