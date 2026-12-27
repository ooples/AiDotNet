using AiDotNet.Interfaces;

namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <content>
/// Training through <c>AiModelBuilder.Build(samples)</c>. A sample is a picture <c>[channels, height, width]</c> with values
/// from 0 to 255 and the texts in it, as polygons in that picture's pixels; a picture without text has an empty list.
/// </content>
public abstract partial class TextDetectorBase<T> :
    ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>,
    ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>
{
    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>.MinimumBatchSize => 1;

    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>.BatchSize => SampleBatchSize;

    T ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>.Train(
        (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts) sample) => RunSamples(new[] { sample }, update: true);

    T ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>.EvaluateTrainingObjective(
        (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts) sample) => RunSamples(new[] { sample }, update: false);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>.TrainBatch(
        IReadOnlyList<(Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)> samples) => RunSamples(samples, update: true);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)>.EvaluateBatch(
        IReadOnlyList<(Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)> samples) => RunSamples(samples, update: false);

    private T RunSamples(IReadOnlyList<(Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Texts)> samples, bool update)
        => RunPictureSamples(samples.Select(sample => (PictureSampleObjective<T>.SinglePicture(sample.Image, Name),
                sample.Texts ?? throw new ArgumentException("A picture without text needs an empty list of texts, not null.", nameof(samples)))).ToList(),
            update, (images, texts) => TrainTextDetections(images, new TextDetectionTrainingBatch(texts)));
}
