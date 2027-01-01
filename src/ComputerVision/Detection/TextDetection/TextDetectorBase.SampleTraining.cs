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
        => RunPictureSamples(samples.Select(sample => AtInputSize(sample.Image, sample.Texts)).ToList(),
            update, (images, texts) => TrainTextDetections(images, new TextDetectionTrainingBatch(texts)));

    // The picture at the network's input size, where Preprocess would bring it, with its polygons in those pixels: pictures of
    // different sizes then fit in one batch.
    private (Tensor<T> Image, IReadOnlyList<TextPolygonTarget> Target) AtInputSize(Tensor<T> image, IReadOnlyList<TextPolygonTarget> texts)
    {
        if (texts is null || texts.Any(text => text is null))
            throw new ArgumentException("A picture needs a list of texts without null entries; without text the list is empty.", nameof(texts));
        var picture = PictureSampleObjective<T>.SinglePicture(image, Name);
        var (height, width) = GetValidatedInputSize();
        int sourceHeight = picture.Shape[2], sourceWidth = picture.Shape[3];
        if (sourceHeight == height && sourceWidth == width) return (picture, texts);

        double scaleX = (double)width / sourceWidth, scaleY = (double)height / sourceHeight;
        return (CvTensorOps<T>.ResizeBilinearAsymmetric(picture, height, width),
            texts.Select(text => new TextPolygonTarget(TextTargetGeometry.Scale(text.Points, scaleX, scaleY), text.Transcription)).ToList());
    }
}
