using AiDotNet.Interfaces;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection;

/// <content>
/// Training through <c>AiModelBuilder.Build(samples)</c>. A sample is a picture as <see cref="Detect(Tensor{T})"/> takes it,
/// <c>[channels, height, width]</c> with values from 0 to 255, and the objects in it, normalized against that picture; a
/// picture without objects has an empty list.
/// </content>
public abstract partial class ObjectDetectorBase<T> :
    ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>,
    ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>
{
    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>.MinimumBatchSize => 1;

    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>.BatchSize => SampleBatchSize;

    T ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>.Train(
        (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects) sample) => RunSamples(new[] { sample }, update: true);

    T ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>.EvaluateTrainingObjective(
        (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects) sample) => RunSamples(new[] { sample }, update: false);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>.TrainBatch(
        IReadOnlyList<(Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)> samples) => RunSamples(samples, update: true);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)>.EvaluateBatch(
        IReadOnlyList<(Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)> samples) => RunSamples(samples, update: false);

    private T RunSamples(IReadOnlyList<(Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Objects)> samples, bool update)
    {
        if (this is not IDetectionTrainingModel<T> trainable)
            throw new NotSupportedException($"{Name} has no detection training objective.");
        return RunPictureSamples(samples.Select(sample => Prepare(sample.Image, sample.Objects)).ToList(), update,
            (images, objects) => trainable.TrainDetections(images, new DetectionTrainingBatch<T>(objects)));
    }

    // The network input Detect would make of the picture, and the objects normalized against that input.
    private (Tensor<T> Image, IReadOnlyList<DetectionTrainingTarget<T>> Target) Prepare(
        Tensor<T> image, IReadOnlyList<DetectionTrainingTarget<T>> objects)
    {
        if (objects is null)
            throw new ArgumentException("A picture without objects needs an empty list of objects, not null.", nameof(objects));
        var picture = PictureSampleObjective<T>.SinglePicture(image, Name);
        var input = Preprocess(picture);
        if (!MapsBoxesThroughTransform) return (input, objects);

        var transform = TransformFor(picture.Shape[2], picture.Shape[3]);
        return (input, DetectionImageTransform.PadTargets(transform, objects));
    }
}
