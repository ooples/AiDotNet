using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.Interfaces;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <content>
/// Training through <c>AiModelBuilder.Build(samples)</c>. A sample is a picture as <see cref="Segment"/> takes it,
/// <c>[3, height, width]</c> with values from 0 to 255, and the objects in it: boxes normalized against that picture and
/// masks of its size. A picture without objects has an empty list.
/// </content>
public partial class MaskRCNN<T> :
    ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>,
    ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>
{
    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>.MinimumBatchSize => 1;

    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>.BatchSize => 1;

    T ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>.Train(
        (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects) sample) => RunSamples(new[] { sample }, update: true);

    T ISampleObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>.EvaluateTrainingObjective(
        (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects) sample) => RunSamples(new[] { sample }, update: false);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>.TrainBatch(
        IReadOnlyList<(Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)> samples) => RunSamples(samples, update: true);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)>.EvaluateBatch(
        IReadOnlyList<(Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)> samples) => RunSamples(samples, update: false);

    private T RunSamples(IReadOnlyList<(Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Objects)> samples, bool update)
        => RunPictureSamples(samples.Select(sample => Prepare(sample.Image, sample.Objects)).ToList(), update, TrainInstanceBatch);

    // The network input Segment would make of the picture, with the objects' boxes and masks mapped onto it.
    private (Tensor<T> Image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> Target) Prepare(
        Tensor<T> image, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> objects)
    {
        if (objects is null || objects.Any(target => target is null))
            throw new ArgumentException("A picture needs a list of objects without null entries; without objects the list is empty.", nameof(objects));
        var picture = PictureSampleObjective<T>.SinglePicture(image, Name);
        int height = picture.Shape[2], width = picture.Shape[3];
        var (input, transform) = Prepare(picture);
        var boxes = DetectionImageTransform.PadTargets(transform, objects.Select(target => target.Box).ToList());
        return (input, objects.Select((target, i) => new InstanceSegmentationTrainingTarget<T>(boxes[i], InputMask(target.Mask))).ToList());

        // torchvision's resize_masks: nearest-neighbour, then zeros where the picture is padded.
        Tensor<T> InputMask(Tensor<T> mask)
        {
            if (mask.Shape[0] != height || mask.Shape[1] != width)
                throw new ArgumentException($"Each mask must be [{height}, {width}], its picture's size.", nameof(objects));
            var resized = CvTensorOps<T>.ResizeNearest(Engine.Reshape(mask, new[] { 1, 1, height, width }),
                transform.ResizedHeight, transform.ResizedWidth);
            return Engine.Reshape(transform.Pad(resized, 0.0), new[] { input.Shape[2], input.Shape[3] });
        }
    }
}
