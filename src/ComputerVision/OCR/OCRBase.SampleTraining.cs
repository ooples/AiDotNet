using AiDotNet.Interfaces;

namespace AiDotNet.ComputerVision.OCR;

/// <content>
/// Training through <c>AiModelBuilder.Build(samples)</c>. A sample is a picture of one line of text,
/// <c>[channels, height, width]</c> with values from 0 to 255, and what it says.
/// </content>
public abstract partial class OCRBase<T> :
    ISampleObjectiveModel<T, (Tensor<T> Image, string Text)>,
    ISampleBatchObjectiveModel<T, (Tensor<T> Image, string Text)>
{
    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, string Text)>.MinimumBatchSize => 1;

    int ISampleBatchObjectiveModel<T, (Tensor<T> Image, string Text)>.BatchSize => SampleBatchSize;

    T ISampleObjectiveModel<T, (Tensor<T> Image, string Text)>.Train(
        (Tensor<T> Image, string Text) sample) => RunSamples(new[] { sample }, update: true);

    T ISampleObjectiveModel<T, (Tensor<T> Image, string Text)>.EvaluateTrainingObjective(
        (Tensor<T> Image, string Text) sample) => RunSamples(new[] { sample }, update: false);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, string Text)>.TrainBatch(
        IReadOnlyList<(Tensor<T> Image, string Text)> samples) => RunSamples(samples, update: true);

    T ISampleBatchObjectiveModel<T, (Tensor<T> Image, string Text)>.EvaluateBatch(
        IReadOnlyList<(Tensor<T> Image, string Text)> samples) => RunSamples(samples, update: false);

    // Lines keep their aspect ratio, so at the network's height each has a width of its own. They are padded to the widest
    // one, as PreprocessCrop pads a narrow line, so that a batch is one step and not one for every width.
    private T RunSamples(IReadOnlyList<(Tensor<T> Image, string Text)> samples, bool update)
    {
        var lines = samples.Select(sample => (Image: ResizeCrop(PictureSampleObjective<T>.SinglePicture(sample.Image, Name)),
            Target: sample.Text ?? throw new ArgumentException("A picture of text needs its transcription.", nameof(samples)))).ToList();
        int width = lines.Count == 0 ? 0 : lines.Max(line => line.Image.Shape[3]);
        return RunPictureSamples(lines.Select(line => (line.Image.Shape[3] == width ? line.Image : PadWidthReplicate(line.Image, width), line.Target)).ToList(),
            update, TrainRecognition);
    }
}
