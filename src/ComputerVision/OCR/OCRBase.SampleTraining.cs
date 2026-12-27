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

    private T RunSamples(IReadOnlyList<(Tensor<T> Image, string Text)> samples, bool update)
        => RunPictureSamples(samples.Select(sample => (PictureSampleObjective<T>.SinglePicture(sample.Image, Name),
                sample.Text ?? throw new ArgumentException("A picture of text needs its transcription.", nameof(samples)))).ToList(),
            update, TrainRecognition);
}
