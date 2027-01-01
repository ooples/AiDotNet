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
    {
        var lines = samples.Select(sample =>
        {
            if (sample.Text is null) throw new ArgumentException("A picture of text needs its transcription.", nameof(samples));
            var picture = PictureSampleObjective<T>.SinglePicture(sample.Image, Name);
            int width = RecognitionWidth(picture.Shape[2], picture.Shape[3]);
            return (Image: ResizeBilinear(picture, Options.RecognitionHeight, width), sample.Text);
        }).ToList();

        // Lines keep their aspect ratio, so their widths differ. The shorter ones repeat their last column up to the widest line
        // of the batch, as the reference pipeline batches them (clovaai deep-text-recognition-benchmark, NormalizePAD); PreprocessCrop
        // pads a narrow line the same way.
        int widest = lines.Max(line => line.Image.Shape[3]);
        return RunPictureSamples(lines.Select(line =>
            (line.Image.Shape[3] == widest ? line.Image : PadWidthReplicate(line.Image, widest), line.Text)).ToList(), update, TrainRecognition);
    }
}
