using AiDotNet.Attributes;

namespace AiDotNet.Document.Options;

/// <summary>
/// Options of <see cref="PixelToSequence.Nougat{T}"/>. The defaults are the published base model and the authors' training settings.
/// </summary>
[PaperDefault(nameof(ImageHeight), 896, Source = "Blecher et al. 2023, Sec. 3.1: pages of 896 x 672 pixels")]
[PaperDefault(nameof(ImageWidth), 672, Source = "Blecher et al. 2023, Sec. 3.1: pages of 896 x 672 pixels")]
[PaperDefault(nameof(NumDecoderLayers), 10, Source = "Blecher et al. 2023, Sec. 3.1: 10 decoder layers")]
[PaperDefault(nameof(MaxSequenceLength), 4096, Source = "Blecher et al. 2023, Sec. 3.1: a maximum sequence length of 4096")]
public class NougatOptions : DonutFamilyOptions
{
    /// <summary>Sets the published base model's sizes.</summary>
    public NougatOptions()
    {
        ImageHeight = 896;
        ImageWidth = 672;
        WindowSize = 7;
        NumDecoderLayers = 10;
        MaxSequenceLength = 4096;
        VocabSize = 50000;
        LearningRate = 5e-5;
        MaxGradNorm = 0.5;
    }

    /// <summary>Cuts the empty margins off a page before it is scaled (default true).</summary>
    public bool CropMargins { get; set; } = true;

    /// <summary>Stops when the model starts to repeat itself, and drops the repeated part (default true).</summary>
    /// <remarks>The scores of written word pieces hardly vary once a text repeats; the authors stop at that sign (Sec. 5.4 of the
    /// paper).</remarks>
    public bool StopOnRepetition { get; set; } = true;

    /// <summary>Writes equation numbers, bold formulas and links the way Markdown readers understand them (default true).</summary>
    public bool FixMarkdown { get; set; } = true;

    /// <summary>Learning rate at which the default optimizer stops lowering it (default 7.5e-6).</summary>
    [PaperDefault(7.5e-6, Source = "Blecher et al. 2023, Sec. 3.1: until the rate reaches 7.5e-6")]
    public double FinalLearningRate { get; set; } = 7.5e-6;

    /// <summary>Factor that lowers the learning rate every <see cref="LearningRateDecaySteps"/> steps (default 0.9996).</summary>
    [PaperDefault(0.9996, Source = "Blecher et al. 2023, Sec. 3.1: a factor of 0.9996 every 15 updates")]
    public double LearningRateDecay { get; set; } = 0.9996;

    /// <summary>Steps between two reductions of the learning rate (default 15).</summary>
    [PaperDefault(15, Source = "Blecher et al. 2023, Sec. 3.1: a factor of 0.9996 every 15 updates")]
    public int LearningRateDecaySteps { get; set; } = 15;

    /// <summary>Fraction of a weight, times the learning rate, that the default optimizer takes off at each step (default 0.01).</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        Require(LearningRateDecaySteps, nameof(LearningRateDecaySteps));
        Require(LearningRateDecay, nameof(LearningRateDecay));
        RequireNonNegative(FinalLearningRate, nameof(FinalLearningRate));
        RequireDecayCoefficient(WeightDecay, nameof(WeightDecay));
        if (LearningRateDecay > 1) throw new ArgumentException($"LearningRateDecay is {LearningRateDecay}; it must not be above 1.", OptionsParameterName);
        if (FinalLearningRate > LearningRate)
            throw new ArgumentException($"FinalLearningRate is {FinalLearningRate}, above the LearningRate of {LearningRate}.", OptionsParameterName);
    }
}
