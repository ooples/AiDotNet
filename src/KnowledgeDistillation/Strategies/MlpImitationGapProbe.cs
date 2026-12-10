using AiDotNet.KnowledgeDistillation.Privileged;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// An imitation-gap probe that is a small ReLU multilayer perceptron on the student's features, trained with Adam.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>In ADVISOR the auxiliary policy is a linear head on the student's learned representation. Here the probe reads
/// features given by the caller (by default the student's raw inputs), so it carries its own hidden layers; pass no
/// hidden widths to get the paper's linear head when the features are already a learned representation.</para>
/// <para>The probe is built on first use, from the feature width and the number of teacher classes it is given, and
/// rejects batches of any other widths afterwards.</para>
/// <para><b>For Beginners:</b> A small network that tries to copy the teacher using only the student's view.</para>
/// </remarks>
public class MlpImitationGapProbe<T> : ImitationGapProbeBase<T>
{
    private readonly int[] _hiddenWidths;
    private readonly double _learningRate;
    private readonly Random _random;
    private TapeMultilayerPerceptron<T>? _network;

    /// <summary>
    /// Creates the probe.
    /// </summary>
    /// <param name="hiddenWidths">The hidden widths; null gives one layer of 32, empty a linear head.</param>
    /// <param name="learningRate">The Adam learning rate.</param>
    /// <param name="seed">The initialization seed; null draws a secure random one.</param>
    public MlpImitationGapProbe(int[]? hiddenWidths = null, double learningRate = 1e-3, int? seed = null)
    {
        if (double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "Must be positive and finite.");
        _hiddenWidths = hiddenWidths is null ? new[] { 32 } : (int[])hiddenWidths.Clone();
        foreach (int width in _hiddenWidths)
        {
            if (width <= 0)
                throw new ArgumentOutOfRangeException(nameof(hiddenWidths), width, "Hidden widths must be positive.");
        }

        _learningRate = learningRate;
        _random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
    }

    /// <summary>Gets the probe's hidden widths.</summary>
    public IReadOnlyList<int> HiddenWidths => Array.AsReadOnly(_hiddenWidths);

    /// <summary>Gets the Adam learning rate.</summary>
    public double LearningRate => _learningRate;

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> studentFeatures, int classes)
        => Network(studentFeatures.Shape[1], classes).Forward(studentFeatures);

    /// <inheritdoc />
    protected override T Step(Tensor<T> studentFeatures, int classes, Func<Tensor<T>> loss)
        => Network(studentFeatures.Shape[1], classes).Step(loss);

    private TapeMultilayerPerceptron<T> Network(int features, int classes)
    {
        if (_network is null)
        {
            _network = new TapeMultilayerPerceptron<T>(features, _hiddenWidths, classes, _learningRate, _random);
        }
        else if (_network.InputSize != features || _network.OutputSize != classes)
        {
            throw new ArgumentException(
                $"The probe was built for {_network.InputSize} features and {_network.OutputSize} classes, "
                + $"not {features} and {classes}.");
        }

        return _network;
    }
}
