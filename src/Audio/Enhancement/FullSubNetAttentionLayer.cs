using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// FullSubNet+'s multi-scale time-sensitive channel attention (Chen et al. 2022, Sec. 2.1) over <c>[B, F, T]</c>: a weight for
/// every frequency from what convolutions of several lengths find in it.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The layer decides which pitches carry speech and turns the others down.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FullSubNetAttentionLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _frequencies;
    private readonly int[] _kernelSizes;

    // A kernel and a bias per scale.
    private readonly FullSubNetDepthwiseLayer<T>[] _scales;
    // One value from the scales, then the squeeze and the excitation.
    private readonly DenseLayer<T>[] _linears;

    /// <summary>Initializes the attention.</summary>
    /// <param name="frequencies">Frequencies of the spectrogram.</param>
    /// <param name="kernelSizes">Frames that the convolution of every scale reads.</param>
    public FullSubNetAttentionLayer([LayerState] int frequencies, [LayerState] int[] kernelSizes)
        : base(new[] { frequencies, -1 }, new[] { frequencies, -1 })
    {
        if (frequencies < 2) throw new ArgumentOutOfRangeException(nameof(frequencies));
        if (kernelSizes is null || kernelSizes.Length == 0 || kernelSizes.Any(k => k <= 0))
            throw new ArgumentException("The attention needs at least one positive kernel size.", nameof(kernelSizes));
        _frequencies = frequencies;
        _kernelSizes = (int[])kernelSizes.Clone();
        _scales = _kernelSizes.Select(k => new FullSubNetDepthwiseLayer<T>(frequencies, k, 1)).ToArray();
        _linears = new[] { 1, frequencies / 2, frequencies }
            .Select(outputs => new DenseLayer<T>(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
    }

    internal IReadOnlyList<FullSubNetDepthwiseLayer<T>> Scales => _scales;
    internal IReadOnlyList<DenseLayer<T>> Linears => _linears;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => FullSubNetBlockLayer<T>.SameAxes(inputRank);

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _frequencies || input.Shape[2] == 0)
            throw new ArgumentException($"Expected [batch, {_frequencies}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[2];

        // Silence fills a recording that is shorter than a kernel.
        var features = Engine.TensorConcatenate(_scales.Select((scale, i) =>
        {
            int missing = _kernelSizes[i] - frames;
            var x = missing > 0 ? Engine.TensorConstantPad(input, new[] { 0, missing }, NumOps.Zero) : input;
            return Engine.ReLU(Engine.ReduceMean(scale.Forward(x), new[] { 2 }, keepDims: true));
        }).ToArray(), 2);
        var squeezed = Engine.Reshape(_linears[0].Forward(features), new[] { batch, _frequencies });
        var gain = Engine.Sigmoid(_linears[2].Forward(Engine.ReLU(_linears[1].Forward(squeezed))));
        return Engine.TensorMultiply(input, Engine.TensorBroadcastTo(Engine.Reshape(gain, new[] { batch, _frequencies, 1 }), input.Shape.ToArray()));
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in _scales) layer.SetTrainingMode(isTraining);
        foreach (var layer in _linears) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in _scales) layer.ResetState();
        foreach (var layer in _linears) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Frequencies"] = _frequencies.ToString(culture);
        metadata["KernelSizes"] = string.Join(",", _kernelSizes.Select(k => k.ToString(culture)));
        return metadata;
    }
}
