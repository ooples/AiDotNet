using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.VoiceActivity;

/// <summary>
/// The likelihood ratio test of WebRTC's voice activity detector as a layer with trainable Gaussians: six band energies in decibels to the logit
/// of speech, <c>[B, 6]</c> to <c>[B, 1]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>In every band two Gaussians describe noise and two describe speech. The logit is the bands' weighted log likelihood ratio, less what
/// the aggressiveness mode asks for.</para>
/// <para><b>For Beginners:</b> The layer asks, band by band, whether a loudness is more typical of speech or of silence, and
/// adds the answers up. Training moves what it takes for typical.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class WebRtcVadMixtureLayer<T> : LayerBase<T>, IShapeContract
{
    private const int Bands = WebRtcVadCore.Bands;
    // WebRTC keeps means and deviations in units of 1/128.
    private const double Unit = 128;

    private readonly int _mode;
    private readonly int _milliseconds;
    // The features' weights over their mean, and what their sum must reach.
    private readonly Tensor<T> _bandWeights;
    private readonly double _required;
    // The logarithms of the Gaussians' weights, [2, 6].
    private readonly Tensor<T> _noiseLogWeights;
    private readonly Tensor<T> _speechLogWeights;

    // All of them [2, 6].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _noiseMeans;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _speechMeans;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _noiseDeviations;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _speechDeviations;

    /// <summary>Initializes the layer with WebRTC's Gaussians.</summary>
    /// <param name="mode">Aggressiveness from 0 to 3.</param>
    /// <param name="milliseconds">Length of a frame: 10, 20 or 30.</param>
    public WebRtcVadMixtureLayer([LayerState] int mode, [LayerState] int milliseconds)
        : base(new[] { Bands }, new[] { 1 })
    {
        if (mode is < 0 or > 3) throw new ArgumentOutOfRangeException(nameof(mode), mode, "The aggressiveness is 0, 1, 2 or 3.");
        if (milliseconds is not (10 or 20 or 30)) throw new ArgumentOutOfRangeException(nameof(milliseconds), milliseconds, "A frame has 10, 20 or 30 ms.");
        _mode = mode;
        _milliseconds = milliseconds;

        static Tensor<T> Of(short[] values, Func<double, double> of) => new Tensor<double>(values.Select(v => of(v)).ToArray(), new[] { values.Length / Bands, Bands }).Cast<T>();
        double mean = WebRtcVadCore.SpectrumWeights.Average(w => (double)w);
        _bandWeights = Of(WebRtcVadCore.SpectrumWeights, w => w / mean);
        // The thresholds are for binary logarithms.
        _required = WebRtcVadCore.TotalThresholds[mode][(milliseconds / 10) - 1] * Math.Log(2) / mean;
        _noiseLogWeights = Of(WebRtcVadCore.NoiseWeights, w => Math.Log(w / Unit));
        _speechLogWeights = Of(WebRtcVadCore.SpeechWeights, w => Math.Log(w / Unit));
        _noiseMeans = Of(WebRtcVadCore.NoiseMeans, v => v / Unit);
        _speechMeans = Of(WebRtcVadCore.SpeechMeans, v => v / Unit);
        _noiseDeviations = Of(WebRtcVadCore.NoiseDeviations, v => v / Unit);
        _speechDeviations = Of(WebRtcVadCore.SpeechDeviations, v => v / Unit);
        RegisterTrainableParameter(_noiseMeans, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_speechMeans, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_noiseDeviations, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_speechDeviations, PersistentTensorRole.Weights);
    }

    /// <summary>A fixed-point detector that starts from the layer's Gaussians.</summary>
    internal WebRtcVadCore CreateDetector()
    {
        static short[] Fixed(Tensor<T> x, double least)
            => ConversionsHelper.ToDoubles<T>(x.ToArray()).Select(v => (short)Math.Max(least, Math.Min(short.MaxValue, Math.Round(v * Unit)))).ToArray();
        return new WebRtcVadCore(_mode, Fixed(_noiseMeans, short.MinValue), Fixed(_speechMeans, short.MinValue),
            Fixed(Engine.TensorAbs(_noiseDeviations), 1), Fixed(Engine.TensorAbs(_speechDeviations), 1));
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Features, AxisRelation.Fixed(1)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != Bands)
            throw new ArgumentException($"Expected [batch, {Bands}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0];
        var x = Engine.TensorBroadcastTo(Engine.Reshape(input, new[] { batch, 1, Bands }), new[] { batch, 2, Bands });
        var ratio = Engine.TensorSubtract(
            LogLikelihood(x, _speechMeans, _speechDeviations, _speechLogWeights), LogLikelihood(x, _noiseMeans, _noiseDeviations, _noiseLogWeights));
        var weighted = Engine.TensorMultiply(ratio, Engine.TensorBroadcastTo(_bandWeights, new[] { batch, Bands }));
        return Engine.TensorAddScalar(Engine.ReduceSum(weighted, new[] { 1 }, keepDims: true), NumOps.FromDouble(-_required));
    }

    /// <summary>The logarithm of the two Gaussians' sum, <c>[B, 6]</c>, less the constant they all share.</summary>
    private Tensor<T> LogLikelihood(Tensor<T> x, Tensor<T> means, Tensor<T> deviations, Tensor<T> logWeights)
    {
        int batch = x.Shape[0];
        Tensor<T> All(Tensor<T> each) => Engine.TensorBroadcastTo(Engine.Reshape(each, new[] { 1, 2, Bands }), x._shape);
        // A variance that cannot vanish.
        var variances = Engine.TensorAddScalar(Engine.TensorSquare(deviations), NumOps.FromDouble(1e-6));
        var squares = Engine.TensorDivide(Engine.TensorSquare(Engine.TensorSubtract(x, All(means))), All(variances));
        var constants = Engine.TensorSubtract(logWeights, Engine.TensorMultiplyScalar(Engine.TensorLog(variances), NumOps.FromDouble(0.5)));
        var logs = Engine.TensorSubtract(All(constants), Engine.TensorMultiplyScalar(squares, NumOps.FromDouble(0.5)));
        // Taking the larger one out first keeps the exponentials from vanishing.
        var largest = Engine.StopGradient(Engine.ReduceMax(logs, new[] { 1 }, keepDims: true));
        var sum = Engine.ReduceSum(Engine.TensorExp(Engine.TensorSubtract(logs, Engine.TensorBroadcastTo(largest, x._shape))), new[] { 1 }, keepDims: true);
        return Engine.Reshape(Engine.TensorAdd(Engine.TensorLog(sum), largest), new[] { batch, Bands });
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Mode"] = _mode.ToString(culture);
        metadata["Milliseconds"] = _milliseconds.ToString(culture);
        return metadata;
    }
}
