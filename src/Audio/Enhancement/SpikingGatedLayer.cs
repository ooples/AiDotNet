using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Gated spiking neurons (Hao et al. 2024, Sec. III) over <c>[B, T, F]</c>: every neuron holds a potential, a learned gate decides how
/// much of it leaks away in a frame, and the neuron fires a one when the potential reaches the threshold.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>A step has no useful gradient, so training uses that of a triangle around the threshold instead.</para>
/// <para><b>For Beginners:</b> Neurons that only say yes or no need additions instead of multiplications, which saves power on
/// hardware made for them.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SpikingGatedLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputs;
    private readonly int _hidden;
    private readonly bool _shared;
    private readonly double _threshold;

    // [G, F] and [G, H]: one row for a neuron's gate and its input together, or one for each.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inputWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _spikeWeights;
    // The gates', then the inputs'.
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;
    private readonly BatchNormalizationLayer<T> _norm;

    /// <summary>Initializes the neurons.</summary>
    /// <param name="inputs">Features of a frame.</param>
    /// <param name="hidden">Neurons.</param>
    /// <param name="shared">Whether a neuron's gate has the weights of its input.</param>
    /// <param name="threshold">Potential at which a neuron fires.</param>
    public SpikingGatedLayer([LayerState] int inputs, [LayerState] int hidden, [LayerState] bool shared, [LayerState] double threshold)
        : base(new[] { -1, inputs }, new[] { -1, hidden })
    {
        if (inputs <= 0) throw new ArgumentOutOfRangeException(nameof(inputs));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (double.IsNaN(threshold) || double.IsInfinity(threshold)) throw new ArgumentOutOfRangeException(nameof(threshold));
        _inputs = inputs;
        _hidden = hidden;
        _shared = shared;
        _threshold = threshold;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        double bound = 1 / Math.Sqrt(hidden);
        Tensor<T> Uniform(params int[] shape)
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return new Tensor<double>(values, shape).Cast<T>();
        }

        int rows = shared ? hidden : 2 * hidden;
        _inputWeights = Uniform(rows, inputs);
        _spikeWeights = Uniform(rows, hidden);
        _bias = Uniform(2 * hidden);
        _norm = new BatchNormalizationLayer<T>(hidden, 1e-5, 0.9);
        RegisterTrainableParameter(_inputWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_spikeWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    /// <summary>The weights of the inputs and of the spikes, then the biases.</summary>
    internal IReadOnlyList<Tensor<T>> Weights => [_inputWeights, _spikeWeights, _bias];
    internal BatchNormalizationLayer<T> Norm => _norm;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _inputs || input.Shape[1] == 0)
            throw new ArgumentException($"Expected [batch, time, {_inputs}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[1], rows = _inputWeights.Shape[0];
        var state = new[] { batch, _hidden };
        Tensor<T> Bias(int half) => Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.TensorSlice(_bias, new[] { half * _hidden }, new[] { _hidden }), new[] { 1, _hidden }), state);
        Tensor<T> gateBias = Bias(0), inputBias = Bias(1);

        // A single row has no statistics of its own.
        _norm.SetTrainingMode(IsTrainingMode && batch > 1);
        var driven = Engine.Reshape(Engine.TensorMatMul(Engine.Reshape(input.Contiguous(), new[] { batch * frames, _inputs }),
            Engine.TensorTranspose(_inputWeights).Contiguous()), new[] { batch, frames, rows });
        var recurrent = Engine.TensorTranspose(_spikeWeights).Contiguous();
        var outputs = new Tensor<T>[frames];
        Tensor<T>? spikes = null, potential = null;
        for (int t = 0; t < frames; t++)
        {
            var drive = Engine.Reshape(Engine.TensorSlice(driven, new[] { 0, t, 0 }, new[] { batch, 1, rows }), new[] { batch, rows });
            if (spikes is not null) drive = Engine.TensorAdd(drive, Engine.TensorMatMul(spikes, recurrent));
            var gate = Engine.Sigmoid(Engine.TensorAdd(_shared ? drive : Engine.TensorSlice(drive, new[] { 0, 0 }, state), gateBias));
            var current = Engine.TensorAdd(_shared ? drive : Engine.TensorSlice(drive, new[] { 0, _hidden }, state), inputBias);

            // The gate keeps that share of the old potential, which is zero at first, and lets in the rest of the input.
            potential = potential is null
                ? Engine.TensorSubtract(current, Engine.TensorMultiply(gate, current))
                : Engine.TensorAdd(current, Engine.TensorMultiply(gate, Engine.TensorSubtract(potential, current)));
            potential = _norm.Forward(potential);
            spikes = Fire(potential);
            outputs[t] = Engine.Reshape(spikes, new[] { batch, 1, _hidden });
        }

        return Engine.TensorConcatenate(outputs, 1);
    }

    /// <summary>One where the potential reaches the threshold and zero elsewhere, with the gradient max(0, 1 - |distance|).</summary>
    private Tensor<T> Fire(Tensor<T> potential)
    {
        var fired = Engine.TensorAddScalar(Engine.TensorNegate(Engine.TensorLessThan(potential, NumOps.FromDouble(_threshold))), NumOps.One);
        if (!IsTrainingMode) return fired;
        // x - x |x| / 2 has that gradient. Adding and taking away its value leaves the spikes as they are.
        var x = Engine.TensorClamp(Engine.TensorAddScalar(potential, NumOps.FromDouble(-_threshold)), NumOps.FromDouble(-1), NumOps.One);
        var smooth = Engine.TensorSubtract(x, Engine.TensorMultiplyScalar(Engine.TensorMultiply(x, Engine.TensorAbs(x)), NumOps.FromDouble(0.5)));
        return Engine.TensorAdd(Engine.StopGradient(fired), Engine.TensorSubtract(smooth, Engine.StopGradient(smooth)));
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _norm.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState() => _norm.ResetState();

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Inputs"] = _inputs.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["Shared"] = _shared.ToString(culture);
        metadata["Threshold"] = _threshold.ToString("R", culture);
        return metadata;
    }
}
