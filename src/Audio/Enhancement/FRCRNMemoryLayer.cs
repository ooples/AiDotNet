using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// FRCRN's complex feedforward sequential memory network (Zhao et al. 2022, Sec. 2.3) over <c>[N, L, 2 x C]</c>, the real parts
/// before the imaginary ones: a residual projection plus learned weights for it at the nineteen positions before.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> It remembers what came before without a recurrent loop. FRCRN runs it from low to high frequencies, so
/// the harmonics of a voice support each other, and once over time.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FRCRNMemoryLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>Positions the memory spans.</summary>
    internal const int Order = 20;

    private readonly int _channels;
    private readonly int _units;

    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _realExpand;
    [SubLayerInput("1, 1, _units")]
    private readonly DenseLayer<T> _realProject;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _imaginaryExpand;
    [SubLayerInput("1, 1, _units")]
    private readonly DenseLayer<T> _imaginaryProject;

    // [C, 1, order], oldest position first.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _realMemory;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _imaginaryMemory;

    /// <summary>Initializes the layer.</summary>
    /// <param name="channels">Complex channels in and out.</param>
    /// <param name="units">Hidden units.</param>
    public FRCRNMemoryLayer([LayerState] int channels, [LayerState] int units)
        : base(new[] { -1, 2 * channels }, new[] { -1, 2 * channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (units <= 0) throw new ArgumentOutOfRangeException(nameof(units));
        _channels = channels;
        _units = units;
        DenseLayer<T> Linear(int outputs, bool bias)
            => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: bias ? BiasMode.Always : BiasMode.Never);
        _realExpand = Linear(units, true);
        _realProject = Linear(channels, false);
        _imaginaryExpand = Linear(units, true);
        _imaginaryProject = Linear(channels, false);

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        Tensor<T> Memory()
        {
            var values = new double[channels * Order];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) / Math.Sqrt(Order);
            return new Tensor<double>(values, new[] { channels, 1, Order }).Cast<T>();
        }

        _realMemory = Memory();
        _imaginaryMemory = Memory();
        RegisterTrainableParameter(_realMemory, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_imaginaryMemory, PersistentTensorRole.Weights);
    }

    internal IReadOnlyList<DenseLayer<T>> Linears => [_realExpand, _realProject, _imaginaryExpand, _imaginaryProject];
    internal IReadOnlyList<Tensor<T>> Memories => [_realMemory, _imaginaryMemory];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != 2 * _channels)
            throw new ArgumentException($"Expected [batch, length, {2 * _channels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], length = input.Shape[1];
        var half = new[] { batch, length, _channels };

        // Both networks read both parts: real parts first, then imaginary ones.
        var parts = Engine.TensorConcatenate(new[]
        {
            Engine.TensorSlice(input, new[] { 0, 0, 0 }, half), Engine.TensorSlice(input, new[] { 0, 0, _channels }, half),
        }, 0);
        Tensor<T> real = Remember(parts, _realExpand, _realProject, _realMemory), imaginary = Remember(parts, _imaginaryExpand, _imaginaryProject, _imaginaryMemory);
        Tensor<T> Of(Tensor<T> x, int part) => Engine.TensorSlice(x, new[] { part * batch, 0, 0 }, half);
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorSubtract(Of(real, 0), Of(imaginary, 1)), Engine.TensorAdd(Of(real, 1), Of(imaginary, 0)),
        }, 2);
    }

    private Tensor<T> Remember(Tensor<T> x, DenseLayer<T> expand, DenseLayer<T> project, Tensor<T> memory)
    {
        var turned = new[] { 0, 2, 1 };
        var h = Engine.TensorPermute(project.Forward(Engine.ReLU(expand.Forward(x))), turned).Contiguous();
        var past = Engine.DepthwiseConv1D(Engine.TensorConstantPad(h, new[] { Order - 1, 0 }, NumOps.Zero), memory, 1, 0);
        return Engine.TensorAdd(x, Engine.TensorPermute(Engine.TensorAdd(h, past), turned).Contiguous());
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Linears) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Linears) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        return metadata;
    }
}
