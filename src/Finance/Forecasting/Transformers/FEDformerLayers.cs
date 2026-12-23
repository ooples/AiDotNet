using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// What a <see cref="FedformerNetwork{T}"/> is built from, saved with it: the network's part of <see cref="FEDformerOptions{T}"/>.
/// </summary>
internal sealed class FedformerConfig
{
    public int SequenceLength { get; set; }
    public int LabelLength { get; set; }
    public int PredictionHorizon { get; set; }
    public int NumFeatures { get; set; }
    public int NumCovariates { get; set; }
    public int ModelDimension { get; set; }
    public int NumHeads { get; set; }
    public int FeedForwardDimension { get; set; }
    public int NumEncoderLayers { get; set; }
    public int NumDecoderLayers { get; set; }
    public FrequencyAttentionType AttentionType { get; set; }
    public int NumModes { get; set; }
    public FourierModeSelection ModeSelection { get; set; }
    public int ModeSelectionSeed { get; set; }
    public FrequencyCrossActivation CrossActivation { get; set; }
    public MultiwaveletBasis WaveletBasis { get; set; }
    public int WaveletOrder { get; set; }
    public int WaveletChannels { get; set; }
    public int WaveletCrossChannels { get; set; }
    public int WaveletModes { get; set; }
    public int WaveletSkippedLevels { get; set; }
    public ActivationFunction FeedForwardActivation { get; set; }
    public double Dropout { get; set; }
}

/// <summary>
/// FEDformer as the official MAZiqing/FEDformer code builds it (Zhou et al., ICML 2022), as one layer from a window
/// [B, SequenceLength, F] to the forecast [B, PredictionHorizon, F]. With covariates the input is
/// [B, SequenceLength + PredictionHorizon, F + C]; the variables' values in the steps to forecast are not read.
/// </summary>
/// <remarks>
/// <para>
/// The input is decomposed into seasonal and trend parts by a moving average. The encoder embeds the window (a
/// circular convolution) and runs frequency-enhanced blocks, each followed by decomposition, and a seasonal norm. The
/// decoder starts from the last LabelLength seasonal steps followed by zeros and runs frequency-enhanced self- and
/// cross-attention and a feed-forward, decomposing after each; the trends it removes, projected, accumulate onto the
/// last LabelLength trend steps followed by the input's mean. Its seasonal output, normed and projected, plus that
/// trend, ends in the forecast.
/// </para>
/// <para>
/// The frequency-enhanced blocks are Fourier (FEDformer-f) or multiwavelet (FEDformer-w) blocks. As in the reference, one
/// block serves every encoder layer, and one self- and one cross-attention block every decoder layer: their weights are
/// shared, while each layer has its own projections. Every weight is
/// kept in the reference's PyTorch layout (<see cref="NamedTensors"/> gives the reference names), and every operation
/// is an engine op the gradient tape records.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class FedformerNetwork<T> : LayerBase<T>, IShapeContract
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly FedformerConfig _config;
    private readonly int[] _movingAverageKernels;
    private readonly int _sequenceLength;
    private readonly int _labelLength;
    private readonly int _predictionHorizon;
    private readonly int _features;
    private readonly int _covariates;
    private readonly int _modelDimension;
    private readonly int _feedForward;
    private readonly int _heads;
    private readonly double _dropout;

    private readonly List<(string Name, Tensor<T> Tensor)> _named = new();
    private Tensor<T> _encoderEmbedding;
    private Tensor<T> _decoderEmbedding;
    private Tensor<T>? _encoderCovariateMap;
    private Tensor<T>? _decoderCovariateMap;
    private readonly Decomposition _decomposition;
    private readonly List<EncoderBlock> _encoder = new();
    private (Tensor<T> Gamma, Tensor<T> Beta) _encoderNorm;
    private readonly List<DecoderBlock> _decoder = new();
    private readonly List<Correlation> _correlations = new();
    private (Tensor<T> Gamma, Tensor<T> Beta) _decoderNorm;
    private Tensor<T> _projectionWeight;
    private Tensor<T> _projectionBias;

    /// <param name="config">The sizes and choices of the network, already checked by the options they come from.</param>
    /// <param name="movingAverageKernels">The windows of the decomposition's moving averages.</param>
    internal FedformerNetwork([LayerState] FedformerConfig config, [LayerState] int[] movingAverageKernels)
        : base(
            new[] { config.SequenceLength + (config.NumCovariates > 0 ? config.PredictionHorizon : 0), config.NumFeatures + config.NumCovariates },
            new[] { config.PredictionHorizon, config.NumFeatures })
    {
        _config = config;
        _movingAverageKernels = (int[])movingAverageKernels.Clone();
        _sequenceLength = config.SequenceLength;
        _labelLength = config.LabelLength;
        _predictionHorizon = config.PredictionHorizon;
        _features = config.NumFeatures;
        _covariates = config.NumCovariates;
        _modelDimension = config.ModelDimension;
        _feedForward = config.FeedForwardDimension;
        _heads = config.NumHeads;
        _dropout = config.Dropout;

        int d = _modelDimension;
        _decomposition = new Decomposition(this);
        _encoderEmbedding = KaimingConv(d, _features);
        _decoderEmbedding = KaimingConv(d, _features);
        if (_covariates > 0)
        {
            _encoderCovariateMap = Uniform(new[] { d, _covariates }, _covariates);
            _decoderCovariateMap = Uniform(new[] { d, _covariates }, _covariates);
        }

        Correlation encoderBlock, decoderBlock, crossBlock;
        if (config.AttentionType == FrequencyAttentionType.Wavelet)
        {
            var filters = new MultiwaveletFilters(config.WaveletBasis, config.WaveletOrder);
            encoderBlock = new WaveletSelfCorrelation(this, filters);
            decoderBlock = new WaveletSelfCorrelation(this, filters);
            crossBlock = new WaveletCrossCorrelation(this, filters);
        }
        else
        {
            // The modes in the reference's order: encoder, decoder self-attention, then the cross-attention's queries and
            // keys, from one seeded generator, so a rebuilt network reads the same frequencies.
            int decoderLength = _labelLength + _predictionHorizon;
            var random = RandomHelper.CreateSeededRandom(config.ModeSelectionSeed);
            var encoderModes = SelectModes(_sequenceLength, random);
            var decoderModes = SelectModes(decoderLength, random);
            var crossQueryModes = SelectModes(decoderLength, random);
            var crossKeyModes = SelectModes(_sequenceLength, random);
            encoderBlock = new FourierCorrelation(this, encoderModes, null);
            decoderBlock = new FourierCorrelation(this, decoderModes, null);
            crossBlock = new FourierCorrelation(this, crossQueryModes, crossKeyModes);
        }

        _correlations.AddRange(new[] { encoderBlock, decoderBlock, crossBlock });
        for (int i = 0; i < config.NumEncoderLayers; i++) _encoder.Add(new EncoderBlock(this, encoderBlock));
        _encoderNorm = (Ones(d), new Tensor<T>(new[] { d }));
        for (int i = 0; i < config.NumDecoderLayers; i++) _decoder.Add(new DecoderBlock(this, decoderBlock, crossBlock));
        _decoderNorm = (Ones(d), new Tensor<T>(new[] { d }));
        _projectionWeight = Uniform(new[] { _features, d }, d);
        _projectionBias = Uniform(new[] { _features }, d);

        RegisterInReferenceOrder();
        NoteConstructorInitialization();
    }

    // Every tensor RegisterInReferenceOrder registered, in that order: the subject of the construction
    // fingerprint and the target of a reseeded re-initialisation.
    private Tensor<T>[] InitializedTensors()
    {
        var tensors = new Tensor<T>[_named.Count];
        for (int i = 0; i < _named.Count; i++) tensors[i] = _named[i].Tensor;
        return tensors;
    }

    [AiDotNet.Attributes.Scratch]
    private bool _initializedWithoutSeed;

    [AiDotNet.Attributes.Scratch]
    private long _unseededInitFingerprint;

    /// <summary>
    /// Records a constructor initialisation that ran without a seed, so a seed assigned later can redo it.
    /// </summary>
    private void NoteConstructorInitialization()
    {
        // A seed drawn from a construction scope an earlier model left armed was chosen by nobody; whoever
        // assigns a seed next replaces it, and that replacement must redo the draw like a first seed does.
        if (RandomSeed.HasValue && !RandomSeedCameFromConstructionScope) return;
        _initializedWithoutSeed = true;
        _unseededInitFingerprint = ComputeParameterFingerprint(InitializedTensors());
    }

    /// <inheritdoc />
    /// <remarks>
    /// Every weight here is drawn in the constructor through <see cref="LayerInitializationSeedScope"/>, which falls
    /// back to a SECURE generator when no scope is armed. Constructed on its own -- as the facade and the reference
    /// tests do, with the seed set through the property afterwards -- this network therefore initialised from
    /// cryptographic randomness and its seed reached only the dropout masks, so two runs at the same seed trained
    /// from different weights. The initialisation is redone here from the seed, as MambaBlock and RWKV7Block already
    /// do (#2290), by building a twin under a scope armed with that seed and copying its initial weights in. The
    /// twin is used rather than a second copy of the constructor's draw order so the two can never drift apart, and
    /// the registered tensors keep their identity, which the blocks' own references and every parameter view need.
    /// Weights that were trained, loaded or set since construction are left alone.
    /// </remarks>
    protected override void OnRandomSeedAssigned()
    {
        if (!_initializedWithoutSeed) return;
        _initializedWithoutSeed = false;
        if (!RandomSeed.HasValue) return;

        var ours = InitializedTensors();
        if (ComputeParameterFingerprint(ours) != _unseededInitFingerprint) return;

        var capturedScope = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.ResumeSequence(RandomHelper.CreateSeededRandom(RandomSeed.Value));
            var seeded = new FedformerNetwork<T>(_config, _movingAverageKernels);
            var theirs = seeded.InitializedTensors();

            // Checked in full before anything is written: a partial copy would leave half-seeded weights, which is
            // worse than the unseeded initialisation this is replacing.
            if (theirs.Length != ours.Length) return;
            for (int i = 0; i < ours.Length; i++)
                if (ours[i].Length != theirs[i].Length) return;

            for (int i = 0; i < ours.Length; i++)
                theirs[i].AsSpan().CopyTo(ours[i].AsWritableSpan());
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(capturedScope);
        }
    }

    // Registered in the reference's state-dict order; a shared Fourier weight is registered once (with its first user,
    // where the reference's parameters() yields it) and named under every block that uses it.
    private void RegisterInReferenceOrder()
    {
        _decomposition.Register("decomp.");
        Register("enc_embedding.value_embedding.tokenConv.weight", _encoderEmbedding);
        if (_encoderCovariateMap is not null) Register("enc_embedding.temporal_embedding.embed.weight", _encoderCovariateMap);
        Register("dec_embedding.value_embedding.tokenConv.weight", _decoderEmbedding);
        if (_decoderCovariateMap is not null) Register("dec_embedding.temporal_embedding.embed.weight", _decoderCovariateMap);
        for (int i = 0; i < _encoder.Count; i++) _encoder[i].Register($"encoder.attn_layers.{i}.", first: i == 0);
        Register("encoder.norm.layernorm.weight", _encoderNorm.Gamma);
        Register("encoder.norm.layernorm.bias", _encoderNorm.Beta);
        for (int i = 0; i < _decoder.Count; i++) _decoder[i].Register($"decoder.layers.{i}.", first: i == 0);
        Register("decoder.norm.layernorm.weight", _decoderNorm.Gamma);
        Register("decoder.norm.layernorm.bias", _decoderNorm.Beta);
        Register("decoder.projection.weight", _projectionWeight);
        Register("decoder.projection.bias", _projectionBias);
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    /// <remarks>
    /// The blocks read their weights through their own references, which the base class's field rebinding cannot
    /// reach; every reference to a replaced tensor (a copy-on-write clone's shared storage, a parameter buffer's
    /// view) is repointed here, a shared block's weights once.
    /// </remarks>
    public override void SetTrainableParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        var previous = GetTrainableParameters().ToArray();
        base.SetTrainableParameters(parameters);
        if (previous.Length != parameters.Count) return;
        Tensor<T> Map(Tensor<T> tensor)
        {
            for (int i = 0; i < previous.Length; i++)
                if (ReferenceEquals(previous[i], tensor)) return parameters[i];
            return tensor;
        }
        _encoderEmbedding = Map(_encoderEmbedding);
        _decoderEmbedding = Map(_decoderEmbedding);
        if (_encoderCovariateMap is not null) _encoderCovariateMap = Map(_encoderCovariateMap);
        if (_decoderCovariateMap is not null) _decoderCovariateMap = Map(_decoderCovariateMap);
        _decomposition.Rebind(Map);
        _encoderNorm = (Map(_encoderNorm.Gamma), Map(_encoderNorm.Beta));
        _decoderNorm = (Map(_decoderNorm.Gamma), Map(_decoderNorm.Beta));
        _projectionWeight = Map(_projectionWeight);
        _projectionBias = Map(_projectionBias);
        foreach (var correlation in _correlations) correlation.Rebind(Map);
        foreach (var block in _encoder) block.Rebind(Map);
        foreach (var block in _decoder) block.Rebind(Map);
        for (int i = 0; i < _named.Count; i++) _named[i] = (_named[i].Name, Map(_named[i].Tensor));
    }

    /// <inheritdoc />
    /// <remarks>[batch, SequenceLength, F] becomes [batch, PredictionHorizon, F].</remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 3 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_predictionHorizon)),
        new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_features)),
    };

    /// <summary>Every weight under its reference state-dict name; shared Fourier weights appear under each user.</summary>
    internal IReadOnlyList<(string Name, Tensor<T> Tensor)> NamedTensors => _named;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int steps = _sequenceLength + (_covariates > 0 ? _predictionHorizon : 0);
        if (input.Rank != 3 || input.Shape[1] != steps || input.Shape[2] != _features + _covariates)
            throw new ArgumentException(
                $"FEDformer expects [batch, {steps}, {_features + _covariates}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0];
        Tensor<T>? encoderMarks = null, decoderMarks = null;
        if (_covariates > 0)
        {
            var marks = Engine.TensorSlice(input, new[] { 0, 0, _features }, new[] { batch, steps, _covariates });
            encoderMarks = Engine.TensorSlice(marks, new[] { 0, 0, 0 }, new[] { batch, _sequenceLength, _covariates });
            decoderMarks = LastSteps(marks, _labelLength + _predictionHorizon);
            input = Engine.TensorSlice(input, new[] { 0, 0, 0 }, new[] { batch, _sequenceLength, _features });
        }

        var mean = Engine.TensorBroadcastTo(Engine.ReduceMean(input, new[] { 1 }, true), new[] { batch, _predictionHorizon, _features });
        var (seasonal, trend) = _decomposition.Split(input);
        var trendSum = Engine.TensorConcatenate(new[] { LastSteps(trend, _labelLength), mean }, 1);
        var seasonalInit = Engine.TensorConcatenate(
            new[] { LastSteps(seasonal, _labelLength), new Tensor<T>(new[] { batch, _predictionHorizon, _features }) }, 1);

        var encoded = Drop(Embed(input, _encoderEmbedding, encoderMarks, _encoderCovariateMap));
        foreach (var block in _encoder) encoded = block.Forward(encoded);
        encoded = SeasonalNorm(encoded, _encoderNorm);

        var decoded = Drop(Embed(seasonalInit, _decoderEmbedding, decoderMarks, _decoderCovariateMap));
        foreach (var block in _decoder)
        {
            var (seasonalPart, residualTrend) = block.Forward(decoded, encoded);
            decoded = seasonalPart;
            trendSum = Engine.TensorAdd(trendSum, residualTrend);
        }
        decoded = Linear(SeasonalNorm(decoded, _decoderNorm), _projectionWeight, _projectionBias);
        return LastSteps(Engine.TensorAdd(trendSum, decoded), _predictionHorizon);
    }

    // DataEmbedding_wo_pos: the values through a circular convolution plus a bias-free linear map of the covariates.
    private Tensor<T> Embed(Tensor<T> values, Tensor<T> kernel, Tensor<T>? marks, Tensor<T>? map)
    {
        var embedded = CircularConv3(values, kernel);
        return marks is null || map is null ? embedded : Engine.TensorAdd(embedded, Linear(marks, map, null));
    }

    // get_frequency_modes: min(modes, length / 2) of the frequencies below length / 2, at random (sorted) or the
    // lowest.
    private int[] SelectModes(int length, Random random)
    {
        int count = Math.Min(_config.NumModes, length / 2);
        if (_config.ModeSelection == FourierModeSelection.Lowest) return Enumerable.Range(0, count).ToArray();
        var all = Enumerable.Range(0, length / 2).ToArray();
        for (int i = all.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (all[i], all[j]) = (all[j], all[i]);
        }
        return all.Take(count).OrderBy(m => m).ToArray();
    }

    private void Register(string name, Tensor<T> tensor)
    {
        RegisterTrainableParameter(tensor, PersistentTensorRole.Weights);
        _named.Add((name, tensor));
    }

    private void Alias(string name, Tensor<T> tensor) => _named.Add((name, tensor));

    private static Tensor<T> Ones(int size)
    {
        var t = new Tensor<T>(new[] { size });
        t.Fill(Ops.One);
        return t;
    }

    // torch.nn.Linear and Conv1d's default initialization: uniform in +-1/sqrt(fan_in).
    private static Tensor<T> Uniform(int[] shape, int fanIn)
    {
        var tensor = new Tensor<T>(shape);
        var random = LayerInitializationSeedScope.NextRandom();
        double bound = 1.0 / Math.Sqrt(fanIn);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = Ops.FromDouble((random.NextDouble() * 2 - 1) * bound);
        return tensor;
    }

    // scale * torch.rand(..., dtype=cfloat): both parts uniform in [0, scale).
    private static (Tensor<T> Real, Tensor<T> Imaginary) ComplexUniform(int[] shape, double scale)
    {
        var random = LayerInitializationSeedScope.NextRandom();
        Tensor<T> Draw()
        {
            var values = new double[shape.Aggregate(1, (size, axis) => size * axis)];
            for (int i = 0; i < values.Length; i++) values[i] = scale * random.NextDouble();
            return new Tensor<double>(values, shape).Cast<T>();
        }

        var real = Draw();
        return (real, Draw());
    }

    // TokenEmbedding's kaiming_normal_(mode='fan_in', nonlinearity='leaky_relu') for a [d_model, features, 3] kernel. Its
    // slope a defaults to 0, so the gain is sqrt(2).
    private static Tensor<T> KaimingConv(int outChannels, int inChannels)
    {
        var tensor = new Tensor<T>(new[] { outChannels, inChannels, 3 });
        var random = LayerInitializationSeedScope.NextRandom();
        double std = Math.Sqrt(2.0 / (inChannels * 3));
        for (int i = 0; i < tensor.Length; i++) tensor[i] = Ops.FromDouble(random.NextGaussian() * std);
        return tensor;
    }

    // Dropout in training mode only, as nn.Dropout: a fresh inverted-dropout mask per call, multiplied in so the tape
    // records it. As DropoutLayer does, the mask seed mixes the layer's RandomSeed with a call counter, so two runs at
    // the same seed drop the same elements. The mask is drawn through CompiledStepRandom, so a compiled training plan
    // refills it in place before every replay instead of reusing the traced step's mask.
    private Tensor<T> Drop(Tensor<T> x)
    {
        if (!IsTrainingMode || _dropout <= 0) return x;
        var mask = AiDotNet.Training.CompiledStepRandom<T>.Draw(x._shape, FillDropoutMask);
        return Engine.TensorMultiply(x, mask);
    }

    private void FillDropoutMask(Tensor<T> mask)
    {
        ulong call = unchecked((ulong)System.Threading.Interlocked.Increment(ref _dropoutCalls) - 1);
        int? seed = RandomSeed.HasValue ? unchecked((int)(((uint)RandomSeed.Value * 2654435761u) ^ (uint)call)) : (int?)null;
        var drawn = Engine.TensorDropoutMask<T>(mask._shape, Ops.FromDouble(_dropout), Ops.FromDouble(1.0 / (1.0 - _dropout)), seed);
        drawn.AsSpan().CopyTo(mask.AsWritableSpan());
    }

    private long _dropoutCalls;

    // x [..., in] times a PyTorch [out, in] weight (plus a bias), over the last axis.
    private Tensor<T> Linear(Tensor<T> x, Tensor<T> weight, Tensor<T>? bias)
    {
        int inFeatures = weight.Shape[1], outFeatures = weight.Shape[0];
        int rows = x.Length / inFeatures;
        var y = Engine.TensorMatMul(Engine.Reshape(x, new[] { rows, inFeatures }), Engine.TensorPermute(weight, new[] { 1, 0 }));
        if (bias is not null)
            y = Engine.TensorAdd(y, Engine.TensorBroadcastTo(Engine.Reshape(bias, new[] { 1, outFeatures }), new[] { rows, outFeatures }));
        var shape = x.Shape.ToArray();
        shape[shape.Length - 1] = outFeatures;
        return Engine.Reshape(y, shape);
    }

    // The feed-forward's activation: ReLU, or F.gelu's exact form, 0.5 x (1 + erf(x / sqrt 2)).
    private Tensor<T> Activate(Tensor<T> x) => _config.FeedForwardActivation == ActivationFunction.ReLU ? Engine.ReLU(x) : Engine.TensorMultiply(Engine.TensorMultiplyScalar(x, Ops.FromDouble(0.5)),
        Engine.TensorAddScalar(Engine.TensorErf(Engine.TensorMultiplyScalar(x, Ops.FromDouble(1.0 / Math.Sqrt(2.0)))), Ops.One));

    // A bias-free 1x1 Conv1d ([out, in, 1] weight) over [B, L, in].
    private Tensor<T> Pointwise(Tensor<T> x, Tensor<T> weight) =>
        Linear(x, Engine.Reshape(weight, new[] { weight.Shape[0], weight.Shape[1] }), null);

    // A circular Conv1d (kernel 3, padding 1) over time on [B, L, C], with a PyTorch [out, C, 3] weight and no bias:
    // out[t] = sum_j W[:, :, j] x[(t + j - 1) mod L].
    private Tensor<T> CircularConv3(Tensor<T> x, Tensor<T> weight)
    {
        var s = x.Shape;
        int batch = s[0], length = s[1], channels = s[2], outChannels = weight.Shape[0];
        var previous = Engine.TensorConcatenate(new[]
        {
            Engine.TensorSlice(x, new[] { 0, length - 1, 0 }, new[] { batch, 1, channels }),
            Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, length - 1, channels }),
        }, 1);
        var next = Engine.TensorConcatenate(new[]
        {
            Engine.TensorSlice(x, new[] { 0, 1, 0 }, new[] { batch, length - 1, channels }),
            Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, 1, channels }),
        }, 1);
        // [x(t-1) | x(t) | x(t+1)] against the kernel taps 0, 1, 2.
        var stacked = Engine.Reshape(Engine.TensorConcatenate(new[] { previous, x, next }, 2), new[] { batch * length, 3 * channels });
        var kernel = Engine.Reshape(Engine.TensorPermute(weight, new[] { 2, 1, 0 }), new[] { 3 * channels, outChannels });
        return Engine.Reshape(Engine.TensorMatMul(stacked, kernel), new[] { batch, length, outChannels });
    }

    // my_Layernorm: LayerNorm over the features, then the mean over time subtracted.
    private Tensor<T> SeasonalNorm(Tensor<T> x, (Tensor<T> Gamma, Tensor<T> Beta) norm)
    {
        var normalized = Engine.LayerNorm(x, norm.Gamma, norm.Beta, 1e-5, out _, out _);
        var mean = Engine.ReduceMean(normalized, new[] { 1 }, true);
        return Engine.TensorSubtract(normalized, Engine.TensorBroadcastTo(mean, normalized.Shape.ToArray()));
    }

    // The last count time steps of [B, L, F] (an empty [B, 0, F] for none).
    private Tensor<T> LastSteps(Tensor<T> x, int count)
    {
        var s = x.Shape;
        return Engine.TensorSlice(x, new[] { 0, s[1] - count, 0 }, new[] { s[0], count, s[2] });
    }

    // The averaging matrix of one moving average with the ends replicated (Autoformer's moving_avg): the reference pads
    // kernel - 1 - (kernel - 1) / 2 copies of the first step in front and (kernel - 1) / 2 of the last behind, then averages
    // each window, so A[t, s] is x[s]'s weight in the trend at t.
    private Tensor<T> AveragingMatrix(int length, int kernel)
    {
        int front = kernel - 1 - (kernel - 1) / 2;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // Each window position adds one share to its (clamped) source column.
        var rowIndex = new int[length * kernel];
        var columnIndex = new int[length * kernel];
        for (int t = 0, n = 0; t < length; t++)
            for (int j = 0; j < kernel; j++, n++)
            {
                rowIndex[n] = t;
                columnIndex[n] = Math.Min(length - 1, Math.Max(0, t - front + j));
            }

        var shares = Engine.TensorFullLike(new Tensor<T>(new[] { length * kernel }), Ops.FromDouble(1.0 / kernel));
        return Engine.TensorIndexPut(
            new Tensor<T>(new[] { length, length }),
            new[] { new Tensor<int>(new[] { rowIndex.Length }, new Vector<int>(rowIndex)), new Tensor<int>(new[] { columnIndex.Length }, new Vector<int>(columnIndex)) },
            shares,
            true);
    }

    /// <summary>
    /// One decomposition block: the trend is a moving average over time, the seasonal part the rest. With several window
    /// sizes (MOEDecomp, §3.4) the trend is their average, weighted at every value by a softmax of a learned linear map of it.
    /// </summary>
    private sealed class Decomposition
    {
        private readonly FedformerNetwork<T> _owner;
        private readonly int[] _kernels;
        private Tensor<T>? _weight;
        private Tensor<T>? _bias;

        internal Decomposition(FedformerNetwork<T> owner)
        {
            _owner = owner;
            _kernels = owner._movingAverageKernels;
            // With one window size the softmax is always 1, so the reference's map has no effect and is left out.
            if (_kernels.Length < 2) return;
            _weight = Uniform(new[] { _kernels.Length, 1 }, 1);
            _bias = Uniform(new[] { _kernels.Length }, 1);
        }

        internal void Register(string prefix)
        {
            if (_weight is null || _bias is null) return;
            _owner.Register(prefix + "layer.weight", _weight);
            _owner.Register(prefix + "layer.bias", _bias);
        }

        internal void Rebind(Func<Tensor<T>, Tensor<T>> map)
        {
            if (_weight is null || _bias is null) return;
            _weight = map(_weight);
            _bias = map(_bias);
        }

        internal (Tensor<T> Seasonal, Tensor<T> Trend) Split(Tensor<T> x)
        {
            var engine = _owner.Engine;
            int batch = x.Shape[0], length = x.Shape[1], channels = x.Shape[2];
            var timeMajor = engine.Reshape(engine.TensorPermute(x, new[] { 1, 0, 2 }), new[] { length, batch * channels });
            Tensor<T> Average(int kernel) => engine.TensorPermute(
                engine.Reshape(engine.TensorMatMul(_owner.AveragingMatrix(length, kernel), timeMajor), new[] { length, batch, channels }),
                new[] { 1, 0, 2 });

            Tensor<T> trend;
            if (_weight is null || _bias is null)
            {
                trend = Average(_kernels[0]);
            }
            else
            {
                var wide = new[] { batch, length, channels, 1 };
                var averages = engine.TensorConcatenate(_kernels.Select(k => engine.Reshape(Average(k), wide)).ToArray(), 3);
                var shares = engine.Softmax(_owner.Linear(engine.Reshape(x, wide), _weight, _bias), axis: -1);
                trend = engine.Reshape(engine.ReduceSum(engine.TensorMultiply(averages, shares), new[] { 3 }, false), new[] { batch, length, channels });
            }

            return (engine.TensorSubtract(x, trend), trend);
        }
    }

    // The real FFT of each row of series [R, L] at the given frequencies: ([R, M] real, imaginary). A product with cosine
    // and sine tables, which keeps it on the tape.
    private (Tensor<T> Real, Tensor<T> Imaginary) Spectrum(Tensor<T> series, int[] modes)
    {
        int length = series.Shape[1];
        Tensor<T> cos, negSin;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // angle[t, k] = 2 pi (modes[k] t mod L) / L: the integer phase is reduced first so the table stays accurate in
            // low precision.
            var angle = PhaseAngles(length, modes.Length, (t, k) => modes[k] * t, length);
            cos = Engine.TensorCos(angle);
            negSin = Engine.TensorNegate(Engine.TensorSin(angle));
        }

        return (Engine.TensorMatMul(series, cos), Engine.TensorMatMul(series, negSin));
    }

    // irfft(n = length) of spectra [R, M] that are zero except at the given bins, times scale: [R, length].
    private Tensor<T> InverseSpectrum(Tensor<T> real, Tensor<T> imaginary, int[] bins, int length, double scale)
    {
        int m = bins.Length;
        Tensor<T> cos, negSin;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // irfft counts each interior bin twice (its conjugate mirror) and drops the imaginary part of bins 0 and n / 2:
            // row k is weight_k cos(angle) and, off the edges, -weight_k sin(angle).
            var edgeFlags = new int[m];
            for (int k = 0; k < m; k++) edgeFlags[k] = bins[k] == 0 || 2 * bins[k] == length ? 1 : 0;
            var edge = new Tensor<int>(new[] { m, 1 }, new Vector<int>(edgeFlags)).Cast<T>();
            var interiorWeight = Engine.TensorFullLike(edge, Ops.FromDouble(2.0 * scale / length));
            var weightColumn = Engine.TensorWhere(edge, Engine.TensorFullLike(edge, Ops.FromDouble(1.0 * scale / length)), interiorWeight);
            var sinWeightColumn = Engine.TensorWhere(edge, Engine.TensorZerosLike(edge), Engine.TensorNegate(interiorWeight));
            var shape = new[] { m, length };
            var angle = PhaseAngles(m, length, (k, t) => bins[k] * t, length);
            cos = Engine.TensorMultiply(Engine.TensorBroadcastTo(weightColumn, shape), Engine.TensorCos(angle));
            negSin = Engine.TensorMultiply(Engine.TensorBroadcastTo(sinWeightColumn, shape), Engine.TensorSin(angle));
        }

        return Engine.TensorAdd(Engine.TensorMatMul(real, cos), Engine.TensorMatMul(imaginary, negSin));
    }

    // 2 pi (phase(r, c) mod period) / period for an [rows, columns] grid of integer phases.
    private Tensor<T> PhaseAngles(int rows, int columns, Func<int, int, int> phase, int period)
    {
        var reduced = new int[rows * columns];
        for (int r = 0, n = 0; r < rows; r++)
            for (int c = 0; c < columns; c++, n++)
                reduced[n] = (int)((long)phase(r, c) % period);
        var turns = new Tensor<int>(new[] { rows, columns }, new Vector<int>(reduced)).Cast<T>();
        return Engine.TensorDivideScalar(Engine.TensorMultiplyScalar(turns, Ops.FromDouble(2.0 * Math.PI)), Ops.FromDouble(period));
    }

    // a b for complex [K, r, i] and [K, i, c].
    private (Tensor<T> Real, Tensor<T> Imaginary) ComplexBatchMatMul(Tensor<T> ar, Tensor<T> ai, Tensor<T> br, Tensor<T> bi) => (
        Engine.TensorSubtract(Engine.BatchMatMul(ar, br), Engine.BatchMatMul(ai, bi)),
        Engine.TensorAdd(Engine.BatchMatMul(ar, bi), Engine.BatchMatMul(ai, br)));

    // The attention of FEA between queries and keys given by their modes [R, E, Mq] and [R, E, Mk]: Q^T K without
    // conjugation, as the reference's einsum, through the activation, mixing the keys' modes to [R, E, Mq].
    private (Tensor<T> Real, Tensor<T> Imaginary) AttendModes(Tensor<T> qr, Tensor<T> qi, Tensor<T> kr, Tensor<T> ki)
    {
        var swap = new[] { 0, 2, 1 };
        var (ar, ai) = ComplexBatchMatMul(Engine.TensorPermute(qr, swap), Engine.TensorPermute(qi, swap), kr, ki);
        if (_config.CrossActivation == FrequencyCrossActivation.Softmax)
        {
            // A real attention: the softmax over the keys' modes of |Q^T K|. The slope of |z| at 0 is taken as 0, as torch does.
            var square = Engine.TensorAdd(Engine.TensorMultiply(ar, ar), Engine.TensorMultiply(ai, ai));
            var zero = Engine.TensorEquals(square, Ops.Zero);
            var magnitude = Engine.TensorSqrt(Engine.TensorWhere(zero, Engine.TensorFullLike(square, Ops.One), square));
            magnitude = Engine.TensorWhere(zero, Engine.TensorZerosLike(square), magnitude);
            var shares = Engine.TensorPermute(Engine.Softmax(magnitude, axis: -1), swap);
            return (Engine.BatchMatMul(kr, shares), Engine.BatchMatMul(ki, shares));
        }

        var (tr, ti) = ComplexTanh(ar, ai);
        return ComplexBatchMatMul(kr, ki, Engine.TensorPermute(tr, swap), Engine.TensorPermute(ti, swap));
    }

    // tanh(a + ib) = (tanh 2a + i sin 2b sech 2a) / (1 + cos 2b sech 2a), sech 2a = 2 e^{-2|a|} / (1 + e^{-4|a|}),
    // which stays finite for large |a|.
    private (Tensor<T> Real, Tensor<T> Imaginary) ComplexTanh(Tensor<T> a, Tensor<T> b)
    {
        var twoA = Engine.TensorMultiplyScalar(a, Ops.FromDouble(2.0));
        var twoB = Engine.TensorMultiplyScalar(b, Ops.FromDouble(2.0));
        var decay = Engine.TensorExp(Engine.TensorNegate(Engine.TensorAbs(twoA)));
        var sech = Engine.TensorDivide(Engine.TensorMultiplyScalar(decay, Ops.FromDouble(2.0)),
            Engine.TensorAddScalar(Engine.TensorMultiply(decay, decay), Ops.One));
        var denominator = Engine.TensorAddScalar(Engine.TensorMultiply(Engine.TensorCos(twoB), sech), Ops.One);
        return (Engine.TensorDivide(Engine.TensorTanh(twoA), denominator),
            Engine.TensorDivide(Engine.TensorMultiply(Engine.TensorSin(twoB), sech), denominator));
    }

    /// <summary>What sits between the projections of an attention layer: a frequency-enhanced block or attention.</summary>
    private abstract class Correlation
    {
        /// <summary>Which projections Forward reads; the others are parameters the reference computes and drops.</summary>
        internal virtual bool ReadsQueries => true;
        internal virtual bool ReadsKeys => false;
        internal virtual bool ReadsValues => false;

        /// <summary>Projected queries [B, Lq, D], keys and values [B, Lkv, D] to [B, Lq, D].</summary>
        internal abstract Tensor<T> Forward(Tensor<T> queries, Tensor<T> keys, Tensor<T> values);

        internal abstract void Rebind(Func<Tensor<T>, Tensor<T>> map);

        /// <summary>The weights under their reference names, in the reference's order.</summary>
        internal abstract IEnumerable<(string Name, Tensor<T> Tensor)> Weights();
    }

    /// <summary>
    /// FEB-f, or FEA-f when it has key modes, per head. The reference fixes eight heads in its weights' shape
    /// [8, d / 8, d / 8, modes]; here the head count is NumHeads (eight by default), which is that shape at eight.
    /// </summary>
    /// <remarks>
    /// <para>
    /// FEB-f: the queries' spectrum at the selected modes is multiplied, per head, by the learned complex matrix and
    /// written into the first <c>modes</c> frequency bins, as the reference's <c>out_ft[..., wi]</c> does, then
    /// transformed back. FEA-f: the selected modes of queries and keys form a complex attention that mixes the keys' modes,
    /// which are multiplied by the learned matrix, written into the queries' bins, divided by d_model squared and
    /// transformed back.
    /// </para>
    /// <para>
    /// As in the reference, the head-major result [B, H, E, L] is read as [B, L, H * E] without a transpose.
    /// </para>
    /// </remarks>
    private sealed class FourierCorrelation : Correlation
    {
        private readonly FedformerNetwork<T> _owner;
        private readonly int[] _modes;
        private readonly int[]? _keyModes;
        private readonly int _d;
        private readonly int _heads;
        private Tensor<T> _real;
        private Tensor<T> _imaginary;

        internal FourierCorrelation(FedformerNetwork<T> owner, int[] modes, int[]? keyModes)
        {
            _owner = owner;
            _modes = modes;
            _keyModes = keyModes;
            _d = owner._modelDimension;
            _heads = owner._heads;
            int e = _d / _heads;
            // scale * torch.rand(8, in / 8, out / 8, modes, dtype=cfloat), scale = 1 / (in * out).
            (_real, _imaginary) = ComplexUniform(new[] { _heads, e, e, modes.Length }, 1.0 / ((double)_d * _d));
        }

        private IEngine Engine => _owner.Engine;

        internal override bool ReadsKeys => _keyModes is not null;

        internal override void Rebind(Func<Tensor<T>, Tensor<T>> map)
        {
            _real = map(_real);
            _imaginary = map(_imaginary);
        }

        internal override IEnumerable<(string Name, Tensor<T> Tensor)> Weights() =>
            new[] { ("weights1.real", _real), ("weights1.imag", _imaginary) };

        internal override Tensor<T> Forward(Tensor<T> queries, Tensor<T> keys, Tensor<T> values)
        {
            int batch = queries.Shape[0], length = queries.Shape[1], e = _d / _heads, rows = batch * _d, modes = _modes.Length;
            var (real, imaginary) = _owner.Spectrum(ByHead(queries), _modes);
            // The reference writes mode wi of FEB-f into bin wi, whichever frequency it was read from; FEA-f writes it back.
            var bins = Enumerable.Range(0, modes).ToArray();
            double scale = 1.0;
            if (_keyModes is not null)
            {
                var (kr, ki) = _owner.Spectrum(ByHead(keys), _keyModes);
                int[] queryShape = { batch * _heads, e, modes }, keyShape = { batch * _heads, e, _keyModes.Length };
                (real, imaginary) = _owner.AttendModes(Engine.Reshape(real, queryShape), Engine.Reshape(imaginary, queryShape),
                    Engine.Reshape(kr, keyShape), Engine.Reshape(ki, keyShape));
                bins = _modes;
                scale = 1.0 / ((double)_d * _d);
            }

            // Y[b, h, o, m] = sum_i X[b, h, i, m] W[h, i, o, m].
            Tensor<T> ByMode(Tensor<T> x) => Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(x, new[] { batch, _heads, e, modes }), new[] { 1, 3, 0, 2 }), new[] { _heads * modes, batch, e });
            Tensor<T> WeightByMode(Tensor<T> w) => Engine.Reshape(Engine.TensorPermute(w, new[] { 0, 3, 1, 2 }), new[] { _heads * modes, e, e });
            Tensor<T> Back(Tensor<T> y) => Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(y, new[] { _heads, modes, batch, e }), new[] { 2, 0, 3, 1 }), new[] { rows, modes });
            var (yr, yi) = _owner.ComplexBatchMatMul(ByMode(real), ByMode(imaginary), WeightByMode(_real), WeightByMode(_imaginary));
            return Engine.Reshape(_owner.InverseSpectrum(Back(yr), Back(yi), bins, length, scale), new[] { batch, length, _d });
        }

        // [B, L, D] to one series per row, [B * D, L], the heads outermost.
        private Tensor<T> ByHead(Tensor<T> x) => Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1 }), new[] { x.Shape[0] * _d, x.Shape[1] });
    }

    /// <summary>The multiwavelet transform between a level's coefficients [B, N, c, k] and the next coarser one's.</summary>
    private abstract class WaveletCorrelation : Correlation
    {
        private readonly Tensor<T> _toDetail;
        private readonly Tensor<T> _toSmooth;
        private readonly Tensor<T> _merge;

        protected WaveletCorrelation(FedformerNetwork<T> owner, MultiwaveletFilters filters, int channels)
        {
            Owner = owner;
            Order = owner._config.WaveletOrder;
            Channels = channels;
            _toDetail = AsTensor(filters.ToDetail);
            _toSmooth = AsTensor(filters.ToSmooth);
            _merge = AsTensor(filters.Merge);
        }

        protected FedformerNetwork<T> Owner { get; }
        protected IEngine Engine => Owner.Engine;
        protected int Order { get; }
        protected int Channels { get; }

        private static Tensor<T> AsTensor(double[,] matrix) => new Tensor<double>(
            new[] { matrix.GetLength(0), matrix.GetLength(1) }, new Vector<double>(matrix.Cast<double>().ToArray())).Cast<T>();

        /// <summary>floor(log2 length), the number of halvings.</summary>
        protected static int Levels(int length)
        {
            int levels = 0;
            while (length >> (levels + 1) > 0) levels++;
            return levels;
        }

        /// <summary>[B, N, c * k] as [B, N', c, k], extended to a power of two by its own first steps.</summary>
        protected Tensor<T> Coefficients(Tensor<T> x)
        {
            int batch = x.Shape[0], length = x.Shape[1], full = 1 << Levels(length);
            if (full < length) full *= 2;
            if (full > length)
                x = Engine.TensorConcatenate(new[] { x, Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, full - length, x.Shape[2] }) }, 1);
            return Engine.Reshape(x, new[] { batch, full, Channels, Order });
        }

        protected (Tensor<T> Detail, Tensor<T> Smooth) Decompose(Tensor<T> x)
        {
            int batch = x.Shape[0], half = x.Shape[1] / 2;
            var pairs = Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(x, new[] { batch, half, 2, Channels, Order }), new[] { 0, 1, 3, 2, 4 }),
                new[] { batch * half * Channels, 2 * Order });
            var shape = new[] { batch, half, Channels, Order };
            return (Engine.Reshape(Engine.TensorMatMul(pairs, _toDetail), shape), Engine.Reshape(Engine.TensorMatMul(pairs, _toSmooth), shape));
        }

        /// <summary>The finer level [B, 2N, c, k] of scaling and wavelet coefficients [B, N, c, k].</summary>
        protected Tensor<T> Reconstruct(Tensor<T> smooth, Tensor<T> detail)
        {
            int batch = smooth.Shape[0], length = smooth.Shape[1];
            var both = Engine.Reshape(Engine.TensorConcatenate(new[] { smooth, detail }, 3), new[] { batch * length * Channels, 2 * Order });
            var pairs = Engine.Reshape(Engine.TensorMatMul(both, _merge), new[] { batch, length, Channels, 2, Order });
            return Engine.Reshape(Engine.TensorPermute(pairs, new[] { 0, 1, 3, 2, 4 }), new[] { batch, 2 * length, Channels, Order });
        }

        /// <summary>The first steps of [B, N, c, k] as [B, count, c * k].</summary>
        protected Tensor<T> FirstSteps(Tensor<T> x, int count) => Engine.TensorSlice(
            Engine.Reshape(x, new[] { x.Shape[0], x.Shape[1], Channels * Order }), new[] { 0, 0, 0 }, new[] { x.Shape[0], count, Channels * Order });
    }

    /// <summary>
    /// FEB-w: the values are decomposed level by level; at each level Fourier-domain maps A, B and C of the lowest modes
    /// turn detail and scaling coefficients into those of the output, a linear map T0 handles the coarsest level, and the
    /// output is put together again from coarse to fine.
    /// </summary>
    private sealed class WaveletSelfCorrelation : WaveletCorrelation
    {
        private Tensor<T> _inWeight;
        private Tensor<T> _inBias;
        private Tensor<T> _outWeight;
        private Tensor<T> _outBias;
        private readonly (Tensor<T> Real, Tensor<T> Imaginary)[] _kernels;
        private Tensor<T> _coarseWeight;
        private Tensor<T> _coarseBias;

        internal WaveletSelfCorrelation(FedformerNetwork<T> owner, MultiwaveletFilters filters)
            : base(owner, filters, owner._config.WaveletChannels)
        {
            int d = owner._modelDimension, width = Channels * Order;
            _inWeight = Uniform(new[] { width, d }, d);
            _inBias = Uniform(new[] { width }, d);
            _outWeight = Uniform(new[] { d, width }, width);
            _outBias = Uniform(new[] { d }, width);
            _kernels = new (Tensor<T>, Tensor<T>)[3];
            for (int i = 0; i < _kernels.Length; i++)
                _kernels[i] = ComplexUniform(new[] { width, width, owner._config.WaveletModes }, 1.0 / ((double)width * width));
            _coarseWeight = Uniform(new[] { Order, Order }, Order);
            _coarseBias = Uniform(new[] { Order }, Order);
        }

        internal override bool ReadsQueries => false;
        internal override bool ReadsValues => true;

        internal override void Rebind(Func<Tensor<T>, Tensor<T>> map)
        {
            _inWeight = map(_inWeight);
            _inBias = map(_inBias);
            _outWeight = map(_outWeight);
            _outBias = map(_outBias);
            for (int i = 0; i < _kernels.Length; i++) _kernels[i] = (map(_kernels[i].Real), map(_kernels[i].Imaginary));
            _coarseWeight = map(_coarseWeight);
            _coarseBias = map(_coarseBias);
        }

        internal override IEnumerable<(string Name, Tensor<T> Tensor)> Weights()
        {
            yield return ("Lk0.weight", _inWeight);
            yield return ("Lk0.bias", _inBias);
            yield return ("Lk1.weight", _outWeight);
            yield return ("Lk1.bias", _outBias);
            for (int i = 0; i < _kernels.Length; i++)
            {
                char name = (char)('A' + i);
                yield return ($"MWT_CZ.0.{name}.weights1.real", _kernels[i].Real);
                yield return ($"MWT_CZ.0.{name}.weights1.imag", _kernels[i].Imaginary);
            }

            yield return ("MWT_CZ.0.T0.weight", _coarseWeight);
            yield return ("MWT_CZ.0.T0.bias", _coarseBias);
        }

        internal override Tensor<T> Forward(Tensor<T> queries, Tensor<T> keys, Tensor<T> values)
        {
            int length = values.Shape[1];
            var x = Coefficients(Owner.Linear(values, _inWeight, _inBias));
            int levels = Math.Max(0, Levels(length) - Owner._config.WaveletSkippedLevels);
            var details = new Tensor<T>[levels];
            var corrections = new Tensor<T>[levels];
            for (int i = 0; i < levels; i++)
            {
                var (detail, smooth) = Decompose(x);
                details[i] = Engine.TensorAdd(LowModes(detail, _kernels[0]), LowModes(smooth, _kernels[1]));
                corrections[i] = LowModes(detail, _kernels[2]);
                x = smooth;
            }

            x = Owner.Linear(x, _coarseWeight, _coarseBias);
            for (int i = levels - 1; i >= 0; i--) x = Reconstruct(Engine.TensorAdd(x, corrections[i]), details[i]);
            return Owner.Linear(FirstSteps(x, length), _outWeight, _outBias);
        }

        // sparseKernelFT1d: the lowest modes over time of [B, N, c, k], each times its own complex [ck, ck] matrix.
        private Tensor<T> LowModes(Tensor<T> x, (Tensor<T> Real, Tensor<T> Imaginary) kernel)
        {
            int batch = x.Shape[0], length = x.Shape[1], width = Channels * Order;
            int modes = Math.Min(Owner._config.WaveletModes, length / 2 + 1);
            var bins = Enumerable.Range(0, modes).ToArray();
            var series = Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(x, new[] { batch, length, width }), new[] { 0, 2, 1 }), new[] { batch * width, length });
            var (real, imaginary) = Owner.Spectrum(series, bins);
            Tensor<T> ByMode(Tensor<T> s) => Engine.TensorPermute(Engine.Reshape(s, new[] { batch, width, modes }), new[] { 2, 0, 1 });
            Tensor<T> Weight(Tensor<T> w) => Engine.TensorPermute(
                Engine.TensorSlice(w, new[] { 0, 0, 0 }, new[] { width, width, modes }), new[] { 2, 0, 1 });
            Tensor<T> Back(Tensor<T> s) => Engine.Reshape(Engine.TensorPermute(s, new[] { 1, 2, 0 }), new[] { batch * width, modes });
            var (yr, yi) = Owner.ComplexBatchMatMul(ByMode(real), ByMode(imaginary), Weight(kernel.Real), Weight(kernel.Imaginary));
            var y = Engine.Reshape(Owner.InverseSpectrum(Back(yr), Back(yi), bins, length, 1.0), new[] { batch, width, length });
            return Engine.Reshape(Engine.TensorPermute(y, new[] { 0, 2, 1 }), new[] { batch, length, Channels, Order });
        }
    }

    /// <summary>
    /// FEA-w: queries and keys are decomposed level by level, attend to each other in the lowest Fourier modes of every
    /// level, and the output is put together again from coarse to fine.
    /// </summary>
    /// <remarks>
    /// As in the reference, the attention mixes the keys and never reads the values. The reference also creates a map of the
    /// values (Lv) and a coarsest-level map (T0) that its forward pass does not use; they are left out here.
    /// </remarks>
    private sealed class WaveletCrossCorrelation : WaveletCorrelation
    {
        private Tensor<T> _keyWeight;
        private Tensor<T> _keyBias;
        private Tensor<T> _queryWeight;
        private Tensor<T> _queryBias;
        private Tensor<T> _outWeight;
        private Tensor<T> _outBias;

        internal WaveletCrossCorrelation(FedformerNetwork<T> owner, MultiwaveletFilters filters)
            : base(owner, filters, owner._config.WaveletCrossChannels)
        {
            int d = owner._modelDimension, width = Channels * Order;
            _keyWeight = Uniform(new[] { width, d }, d);
            _keyBias = Uniform(new[] { width }, d);
            _queryWeight = Uniform(new[] { width, d }, d);
            _queryBias = Uniform(new[] { width }, d);
            _outWeight = Uniform(new[] { d, width }, width);
            _outBias = Uniform(new[] { d }, width);
        }

        internal override bool ReadsKeys => true;

        internal override void Rebind(Func<Tensor<T>, Tensor<T>> map)
        {
            _keyWeight = map(_keyWeight);
            _keyBias = map(_keyBias);
            _queryWeight = map(_queryWeight);
            _queryBias = map(_queryBias);
            _outWeight = map(_outWeight);
            _outBias = map(_outBias);
        }

        internal override IEnumerable<(string Name, Tensor<T> Tensor)> Weights() => new[]
        {
            ("Lk.weight", _keyWeight), ("Lk.bias", _keyBias),
            ("Lq.weight", _queryWeight), ("Lq.bias", _queryBias),
            ("out.weight", _outWeight), ("out.bias", _outBias),
        };

        internal override Tensor<T> Forward(Tensor<T> queries, Tensor<T> keys, Tensor<T> values)
        {
            int batch = queries.Shape[0], length = queries.Shape[1], keyLength = keys.Shape[1], width = Channels * Order;
            var k = Owner.Linear(keys, _keyWeight, _keyBias);
            if (keyLength > length)
                k = Engine.TensorSlice(k, new[] { 0, 0, 0 }, new[] { batch, length, width });
            else if (keyLength < length)
                k = Engine.TensorConcatenate(new[] { k, new Tensor<T>(new[] { batch, length - keyLength, width }) }, 1);
            var smoothKeys = Coefficients(k);
            var smoothQueries = Coefficients(Owner.Linear(queries, _queryWeight, _queryBias));

            int levels = Levels(length);
            var details = new Tensor<T>[levels];
            var corrections = new Tensor<T>[levels];
            for (int i = 0; i < levels; i++)
            {
                var (detailQueries, nextQueries) = Decompose(smoothQueries);
                var (detailKeys, nextKeys) = Decompose(smoothKeys);
                corrections[i] = Attend(detailQueries, detailKeys);
                details[i] = Engine.TensorAdd(corrections[i], Attend(nextQueries, nextKeys));
                smoothQueries = nextQueries;
                smoothKeys = nextKeys;
            }

            var x = Attend(smoothQueries, smoothKeys);
            for (int i = levels - 1; i >= 0; i--) x = Reconstruct(Engine.TensorAdd(x, corrections[i]), details[i]);
            return Owner.Linear(FirstSteps(x, length), _outWeight, _outBias);
        }

        // FourierCrossAttentionW on [B, N, c, k]: FEA-f's attention between the lowest modes, separately for each of the k
        // polynomials, without a learned matrix. One step has no mode below N / 2, so its output is zero.
        private Tensor<T> Attend(Tensor<T> queries, Tensor<T> keys)
        {
            int batch = queries.Shape[0], length = queries.Shape[1];
            int modes = Math.Min(length / 2, Owner._config.NumModes);
            if (modes == 0) return new Tensor<T>(queries.Shape.ToArray());
            var bins = Enumerable.Range(0, modes).ToArray();
            var shape = new[] { batch * Order, Channels, modes };
            Tensor<T> Series(Tensor<T> x) => Engine.Reshape(
                Engine.TensorPermute(x, new[] { 0, 3, 2, 1 }), new[] { batch * Order * Channels, length });
            var (qr, qi) = Owner.Spectrum(Series(queries), bins);
            var (kr, ki) = Owner.Spectrum(Series(keys), bins);
            var (yr, yi) = Owner.AttendModes(Engine.Reshape(qr, shape), Engine.Reshape(qi, shape), Engine.Reshape(kr, shape), Engine.Reshape(ki, shape));
            var flat = new[] { batch * Order * Channels, modes };
            double scale = 1.0 / ((double)Owner._modelDimension * Owner._modelDimension);
            var y = Engine.Reshape(
                Owner.InverseSpectrum(Engine.Reshape(yr, flat), Engine.Reshape(yi, flat), bins, length, scale), new[] { batch, Order, Channels, length });
            return Engine.TensorPermute(y, new[] { 0, 3, 2, 1 });
        }
    }

    /// <summary>
    /// One AutoCorrelationLayer: query, key, value and output projections around a frequency-enhanced block. The projections
    /// the block never reads are kept as parameters, as in the reference.
    /// </summary>
    private sealed class CorrelationAttention
    {
        private readonly FedformerNetwork<T> _owner;
        private readonly Correlation _correlation;
        private Tensor<T> _queryWeight;
        private Tensor<T> _queryBias;
        private Tensor<T> _keyWeight;
        private Tensor<T> _keyBias;
        private Tensor<T> _valueWeight;
        private Tensor<T> _valueBias;
        private Tensor<T> _outWeight;
        private Tensor<T> _outBias;

        internal CorrelationAttention(FedformerNetwork<T> owner, Correlation correlation)
        {
            _owner = owner;
            _correlation = correlation;
            int d = owner._modelDimension;
            _queryWeight = Uniform(new[] { d, d }, d);
            _queryBias = Uniform(new[] { d }, d);
            _keyWeight = Uniform(new[] { d, d }, d);
            _keyBias = Uniform(new[] { d }, d);
            _valueWeight = Uniform(new[] { d, d }, d);
            _valueBias = Uniform(new[] { d }, d);
            _outWeight = Uniform(new[] { d, d }, d);
            _outBias = Uniform(new[] { d }, d);
        }

        internal void Rebind(Func<Tensor<T>, Tensor<T>> map)
        {
            _queryWeight = map(_queryWeight);
            _queryBias = map(_queryBias);
            _keyWeight = map(_keyWeight);
            _keyBias = map(_keyBias);
            _valueWeight = map(_valueWeight);
            _valueBias = map(_valueBias);
            _outWeight = map(_outWeight);
            _outBias = map(_outBias);
        }

        internal void Register(string prefix, bool ownsCorrelation)
        {
            foreach (var (name, tensor) in _correlation.Weights())
            {
                if (ownsCorrelation) _owner.Register($"{prefix}.inner_correlation.{name}", tensor);
                else _owner.Alias($"{prefix}.inner_correlation.{name}", tensor);
            }

            _owner.Register(prefix + ".query_projection.weight", _queryWeight);
            _owner.Register(prefix + ".query_projection.bias", _queryBias);
            _owner.Register(prefix + ".key_projection.weight", _keyWeight);
            _owner.Register(prefix + ".key_projection.bias", _keyBias);
            _owner.Register(prefix + ".value_projection.weight", _valueWeight);
            _owner.Register(prefix + ".value_projection.bias", _valueBias);
            _owner.Register(prefix + ".out_projection.weight", _outWeight);
            _owner.Register(prefix + ".out_projection.bias", _outBias);
        }

        /// <summary>Queries from x [B, Lq, D], keys and values from source [B, Lkv, D].</summary>
        internal Tensor<T> Forward(Tensor<T> x, Tensor<T> source)
        {
            var queries = _correlation.ReadsQueries ? _owner.Linear(x, _queryWeight, _queryBias) : x;
            var keys = _correlation.ReadsKeys ? _owner.Linear(source, _keyWeight, _keyBias) : source;
            var values = _correlation.ReadsValues ? _owner.Linear(source, _valueWeight, _valueBias) : source;
            return _owner.Linear(_correlation.Forward(queries, keys, values), _outWeight, _outBias);
        }
    }

    /// <summary>
    /// An encoder layer: x plus its frequency-enhanced block, decomposed; plus the bias-free 1x1-convolution feed-forward,
    /// decomposed again. Only the seasonal parts go on.
    /// </summary>
    private sealed class EncoderBlock
    {
        private readonly FedformerNetwork<T> _owner;
        private readonly CorrelationAttention _attention;
        private Tensor<T> _conv1;
        private Tensor<T> _conv2;
        private readonly Decomposition _decomposition1;
        private readonly Decomposition _decomposition2;

        internal EncoderBlock(FedformerNetwork<T> owner, Correlation correlation)
        {
            _owner = owner;
            _attention = new CorrelationAttention(owner, correlation);
            _decomposition1 = new Decomposition(owner);
            _decomposition2 = new Decomposition(owner);
            _conv1 = Uniform(new[] { owner._feedForward, owner._modelDimension, 1 }, owner._modelDimension);
            _conv2 = Uniform(new[] { owner._modelDimension, owner._feedForward, 1 }, owner._feedForward);
        }

        internal void Rebind(Func<Tensor<T>, Tensor<T>> map)
        {
            _attention.Rebind(map);
            _conv1 = map(_conv1);
            _conv2 = map(_conv2);
            _decomposition1.Rebind(map);
            _decomposition2.Rebind(map);
        }

        internal void Register(string prefix, bool first)
        {
            _attention.Register(prefix + "attention", ownsCorrelation: first);
            _owner.Register(prefix + "conv1.weight", _conv1);
            _owner.Register(prefix + "conv2.weight", _conv2);
            _decomposition1.Register(prefix + "decomp1.");
            _decomposition2.Register(prefix + "decomp2.");
        }

        internal Tensor<T> Forward(Tensor<T> input)
        {
            var engine = _owner.Engine;
            var x = engine.TensorAdd(input, _owner.Drop(_attention.Forward(input, input)));
            x = _decomposition1.Split(x).Seasonal;
            var y = _owner.Drop(_owner.Activate(_owner.Pointwise(x, _conv1)));
            y = _owner.Drop(_owner.Pointwise(y, _conv2));
            return _decomposition2.Split(engine.TensorAdd(x, y)).Seasonal;
        }
    }

    /// <summary>
    /// A decoder layer: a frequency-enhanced block, frequency-enhanced attention to the encoder output and the feed-forward, each followed by a
    /// decomposition; the three trends, summed and projected by a bias-free circular Conv1d (kernel 3) to the
    /// output features, are the layer's contribution to the trend.
    /// </summary>
    private sealed class DecoderBlock
    {
        private readonly FedformerNetwork<T> _owner;
        private readonly CorrelationAttention _selfAttention;
        private readonly CorrelationAttention _crossAttention;
        private readonly Decomposition[] _decompositions;
        private Tensor<T> _conv1;
        private Tensor<T> _conv2;
        private Tensor<T> _trendProjection;

        internal DecoderBlock(FedformerNetwork<T> owner, Correlation selfCorrelation, Correlation crossCorrelation)
        {
            _owner = owner;
            _selfAttention = new CorrelationAttention(owner, selfCorrelation);
            _crossAttention = new CorrelationAttention(owner, crossCorrelation);
            _decompositions = new[] { new Decomposition(owner), new Decomposition(owner), new Decomposition(owner) };
            _conv1 = Uniform(new[] { owner._feedForward, owner._modelDimension, 1 }, owner._modelDimension);
            _conv2 = Uniform(new[] { owner._modelDimension, owner._feedForward, 1 }, owner._feedForward);
            _trendProjection = Uniform(new[] { owner._features, owner._modelDimension, 3 }, owner._modelDimension * 3);
        }

        internal void Rebind(Func<Tensor<T>, Tensor<T>> map)
        {
            _selfAttention.Rebind(map);
            _crossAttention.Rebind(map);
            _conv1 = map(_conv1);
            _conv2 = map(_conv2);
            _trendProjection = map(_trendProjection);
            foreach (var decomposition in _decompositions) decomposition.Rebind(map);
        }

        internal void Register(string prefix, bool first)
        {
            _selfAttention.Register(prefix + "self_attention", ownsCorrelation: first);
            _crossAttention.Register(prefix + "cross_attention", ownsCorrelation: first);
            _owner.Register(prefix + "conv1.weight", _conv1);
            _owner.Register(prefix + "conv2.weight", _conv2);
            for (int i = 0; i < _decompositions.Length; i++) _decompositions[i].Register($"{prefix}decomp{i + 1}.");
            _owner.Register(prefix + "projection.weight", _trendProjection);
        }

        internal (Tensor<T> Seasonal, Tensor<T> Trend) Forward(Tensor<T> x, Tensor<T> encoderOutput)
        {
            var engine = _owner.Engine;
            x = engine.TensorAdd(x, _owner.Drop(_selfAttention.Forward(x, x)));
            var (s1, t1) = _decompositions[0].Split(x);
            x = engine.TensorAdd(s1, _owner.Drop(_crossAttention.Forward(s1, encoderOutput)));
            var (s2, t2) = _decompositions[1].Split(x);
            var y = _owner.Drop(_owner.Activate(_owner.Pointwise(s2, _conv1)));
            y = _owner.Drop(_owner.Pointwise(y, _conv2));
            var (s3, t3) = _decompositions[2].Split(engine.TensorAdd(s2, y));
            var trend = _owner.CircularConv3(engine.TensorAdd(engine.TensorAdd(t1, t2), t3), _trendProjection);
            return (s3, trend);
        }
    }
}
