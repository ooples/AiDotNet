using AiDotNet.ActivationFunctions;
// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Dueling DQN combination head (Wang et al. 2016, "Dueling Network
/// Architectures for Deep Reinforcement Learning"). Splits the shared
/// feature trunk's output into a scalar state-value V(s) and an
/// action-advantage vector A(s, a), then combines them as
/// Q(s, a) = V(s) + (A(s, a) − mean_a A(s, a))
/// to enforce the identifiability constraint Eq. 9 of the paper.
/// </summary>
/// <typeparam name="T">Numeric type used for tensor data.</typeparam>
/// <remarks>
/// <para>
/// <b>What this layer does:</b> Reads <c>[batch, featureDim]</c> shared
/// trunk features and emits <c>[batch, actionSize]</c> Q-values. Internally
/// holds two parallel linear projections — a single-unit value head and an
/// <c>actionSize</c>-unit advantage head — and combines them using the
/// mean-subtraction form (paper §3, Eq. 9). The mean form is what every
/// production Rainbow / Double-DQN implementation uses (e.g.
/// Stable-Baselines3 <c>DuelingQ</c>, RLlib <c>DuelingMixin</c>) because the
/// max-subtraction alternative is unstable under bootstrapping.
/// </para>
/// <para>
/// <b>For Beginners:</b> "Dueling" means the network learns the value of
/// being in a state separately from the relative benefit of each action.
/// V(s) answers "is this state good?", A(s, a) answers "given this state,
/// is action a better or worse than average?". Combining them gives more
/// stable training than predicting Q(s, a) directly with one big head —
/// the value head doesn't have to redundantly encode "this state is good"
/// for every action.
/// </para>
/// <para>
/// All forward arithmetic runs through <see cref="LayerBase{T}.Engine"/>
/// ops on the trainable tensor instances, so the gradient tape captures
/// gradients for both heads automatically.
/// </para>
/// </remarks>
// FEATURE-LAST, like DenseLayer: ForwardTraced checks only the TRAILING axis
// ("expects last-dim feature size {_featureDim}"), flattens everything before it into a batch, and
// then restores the caller's leading axes verbatim. Batch is optional because rank 1 is a first-class
// case in that method - "1D in -> 1D out" - not an accident of broadcasting.
//
// Only ranks 1 and 2 are declared even though the flatten-and-restore path accepts more. This is a
// Q-value head: its input is a state feature vector, and there is no evidence in this file for what
// a third axis would MEAN. Naming it would be inventing a role, and an axis named wrongly is worse
// than an axis not declared - the extra ranks still work, inference just declines to describe them.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output,
    Note = "Trailing axis leaves as the action count: Q(s,a) has one value per action.")]
[AutoParameters]
public partial class DuelingCombinationLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _featureDim;
    private readonly int _actionSize;

    // Trainable parameters — tape tracks them by reference identity. Fields
    // are NOT readonly because NeuralNetworkBase.GetOrCreateParameterBuffer
    // rebinds them to views into the contiguous ParameterBuffer via
    // SetTrainableParameters; the tape's TapeStepContext.ValidateBufferAlignment
    // then requires every tensor it sees during forward to be the same
    // reference the buffer holds. Copying data into the old standalone
    // tensors would leave Forward() using standalone-tensor references the
    // tape rejects with "Parameter N is not a view into the provided
    // ParameterBuffer" — the supervised RainbowDQNAgent.Train(state, target)
    // path takes for offline pretraining / BC warm-start.
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _valueWeights;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _valueBias;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _advantageWeights;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _advantageBias;

    // Hidden ReLU layers of each stream (Wang et al. 2016, Fig. 1: each stream is its own fully connected
    // layer before its output), in order. Empty arrays give the single-projection head.
    [AiDotNet.Attributes.TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _valueHiddenWeights;
    [AiDotNet.Attributes.TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _valueHiddenBiases;
    [AiDotNet.Attributes.TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _advantageHiddenWeights;
    [AiDotNet.Attributes.TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _advantageHiddenBiases;

    // The noise scales of a noisy head, in the order value stream then advantage stream, each from its first hidden
    // layer to its output; empty without noise.
    [AiDotNet.Attributes.TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _noisyWeightScales;
    [AiDotNet.Attributes.TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _noisyBiasScales;

    private readonly double? _noisySigma;
    private readonly double _sharedGradientScale;
    private readonly Random _rng;
    private readonly object _rngLock = new();

    private readonly int _numAtoms;
    private readonly int[] _valueHiddenWidths;
    private readonly int[] _advantageHiddenWidths;

    /// <inheritdoc />
    /// <remarks>Every head and stream tensor is sized by the constructor arguments; no input observation is
    /// needed to restore them.</remarks>
    protected override bool ParametersAreConstructionSized => true;

    /// <summary>
    /// Initializes a dueling head: by default one Q-value per action with linear value and advantage heads, and
    /// optionally hidden stream layers and, for a distributional agent, one value per atom.
    /// </summary>
    /// <param name="featureDim">Trunk output feature dimension (the per-sample width of the input).</param>
    /// <param name="actionSize">Number of discrete actions.</param>
    /// <param name="numAtoms">
    /// Support atoms per action: 1 for a Q-value head; the categorical support size for a distributional one
    /// (Hessel et al. 2018, Sec. 3). The output has <c>actionSize * numAtoms</c> values, action-major.
    /// </param>
    /// <param name="valueHiddenWidths">
    /// Widths of the value stream's hidden ReLU layers, in order; null or empty for a value head straight off the
    /// trunk.
    /// </param>
    /// <param name="advantageHiddenWidths">
    /// Widths of the advantage stream's hidden ReLU layers; null or empty for an advantage head straight off the trunk.
    /// </param>
    /// <param name="seed">RNG seed for weight initialisation, or <c>null</c> for an unseeded one.</param>
    /// <remarks>
    /// With atoms, V(s) has one output per atom and the advantage mean is taken over actions separately for each
    /// atom: logit(s, a, z) = V(s, z) + A(s, a, z) − mean_a' A(s, a', z) (Hessel et al. 2018, Sec. 3). A scalar V,
    /// or a mean over every (action, atom) logit, adds the same constant to all of an action's logits, which
    /// the per-action softmax over atoms cancels, so the value stream would receive no gradient.
    /// </remarks>
    /// <param name="noisySigma">
    /// Null for ordinary streams. Otherwise every layer of both streams is a factorised noisy layer (Fortunato et al.,
    /// 2018) whose noise scales start at this value divided by the square root of the layer's input width (0.5 in the
    /// paper). The noise is on in training mode only.
    /// </param>
    /// <param name="sharedGradientScale">
    /// What the gradient that both streams send back into the shared features is multiplied by; Wang et al. use 1/sqrt(2).
    /// </param>
    public DuelingCombinationLayer(int featureDim, int actionSize, int numAtoms = 1, int[]? valueHiddenWidths = null,
        int[]? advantageHiddenWidths = null, int? seed = null, double? noisySigma = null, double sharedGradientScale = 1.0)
        : base(
            inputShape: [-1],
            outputShape: [actionSize * numAtoms],
            scalarActivation: new IdentityActivation<T>())
    {
        if (featureDim <= 0) throw new ArgumentOutOfRangeException(nameof(featureDim));
        if (actionSize <= 0) throw new ArgumentOutOfRangeException(nameof(actionSize));
        if (numAtoms <= 0) throw new ArgumentOutOfRangeException(nameof(numAtoms));
        valueHiddenWidths ??= Array.Empty<int>();
        advantageHiddenWidths ??= Array.Empty<int>();
        if (valueHiddenWidths.Any(w => w <= 0) || advantageHiddenWidths.Any(w => w <= 0))
            throw new ArgumentOutOfRangeException(nameof(valueHiddenWidths), "Every stream width must be positive.");

        if (noisySigma is double sigma && (!(sigma >= 0.0) || double.IsInfinity(sigma)))
            throw new ArgumentOutOfRangeException(nameof(noisySigma), sigma, "The noise scale must be finite and not negative.");
        if (!(sharedGradientScale > 0.0) || double.IsInfinity(sharedGradientScale))
            throw new ArgumentOutOfRangeException(nameof(sharedGradientScale), sharedGradientScale, "The gradient scale must be positive and finite.");

        _noisySigma = noisySigma;
        _sharedGradientScale = sharedGradientScale;
        _featureDim = featureDim;
        _actionSize = actionSize;
        _numAtoms = numAtoms;
        _valueHiddenWidths = (int[])valueHiddenWidths.Clone();
        _advantageHiddenWidths = (int[])advantageHiddenWidths.Clone();

        var rng = (seed ?? RandomSeed).HasValue
            ? RandomHelper.CreateSeededRandom((seed ?? RandomSeed).GetValueOrDefault())
            : RandomHelper.CreateSecureRandom();
        _rng = rng;

        int valueIn = featureDim;
        int advantageIn = featureDim;
        _valueWeights = new Tensor<T>([LastWidth(_valueHiddenWidths, featureDim), numAtoms]);
        _valueBias = new Tensor<T>([numAtoms]);
        _advantageWeights = new Tensor<T>([LastWidth(_advantageHiddenWidths, featureDim), actionSize * numAtoms]);
        _advantageBias = new Tensor<T>([actionSize * numAtoms]);

        // Linear layers draw both weights and biases uniformly in ±1/sqrt(fan_in).
        InitializeUniform(_valueWeights, _valueBias, rng);
        InitializeUniform(_advantageWeights, _advantageBias, rng);

        _valueHiddenWeights = new Tensor<T>[_valueHiddenWidths.Length];
        _valueHiddenBiases = new Tensor<T>[_valueHiddenWidths.Length];
        for (int i = 0; i < _valueHiddenWidths.Length; i++)
        {
            _valueHiddenWeights[i] = new Tensor<T>([valueIn, _valueHiddenWidths[i]]);
            _valueHiddenBiases[i] = new Tensor<T>([_valueHiddenWidths[i]]);
            InitializeUniform(_valueHiddenWeights[i], _valueHiddenBiases[i], rng);
            valueIn = _valueHiddenWidths[i];
        }

        _advantageHiddenWeights = new Tensor<T>[_advantageHiddenWidths.Length];
        _advantageHiddenBiases = new Tensor<T>[_advantageHiddenWidths.Length];
        for (int i = 0; i < _advantageHiddenWidths.Length; i++)
        {
            _advantageHiddenWeights[i] = new Tensor<T>([advantageIn, _advantageHiddenWidths[i]]);
            _advantageHiddenBiases[i] = new Tensor<T>([_advantageHiddenWidths[i]]);
            InitializeUniform(_advantageHiddenWeights[i], _advantageHiddenBiases[i], rng);
            advantageIn = _advantageHiddenWidths[i];
        }

        var noisyLayers = noisySigma is null
            ? Array.Empty<Tensor<T>>()
            : _valueHiddenWeights.Append(_valueWeights).Concat(_advantageHiddenWeights).Append(_advantageWeights).ToArray();
        _noisyWeightScales = noisyLayers.Select(weights => NoiseScale(weights, [weights.Shape[0], weights.Shape[1]])).ToArray();
        _noisyBiasScales = noisyLayers.Select(weights => NoiseScale(weights, [weights.Shape[1]])).ToArray();
    }

    private static int LastWidth(int[] widths, int input) => widths.Length == 0 ? input : widths[widths.Length - 1];

    /// <summary>Support atoms per action; 1 for a plain Q-value head.</summary>
    internal int NumAtoms => _numAtoms;

    /// <summary>Widths of the value stream's hidden layers.</summary>
    internal IReadOnlyList<int> ValueHiddenWidths => _valueHiddenWidths;

    /// <summary>Widths of the advantage stream's hidden layers.</summary>
    internal IReadOnlyList<int> AdvantageHiddenWidths => _advantageHiddenWidths;

    /// <summary>The noise scale the constructor was given, or null for ordinary streams.</summary>
    internal double? NoisySigma => _noisySigma;

    // The parameter vector carries noise scales, but not the next random draws.
    internal void RegisterNoiseState(AiDotNet.Models.ModelStateRegistry<T> state, string name)
    {
        if (_noisySigma.HasValue) state.DeclareRandom(name, () => _rng);
    }

    // SignedRootNoise draws on the host. A captured training step would reuse its first
    // noise sample on every update and leave the checkpointed generator out of sequence.
    internal override string? CompiledTrainingGraphBreakReason => _noisySigma.HasValue
        ? "Noisy dueling streams draw fresh factorized noise on every training forward."
        : null;

    /// <summary>What the gradient into the shared features is multiplied by.</summary>
    internal double SharedGradientScale => _sharedGradientScale;

    private Tensor<T> NoiseScale(Tensor<T> weights, int[] shape)
    {
        var scale = new Tensor<T>(shape);
        scale.Fill(NumOps.FromDouble(_noisySigma.GetValueOrDefault() / Math.Sqrt(weights.Shape[0])));
        return scale;
    }

    // Weights and biases start uniform in +-1/sqrt(fan-in), as nn.Linear and the noisy layers of Fortunato et al. do.
    private void InitializeUniform(Tensor<T> weights, Tensor<T> bias, Random rng)
    {
        double range = 1.0 / Math.Sqrt(weights.Shape[0]);
        foreach (var tensor in new[] { weights, bias })
            new Vector<double>(Enumerable.Range(0, tensor.Length).Select(_ => (rng.NextDouble() * 2.0 - 1.0) * range))
                .AsTensor().Cast<T>().AsSpan().CopyTo(tensor.AsWritableSpan());
    }

    /// <summary>One layer of a stream; <paramref name="layer"/> is its position among the noise scales.</summary>
    private Tensor<T> Project(Tensor<T> features, Tensor<T> weights, Tensor<T> bias, int layer)
    {
        if (_noisySigma is not null && IsTrainingMode)
        {
            var input = SignedRootNoise(weights.Shape[0]);
            var output = SignedRootNoise(weights.Shape[1]);
            var weightNoise = Engine.TensorMatMul(Engine.Reshape(input, [input.Length, 1]), Engine.Reshape(output, [1, output.Length]));
            weights = Engine.TensorAdd(weights, Engine.TensorMultiply(_noisyWeightScales[layer], weightNoise));
            bias = Engine.TensorAdd(bias, Engine.TensorMultiply(_noisyBiasScales[layer], output));
        }

        return Engine.TensorAdd(Engine.TensorMatMul(features, weights), Engine.Reshape(bias, [1, bias.Length]));
    }

    // f(x) = sgn(x) * sqrt(|x|) of standard normal draws.
    private Tensor<T> SignedRootNoise(int count)
    {
        double[] draws;
        lock (_rngLock)
        {
            draws = Enumerable.Range(0, count).Select(_ => AiDotNet.Extensions.RandomExtensions.NextGaussian(_rng)).ToArray();
        }

        return new Vector<double>(draws.Select(x => Math.Sign(x) * Math.Sqrt(Math.Abs(x)))).AsTensor().Cast<T>();
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;



    private static void ValidateShapeMatch(Tensor<T> incoming, Tensor<T> existing, string paramName)
    {
        if (incoming.Rank != existing.Rank || incoming.Length != existing.Length)
            throw new ArgumentException(
                $"Shape mismatch for {paramName}: incoming rank={incoming.Rank} length={incoming.Length}, " +
                $"existing rank={existing.Rank} length={existing.Length}.");
        for (int dim = 0; dim < incoming.Rank; dim++)
        {
            if (incoming.Shape[dim] != existing.Shape[dim])
                throw new ArgumentException(
                    $"Shape mismatch for {paramName} at dim {dim}: incoming={incoming.Shape[dim]}, " +
                    $"existing={existing.Shape[dim]}.");
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Read off the tail of <c>ForwardTraced</c>: the returned tensor keeps every leading axis
    /// (<c>outShape[i] = input.Shape[i]</c>) and sets the last one to <c>_actionSize</c>. So the
    /// feature axis is <c>Fixed(_actionSize)</c> - the constructor argument - and the batch axis is
    /// carried through.
    /// </para>
    /// <para>
    /// <c>_featureDim</c> is the INPUT width, not an output relation, which is why it does not appear
    /// here. It is enforced as a precondition ("expects last-dim feature size {_featureDim}") and
    /// never shows up in the result; both heads project it away in the two
    /// <c>Engine.TensorMatMul(flatInput, ...)</c> calls.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (1 or 2) || _actionSize <= 0) return null;

        var actions = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_actionSize * _numAtoms));

        return inputRank == 1
            ? new[] { actions }
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                actions,
            };
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank == 0)
            throw new ArgumentException(
                "DuelingCombinationLayer expects an input with at least one dimension.",
                nameof(input));

        int featureSize = input.Rank == 1 ? input.Length : input.Shape[input.Rank - 1];
        if (featureSize != _featureDim)
            throw new ArgumentException(
                $"DuelingCombinationLayer expects last-dim feature size {_featureDim}, got {featureSize} " +
                $"(input shape [{string.Join(",", input.Shape)}]).",
                nameof(input));

        // Flatten to [batch, featureDim].
        int batchSize;
        Tensor<T> flatInput;
        if (input.Rank == 1)
        {
            batchSize = 1;
            flatInput = Engine.Reshape(input, [1, _featureDim]);
        }
        else if (input.Rank == 2)
        {
            batchSize = input.Shape[0];
            flatInput = input;
        }
        else
        {
            batchSize = 1;
            for (int i = 0; i < input.Rank - 1; i++) batchSize *= input.Shape[i];
            flatInput = Engine.Reshape(input, [batchSize, _featureDim]);
        }

        // Each stream's hidden ReLU layers.
        if (_sharedGradientScale != 1.0)
        {
            var scaled = Engine.TensorMultiplyScalar(flatInput, NumOps.FromDouble(_sharedGradientScale));
            flatInput = Engine.TensorAdd(scaled, Engine.StopGradient(Engine.TensorSubtract(flatInput, scaled)));
        }

        var valueFeatures = flatInput;
        int layer = 0;
        for (int i = 0; i < _valueHiddenWeights.Length; i++)
            valueFeatures = Engine.ReLU(Project(valueFeatures, _valueHiddenWeights[i], _valueHiddenBiases[i], layer++));
        var valueOutput = Project(valueFeatures, _valueWeights, _valueBias, layer++);
        var advantageFeatures = flatInput;
        for (int i = 0; i < _advantageHiddenWeights.Length; i++)
            advantageFeatures = Engine.ReLU(Project(advantageFeatures, _advantageHiddenWeights[i], _advantageHiddenBiases[i], layer++));
        var advantageOutput = Project(advantageFeatures, _advantageWeights, _advantageBias, layer);

        // V(s, z): [batch, numAtoms] -> [batch, 1, numAtoms].
        var v = Engine.Reshape(valueOutput, [batchSize, 1, _numAtoms]);

        // A(s, a, z): [batch, actionSize * numAtoms] -> [batch, actionSize, numAtoms], action-major.
        var a = Engine.Reshape(advantageOutput, [batchSize, _actionSize, _numAtoms]);

        // Mean of A across the action axis (axis=1) for each atom → [batch, 1, numAtoms].
        var aMean = Engine.ReduceMean(a, [1], keepDims: true);
        // A_centered = A − mean_a A. Tile mean across actionSize and subtract.
        var aMeanTiled = Engine.TensorTile(aMean, [1, _actionSize, 1]);
        var aCentered = Engine.TensorSubtract(a, aMeanTiled);

        // Q(s, a, z) = V(s, z) + A_centered. Tile V across actionSize first.
        int width = _actionSize * _numAtoms;
        var vTiled = Engine.TensorTile(v, [1, _actionSize, 1]);
        var q = Engine.Reshape(Engine.TensorAdd(vTiled, aCentered), [batchSize, width]);

        // Restore the caller's rank (1D in → 1D out, N-D batch in → N-D out).
        if (input.Rank == 1) return Engine.Reshape(q, [width]);
        if (input.Rank == 2) return q;
        var outShape = new int[input.Rank];
        for (int i = 0; i < input.Rank - 1; i++) outShape[i] = input.Shape[i];
        outShape[^1] = width;
        return Engine.Reshape(q, outShape);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        if (ParameterGradients is null) return;
        if (ParameterGradients.Length != ParameterCount)
            throw new InvalidOperationException(
                $"DuelingCombinationLayer.UpdateParameters: gradient buffer length " +
                $"{ParameterGradients.Length} does not match ParameterCount {ParameterCount}.");

        // GetParameters and ParameterGradients share the generated registry's order (heads, then the stream
        // arrays), so one flat step covers every tensor without restating that order here.
        var parameters = GetParameters();
        var stepped = Engine.Subtract(parameters, Engine.Multiply(ParameterGradients, learningRate));
        SetParameters(stepped);
    }

    /// <inheritdoc/>
    public override void ResetState() { /* no per-forward state outside the tape */ }

    /// <summary>
    /// Constructor metadata for DeserializationHelper post-Clone reconstruction.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["FeatureDim"] = _featureDim.ToString(inv);
        metadata["ActionSize"] = _actionSize.ToString(inv);
        metadata["NumAtoms"] = _numAtoms.ToString(inv);
        metadata["ValueHiddenWidths"] = string.Join(",", _valueHiddenWidths.Select(w => w.ToString(inv)));
        metadata["AdvantageHiddenWidths"] = string.Join(",", _advantageHiddenWidths.Select(w => w.ToString(inv)));
        if (_noisySigma is double sigma) metadata["NoisySigma"] = sigma.ToString("R", inv);
        metadata["SharedGradientScale"] = _sharedGradientScale.ToString("R", inv);
        return metadata;
    }
}
