using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Mixture-of-Recursions (MoR): applies a lightweight token-level adaptive recursion router over a deterministic
/// shared SwiGLU core block with step-conditioned input-anchor injection to decouple computational depth from
/// static parameter count.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Mixture-of-Recursions (MoR) shares a single feed-forward transformation across up to <c>maxDepth</c>
/// recurrent refinement steps while a per-token linear router predicts a probability distribution over exit
/// depths <c>w = softmax(h W_r + b_r) ∈ Δ^{maxDepth}</c>. At each step <c>r</c>, a learned scalar anchor
/// <c>σ(γ_r) · x_0</c> re-injects the block's input state to prevent representation collapse across deep loops,
/// and the final output is the token-weighted depth mixture <c>Σ_r w_r · h^{(r)}</c>.
/// </para>
/// <para><b>For Beginners:</b> Easy tokens need fewer thinking steps while hard tokens benefit from more loops.
/// This layer reuses one shared block multiple times and lets every token choose how many loops to blend, giving
/// deeper effective reasoning without multiplying parameter count.</para>
/// <example>
/// <code>
/// var mor = new MixtureOfRecursionsLayer&lt;float&gt;(modelDimension: 64, feedForwardDimension: 128, maxDepth: 4);
/// var x = Tensor&lt;float&gt;.CreateRandom(2, 8, 64);
/// var y = mor.Forward(x); // [2, 8, 64]
/// </code>
/// </example>
/// </remarks>
[LayerCategory(LayerCategory.FeedForward)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = false, ChangesShape = false,
    TestInputShape = "2, 8, 16", TestConstructorArgs = "16, 32, 4")]
[ElementWiseShape]
[AutoParameters]
public partial class MixtureOfRecursionsLayer<T> : LayerBase<T>
{
    private readonly int _modelDimension;
    private readonly int _feedForwardDimension;
    private readonly int _maxDepth;
    private readonly int _seed;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 0)]
    private Tensor<T> _gateWeight;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 1)]
    private Tensor<T> _upWeight;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 2)]
    private Tensor<T> _downWeight;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 3)]
    private Tensor<T> _routerWeight;

    [TrainableParameter(Role = PersistentTensorRole.Biases, Order = 4)]
    private Tensor<T> _routerBias;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 5)]
    private Tensor<T> _anchorGammas;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Gets the maximum number of recurrent refinement steps.</summary>
    public int MaxDepth => _maxDepth;

    /// <summary>
    /// Initializes a new instance of the <see cref="MixtureOfRecursionsLayer{T}"/> class.
    /// </summary>
    /// <param name="modelDimension">The hidden dimension of the input and output tensors.</param>
    /// <param name="feedForwardDimension">The intermediate SwiGLU dimension of the shared core block.</param>
    /// <param name="maxDepth">The maximum recursion depth (at least 2; default 4).</param>
    /// <param name="seed">Optional deterministic seed for parameter initialization.</param>
    public MixtureOfRecursionsLayer(
        [LayerState] int modelDimension,
        [LayerState] int feedForwardDimension,
        [LayerState] int maxDepth = 4,
        [LayerState] int seed = 42)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(modelDimension), modelDimension, "modelDimension must be positive.");
        if (feedForwardDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(feedForwardDimension), feedForwardDimension, "feedForwardDimension must be positive.");
        if (maxDepth < 2)
            throw new ArgumentOutOfRangeException(nameof(maxDepth), maxDepth, "maxDepth must be at least 2.");

        _modelDimension = modelDimension;
        _feedForwardDimension = feedForwardDimension;
        _maxDepth = maxDepth;
        _seed = seed;

        var rng = new Random(seed);
        double scaleIn = 1.0 / Math.Sqrt(modelDimension);
        double scaleOut = 0.25 / Math.Sqrt(feedForwardDimension);

        _gateWeight = InitMatrix(modelDimension, feedForwardDimension, scaleIn, rng);
        _upWeight = InitMatrix(modelDimension, feedForwardDimension, scaleIn, rng);
        _downWeight = InitMatrix(feedForwardDimension, modelDimension, scaleOut, rng);
        _routerWeight = InitMatrix(modelDimension, maxDepth, scaleIn, rng);
        _routerBias = new Tensor<T>(new[] { maxDepth });
        _anchorGammas = new Tensor<T>(new[] { maxDepth });
        var gSpan = _anchorGammas.AsWritableSpan();
        T initGamma = NumOps.FromDouble(-3.0);
        for (int r = 0; r < maxDepth; r++)
        {
            gSpan[r] = initGamma;
        }

        RegisterTrainableParameter(_gateWeight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_upWeight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_downWeight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_routerWeight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_routerBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_anchorGammas, PersistentTensorRole.Weights);
    }

    [AiDotNet.Attributes.ScalarKernel("One-time deterministic parameter matrix initialization in constructor")]
    private Tensor<T> InitMatrix(int rows, int cols, double scale, Random rng)
    {
        var t = new Tensor<T>(new[] { rows, cols });
        var sp = t.AsWritableSpan();
        for (int i = 0; i < sp.Length; i++)
        {
            sp[i] = NumOps.FromDouble((rng.NextDouble() * 2.0 - 1.0) * scale);
        }

        return t;
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (input.Length % _modelDimension != 0)
            throw new ArgumentException($"Input length {input.Length} must be divisible by modelDimension {_modelDimension}.", nameof(input));

        int rows = input.Length / _modelDimension;
        var flat = Engine.Reshape(input, new[] { rows, _modelDimension });
        var logits = Engine.TensorAdd(
            Engine.TensorMatMul(flat, _routerWeight),
            Engine.Reshape(_routerBias, new[] { 1, _maxDepth }));
        var depthProbs = Engine.TensorSoftmax(logits, 1);
        var gammas = Engine.TensorSigmoid(_anchorGammas);

        Tensor<T> cur = flat;
        Tensor<T>? weightedOut = null;
        for (int r = 0; r < _maxDepth; r++)
        {
            var gr = Engine.TensorSlice(gammas, new[] { r }, new[] { 1 });
            var stepIn = Engine.TensorAdd(cur, Engine.TensorMultiply(gr, flat));
            var gate = Engine.Swish(Engine.TensorMatMul(stepIn, _gateWeight));
            var up = Engine.TensorMatMul(stepIn, _upWeight);
            var delta = Engine.TensorMatMul(Engine.TensorMultiply(gate, up), _downWeight);
            cur = Engine.TensorAdd(cur, delta);

            var wr = Engine.TensorSlice(depthProbs, new[] { 0, r }, new[] { rows, 1 });
            var term = Engine.TensorMultiply(cur, wr);
            weightedOut = weightedOut is null ? term : Engine.TensorAdd(weightedOut, term);
        }

        return Engine.Reshape(weightedOut ?? cur, input.Shape.ToArray());
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }
}
