using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Root-Mean-Square Layer Normalization (Zhang &amp; Sennrich 2019).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// RMSNorm rescales each sample's feature vector by its root-mean-square magnitude
/// (without re-centering on the mean), then multiplies by a learnable per-feature
/// gain γ. Concretely:
/// </para>
/// <para>
/// <c>RMSNorm(x)_i = (x_i / sqrt(mean(x²) + ε)) · γ_i</c>
/// </para>
/// <para>
/// This is the normalization used by T5 (Raffel et al. 2020), LLaMA (Touvron et al.
/// 2023), Gemma (Gemma Team 2024), Qwen2 (Yang et al. 2024), and ChatGLM3
/// (Zeng et al. 2023). Unlike standard LayerNorm there is NO learnable shift β —
/// the paper-canonical RMSNorm formulation only includes a multiplicative gain.
/// </para>
/// <para><b>For Beginners:</b> RMSNorm is a simpler, faster cousin of LayerNorm.
///
/// LayerNorm: subtracts the mean, divides by standard deviation, then scales and shifts.
/// RMSNorm: skips the mean-subtraction step, divides by the root-mean-square, then scales.
///
/// The "skip the mean" part isn't a shortcut — Zhang &amp; Sennrich showed it works
/// just as well in practice but costs less compute. Every modern LLM-style text
/// encoder (T5, LLaMA, Gemma, Qwen, ChatGLM) uses RMSNorm because it's both
/// paper-validated and faster.
/// </para>
/// <para>
/// <b>Reference:</b> Zhang &amp; Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019.
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Normalization)]
[LayerTask(LayerTask.ActivationNormalization)]
[LayerProperty(NormalizesInput = true, IsTrainable = true, HasTrainingMode = false, TestInputShape = "1, 4", TestConstructorArgs = "")]
// Rescales values, never resizes. Rank-agnostic, so its axes carry no intrinsic meaning to name.
[ElementWiseShape(Note = "Root-mean-square normalisation; every dimension is carried through.")]
[AutoParameters]
public partial class RMSNormalizationLayer<T> : LayerBase<T>, IShapeContract, IDetachablePreHeadLayer<T>
{
    private readonly T _epsilon;

    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _gamma;

    private Tensor<T>? _gammaGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the gain (γ) parameters of the layer.
    /// </summary>
    public Vector<T> GetGamma() => _gamma.ToVector();

    /// <summary>
    /// Gets the gain (γ) tensor for JIT compilation and internal use.
    /// </summary>
    public Tensor<T> GetGammaTensor() => _gamma;

    /// <summary>
    /// Gets the epsilon value used for numerical stability.
    /// </summary>
    public T GetEpsilon() => _epsilon;

    /// <summary>
    /// Returns layer-specific metadata required for cloning/serialization.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Epsilon"] = Convert.ToDouble(_epsilon, System.Globalization.CultureInfo.InvariantCulture)
            .ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="RMSNormalizationLayer{T}"/> class.
    /// </summary>
    /// <param name="epsilon">A small value added to the mean-square for numerical stability.
    /// Default 1e-6 matches the T5 / LLaMA / Gemma / Qwen2 / ChatGLM3 paper convention
    /// (LayerNorm uses 1e-5, but RMSNorm without mean-subtraction tolerates a tighter
    /// epsilon).</param>
    /// <remarks>
    /// Feature size is resolved lazily on the first forward pass from
    /// <c>input.Shape[^1]</c>, matching the <see cref="LayerNormalizationLayer{T}"/>
    /// convention.
    /// </remarks>
    public RMSNormalizationLayer(double epsilon = 1e-6)
        : base(new[] { -1 }, new[] { -1 })
    {
        _epsilon = NumericalStabilityHelper.GetEpsilon<T>(epsilon);
        // Lazy init: feature dim resolved from input.Shape[^1] on first forward.
        _gamma = new Tensor<T>([0]);
    }

    /// <summary>Construction state: the 'featureSize' the layer was built with.</summary>
    private readonly int _featureSize;

    /// <summary>
    /// AiDotNet#1370 eager-init constructor. Pass <paramref name="featureSize"/> at
    /// construction to allocate γ immediately and resolve the layer's input + output
    /// shapes — eliminating the need for a warmup forward pass before downstream
    /// consumers (LoRA wrapping, parameter introspection, ONNX export) can read
    /// shape-dependent state. Per Zhang &amp; Sennrich 2019, γ is initialised to 1
    /// (the no-op identity).
    /// </summary>
    /// <param name="featureSize">The size of the last (feature) axis. Must be positive.</param>
    /// <param name="epsilon">A small value added to the variance for numerical stability.</param>
    /// <remarks>
    /// After this constructor returns, <see cref="LayerBase{T}.IsShapeResolved"/> is
    /// <c>true</c> and <see cref="LayerBase{T}.TryDeclareShape"/> returns <c>true</c>
    /// via the default implementation — no override needed.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">When <paramref name="featureSize"/> is not positive.</exception>
    public RMSNormalizationLayer(
        [LayerState(OmitWhenNonPositive = true)] int featureSize,
        double epsilon = 1e-6)
        : base(new[] { featureSize }, new[] { featureSize })
    {
        _featureSize = featureSize;
        if (featureSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(featureSize),
                $"featureSize must be positive, got {featureSize}.");

        _epsilon = NumericalStabilityHelper.GetEpsilon<T>(epsilon);

        _gamma = Tensor<T>.CreateDefault([featureSize], NumOps.One);
        RegisterTrainableParameter(_gamma, PersistentTensorRole.NormalizationParams);
    }

    /// <summary>
    /// Resolves <c>featureSize</c> from <c>input.Shape[^1]</c> on the first forward call
    /// and allocates the γ tensor. Per Zhang &amp; Sennrich 2019, γ is initialised to 1
    /// (the no-op identity) so the layer behaves as a pass-through before training.
    /// </summary>
    protected override void OnFirstForward(Tensor<T> input)
    {
        int featureSize = input.Shape[input.Shape.Length - 1];
        if (featureSize <= 0)
        {
            throw new ArgumentException(
                $"RMSNormalizationLayer cannot resolve featureSize: input.Shape[^1] = {featureSize}.",
                nameof(input));
        }

        _gamma = Tensor<T>.CreateDefault([featureSize], NumOps.One);
        RegisterTrainableParameter(_gamma, PersistentTensorRole.NormalizationParams);

        ResolveShapes(new[] { featureSize }, new[] { featureSize });
    }

    /// <summary>
    /// Performs the forward pass of RMSNorm via composed Engine ops so the gradient
    /// tape records each step and Backward is supplied automatically by autodiff —
    /// no manual backward kernel needed.
    /// </summary>
    /// <remarks>
    /// Compute graph (last axis normalisation):
    /// <list type="number">
    /// <item><c>x² = TensorSquare(x)</c></item>
    /// <item><c>sumSq = ReduceSum(x², axes=[last], keepDims=true)</c></item>
    /// <item><c>meanSq = sumSq / featureSize</c></item>
    /// <item><c>rms = sqrt(meanSq + ε)</c></item>
    /// <item><c>invRms = 1 / rms</c></item>
    /// <item><c>normalised = x · invRms</c> (broadcast over the last axis)</item>
    /// <item><c>output = normalised · γ</c> (broadcast over the last axis)</item>
    /// </list>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);

        if (!AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.CreatesGraph)
        {
            return Engine.RMSNorm(input, _gamma, NumOps.ToDouble(_epsilon), out _);
        }

        int rank = input.Shape.Length;
        int featureSize = input.Shape[rank - 1];

        // mean(x²) along the last axis, keeping that axis as size-1 so broadcast
        // shape inference treats the result as [..., 1] against the original [..., F].
        var squared = Engine.TensorSquare(input);
        var sumSq = Engine.ReduceSum(squared, new[] { rank - 1 }, keepDims: true);
        var meanSq = Engine.TensorDivideScalar(sumSq, NumOps.FromDouble(featureSize));

        // Add ε before sqrt so a zero-input doesn't divide by zero.
        var stabilised = Engine.TensorAddScalar(meanSq, _epsilon);
        var rms = Engine.TensorSqrt(stabilised);
        var invRms = Engine.TensorReciprocal(rms);

        // x · (1/rms), then apply per-feature γ. Both broadcast along the last axis.
        var normalised = Engine.TensorMultiply(input, invRms);
        var output = Engine.TensorMultiply(normalised, _gamma);

        return output;
    }

    bool IDetachablePreHeadLayer<T>.CanForwardWithDetachedParameters => GetType() == typeof(RMSNormalizationLayer<T>);

    bool IDetachablePreHeadLayer<T>.PreservesIndependentStackedBatches(int inputRank) =>
        GetType() == typeof(RMSNormalizationLayer<T>) && inputRank >= 2;

    Tensor<T> IDetachablePreHeadLayer<T>.ForwardWithDetachedParameters(Tensor<T> input, ref object? detachedState)
    {
        EnsureInitializedFromInput(input);
        var detachedGamma = detachedState as Tensor<T>;
        if (detachedGamma is null)
        {
            detachedGamma = Engine.StopGradient(_gamma);
            detachedState = detachedGamma;
        }

        if (!AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.CreatesGraph)
        {
            return Engine.RMSNorm(input, detachedGamma, NumOps.ToDouble(_epsilon), out _);
        }

        int rank = input.Shape.Length;
        int featureSize = input.Shape[rank - 1];
        var squared = Engine.TensorSquare(input);
        var sumSq = Engine.ReduceSum(squared, new[] { rank - 1 }, keepDims: true);
        var meanSq = Engine.TensorDivideScalar(sumSq, NumOps.FromDouble(featureSize));
        var stabilised = Engine.TensorAddScalar(meanSq, _epsilon);
        var rms = Engine.TensorSqrt(stabilised);
        var invRms = Engine.TensorReciprocal(rms);
        var normalised = Engine.TensorMultiply(input, invRms);
        return Engine.TensorMultiply(normalised, detachedGamma);
    }

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        _gammaGradient = null;
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        if (_gammaGradient == null)
            throw new InvalidOperationException(
                "Backward pass must be called before updating parameters.");

        // Update in-place to preserve engine persistent-tensor references.
        var updGamma = Engine.TensorSubtract(
            _gamma,
            Engine.TensorMultiplyScalar(_gammaGradient, learningRate));
        Engine.TensorCopy(updGamma, _gamma);

        Engine.InvalidatePersistentTensor(_gamma);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _gammaGradient = null;
    }
}
