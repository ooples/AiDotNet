using AiDotNet.Attributes;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>Multiplies its input by tanh(alpha), where alpha is one learned scalar.</summary>
/// <typeparam name="T">The numeric type used for the values and the learned gate.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> This is a learned "volume knob" for a residual branch. With alpha at 0
/// the knob is fully closed (tanh(0) = 0), so the branch adds nothing; training opens it gradually.
/// Flamingo uses one such gate on each cross-attention block and on each feed-forward block it inserts
/// into a pretrained language model, so the model starts out exactly equal to that language model.</para>
/// <para><b>Reference:</b> Alayrac et al., "Flamingo: a Visual Language Model for Few-Shot Learning",
/// 2022, Sec. 2.2 (tanh-gating, alpha initialized to 0).</para>
/// </remarks>
[LayerCategory(LayerCategory.Normalization)]
[LayerTask(LayerTask.Projection)]
[LayerProperty(IsTrainable = true, TestInputShape = "1, 4", TestConstructorArgs = "0.5")]
[ElementWiseShape(Note = "A learned scalar gate rescales values without changing any axis.")]
[AutoParameters]
public partial class TanhGateLayer<T> : LayerBase<T>
{
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _alpha;

    /// <inheritdoc />
    public override bool SupportsTraining => true;
    /// <summary>Construction state: kept so the generated clone factory can rebuild this layer.</summary>
    private readonly double _initialAlpha;

    /// <summary>Creates a gate whose pre-activation alpha starts at <paramref name="initialAlpha"/>.</summary>
    /// <param name="initialAlpha">The starting alpha. Flamingo uses 0, which closes the gate.</param>
    public TanhGateLayer(double initialAlpha = 0.0)
        : base([-1], [-1])
    {
        if (double.IsNaN(initialAlpha) || double.IsInfinity(initialAlpha))
            throw new ArgumentOutOfRangeException(nameof(initialAlpha), "The initial alpha must be finite.");
        _initialAlpha = initialAlpha;
        _alpha = new Tensor<T>([1]);
        _alpha[0] = NumOps.FromDouble(initialAlpha);
        RegisterTrainableParameter(_alpha, PersistentTensorRole.Weights);
    }

    /// <summary>The current gate value tanh(alpha).</summary>
    public T Gate => NumOps.FromDouble(Math.Tanh(NumOps.ToDouble(_alpha[0])));

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        return Engine.TensorMultiply(input, Engine.TensorTanh(_alpha));
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        var gradient = GetParameterGradients();
        if (gradient.Length == 1)
            _alpha[0] = NumOps.Subtract(_alpha[0], NumOps.Multiply(learningRate, gradient[0]));
        Engine.InvalidatePersistentTensor(_alpha);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }
}
