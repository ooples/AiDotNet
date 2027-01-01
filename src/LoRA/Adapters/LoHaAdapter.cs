using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// LoHa (Low-Rank Hadamard Product Adaptation) adapter for parameter-efficient fine-tuning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// LoHa (FedPara, Hyeon-Woo et al. 2022; LyCORIS; peft <c>LoHaConfig</c>) combines two low-rank
/// products with an element-wise Hadamard product (⊙):
/// <c>ΔW = ((A1 B1) ⊙ (A2 B2)) * alpha / r</c>
/// with <c>A1, A2: input × r</c> and <c>B1, B2: r × output</c> (input-major, like <see cref="DenseLayer{T}"/>).
/// The Hadamard product of two rank-r matrices has rank up to r², so LoHa reaches a higher effective
/// rank than LoRA for the same <c>2r(input + output)</c> trainable values.
/// </para>
/// <para><b>Initialization:</b> as in peft, A1, B1 and A2 are drawn from N(0, 0.1²) and B2 starts at
/// zero, so <c>ΔW = 0</c> and the wrapped layer starts exactly equal to the base layer.
/// </para>
/// <para><b>For Beginners:</b> LoHa is a variant of LoRA. Standard LoRA learns one low-rank update
/// <c>A B</c>; LoHa learns two of them and multiplies them element by element. That product can
/// express richer weight changes (higher rank) with the same small number of trainable values.
///
/// Example: A 100×100 weight matrix with rank=8
/// - Standard LoRA: 8×100 + 100×8 = 1,600 parameters (rank ≤ 8)
/// - LoHa: 2 × 8 × (100 + 100) = 3,200 parameters (rank ≤ 64)
/// </para>
/// </remarks>
[AutoParameters]
public partial class LoHaAdapter<T> : LoRAAdapterBase<T>
{
    /// <summary>
    /// Left factors of the two Hadamard terms, A1 and A2, each [inputSize, rank].
    /// </summary>
    [TrainableParameter]
    private readonly Tensor<T>[] _matricesA;

    /// <summary>
    /// Right factors of the two Hadamard terms, B1 and B2, each [rank, outputSize] (B2 is zero at init).
    /// </summary>
    [TrainableParameter]
    private readonly Tensor<T>[] _matricesB;

    /// <summary>
    /// Computed scaling factor (alpha / rank) used during forward pass.
    /// </summary>
    private readonly T _scaling;

    /// <summary>
    /// Initializes a new LoHa adapter wrapping an existing layer.
    /// </summary>
    /// <param name="baseLayer">The layer to adapt with LoHa.</param>
    /// <param name="rank">The rank of each of the two low-rank factors.</param>
    /// <param name="alpha">The LoHa scaling factor (defaults to rank if negative).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training.</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the base layer doesn't have 1D input/output shapes.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a LoHa adapter for any layer with 1D input/output.
    ///
    /// Parameters:
    /// - baseLayer: The layer you want to make more efficient to fine-tune
    /// - rank: The rank of each low-rank factor (the update can reach rank × rank)
    /// - alpha: How strong the LoHa adaptation is (typically same as rank)
    /// - freezeBaseLayer: Whether to lock the original layer's weights (usually true for efficiency)
    /// </para>
    /// </remarks>
    public LoHaAdapter(ILayer<T> baseLayer, int rank, double alpha = -1, bool freezeBaseLayer = true)
        : base(
            baseLayer,
            rank,
            alpha,
            freezeBaseLayer,
            usesStandardLoRAParameters: false)
    {
        // Validate base layer has single-dimensional input/output
        if (baseLayer.GetInputShape().Length != 1 || baseLayer.GetOutputShape().Length != 1)
        {
            throw new ArgumentException("LoHaAdapter only supports layers with 1D input/output shapes", nameof(baseLayer));
        }

        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // Calculate scaling
        _scaling = NumOps.Divide(_loraLayer.Alpha, NumOps.FromDouble(rank));

        // peft LoHa init: w1a, w1b, w2a ~ N(0, 0.1^2), w2b = 0, so ΔW = 0 at init.
        T std = NumOps.FromDouble(0.1);
        _matricesA = new[]
        {
            OwnedRandomNormal(new[] { inputSize, rank }, std),
            OwnedRandomNormal(new[] { inputSize, rank }, std),
        };
        _matricesB = new[]
        {
            OwnedRandomNormal(new[] { rank, outputSize }, std),
            new Tensor<T>([rank, outputSize]),
        };

        // The base capability declaration excludes the unused standard LoRA child; the generated
        // parameter surface owns the factors in order A1, A2, B1, B2.
    }

    /// <summary>
    /// A freshly allocated tensor (owned by this adapter) filled with N(0, std^2) values.
    /// </summary>
    private Tensor<T> OwnedRandomNormal(int[] shape, T std)
    {
        var owned = new Tensor<T>(shape);
        Engine.TensorRandomNormal<T>(shape, NumOps.Zero, std).AsSpan().CopyTo(owned.AsWritableSpan());
        return owned;
    }

    /// <summary>
    /// Performs the forward pass through both base layer and LoHa adaptation.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>base_layer(input) + input × ΔW.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        Tensor<T> baseOutput = _baseLayer.Forward(input);
        Tensor<T> lohaDelta = ComputeLoHaDelta(AdapterInput(input));
        return Engine.TensorAdd(baseOutput, Engine.Reshape(lohaDelta, baseOutput._shape));
    }

    /// <summary>
    /// Computes <c>input × ΔW</c> for an input of shape [batchSize, inputSize].
    /// </summary>
    private Tensor<T> ComputeLoHaDelta(Tensor<T> input)
    {
        int inputSize = input.Shape[input.Shape.Length - 1];
        int batchSize = input.Length / inputSize; // every row of a batch, and every step of a sequence
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        Tensor<T> inputTensor = Engine.Reshape(input, [batchSize, inputSize]);
        Tensor<T> delta = Engine.TensorMatMul(inputTensor, ComputeDeltaWeights());
        return delta.Reshape(batchSize, outputSize);
    }

    /// <summary>
    /// The input-major weight delta <c>((A1 B1) ⊙ (A2 B2)) * scaling</c>, shape [inputSize, outputSize].
    /// </summary>
    private Tensor<T> ComputeDeltaWeights()
    {
        Tensor<T> first = Engine.TensorMatMul(_matricesA[0], _matricesB[0]);
        Tensor<T> second = Engine.TensorMatMul(_matricesA[1], _matricesB[1]);
        return Engine.TensorMultiplyScalar(Engine.TensorMultiply(first, second), _scaling);
    }

    /// <summary>
    /// Updates the base layer when it is not frozen. The LoHa factors are registered trainable
    /// tensors and are updated by the optimizer from their tape gradients.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    public override void UpdateParameters(T learningRate)
    {
        if (!_freezeBaseLayer)
        {
            _baseLayer.UpdateParameters(learningRate);
        }
    }

    /// <summary>
    /// Merges the LoHa adaptation into the base layer and returns the merged layer.
    /// </summary>
    /// <returns>A new DenseLayer/FullyConnectedLayer with ΔW added to the base weights.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the base layer type is not DenseLayer or FullyConnectedLayer.</exception>
    public override ILayer<T> MergeToOriginalLayer()
    {
        // Support both DenseLayer and FullyConnectedLayer
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase == null && fcBase == null)
        {
            throw new InvalidOperationException("LoHaAdapter only supports DenseLayer or FullyConnectedLayer base layers");
        }

        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        Matrix<T> lohaDelta = ComputeDeltaWeights().ToMatrix();

        Vector<T> baseParams = _baseLayer.GetParameters();
        int weightCount = inputSize * outputSize;

        // FullyConnectedLayer stores its weights output-major ([output, input]) and DenseLayer
        // input-major, so FullyConnectedLayer uses the transpose. Biases are kept unchanged.
        bool isOutputMajor = _baseLayer is FullyConnectedLayer<T>;
        Vector<T> mergedParams = AddFlatWeightsToParameters(
            baseParams, isOutputMajor ? lohaDelta.Transpose() : lohaDelta, weightCount);

        return CreateMergedLayerWithClone(mergedParams);
    }

    /// <summary>
    /// Resets the internal state of the base layer.
    /// </summary>
    public override void ResetState()
    {
        _baseLayer.ResetState();
    }
}
