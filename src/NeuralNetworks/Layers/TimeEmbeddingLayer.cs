using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Represents a time embedding layer that encodes timesteps using sinusoidal embeddings for diffusion models.
/// </summary>
/// <remarks>
/// <para>
/// The time embedding layer converts scalar timesteps into high-dimensional embeddings using sinusoidal
/// functions, similar to positional encodings in transformers. This embedding is then projected through
/// a small MLP to produce the final time conditioning vector used in diffusion U-Net blocks.
/// </para>
/// <para><b>For Beginners:</b> In diffusion models, the network needs to know "what time step are we at?"
///
/// - At early timesteps (t near 0), images are clean and noise is minimal
/// - At late timesteps (t near T), images are mostly noise
/// - The network needs this information to know how much denoising to apply
///
/// This layer encodes the timestep number into a rich vector representation that:
/// 1. Uses sine and cosine functions at different frequencies (sinusoidal encoding)
/// 2. Passes through a small neural network (MLP) to learn task-specific representations
/// 3. Gets injected into every ResNet block of the U-Net
///
/// The sinusoidal encoding is inspired by transformer positional encodings:
/// - Low frequencies capture coarse time information
/// - High frequencies capture fine-grained time details
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Embedding)]
[LayerTask(LayerTask.PositionalEncoding)]
[LayerTask(LayerTask.TemporalProcessing)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 1", TestConstructorArgs = "8, 16")]
// Two INPUT forms, both handled explicitly by ForwardTraced: a bare vector of timesteps [batch]
// (`input.Rank == 1 ? input : ...`) and the column form [batch, 1] which it reshapes to [batch].
// The second axis of the rank-2 form is the scalar timestep itself, so it is a Features axis of
// width 1 rather than a sequence.
//
// The OUTPUT is rank 2 in BOTH cases - nothing reshapes it back - so a rank-1 input produces a
// rank-2 output. That is why OutputAxesFor below is hand-written: the generator derives axes by
// matching input roles at the SAME rank, which cannot express a rank change.
[TensorLayout(TensorAxis.Batch, Direction = TensorLayoutDirection.Input,
    Note = "Bare timestep vector; ForwardTraced takes the input.Rank == 1 branch.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input,
    Note = "Column form [batch, 1]; the trailing axis is the scalar timestep.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TimeEmbeddingLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// The embedding width is the layer's own <c>_outputDim</c> constructor argument, and the forward
    /// pass enforces it rather than merely passing it along: the MLP allocates
    /// <c>new Tensor&lt;T&gt;([batch, _outputDim])</c> and the second linear projection is
    /// <c>[outputDim, outputDim]</c>, so no input width can survive to the output.
    /// </para>
    /// <para>
    /// The sinusoidal encoding's <c>_embeddingDim</c> is deliberately NOT in this contract. It sizes an
    /// intermediate only - sin/cos are concatenated to <c>_embeddingDim</c> features and then consumed
    /// by <c>_linear1Weights: [embeddingDim, outputDim]</c> - so it is invisible from outside the layer.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_outputDim <= 0 || inputRank is not (1 or 2)) return null;

        // Identical for both accepted input ranks, because both funnel through the same
        // [batch] -> sinusoidal -> MLP path and neither restores the original rank.
        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputDim)),
        };
    }

    /// <summary>
    /// The dimension of the sinusoidal embedding before MLP projection.
    /// </summary>
    private readonly int _embeddingDim;

    /// <summary>
    /// The dimension of the output after MLP projection.
    /// </summary>
    private readonly int _outputDim;

    /// <summary>
    /// First linear layer weights: [embeddingDim, outputDim]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _linear1Weights;

    /// <summary>
    /// First linear layer biases: [outputDim]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _linear1Bias;

    /// <summary>
    /// Second linear layer weights: [outputDim, outputDim]
    /// </summary>
    private Tensor<T> _linear2Weights;

    /// <summary>
    /// Second linear layer biases: [outputDim]
    /// </summary>
    private Tensor<T> _linear2Bias;

    /// <summary>
    /// Gradient for first linear layer weights.
    /// </summary>
    [Scratch]
    private Tensor<T>? _linear1WeightsGradient;

    /// <summary>
    /// Gradient for first linear layer biases.
    /// </summary>
    [Scratch]
    private Tensor<T>? _linear1BiasGradient;

    /// <summary>
    /// Gradient for second linear layer weights.
    /// </summary>
    [Scratch]
    private Tensor<T>? _linear2WeightsGradient;

    /// <summary>
    /// Gradient for second linear layer biases.
    /// </summary>
    [Scratch]
    private Tensor<T>? _linear2BiasGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _linear1WeightsGradient = null; _linear1BiasGradient = null;
        _linear2WeightsGradient = null; _linear2BiasGradient = null;
    }

    [TrainableParameter(Role = PersistentTensorRole.Constant)]
    private Tensor<T> _frequencies;

    /// <summary>
    /// The frequencies in float, used for a narrow T (Half, BFloat16): rounded to Half, freq_i alone moves
    /// t * freq_i by up to a tenth of a radian at t = 999.
    /// </summary>
    private readonly Tensor<float>? _wideFrequencies;

    /// <summary>
    /// The maximum timestep value for scaling embeddings.
    /// </summary>
    private readonly T _maxTimestep;

    /// <summary>
    /// Initializes a new instance of the <see cref="TimeEmbeddingLayer{T}"/> class.
    /// </summary>
    /// <param name="embeddingDim">The dimension of the sinusoidal embedding (typically model_dim / 4).</param>
    /// <param name="outputDim">The dimension of the output embedding (typically model_dim * 4).</param>
    /// <param name="maxTimestep">Maximum timestep value for normalization. Default: 1000.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a time embedding layer with specified dimensions.
    ///
    /// Common configurations:
    /// - embeddingDim = 64, outputDim = 256 for small models
    /// - embeddingDim = 128, outputDim = 512 for medium models
    /// - embeddingDim = 320, outputDim = 1280 for Stable Diffusion scale
    ///
    /// The layer consists of:
    /// 1. Sinusoidal encoding: timestep -> [embeddingDim] features
    /// 2. Linear1 + SiLU: [embeddingDim] -> [outputDim]
    /// 3. Linear2: [outputDim] -> [outputDim]
    /// </para>
    /// </remarks>
    public TimeEmbeddingLayer(int embeddingDim, int outputDim, int maxTimestep = 1000)
        : base([1], [outputDim])
    {
        _embeddingDim = embeddingDim;
        _outputDim = outputDim;
        _maxTimestep = NumOps.FromDouble(maxTimestep);

        // Initialize weights using Xavier initialization
        var random = RandomHelper.CreateSeededRandom(42);
        double scale1 = Math.Sqrt(2.0 / (embeddingDim + outputDim));
        double scale2 = Math.Sqrt(2.0 / (outputDim + outputDim));

        _linear1Weights = new Tensor<T>([embeddingDim, outputDim]);
        _linear1Bias = Tensor<T>.CreateDefault([outputDim], NumOps.Zero);
        _linear2Weights = new Tensor<T>([outputDim, outputDim]);
        _linear2Bias = Tensor<T>.CreateDefault([outputDim], NumOps.Zero);

        // Frequencies are deterministic, persistent model state rather than trainable weights.
        // Initialize the real shape here for both execution paths. The old [1, 1] field initializer
        // made ForwardGpu's null-guard unreachable and silently reduced every GPU embedding to one
        // sin/cos frequency regardless of embeddingDim.
        int halfDim = embeddingDim / 2;
        double logMax = Math.Log(10000.0);
        // freq_i = exp(-ln(10000) * i / halfDim), formed in double and converted once: in a narrow T such as
        // Half, i * (-ln(10000) / halfDim) and its exponential would each round.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>())
        {
            _frequencies = halfDim == 0
                ? new Tensor<T>([0, 1])
                : Engine.Reshape(
                    Engine.TensorExp(Engine.TensorMultiplyScalar(
                        Engine.TensorArange<double>(0, halfDim, 1), -logMax / halfDim)),
                    [halfDim, 1]).Cast<T>();
            if (halfDim > 0 && (typeof(T) == typeof(Half) || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16)))
            {
                _wideFrequencies = Engine.Reshape(
                    Engine.TensorExp(Engine.TensorMultiplyScalar(
                        Engine.TensorArange<double>(0, halfDim, 1), -logMax / halfDim)),
                    [halfDim, 1]).Cast<float>();
            }
        }

        // Initialize weights with Xavier/Glorot
        var w1Raw = new double[embeddingDim * outputDim];
        for (int i = 0; i < w1Raw.Length; i++)
        {
            w1Raw[i] = (random.NextDouble() * 2 - 1) * scale1;
        }
        new Tensor<double>(w1Raw, [embeddingDim, outputDim]).Cast<T>().AsSpan().CopyTo(_linear1Weights.AsWritableSpan());

        var w2Raw = new double[outputDim * outputDim];
        for (int i = 0; i < w2Raw.Length; i++)
        {
            w2Raw[i] = (random.NextDouble() * 2 - 1) * scale2;
        }
        new Tensor<double>(w2Raw, [outputDim, outputDim]).Cast<T>().AsSpan().CopyTo(_linear2Weights.AsWritableSpan());

        // Register trainable parameters for GPU memory optimization
        RegisterTrainableParameter(_linear1Weights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_linear1Bias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_linear2Weights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_linear2Bias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_frequencies, PersistentTensorRole.Constant);
    }

    /// <summary>
    /// Computes sinusoidal embedding for the given timesteps.
    /// </summary>
    /// <param name="timesteps">Tensor of timesteps with shape [batch] or [batch, 1].</param>
    /// <returns>Sinusoidal embedding tensor with shape [batch, embeddingDim].</returns>
    private Tensor<T> ComputeSinusoidalEmbedding(Tensor<T> timesteps)
    {
        int batch = timesteps.Shape[0];
        var timestepColumn = Engine.Reshape(timesteps, [batch, 1]);

        // A narrow T (Half, BFloat16) forms the angles in float: a Half t * freq_i is off by up to a
        // quarter radian at t = 999. Timesteps and frequencies carry no gradient.
        Tensor<T> embedding;
        if (_wideFrequencies is not null)
        {
            var wideAngles = Engine.TensorMatMul(
                timestepColumn.Cast<float>(), Engine.TensorTranspose(_wideFrequencies));
            embedding = Engine.TensorConcatenate(
                [Engine.TensorSin(wideAngles), Engine.TensorCos(wideAngles)], axis: 1).Cast<T>();
        }
        else
        {
            var angles = Engine.TensorMatMul(
                timestepColumn,
                Engine.TensorTranspose(_frequencies));
            embedding = Engine.TensorConcatenate(
                [Engine.TensorSin(angles), Engine.TensorCos(angles)],
                axis: 1);
        }

        // For odd embedding widths, retain the historical zero-valued final feature while keeping
        // every timestep-dependent feature on the IEngine graph.
        if (embedding.Shape[1] != _embeddingDim)
        {
            var zeroColumn = Tensor<T>.CreateDefault([batch, 1], NumOps.Zero);
            embedding = Engine.TensorConcatenate([embedding, zeroColumn], axis: 1);
        }

        return embedding;
    }

    /// <summary>
    /// Performs the forward pass of the time embedding layer.
    /// </summary>
    /// <param name="input">Input tensor containing timesteps. Shape: [batch] or [batch, 1].</param>
    /// <returns>Time embedding tensor with shape [batch, outputDim].</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int batch = input.Shape[0];

        // Flatten if needed
        var timesteps = input.Rank == 1 ? input : Engine.Reshape(input, [batch]);

        // Step 1: Compute sinusoidal embedding
        var sinEmbed = ComputeSinusoidalEmbedding(timesteps);

        // Step 2: First linear layer + SiLU activation
        // sinEmbed: [batch, embeddingDim] @ _linear1Weights: [embeddingDim, outputDim] -> [batch, outputDim]
        var preActivation = Engine.TensorMatMul(sinEmbed, _linear1Weights);
        var bias1Broadcast = Engine.Reshape(_linear1Bias, [1, _outputDim]);
        preActivation = Engine.TensorAdd(preActivation, bias1Broadcast);

        // Swish is the SiLU activation and records its VJP through IEngine.
        var hidden = Engine.Swish(preActivation);

        // Step 3: Second linear layer
        // hidden: [batch, outputDim] @ _linear2Weights: [outputDim, outputDim] -> [batch, outputDim]
        var output = Engine.TensorMatMul(hidden, _linear2Weights);
        var bias2Broadcast = Engine.Reshape(_linear2Bias, [1, _outputDim]);
        output = Engine.TensorAdd(output, bias2Broadcast);

        return output;
    }

    /// <summary>
    /// Updates the parameters of the layer using the calculated gradients.
    /// </summary>
    /// <param name="learningRate">The learning rate to use for the parameter updates.</param>
    public override void UpdateParameters(T learningRate)
    {
        if (_linear1WeightsGradient == null || _linear1BiasGradient == null ||
            _linear2WeightsGradient == null || _linear2BiasGradient == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        Engine.TensorSubtractInPlace(_linear1Weights, Engine.TensorMultiplyScalar(_linear1WeightsGradient, learningRate));
        Engine.TensorSubtractInPlace(_linear1Bias, Engine.TensorMultiplyScalar(_linear1BiasGradient, learningRate));
        Engine.TensorSubtractInPlace(_linear2Weights, Engine.TensorMultiplyScalar(_linear2WeightsGradient, learningRate));
        Engine.TensorSubtractInPlace(_linear2Bias, Engine.TensorMultiplyScalar(_linear2BiasGradient, learningRate));

        // Notify GPU that tensor data has changed
        Engine.InvalidatePersistentTensor(_linear1Weights);
        Engine.InvalidatePersistentTensor(_linear1Bias);
        Engine.InvalidatePersistentTensor(_linear2Weights);
        Engine.InvalidatePersistentTensor(_linear2Bias);
    }

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    public override void ResetState()
    {
        _linear1WeightsGradient = null;
        _linear1BiasGradient = null;
        _linear2WeightsGradient = null;
        _linear2BiasGradient = null;
    }
}
