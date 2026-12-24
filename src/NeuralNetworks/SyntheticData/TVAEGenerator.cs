using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regularization;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Tabular Variational Autoencoder (TVAE) for generating synthetic tabular data.
/// </summary>
/// <remarks>
/// <para>
/// TVAE applies the VAE framework to tabular data with the same VGM preprocessing as CTGAN:
/// - <b>Encoder</b>: Maps transformed data row to latent distribution parameters (mean, logvar)
/// - <b>Reparameterization</b>: z = mean + exp(0.5 * logvar) * epsilon (epsilon ~ N(0,1))
/// - <b>Decoder</b>: Reconstructs the transformed data from the latent code
/// - <b>ELBO Loss</b>: Reconstruction loss (per-column cross-entropy/MSE) + KL divergence
/// </para>
/// <para>
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Engine-based tensor operations for CPU/GPU acceleration
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> TVAE works like a compression algorithm that can also generate new data:
///
/// <b>Training (learning to compress and decompress):</b>
/// <code>
/// Data row --&gt; [Encoder] --&gt; (mean, variance) --&gt; sample z --&gt; [Decoder] --&gt; reconstructed row
///                                                                            |
///                                                            Compare with original --&gt; loss
/// </code>
///
/// <b>Generation (creating new data):</b>
/// <code>
/// Random noise z ~ N(0,1) --&gt; [Decoder] --&gt; new synthetic row --&gt; inverse transform
/// </code>
///
/// The key insight is that the latent space is regularized to be Gaussian,
/// so we can sample random points from it and decode them into realistic rows.
///
/// If you provide custom layers in the architecture, those will be used directly
/// for the encoder network. If not, the network creates industry-standard
/// TVAE layers based on the original research paper specifications.
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputFeatures: 10,
///     outputSize: 10
/// );
/// var options = new TVAEOptions&lt;double&gt;
/// {
///     EncoderDimensions = new[] { 128, 128 },
///     DecoderDimensions = new[] { 128, 128 },
///     LatentDimension = 128,
///     Epochs = 300
/// };
/// var tvae = new TVAEGenerator&lt;double&gt;(architecture, options);
/// tvae.Fit(data, columns, epochs: 300);
/// var synthetic = tvae.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "Modeling Tabular Data using Conditional GAN" (Xu et al., NeurIPS 2019)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Modeling Tabular Data using Conditional GAN",
    "https://arxiv.org/abs/1907.00503",
    Year = 2019,
    Authors = "Lei Xu, Maria Skoularidou, Alfredo Cuesta-Infante, Kalyan Veeramachaneni")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3,
                Source = "Xu et al. 2019, Sec. 4.4: TVAE is trained using Adam with learning rate 1e-3.")]
public partial class TVAEGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>
{
    private readonly TVAEOptions<T> _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private TabularDataTransformer<T>? _transformer;
    private int _dataWidth;
    private Random _random;

    // Encoder layers (the forward iterates this typed list; all sub-networks are
    // ALSO registered in the shared Layers collection so the tape-training
    // parameter collection / optimizer sees encoder + heads + decoder together).
    private readonly List<ILayer<T>> _encoderLayers = new();

    // Mean and logvar projection heads (auxiliary, used when not using custom layers)
    // Custom layers produce concatenated 2*latentDim output; default layers use separate heads
    private FullyConnectedLayer<T>? _meanLayer;
    private FullyConnectedLayer<T>? _logVarLayer;

    // Decoder layers (auxiliary, not user-overridable)
    private readonly List<ILayer<T>> _decoderLayers = new();

    // Whether custom layers are being used (changes encoder output handling)
    private bool _usingCustomLayers;

    /// <summary>
    /// The decoder's learned per-output standard deviation (ctgan <c>Decoder.sigma</c>, initialized to 0.1 and kept in
    /// [0.01, 1]). The continuous normalized values are Gaussian with this scale: it weighs their reconstruction term
    /// and is the noise added to them when sampling.
    /// </summary>
    [TrainableParameter]
    private Tensor<T> _sigma = InitialSigma(1);

    private const double InitialSigmaValue = 0.1;
    private const double MinSigma = 0.01;
    private const double MaxSigma = 1.0;

    /// <summary>
    /// Gets the TVAE-specific options.
    /// </summary>
    public new TVAEOptions<T> Options => _options;

    /// <summary>
    /// Initializes a new TVAE generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">TVAE-specific options for encoder and decoder configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates a TVAE network based on the architecture you provide.
    ///
    /// If you provide custom layers in the architecture, those will be used directly
    /// for the encoder network. If not, the network will create industry-standard
    /// TVAE encoder layers based on the original research paper specifications.
    ///
    /// Example usage:
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputFeatures: 10,
    ///     outputSize: 10
    /// );
    /// var options = new TVAEOptions&lt;double&gt; { LatentDimension = 128 };
    /// var tvae = new TVAEGenerator&lt;double&gt;(architecture, options);
    /// </code>
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TVAEGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public TVAEGenerator(NeuralNetworkArchitecture<T> architecture,
        TVAEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TVAEOptions<T>()).MaxGradNorm)
    {
        _options = options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer ?? CreateOptimizer();

        int? seed = _options.Seed;
        _random = LayerInitializationSeedScope.CreateComponentRandom(seed);

        InitializeLayers();
    }

    // torch.optim.Adam(..., weight_decay): the pull towards zero is part of the gradient, for the weights and sigma alike.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer()
    {
        var settings = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        };
        if (_options.WeightDecay > 0)
        {
            settings.Regularization = new L2Regularization<T, Tensor<T>, Tensor<T>>(
                new RegularizationOptions { Strength = _options.WeightDecay, L1Ratio = 0.0 });
        }

        return PaperOptimizerFactory.VerifyHandBuilt(this, new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, settings));
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the layers of the TVAE network based on the provided architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method either uses custom layers provided in the architecture or creates
    /// default TVAE encoder layers following the original paper specifications.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the encoder network structure:
    /// - If you provided custom layers, those are used for the encoder
    /// - Otherwise, it creates the standard TVAE encoder architecture
    ///
    /// The decoder is always created internally and is not user-overridable.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        _encoderLayers.Clear();
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user for the encoder
            _encoderLayers.AddRange(Architecture.Layers);
            _usingCustomLayers = true;

            // Create separate mean and logvar projection heads for custom layers
            var identity = new IdentityActivation<T>() as IActivationFunction<T>;
            _meanLayer = new FullyConnectedLayer<T>(_options.LatentDimension, identity);
            _logVarLayer = new FullyConnectedLayer<T>(_options.LatentDimension, identity);
        }
        else
        {
            // Create default encoder layers
            // Default encoder outputs 2*latentDim (mean+logvar concatenated)
            int inputDim = Architecture.CalculatedInputSize;
            _encoderLayers.AddRange(LayerHelper<T>.CreateDefaultTVAEEncoderLayers(
                inputDim, _options.LatentDimension, _options.EncoderDimensions));
            _usingCustomLayers = false;
        }

        // Create default decoder layers (always internal, not user-overridable)
        _decoderLayers.Clear();
        _decoderLayers.AddRange(LayerHelper<T>.CreateDefaultTVAEDecoderLayers(
            _options.LatentDimension, Architecture.OutputSize, _options.DecoderDimensions));
        _sigma = InitialSigma(Math.Max(1, Architecture.OutputSize));

        RegisterAllLayers();
    }

    /// <summary>
    /// Rebuilds encoder and decoder layers with actual data dimensions discovered during Fit().
    /// </summary>
    private void RebuildLayersWithActualDimensions(int dataWidth)
    {
        if (!_usingCustomLayers)
        {
            _encoderLayers.Clear();
            _encoderLayers.AddRange(LayerHelper<T>.CreateDefaultTVAEEncoderLayers(
                dataWidth, _options.LatentDimension, _options.EncoderDimensions));
        }
        else
        {
            // For custom layers, rebuild the projection heads with actual latent dimension
            var identity = new IdentityActivation<T>() as IActivationFunction<T>;
            _meanLayer = new FullyConnectedLayer<T>(_options.LatentDimension, identity);
            _logVarLayer = new FullyConnectedLayer<T>(_options.LatentDimension, identity);
        }

        // Always rebuild decoder with actual dimensions
        _decoderLayers.Clear();
        _decoderLayers.AddRange(LayerHelper<T>.CreateDefaultTVAEDecoderLayers(
            _options.LatentDimension, dataWidth, _options.DecoderDimensions));
        _sigma = InitialSigma(dataWidth);

        RegisterAllLayers();
    }

    /// <summary>
    /// Registers every trainable sub-network (encoder, mean/logvar heads, decoder)
    /// in the shared <see cref="NeuralNetworkBase{T}.Layers"/> collection in a
    /// stable order so the tape-based training parameter collection and
    /// GetParameters/GetParameterGradients/UpdateParameters see the full set.
    /// The forward pass uses the typed lists (<see cref="_encoderLayers"/> /
    /// <see cref="_decoderLayers"/>), not Layers, so encoder and decoder stay
    /// distinct stages.
    /// </summary>
    private void RegisterAllLayers()
    {
        Layers.Clear();
        Layers.AddRange(_encoderLayers);
        if (_meanLayer is not null) Layers.Add(_meanLayer);
        if (_logVarLayer is not null) Layers.Add(_logVarLayer);
        Layers.AddRange(_decoderLayers);
    }

    #endregion

    #region Neural Network Methods (GANDALF Pattern)

    /// <summary>
    /// Runs the encoder forward pass to produce latent distribution parameters.
    /// </summary>
    /// <param name="input">The input tensor (transformed data row).</param>
    /// <returns>The encoder output tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This takes a data row and compresses it into a latent representation.
    /// The output is either 2*latentDim (concatenated mean+logvar) for default layers, or
    /// a hidden representation that gets projected into mean and logvar by separate heads.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        EnsureSizedForInput(input);

        // Deterministic VAE reconstruction: encode, take the latent MEAN (no
        // sampling, so Predict is deterministic), decode, apply per-column output
        // activations. Sampling-based generation lives in Generate().
        var (mean, _) = EncoderForward(input);
        var raw = DecoderForward(mean);
        return ApplyOutputActivations(raw);
    }

    /// <summary>
    /// When the generator has not yet been fitted (e.g. the generated ModelFamily
    /// tests call Train()/Predict() directly), adapt the encoder/decoder layout to
    /// the actual input width so the model is a valid network for any 1-D input.
    /// Once fitted, the width is fixed by the TabularDataTransformer.
    /// </summary>
    private void EnsureSizedForInput(Tensor<T> input)
    {
        // The row width is the last axis: a training batch is [batch, width].
        int width = input.Rank == 0 ? input.Length : input.Shape[input.Rank - 1];
        if (!IsFitted && width != _dataWidth)
        {
            _dataWidth = width;
            BuildFromConstructionSequence(() => RebuildLayersWithActualDimensions(_dataWidth));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    #endregion

    #region ISyntheticTabularGenerator<T> Implementation

    /// <inheritdoc />
    protected override int DefaultEpochs => _options.Epochs;

    /// <inheritdoc />
    protected override SyntheticDataGeneratorOptions<T> GeneratorOptions => _options;

    /// <inheritdoc />
    protected override void FitInternal(
        Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs, CancellationToken cancellationToken)
    {
        // Step 1: Fit transformer (same VGM + one-hot as CTGAN)
        _transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
        _transformer.Fit(data, columns);
        _dataWidth = _transformer.TransformedWidth;

        // Step 2: Transform data
        var transformedData = _transformer.Transform(data);

        // Step 3: Rebuild layers with actual data dimensions
        BuildFromConstructionSequence(() => RebuildLayersWithActualDimensions(_dataWidth));

        // Step 4: Training loop
        var rows = Tensor<T>.FromMatrix(transformedData);
        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                TrainEpoch(rows);
            }
        }
        finally
        {
            SetTrainingMode(false);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> GenerateInternal(int numSamples, Vector<T>? conditionColumn, Vector<T>? conditionValue)
    {
        if (_transformer is null)
        {
            throw new InvalidOperationException("Generator must be fitted before generating data. Call Fit() first.");
        }

        // ctgan TVAE.sample: decode z ~ N(0, I), tanh / softmax per span, then draw each continuous normalized value
        // from N(tanh(output), sigma) before the inverse transform.
        // Decoded in batches of BatchSize rows, as ctgan samples, so the decoder's activations stay bounded.
        var noiseScale = Engine.Reshape(
            Engine.TensorMultiply(ClampedSigma(), ContinuousValueMask(_dataWidth)), new[] { 1, _dataWidth });
        int chunk = Math.Max(1, _options.BatchSize);
        var chunks = new List<Tensor<T>>((numSamples + chunk - 1) / chunk);
        for (int start = 0; start < numSamples; start += chunk)
        {
            int count = Math.Min(chunk, numSamples - start);
            var z = new Tensor<T>(new[] { count, _options.LatentDimension });
            FillStandardNormal(z);
            var activated = ApplyOutputActivations(DecoderForward(z));
            var noise = new Tensor<T>(activated._shape);
            FillStandardNormal(noise);
            chunks.Add(Engine.TensorAdd(activated, Engine.TensorMultiply(noise, noiseScale)));
        }

        if (chunks.Count == 0) return _transformer.InverseTransform(new Matrix<T>(0, _dataWidth));
        var sampled = chunks.Count == 1 ? chunks[0] : Engine.TensorConcatenate(chunks.ToArray(), 0);
        return _transformer.InverseTransform(sampled.ToMatrix());
    }

    #endregion

    #region Forward Passes

    /// <summary>
    /// Encoder forward pass: produces mean and logvar for the latent distribution.
    /// For default layers, the last layer outputs 2*latentDim which is split.
    /// For custom layers, separate mean/logvar heads project from the encoder output.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T> LogVar) EncoderForward(Tensor<T> input)
    {
        var current = input;
        foreach (var layer in _encoderLayers)
        {
            current = layer.Forward(current);
        }

        if (_usingCustomLayers)
        {
            // Custom layers: use separate projection heads
            var mean = _meanLayer is not null ? _meanLayer.Forward(current) : current;
            var logVar = _logVarLayer is not null ? _logVarLayer.Forward(current) : current;
            return (mean, logVar);
        }
        else
        {
            // Default layers: last layer outputs 2*latentDim, split into mean and logvar
            return SplitEncoderOutput(current);
        }
    }

    /// <summary>
    /// Splits the encoder output tensor into mean and logvar halves, using
    /// tape-connected <see cref="NeuralNetworkBase{T}.Engine"/> slices so the
    /// reparameterization gradient flows back into the encoder.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T> LogVar) SplitEncoderOutput(Tensor<T> encoderOutput)
    {
        int latentDim = _options.LatentDimension;
        int axis = encoderOutput.Rank - 1;
        var mean = Engine.TensorNarrow(encoderOutput, axis, 0, latentDim);
        var logVar = Engine.TensorNarrow(encoderOutput, axis, latentDim, latentDim);
        return (mean, logVar);
    }

    /// <summary>
    /// Reparameterization trick: z = mean + exp(0.5 * logVar) ⊙ epsilon, computed
    /// with tape-connected <see cref="NeuralNetworkBase{T}.Engine"/> ops (epsilon is
    /// a sampled constant leaf) so gradients flow into mean and logVar. This is the
    /// standard low-variance VAE gradient estimator (Kingma &amp; Welling, 2014).
    /// </summary>
    private Tensor<T> Reparameterize(Tensor<T> mean, Tensor<T> logVar)
    {
        // Declared as a per-step draw so the fused compiled plan redraws epsilon on every replay; drawn with a host
        // loop alone, the plan would reuse the first step's epsilon for the whole run.
        var eps = AiDotNet.Training.CompiledStepRandom<T>.Draw(mean._shape, FillStandardNormal);

        // std = exp(0.5 * logVar); z = mean + std ⊙ eps
        var std = Engine.TensorExp(Engine.TensorMultiplyScalar(logVar, NumOps.FromDouble(0.5)));
        return Engine.TensorAdd(mean, Engine.TensorMultiply(std, eps));
    }

    /// <summary>
    /// Decoder forward pass: reconstructs data from latent code z.
    /// </summary>
    private Tensor<T> DecoderForward(Tensor<T> z)
    {
        var current = z;
        foreach (var layer in _decoderLayers)
        {
            current = layer.Forward(current);
        }
        return current;
    }

    #endregion

    #region Training

    /// <summary>
    /// One epoch as ctgan trains it: the rows in a fresh random order, one optimizer step per batch of
    /// <see cref="TVAEOptions{T}.BatchSize"/> rows (the last batch keeps the remainder), each on the batch-mean loss.
    /// </summary>
    private void TrainEpoch(Tensor<T> rows)
    {
        int rowCount = rows.Shape[0];
        int batchSize = Math.Max(1, Math.Min(_options.BatchSize, rowCount));
        var order = Enumerable.Range(0, rowCount).OrderBy(_ => _random.Next()).ToArray();
        for (int start = 0; start < rowCount; start += batchSize)
        {
            int count = Math.Min(batchSize, rowCount - start);
            var indices = new int[count];
            Array.Copy(order, start, indices, 0, count);
            ElboStep(Engine.TensorIndexSelect(rows, new Tensor<int>(indices, new[] { count }), 0));
        }
    }

    /// <summary>
    /// Runs one tape-connected ELBO optimization step on a batch of transformed rows ([batch, width], or one
    /// row): encode → reparameterize → decode, then the negative ELBO of
    /// <see cref="ComputeElboLossTape"/> backpropagated through the encoder, the decoder and the decoder's sigma,
    /// and sigma clamped to [0.01, 1] after the step as ctgan does.
    /// </summary>
    private void ElboStep(Tensor<T> input)
    {
        EnsureSizedForInput(input);

        // GPU-RESIDENT fast path — encoder + reparam + decoder + composite
        // (recon + KL) loss all captured on the fused plan. Reparam re-samples
        // per replay via the closure so training remains stochastic.
        var trainableLayers = Layers.OfType<ITrainableLayer<T>>().ToList();
        if (trainableLayers.Count > 0)
        {
            Tensor<T> Fwd(Tensor<T> inp)
            {
                var (m, lv) = EncoderForward(inp);
                var zz = Reparameterize(m, lv);
                return DecoderForward(zz);
            }
            Tensor<T> Loss(Tensor<T> rawOutput, Tensor<T> target)
            {
                // Re-run encoder to get fresh mean/logVar for the KL term.
                var (m, lv) = EncoderForward(target);
                return ComputeElboLossTape(rawOutput, target, m, lv);
            }
            if (AiDotNet.Training.FusedTrainingStep<T>.TryStep(
                    trainableLayers, input, input,
                    forward: Fwd, computeLoss: Loss,
                    optimizer: ResolveCustomStepOptimizer(_optimizer),
                    out T _,
                    extraTensors: new[] { _sigma },
                    owner: this))
            {
                ClampSigma();
                return;
            }
        }

        DistributedCoordinator?.EnsureInitialParametersSynchronized(
            CollectModelTrainableTensors(),
            InvalidateLayerWeightCaches);
        using (var tape = new GradientTape<T>())
        {
            var (mean, logVar) = EncoderForward(input);
            var z = Reparameterize(mean, logVar);
            var rawOutput = DecoderForward(z);
            var loss = ComputeElboLossTape(rawOutput, input, mean, logVar);
            BackwardAndStepOnPrecomputedLoss(tape, loss, _optimizer);
        }

        ClampSigma();
    }

    private static Tensor<T> InitialSigma(int width)
    {
        var sigma = new Tensor<T>(new[] { width });
        sigma.Fill(AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>().FromDouble(InitialSigmaValue));
        return sigma;
    }

    private Tensor<T> ClampedSigma()
        => Engine.TensorClamp(_sigma, NumOps.FromDouble(MinSigma), NumOps.FromDouble(MaxSigma));

    /// <summary>ctgan: <c>decoder.sigma.data.clamp_(0.01, 1.0)</c> after every optimizer step.</summary>
    private void ClampSigma()
    {
        ClampedSigma().AsSpan().CopyTo(_sigma.AsWritableSpan());
        Engine.InvalidatePersistentTensor(_sigma);
    }

    /// <summary>1 at each continuous normalized value of a transformed row, 0 at mode indicators and one-hots.</summary>
    private Tensor<T> ContinuousValueMask(int width)
    {
        var mask = new Tensor<T>(new[] { width });
        if (_transformer is null) return mask;
        var parts = new List<Tensor<T>>();
        var one = Engine.TensorAddScalar(new Tensor<T>(new[] { 1 }), NumOps.One);
        int idx = 0;
        for (int col = 0; col < Columns.Count && idx < width; col++)
        {
            var transform = _transformer.GetTransformInfo(col);
            if (transform.IsContinuous)
            {
                parts.Add(one);
                if (transform.Width > 1) parts.Add(new Tensor<T>(new[] { transform.Width - 1 }));
            }
            else
            {
                parts.Add(new Tensor<T>(new[] { transform.Width }));
            }

            idx += transform.Width;
        }

        if (idx < width) parts.Add(new Tensor<T>(new[] { width - idx }));
        if (parts.Count == 0) return mask;
        var joined = Engine.TensorConcatenate(parts.ToArray(), 0);
        return joined.Length == width ? joined : Engine.TensorNarrow(joined, 0, 0, width);
    }

    /// <summary>
    /// Computes the tape-connected negative ELBO: per-column reconstruction loss
    /// (a Gaussian with the learned sigma for the continuous normalized value,
    /// softmax + cross-entropy for mode indicators and categorical one-hots — the
    /// CTGAN/TVAE loss of Xu et al. 2019) scaled by
    /// <see cref="TVAEOptions{T}.LossWeight"/> (ctgan's loss_factor, 2 by default),
    /// plus the standard Gaussian KL divergence to the N(0,I) prior, averaged over the batch.
    /// </summary>
    private Tensor<T> ComputeElboLossTape(Tensor<T> rawOutput, Tensor<T> target, Tensor<T> mean, Tensor<T> logVar)
    {
        // ctgan tvae._loss_function on a [batch, width] batch (one row is a batch of one):
        //   continuous value: sum_b (x - tanh(r))^2 / (2 sigma^2) + batch * log(sigma)
        //   mode indicators and one-hots: summed softmax cross-entropy
        //   loss = (LossWeight * sum of the above + KL) / batch.
        int width = rawOutput.Shape[rawOutput.Rank - 1];
        var raw = rawOutput.Rank == 2 ? rawOutput : Engine.Reshape(rawOutput, new[] { rawOutput.Length / width, width });
        var tgt = target.Rank == 2 ? target : Engine.Reshape(target, new[] { target.Length / width, width });
        int batch = raw.Shape[0];
        var sigma = _sigma.Length == width ? ClampedSigma() : null;
        T two = NumOps.FromDouble(2.0);
        T batchCount = NumOps.FromDouble(batch);

        Tensor<T>? recon = null;
        int idx = 0;
        if (_transformer is not null)
        {
            for (int col = 0; col < Columns.Count && idx < width; col++)
            {
                var transform = _transformer.GetTransformInfo(col);
                if (transform.IsContinuous)
                {
                    var diff = Engine.TensorSubtract(
                        Engine.TensorTanh(Engine.TensorNarrow(raw, 1, idx, 1)), Engine.TensorNarrow(tgt, 1, idx, 1));
                    var squared = ReduceToScalar(Engine.TensorSquare(diff));
                    if (sigma is null)
                    {
                        recon = AddScalarLoss(recon, squared);
                    }
                    else
                    {
                        var std = Engine.TensorNarrow(sigma, 0, idx, 1);
                        var twoVar = Engine.TensorMultiplyScalar(Engine.TensorSquare(std), two);
                        recon = AddScalarLoss(recon, Engine.TensorDivide(squared, twoVar));
                        recon = AddScalarLoss(recon,
                            Engine.TensorMultiplyScalar(Engine.TensorLog(std), batchCount));
                    }

                    idx++;

                    // Mode indicators: softmax + cross-entropy.
                    int numModes = transform.Width - 1;
                    if (numModes > 0)
                    {
                        recon = AddScalarLoss(recon, SoftmaxCrossEntropy(raw, tgt, idx, numModes));
                        idx += numModes;
                    }
                }
                else
                {
                    // Categorical one-hot: softmax + cross-entropy.
                    recon = AddScalarLoss(recon, SoftmaxCrossEntropy(raw, tgt, idx, transform.Width));
                    idx += transform.Width;
                }
            }
        }

        if (recon is null)
            throw new InvalidOperationException("TVAE's loss needs the fitted columns of a table. Call Fit first.");
        recon = Engine.TensorMultiplyScalar(recon, NumOps.FromDouble(_options.LossWeight));

        // KL(N(mean, exp(logVar)) || N(0, I)) = -0.5 * Σ(1 + logVar - mean² - exp(logVar)).
        var meanSq = Engine.TensorSquare(mean);
        var expLogVar = Engine.TensorExp(logVar);
        var klTerm = Engine.TensorSubtract(
            Engine.TensorSubtract(Engine.TensorAddScalar(logVar, NumOps.One), meanSq),
            expLogVar);
        var kl = Engine.TensorMultiplyScalar(ReduceToScalar(klTerm), NumOps.FromDouble(-0.5));

        return Engine.TensorMultiplyScalar(Engine.TensorAdd(recon, kl), NumOps.FromDouble(1.0 / batch));
    }

    /// <summary>Tape-connected softmax cross-entropy −Σ target·log(softmax(raw_slice)) over a column slice.</summary>
    private Tensor<T> SoftmaxCrossEntropy(Tensor<T> raw, Tensor<T> tgt, int start, int count)
    {
        if (count <= 0) return ReduceToScalar(Engine.TensorNarrow(raw, 1, start, 0));
        var rawSlice = Engine.TensorNarrow(raw, 1, start, count);
        var tgtSlice = Engine.TensorNarrow(tgt, 1, start, count);
        var logProbs = Engine.TensorLogSoftmax(rawSlice, axis: -1);
        return Engine.TensorNegate(ReduceToScalar(Engine.TensorMultiply(tgtSlice, logProbs)));
    }

    /// <summary>Reduces a tensor to a scalar [1] by summing all elements (tape-connected).</summary>
    private Tensor<T> ReduceToScalar(Tensor<T> t)
    {
        var axes = Enumerable.Range(0, t.Shape.Length).ToArray();
        return Engine.Reshape(Engine.ReduceSum(t, axes, keepDims: false), new[] { 1 });
    }

    private Tensor<T> AddScalarLoss(Tensor<T>? acc, Tensor<T> term)
        => acc is null ? term : Engine.TensorAdd(acc, term);

    #endregion

    #region Output Activations

    /// <summary>
    /// Applies per-column output activations (tanh for continuous, softmax for categorical).
    /// </summary>
    private Tensor<T> ApplyOutputActivations(Tensor<T> output)
    {
        if (_transformer is null) return output;
        if (output.Rank == 2)
            return SyntheticTensorOps<T>.ApplyOutputActivationsBatched(output, _transformer, Columns.Count, null, 1.0);
        var rows = Engine.Reshape(output, new[] { 1, output.Length });
        return Engine.Reshape(
            SyntheticTensorOps<T>.ApplyOutputActivationsBatched(rows, _transformer, Columns.Count, null, 1.0),
            output._shape);
    }

    

    #endregion

    #region Serialization and Model Metadata (GANDALF Pattern)

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LatentDimension", _options.LatentDimension },
                { "EncoderDimensions", _options.EncoderDimensions },
                { "DecoderDimensions", _options.DecoderDimensions },
                { "BatchSize", _options.BatchSize },
                { "LossWeight", _options.LossWeight },
                { "EncoderLayerCount", Layers.Count },
                { "DecoderLayerCount", _decoderLayers.Count },
                { "EncoderLayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    #endregion

    #region Random Sampling Utilities

    private void FillStandardNormal(Tensor<T> tensor)
        => SeededNoiseTensors.FillStandardNormal(tensor, _random);

    #endregion

}
