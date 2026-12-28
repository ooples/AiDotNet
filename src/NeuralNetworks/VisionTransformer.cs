using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the Vision Transformer (ViT) architecture for image classification tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// The Vision Transformer applies transformer architecture, originally designed for natural language processing,
/// to computer vision tasks. It divides images into fixed-size patches, linearly embeds them, adds positional
/// embeddings, and processes the sequence through transformer encoder layers.
/// </para>
/// <para>
/// <b>For Beginners:</b> The Vision Transformer (ViT) is a modern approach to understanding images using transformers.
///
/// Unlike traditional neural networks that process images pixel by pixel or with sliding windows (convolutions),
/// ViT treats an image like a sentence of words:
/// - First, it cuts the image into small square patches (like breaking a sentence into words)
/// - Each patch gets converted to a numerical representation (like word embeddings)
/// - Position information is added so the model knows where each patch came from
/// - A special classification token is added to gather information about the whole image
/// - Transformer layers process all patches together, learning relationships between them
/// - Finally, the classification token's output is used to predict the image class
///
/// This approach has been very successful and often outperforms traditional convolutional neural networks,
/// especially when trained on large datasets.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var image = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 224, 224 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new VisionTransformer&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "https://arxiv.org/abs/2010.11929", Year = 2021, Authors = "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-3, Beta1 = 0.9, Beta2 = 0.999, WeightDecay = 0.3, ReferenceBatchSize = 4096,
                WarmupSteps = 10000, Schedule = LearningRateSchedulerType.CosineAnnealing, MaxGradientNorm = 1.0,
                Source = "Dosovitskiy et al. 2021, Sec. 4.1 and Appendix B.1, Table 3 (ViT-B/16 trained on ImageNet): Adam with β1 0.9 and β2 0.999, batch size 4096, base learning rate 3e-3 with a linear warmup of 10k steps and cosine decay, weight decay 0.3, dropout 0.1, gradient clipping at global norm 1. The weight decay is decoupled in the authors' code (AdamW).")]
public partial class VisionTransformer<T> : ImageClassifierModelLayoutBase<T>
{
    private readonly VisionTransformerOptions _options;
    private int ReferenceSeed => Architecture.HasExplicitRandomSeed ? Architecture.RandomSeed ?? 42 : _options.Seed ?? 42;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    // Dropout after adding the positions. A layer, so that every rank draws its own masks and a checkpoint continues them.
    private readonly DropoutLayer<T> _positionDropout;

    /// <summary>
    /// The size of each square patch.
    /// </summary>
    private readonly int _patchSize;

    /// <summary>
    /// The number of transformer encoder layers.
    /// </summary>
    private readonly int _numLayers;

    /// <summary>
    /// The number of attention heads in each transformer layer.
    /// </summary>
    private readonly int _numHeads;

    /// <summary>
    /// The dimension of the embedding vectors.
    /// </summary>
    private readonly int _hiddenDim;

    /// <summary>
    /// The dimension of the feed-forward network in each transformer layer.
    /// </summary>
    private readonly int _mlpDim;

    /// <summary>
    /// The height of input images.
    /// </summary>
    private readonly int _imageHeight;

    /// <summary>
    /// The width of input images.
    /// </summary>
    private readonly int _imageWidth;

    /// <summary>
    /// The number of color channels in input images.
    /// </summary>
    private readonly int _channels;

    /// <summary>
    /// The number of output classes.
    /// </summary>
    private readonly int _numClasses;

    /// <summary>
    /// The total number of patches.
    /// </summary>
    private readonly int _numPatches;

    /// <summary>
    /// The classification token embedding (rank-1 [hiddenDim] tensor).
    /// Stored as Tensor&lt;T&gt; (not Vector&lt;T&gt;) so the tape-tracked
    /// training forward can pass this field directly into Engine ops and
    /// have gradients flow back to it. Wrapping it as a fresh constant
    /// Tensor (the prior approach) severed the gradient chain and silently
    /// froze the cls token even though the public parameter surface still
    /// counted it as trainable.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _clsToken;

    /// <summary>
    /// The positional embeddings (rank-2 [_numPatches+1, hiddenDim] tensor).
    /// Stored as Tensor&lt;T&gt; for the same gradient-flow reason as
    /// <see cref="_clsToken"/>.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _positionalEmbeddings;

    /// <summary>
    /// The final classification head (MLP).
    /// </summary>
    private DenseLayer<T>? _classificationHead;

    /// <summary>
    /// True when a custom classification head applies a softmax itself, so its output is already class probabilities.
    /// The default head emits logits.
    /// </summary>
    private bool _headEmitsProbabilities;

    /// <summary>
    /// Indicates whether this network supports training.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Creates a new Vision Transformer with the specified configuration.
    /// </summary>
    /// <param name="architecture">The architecture defining the network structure.</param>
    /// <param name="imageHeight">The height of input images.</param>
    /// <param name="imageWidth">The width of input images.</param>
    /// <param name="channels">The number of color channels (e.g., 3 for RGB).</param>
    /// <param name="patchSize">The size of each square patch.</param>
    /// <param name="numClasses">The number of output classes.</param>
    /// <param name="hiddenDim">The dimension of embeddings (default: 768).</param>
    /// <param name="numLayers">The number of transformer encoder layers (default: 12).</param>
    /// <param name="numHeads">The number of attention heads (default: 12).</param>
    /// <param name="mlpDim">The dimension of the feed-forward network (default: 3072).</param>
    /// <param name="lossFunction">The loss function, applied to the head's output. If null, it is cross-entropy with
    /// logits for a head that emits logits (the default head, or a custom <see cref="DenseLayer{T}"/> head with no or an
    /// identity activation), and categorical cross-entropy for a custom head with a softmax activation.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates a Vision Transformer with your specifications.
    ///
    /// The parameters let you customize:
    /// - Image dimensions: Size and channels of input images
    /// - Patch size: How to divide images (common values: 16 or 32)
    /// - Architecture depth: More layers = more capacity but slower and needs more data
    /// - Hidden dimensions: Larger = more expressive but more parameters
    /// - Attention heads: More heads = more diverse attention patterns
    ///
    /// Common configurations:
    /// - ViT-Base: hiddenDim=768, numLayers=12, numHeads=12, mlpDim=3072
    /// - ViT-Large: hiddenDim=1024, numLayers=24, numHeads=16, mlpDim=4096
    /// - ViT-Huge: hiddenDim=1280, numLayers=32, numHeads=16, mlpDim=5120
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public VisionTransformer()
        : this(new VisionTransformerOptions())
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="VisionTransformer{T}"/> class from options.
    /// </summary>
    public VisionTransformer(VisionTransformerOptions options)
        : this(
            CreateArchitectureFromOptions(options ?? throw new ArgumentNullException(nameof(options))),
            lossFunction: null,
            options: options)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="VisionTransformer{T}"/> class from options and a loss function.
    /// </summary>
    public VisionTransformer(VisionTransformerOptions options, ILossFunction<T> lossFunction)
        : this(
            CreateArchitectureFromOptions(options ?? throw new ArgumentNullException(nameof(options))),
            lossFunction: lossFunction,
            options: options)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="VisionTransformer{T}"/> class.
    /// </summary>
    public VisionTransformer(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        VisionTransformerOptions? options = null)
        : base(architecture, lossFunction ?? DefaultLoss(architecture), (options ??= new VisionTransformerOptions()).MaxGradNorm)
    {
        options.Validate();
        if (options.Pretrained)
            throw new NotSupportedException("Pretrained weights for VisionTransformer are not yet bundled. Leave Pretrained = false or load a checkpoint explicitly.");

        _options = options;
        Options = _options;

        _optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? throw new InvalidOperationException("VisionTransformer declares its paper recipe.");
        _positionDropout = new DropoutLayer<T>(_options.DropoutRate);

        _imageHeight = _options.ImageHeight;
        _imageWidth = _options.ImageWidth;
        _channels = _options.InputChannels;
        _patchSize = _options.PatchSize;
        _numClasses = _options.NumClasses;
        _hiddenDim = _options.HiddenDim;
        _numLayers = _options.NumLayers;
        _numHeads = _options.NumHeads;
        _mlpDim = _options.MlpDim;

        _numPatches = (_imageHeight / _patchSize) * (_imageWidth / _patchSize);

        _clsToken = new Tensor<T>(new[] { _hiddenDim });
        _positionalEmbeddings = new Tensor<T>(new[] { _numPatches + 1, _hiddenDim });

        InitializeLayers();

        // The head and the loss must agree: logits for the logits loss, probabilities for a probability loss.
        ClassificationHeadContract.Validate(_headEmitsProbabilities, LossFunction, nameof(lossFunction));
    }

    private static NeuralNetworkArchitecture<T> CreateArchitectureFromOptions(VisionTransformerOptions options)
    {
        options.Validate();
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: options.InputChannels * options.ImageHeight * options.ImageWidth,
            inputHeight: options.ImageHeight,
            inputWidth: options.ImageWidth,
            inputDepth: options.InputChannels,
            outputSize: options.NumClasses,
            layers: null);
    }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTrainingMode)
    {
        base.SetTrainingMode(isTrainingMode);
        if (isTrainingMode && _options.FreezeBackbone && _classificationHead is not null)
        {
            foreach (var layer in Layers)
                layer.SetTrainingMode(ReferenceEquals(layer, _classificationHead));
        }
    }

    /// <inheritdoc/>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!_options.FreezeBackbone || _classificationHead is null)
            return parameters;
        return _classificationHead.GetTrainableParameters();
    }

    /// <summary>
    /// The loss used when none is given: cross-entropy with logits, unless a custom head emits probabilities.
    /// </summary>
    private static ILossFunction<T> DefaultLoss(NeuralNetworkArchitecture<T> architecture)
        => architecture?.Layers is { Count: > 0 } layers && HeadEmitsProbabilities(layers[^1])
            ? new CategoricalCrossEntropyLoss<T>()
            : new CrossEntropyWithLogitsLoss<T>();

    /// <summary>
    /// Whether a classification head's output is class probabilities (a softmax activation) rather than logits (no or
    /// an identity activation). Any other activation is rejected: neither loss nor <see cref="PredictCore"/> can
    /// interpret, say, a ReLU head's output as a class distribution.
    /// </summary>
    private static bool HeadEmitsProbabilities(ILayer<T> head)
    {
        if (head is not LayerBase<T> layer)
            return false;
        object? activation = (object?)layer.VectorActivation ?? layer.ScalarActivation;
        return activation switch
        {
            null or IdentityActivation<T> => false,
            SoftmaxActivation<T> => true,
            _ => throw new ArgumentException(
                $"The classification head's activation must be identity (logits) or softmax, not {activation.GetType().Name}.")
        };
    }

    /// <summary>
    /// Initializes the layers of the Vision Transformer.
    /// </summary>
    protected override void InitializeLayers()
    {
        ClearLayers();

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateVisionTransformerLayers(
                _patchSize, _hiddenDim, _numLayers, _numHeads, _mlpDim, _numClasses, _options.DropoutRate));
            InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(ReferenceSeed));
        }

        // Last layer is the classification head
        _classificationHead = (DenseLayer<T>)Layers[^1];
        _headEmitsProbabilities = HeadEmitsProbabilities(_classificationHead);

        // The class token starts at zero, the positions at N(0, 0.02²) (the authors' code and torchvision).
        _clsToken.AsWritableSpan().Clear();
        TextToSpeech.CodecBased.TorchParameters.Gaussian<T>(
                Tensors.Helpers.RandomHelper.CreateSeededRandom(ReferenceSeed + 2), _positionalEmbeddings.Length, 0.02)
            .AsSpan().CopyTo(_positionalEmbeddings.AsWritableSpan());
    }

    /// <summary>
    /// torchvision's initialization: the patch projection truncated N(0, 1 / fan-in), the MLPs Xavier uniform with biases
    /// N(0, 1e-6²), the head zero. The attention has PyTorch's default, which the layer draws itself.
    /// </summary>
    private void InitializeLikeReference(Random random)
    {
        int inputs = _channels * _patchSize * _patchSize;
        double std = Math.Sqrt(1.0 / inputs);
        var patch = new double[(inputs + 1) * _hiddenDim];
        for (int i = 0; i < inputs * _hiddenDim; i++)
        {
            // torchvision truncates at absolute bounds, which matter at small fan-in.
            double sample;
            do { sample = std * Gaussian(); } while (Math.Abs(sample) > 2.0);
            patch[i] = sample;
        }
        // Resolve the lazy patch weights before assigning them so the full projection is visible before first inference.
        var projection = (LayerBase<T>)Layers[0];
        projection.ResolveFromShape([1, _channels, _imageHeight, _imageWidth]);
        SetParameters(projection, patch);
        foreach (var block in Layers.OfType<TransformerEncoderBlock<T>>())
        {
            Mlp(block.FfnUpLayer, _hiddenDim, _mlpDim);
            Mlp(block.FfnDownLayer, _mlpDim, _hiddenDim);
        }
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, (DenseLayer<T>)Layers[^1], _hiddenDim, _numClasses,
            new double[_hiddenDim * _numClasses], new double[_numClasses]);

        double Gaussian() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        void Mlp(LayerBase<T> layer, int from, int to)
        {
            double bound = Math.Sqrt(6.0 / (from + to));
            TextToSpeech.CodecBased.TorchParameters.Linear(Engine, (DenseLayer<T>)layer, from, to,
                () => bound * (2.0 * random.NextDouble() - 1.0), () => 1e-6 * Gaussian());
        }
    }

    private static void SetParameters(LayerBase<T> layer, double[] values)
    {
        var parameters = new Vector<T>(values.Length);
        ConversionsHelper.FromDoubles<T>(values, parameters.AsWritableSpan());
        layer.SetParameters(parameters);
    }

    /// <summary>
    /// Loads a torchvision VisionTransformer state dict (<c>class_token</c>, <c>conv_proj</c>, <c>encoder</c> and
    /// <c>heads.head</c>). The bias of its key projections cancels in the softmax and is not read.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        int d = _hiddenDim, inputs = _channels * _patchSize * _patchSize;
        Write(_clsToken, source.Read("class_token", new[] { 1, 1, d }));
        Write(_positionalEmbeddings, source.Read("encoder.pos_embedding", new[] { 1, _numPatches + 1, d }));

        // [width, channels, patch, patch] there, [channels * patch * patch, width] and then the bias here.
        var kernel = source.Read("conv_proj.weight", new[] { d, _channels, _patchSize, _patchSize });
        var patch = new double[(inputs + 1) * d];
        for (int o = 0; o < d; o++)
            for (int i = 0; i < inputs; i++) patch[i * d + o] = kernel[o * inputs + i];
        source.Read("conv_proj.bias", new[] { d }).CopyTo(patch, inputs * d);
        SetParameters((LayerBase<T>)Layers[0], patch);

        int index = 0;
        foreach (var block in Layers.OfType<TransformerEncoderBlock<T>>())
        {
            string prefix = $"encoder.layers.encoder_layer_{index++}.";
            Norm(block.Norm1Layer, prefix + "ln_1");
            Norm(block.Norm2Layer, prefix + "ln_2");
            var attention = (MultiHeadAttentionLayer<T>)block.AttentionLayer;
            var projections = source.Read(prefix + "self_attention.in_proj_weight", new[] { 3 * d, d });
            var biases = source.Read(prefix + "self_attention.in_proj_bias", new[] { 3 * d });
            Write(attention.GetQueryWeights(), Transposed(projections, 0));
            Write(attention.GetKeyWeights(), Transposed(projections, 1));
            Write(attention.GetValueWeights(), Transposed(projections, 2));
            Write(attention.GetQueryBias(), biases.Take(d).ToArray());
            Write(attention.GetValueBias(), biases.Skip(2 * d).ToArray());
            Write(attention.GetOutputWeights(), Transposed(source.Read(prefix + "self_attention.out_proj.weight", new[] { d, d }), 0));
            Write(attention.GetOutputBias(), source.Read(prefix + "self_attention.out_proj.bias", new[] { d }));
            Linear(block.FfnUpLayer, d, _mlpDim, prefix + "mlp.0");
            Linear(block.FfnDownLayer, _mlpDim, d, prefix + "mlp.3");
        }
        Norm((LayerBase<T>)Layers[^2], "encoder.ln");
        Linear((LayerBase<T>)Layers[^1], d, _numClasses, "heads.head");

        void Linear(LayerBase<T> layer, int from, int to, string name) => TextToSpeech.CodecBased.TorchParameters.Linear(
            Engine, (DenseLayer<T>)layer, from, to, source, name + ".weight", name + ".bias");
        void Norm(LayerBase<T> layer, string name) => SetParameters(layer,
            source.Read(name + ".weight", new[] { d }).Concat(source.Read(name + ".bias", new[] { d })).ToArray());
        double[] Transposed(double[] weight, int part)
        {
            var result = new double[d * d];
            for (int o = 0; o < d; o++)
                for (int i = 0; i < d; i++) result[i * d + o] = weight[(part * d + o) * d + i];
            return result;
        }
        void Write(Tensor<T>? target, double[] values)
        {
            if (target is null || target.Length != values.Length)
                throw new InvalidOperationException("Weights can only be loaded into the generated Vision Transformer layers.");
            ConversionsHelper.FromDoubles<T>(values, target.AsWritableSpan());
            target.IncrementVersion();
            Engine.InvalidatePersistentTensor(target);
        }
    }

    // Layout 1 has the paper's attention biases, exact GELU and layer-norm ε. Earlier files would give other answers.
    private const string LayoutEntry = "VisionTransformer.$layers";

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        if (Architecture.Layers is { Count: > 0 }) return;
        state.DeclareLayoutVersion(LayoutEntry, 1, _ => { });
        state.RefuseLayoutsBelow(LayoutEntry, 1, _ => SavedModelFormat.EarlierVersion(GetType(),
            "Its attention had no query and value biases, and its GELU and layer normalization differed from the published network.").Message);
    }

    /// <summary>
    /// Makes a prediction using the Vision Transformer.
    /// </summary>
    /// <param name="input">The input image tensor with shape [batch, channels, height, width].</param>
    /// <returns>The predicted class probabilities with shape [batch, num_classes].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method processes an image to predict its class.
    ///
    /// The prediction process:
    /// 1. Convert the image into patches and embed them
    /// 2. Add a classification token to the beginning of the sequence
    /// 3. Add positional embeddings so the model knows where each patch came from
    /// 4. Process through transformer encoder layers
    /// 5. Extract the classification token's representation
    /// 6. Pass through the classification head to get class probabilities
    ///
    /// The output is a probability distribution over classes (values sum to 1),
    /// where higher values indicate more confidence in that class.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        Tensor<T> input4D;

        // Support both 3D [C, H, W] and 4D [B, C, H, W] input
        if (input.Shape.Length == 3)
        {
            // Add batch dimension: [C, H, W] -> [1, C, H, W]
            input4D = input.Reshape(1, input.Shape[0], input.Shape[1], input.Shape[2]);
        }
        else if (input.Shape.Length == 4)
        {
            input4D = input;
        }
        else
        {
            throw new ArgumentException(
                $"Input must be a 3D tensor [C, H, W] or 4D tensor [B, C, H, W], but got rank {input.Shape.Length}.",
                nameof(input));
        }

        if (input4D.Shape[1] != _channels || input4D.Shape[2] != _imageHeight || input4D.Shape[3] != _imageWidth)
        {
            throw new ArgumentException(
                $"Input shape {string.Join("x", input4D._shape)} does not match expected " +
                $"[batch, {_channels}, {_imageHeight}, {_imageWidth}].",
                nameof(input));
        }

        int batchSize = input4D.Shape[0];

        // Use input4D for the forward pass
        input = input4D;

        // #2384: the same engine-op forward as training. The element-by-element CLS/positional/slice loops this
        // replaced read every activation back to the host one indexer call at a time: half of a GPU b32 Predict.
        // The head emits logits (ForwardForTraining's output, which the loss consumes); Predict returns the class
        // probabilities documented above. A custom softmax head already emits probabilities, so it is not normalized again.
        if (_headEmitsProbabilities)
            return Accelerate(input, () => ForwardFromImages(input, batchSize));
        return Accelerate(input, () => Engine.Softmax(ForwardFromImages(input, batchSize), axis: -1));
    }

    /// <summary>
    /// Tape-tracked forward pass for training. Mirrors <see cref="Predict"/> but
    /// uses Engine ops (TensorConcatenate, TensorAdd, Reshape, TensorSlice)
    /// so gradients flow back through the patch embedding, CLS token, positional
    /// embeddings, transformer encoder stack, final LayerNorm and classification
    /// head. Returns the head's logits, which the loss consumes; <see cref="PredictCore"/>
    /// applies the softmax.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        // Same input-shape canonicalization as Predict.
        Tensor<T> input4D;
        if (input.Shape.Length == 3)
            input4D = Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]]);
        else if (input.Shape.Length == 4)
            input4D = input;
        else
            throw new ArgumentException(
                $"Input must be a 3D tensor [C, H, W] or 4D tensor [B, C, H, W], but got rank {input.Shape.Length}.",
                nameof(input));

        if (input4D.Shape[1] != _channels || input4D.Shape[2] != _imageHeight || input4D.Shape[3] != _imageWidth)
            throw new ArgumentException(
                $"Input shape {string.Join("x", input4D._shape)} does not match expected " +
                $"[batch, {_channels}, {_imageHeight}, {_imageWidth}].",
                nameof(input));

        int batchSize = input4D.Shape[0];

        return ForwardFromImages(input4D, batchSize);
    }

    /// <summary>
    /// The ViT forward from a validated [B, C, H, W] batch, on engine ops so it stays on the device and is
    /// tape-tracked: patch embedding, CLS token, positional embeddings, encoder blocks, CLS slice, head.
    /// <see cref="PredictCore"/> and <see cref="ForwardForTraining"/> both run it.
    /// </summary>
    private Tensor<T> ForwardFromImages(Tensor<T> input4D, int batchSize)
    {
        // 1. Patch embedding (Layers[0]) — tape-tracked through layer.Forward.
        var patchEmbeddings = Layers[0].Forward(input4D); // [B, N, D]

        // 2. Reshape the parameter cls token [D] into a [1, 1, D] tensor and
        //    broadcast-add it across batch via Engine.TensorBroadcastTo. We
        //    must NOT copy _clsToken into a fresh constant Tensor — that
        //    severs the gradient chain and silently freezes the cls token
        //    parameter. Reshape is a tape-tracked view op that keeps the
        //    backward path connected to _clsToken.
        var clsExpanded = Engine.Reshape(_clsToken, new[] { 1, 1, _hiddenDim });
        var clsTensor = Engine.TensorBroadcastTo(clsExpanded, new[] { batchSize, 1, _hiddenDim });

        // 3. Concat cls token + patch embeddings along sequence axis (axis=1)
        //    → [B, N+1, D]. TensorConcatenate is tape-tracked so gradients flow
        //    back into the patch embedding AND _clsToken sides.
        var sequence = Engine.TensorConcatenate(new[] { clsTensor, patchEmbeddings }, axis: 1);

        // 4. Add positional embeddings. Reshape the parameter
        //    _positionalEmbeddings [N+1, D] into a [1, N+1, D] tensor for
        //    broadcast-add across the batch. Same gradient-flow rationale
        //    as the cls token above — must reference the field tensor
        //    directly via tape-tracked Reshape, not copy into a fresh
        //    constant.
        var posEmbedding = Engine.Reshape(_positionalEmbeddings, new[] { 1, _numPatches + 1, _hiddenDim });
        var withPos = Engine.TensorAdd(sequence, posEmbedding);

        // Dropout directly after adding the positions (Appendix B.1).
        if (IsTrainingMode && !_options.FreezeBackbone && _options.DropoutRate > 0 && Architecture.Layers is not { Count: > 0 })
            withPos = _positionDropout.Forward(withPos);

        // 5. Transformer encoder stack (Layers[1..count-2]) — each block is
        //    tape-aware via its own Forward.
        var current = withPos;
        for (int i = 1; i < Layers.Count - 1; i++)
            current = Layers[i].Forward(current);

        // 6. Extract cls token output via TensorSlice [B, 0, :] → [B, 1, D].
        var rank = current.Rank;
        var sliceStart = new int[rank];
        var sliceLen = new int[rank];
        for (int d = 0; d < rank; d++) sliceLen[d] = current.Shape[d];
        sliceLen[1] = 1;
        var clsOutput = Engine.TensorSlice(current, sliceStart, sliceLen); // [B, 1, D]

        // 7. Classification head (Layers[^1]) → [B, 1, num_classes].
        if (_classificationHead is null)
            throw new InvalidOperationException("Classification head not initialized.");
        var headOut = _classificationHead.Forward(clsOutput);

        // 8. Reshape to [B, num_classes] for loss compatibility.
        return Engine.Reshape(headOut, [batchSize, _numClasses]);
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <summary>
    /// Gets the model metadata.
    /// </summary>
    /// <returns>Metadata describing the Vision Transformer model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method returns information about the model like its type,
    /// parameter count, and configuration. This is useful for documentation and debugging.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "VisionTransformer",
            FeatureCount = _imageHeight * _imageWidth * _channels,
            Complexity = ParameterCount,
            Description = $"Vision Transformer with {_numLayers} layers, {_numHeads} attention heads, and {_numPatches} patches",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ImageHeight", _imageHeight },
                { "ImageWidth", _imageWidth },
                { "Channels", _channels },
                { "PatchSize", _patchSize },
                { "NumClasses", _numClasses },
                { "HiddenDim", _hiddenDim },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "MlpDim", _mlpDim },
                { "NumPatches", _numPatches }
            }
        };
        return metadata;
    }
}

