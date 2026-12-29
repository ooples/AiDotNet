using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.ActivationFunctions;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.Document.OCR.TextRecognition;

/// <summary>
/// SVTR (Scene Text Visual Transformer) for text recognition.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SVTR is a single-stream vision transformer for scene text recognition that processes
/// text images as visual sequences without requiring recurrent networks.
/// </para>
/// <para>
/// <b>For Beginners:</b> SVTR modernizes text recognition:
/// 1. Uses vision transformer (no RNN needed)
/// 2. Handles various text heights and lengths
/// 3. Multi-scale feature extraction
/// 4. Efficient single-stream architecture
///
/// Key features:
/// - Pure transformer architecture
/// - Local + global mixing blocks
/// - Height compression for efficiency
/// - State-of-the-art accuracy
///
/// Example usage:
/// <code>
/// var model = new SVTR&lt;float&gt;(architecture);
/// var result = model.RecognizeText(textImage);
/// // Result is available in the returned value
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "SVTR: Scene Text Recognition with a Single Visual Model" (IJCAI 2022)
/// https://arxiv.org/abs/2205.00159
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SVTR: Scene Text Recognition with a Single Visual Model", "https://doi.org/10.48550/arXiv.2205.00159", Year = 2022, Authors = "Yongkun Du, Zhineng Chen, Caiyan Jia, Xiaoting Yin, Tianlun Zheng, Chenxia Li, Yuning Du, Yu-Gang Jiang")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-4, WeightDecay = 0.05,
                ReferenceBatchSize = 2048,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Du et al. 2022, Sec. 3.2: AdamW with a weight decay of 0.05, under a cosine "
                        + "learning rate scheduler across all 21 epochs. For English models the initial "
                        + "learning rate is 5e-4 x batchsize/2048, which is the linear scaling rule, so "
                        + "2048 is declared as the reference batch size the rate belongs to. The Chinese "
                        + "models instead use 3e-4 x batchsize/512 with a 5-epoch warmup, which is "
                        + "declared separately.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-4, WeightDecay = 0.05,
                ReferenceBatchSize = 512,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Variant = "Chinese",
                Source = "Du et al. 2022, Sec. 3.2: for Chinese models the initial learning rate is "
                        + "3e-4 x batchsize/512, under the same AdamW optimizer, weight decay and cosine "
                        + "scheduler.")]
public partial class SVTR<T> : DocumentNeuralNetworkBase<T>, ITextRecognizer<T>, IPaperOptimizerVariant
{
    private const int NetworkDataVersion = 2;
    private readonly SVTROptions _options;

    #region Fields

    private readonly bool _useNativeMode;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly int _embedDim;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _imageHeight;
    private readonly string _charset;

    private bool _hasCustomArchitecture;
    private SVTRThinPlateSplineLayer<T>? _tpsRectifier;
    private ConvolutionalLayer<T>? _patchConv1;
    private BatchNormalizationLayer<T>? _patchNorm1;
    private ActivationLayer<T>? _patchAct1;
    private ConvolutionalLayer<T>? _patchConv2;
    private BatchNormalizationLayer<T>? _patchNorm2;
    private ActivationLayer<T>? _patchAct2;
    private LearnedPositionalEmbeddingLayer<T>? _positionLayer;
    private readonly List<SVTRMixingBlockLayer<T>> _referenceBlocks = [];
    private ConvolutionalLayer<T>? _merge1;
    private LayerNormalizationLayer<T>? _mergeNorm1;
    private ConvolutionalLayer<T>? _merge2;
    private LayerNormalizationLayer<T>? _mergeNorm2;
    private LayerNormalizationLayer<T>? _encoderNorm;
    private AdaptiveAveragePoolingLayer<T>? _heightCollapse;
    private BiasFreeLinearLayer<T>? _lastProjection;
    private ActivationLayer<T>? _lastActivation;
    private DropoutLayer<T>? _lastDropout;
    private DenseLayer<T>? _ctcHead;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => false;

    /// <inheritdoc/>
    public int ExpectedImageSize => ImageSize;

    /// <inheritdoc/>
    public string SupportedCharacters => _charset;

    /// <inheritdoc/>
    /// <remarks>
    /// SVTR's paper states two different rates (Du et al. 2022, Sec. 3.2): 5e-4 at batch 2048 for
    /// the English models and 3e-4 at batch 512 for the Chinese ones. The charset is what separates
    /// the two in this library -- a Chinese model is configured by passing a charset containing CJK
    /// ideographs -- so it is read here rather than adding a second knob that could disagree with
    /// the charset the model actually recognizes. Read during construction, which is safe because
    /// the charset is assigned before the optimizer is built in both constructors. Returns null for
    /// the default ASCII charset so the unkeyed English row is selected.
    /// </remarks>
    public string? PaperOptimizerVariant => ContainsCjkIdeograph(_charset) ? "Chinese" : null;

    /// <summary>
    /// True when the charset contains a CJK unified ideograph, which is what distinguishes a
    /// Chinese SVTR model from an English one.
    /// </summary>
    /// <remarks>
    /// The U+4E00..U+9FFF range is the same CJK test the Alibaba ASR models in this library already
    /// use to classify a transcript as Chinese, so the two agree on what "Chinese" means.
    /// </remarks>
    private static bool ContainsCjkIdeograph(string charset)
    {
        if (string.IsNullOrEmpty(charset)) return false;

        foreach (char character in charset)
        {
            if (character >= 0x4E00 && character <= 0x9FFF) return true;
        }

        return false;
    }

    /// <inheritdoc/>
    public new int MaxSequenceLength => base.MaxSequenceLength;

    /// <inheritdoc/>
    public bool SupportsAttentionVisualization => true;

    /// <summary>
    /// Gets the input image height.
    /// </summary>
    public int ImageHeight => _imageHeight;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an SVTR model with default configuration for native training.
    /// </summary>
    public SVTR()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 100,
            outputSize: 96))
    {
    }

    /// <summary>
    /// Creates an SVTR model using a pre-trained ONNX model for inference.
    /// </summary>
    public SVTR(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SVTROptions? options = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), options?.MaxGradNorm ?? 1.0)
    {
        options ??= new SVTROptions();
        _options = new SVTROptions(options);
        _options.ValidateReferenceTopology();
        Options = _options;

        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}", onnxModelPath);

        _useNativeMode = false;
        _embedDim = _options.OutputChannels;
        _numLayers = _options.StageDepths.Sum();
        _numHeads = _options.StageHeads.Max();
        _imageHeight = _options.InputHeight;
        _charset = _options.Charset ?? GetDefaultCharset();
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.InputWidth;
        base.MaxSequenceLength = _options.OutputCharacterPositions;

        // Install the ONNX model through the base abstraction so DocumentNeuralNetworkBase.RunOnnxInference
        // (which reads OnnxModel/OnnxEncoder/OnnxDecoder) actually runs it. The previous code created a raw
        // InferenceSession the base never consulted, so every ONNX PredictCore hit "No ONNX model loaded".
        OnnxModel = new AiDotNet.Onnx.OnnxModel<T>(onnxModelPath);

        InitializeLayers();
    }

    /// <summary>
    /// Creates an SVTR model using native layers for training and inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Default Configuration (SVTR-Tiny from IJCAI 2022):</b>
    /// - Patch embedding: 4×4 patches
    /// - Local + Global mixing blocks
    /// - Height compression
    /// - CTC decoder
    /// </para>
    /// </remarks>
    public SVTR(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SVTROptions? options = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), options?.MaxGradNorm ?? 1.0)
    {
        options ??= new SVTROptions();
        _options = new SVTROptions(options);
        _options.ValidateReferenceTopology();
        Options = _options;

        _useNativeMode = true;
        _embedDim = _options.OutputChannels;
        _numLayers = _options.StageDepths.Sum();
        _numHeads = _options.StageHeads.Max();
        _imageHeight = _options.InputHeight;
        _charset = _options.Charset ?? GetDefaultCharset();
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.InputWidth;
        base.MaxSequenceLength = _options.OutputCharacterPositions;

        // Wire SVTR's optimizer into the base tape-training loop. base.Train drives training through
        // the base training optimizer, not this private field, so without this a caller-supplied
        // optimizer would be silently ignored (the field and the base trainer would disagree).
        SetBaseTrainOptimizer(_optimizer);

        InitializeLayers();
    }

    private static string GetDefaultCharset()
    {
        return "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ ";
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
        {
            return;
        }

        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
            _hasCustomArchitecture = true;
            return;
        }
        BuildReferenceSVTRTiny();
    }

    private void BuildReferenceSVTRTiny()
    {
        int[] dims = _options.EmbedDimensions;
        int[] depths = _options.StageDepths;
        int[] heads = _options.StageHeads;
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;
        var gelu = new GELUActivation<T>() as IActivationFunction<T>;

        if (_options.UseTpsRectification)
        {
            _tpsRectifier = new SVTRThinPlateSplineLayer<T>(
                inputChannels: 3,
                localizationHeight: _options.TpsInputHeight,
                localizationWidth: _options.TpsInputWidth,
                outputHeight: _options.InputHeight,
                outputWidth: _options.InputWidth,
                controlPointCount: _options.TpsControlPointCount,
                marginX: _options.TpsMarginX,
                marginY: _options.TpsMarginY);
            Layers.Add(_tpsRectifier);
        }

        _patchConv1 = new ConvolutionalLayer<T>(dims[0] / 2, 3, 2, 1, identity);
        _patchNorm1 = new BatchNormalizationLayer<T>();
        _patchAct1 = new ActivationLayer<T>(gelu);
        _patchConv2 = new ConvolutionalLayer<T>(dims[0], 3, 2, 1, identity);
        _patchNorm2 = new BatchNormalizationLayer<T>();
        _patchAct2 = new ActivationLayer<T>(gelu);
        int gridH = _options.InputHeight / 4;
        int gridW = _options.InputWidth / 4;
        _positionLayer = new LearnedPositionalEmbeddingLayer<T>(gridH * gridW, dims[0]);
        AddReferenceLayers(_patchConv1, _patchNorm1, _patchAct1, _patchConv2, _patchNorm2, _patchAct2, _positionLayer);

        int globalBlockIndex = 0;
        int totalBlocks = depths.Sum();
        for (int stage = 0; stage < 3; stage++)
        {
            for (int block = 0; block < depths[stage]; block++, globalBlockIndex++)
            {
                var mixer = new SVTRMixingBlockLayer<T>(
                    dims[stage], heads[stage], gridH, gridW,
                    _options.LocalWindowHeight, _options.LocalWindowWidth,
                    local: globalBlockIndex < _options.LocalMixingBlocks,
                    dropPathRate: totalBlocks > 1
                        ? _options.DropPathRate * globalBlockIndex / (totalBlocks - 1)
                        : 0.0);
                _referenceBlocks.Add(mixer);
                Layers.Add(mixer);
            }

            if (stage == 0)
            {
                _merge1 = new ConvolutionalLayer<T>(dims[1], 3, 1, 1, identity);
                _mergeNorm1 = new LayerNormalizationLayer<T>(dims[1]);
                AddReferenceLayers(_merge1, _mergeNorm1);
                gridH /= 2;
            }
            else if (stage == 1)
            {
                _merge2 = new ConvolutionalLayer<T>(dims[2], 3, 1, 1, identity);
                _mergeNorm2 = new LayerNormalizationLayer<T>(dims[2]);
                AddReferenceLayers(_merge2, _mergeNorm2);
                gridH /= 2;
            }
        }

        // rec_svtrnet.yml selects `prenorm: False`. In PaddleOCR's implementation that
        // means each block is pre-normalized and the encoder receives one final norm.
        _encoderNorm = new LayerNormalizationLayer<T>(dims[2]);
        Layers.Add(_encoderNorm);
        _heightCollapse = new AdaptiveAveragePoolingLayer<T>(1, _options.OutputCharacterPositions);
        _lastProjection = new BiasFreeLinearLayer<T>(dims[2], _options.OutputChannels);
        _lastActivation = new ActivationLayer<T>(new HardSwishActivation<T>() as IActivationFunction<T>);
        _lastDropout = new DropoutLayer<T>(_options.LastStageDropout);
        _ctcHead = new DenseLayer<T>(_charset.Length + 1, identity);
        AddReferenceLayers(_heightCollapse, _lastProjection, _lastActivation, _lastDropout, _ctcHead);
    }

    private void AddReferenceLayers(params ILayer<T>[] layers)
    {
        foreach (var layer in layers) Layers.Add(layer);
    }

    private Tensor<T> RunNativeForward(Tensor<T> input)
    {
        if (_hasCustomArchitecture)
        {
            var custom = input;
            foreach (var layer in Layers) custom = layer.Forward(custom);
            return custom;
        }

        EnsureReferenceLayerBindings();
        if (_patchConv1 is null || _patchNorm1 is null || _patchAct1 is null ||
            _patchConv2 is null || _patchNorm2 is null || _patchAct2 is null ||
            _positionLayer is null || _merge1 is null || _mergeNorm1 is null ||
            _merge2 is null || _mergeNorm2 is null || _encoderNorm is null || _heightCollapse is null ||
            _lastProjection is null || _lastActivation is null || _lastDropout is null || _ctcHead is null)
            throw new InvalidOperationException("SVTR-Tiny reference architecture is not initialized.");

        var x = _tpsRectifier is null ? input : _tpsRectifier.Forward(input);
        x = _patchAct1.Forward(_patchNorm1.Forward(_patchConv1.Forward(x)));
        x = _patchAct2.Forward(_patchNorm2.Forward(_patchConv2.Forward(x)));
        int batch = x.Shape[0];
        int height = x.Shape[2];
        int width = x.Shape[3];
        var tokens = SpatialToTokens(x);
        tokens = _positionLayer.Forward(tokens);

        int blockOffset = 0;
        tokens = RunBlocks(tokens, blockOffset, _options.StageDepths[0]);
        blockOffset += _options.StageDepths[0];
        tokens = SubsampleHeight(tokens, batch, height, width, _options.EmbedDimensions[0], _merge1, _mergeNorm1);
        height /= 2;

        tokens = RunBlocks(tokens, blockOffset, _options.StageDepths[1]);
        blockOffset += _options.StageDepths[1];
        tokens = SubsampleHeight(tokens, batch, height, width, _options.EmbedDimensions[1], _merge2, _mergeNorm2);
        height /= 2;

        tokens = RunBlocks(tokens, blockOffset, _options.StageDepths[2]);
        tokens = _encoderNorm.Forward(tokens);
        x = TokensToSpatial(tokens, batch, height, width, _options.EmbedDimensions[2]);
        x = _heightCollapse.Forward(x);
        tokens = SpatialToTokens(x);
        tokens = _lastDropout.Forward(_lastActivation.Forward(_lastProjection.Forward(tokens)));
        var flat = Engine.Reshape(tokens, [batch * _options.OutputCharacterPositions, _options.OutputChannels]);
        var logits = _ctcHead.Forward(flat);
        logits = Engine.Reshape(logits,
            [batch, _options.OutputCharacterPositions, _charset.Length + 1]);
        return logits;
    }

    private Tensor<T> RunBlocks(Tensor<T> input, int offset, int count)
    {
        var current = input;
        for (int i = 0; i < count; i++) current = _referenceBlocks[offset + i].Forward(current);
        return current;
    }

    private Tensor<T> SubsampleHeight(
        Tensor<T> tokens, int batch, int height, int width, int channels,
        ConvolutionalLayer<T> convolution, LayerNormalizationLayer<T> normalization)
    {
        var spatial = TokensToSpatial(tokens, batch, height, width, channels);
        spatial = convolution.Forward(spatial);
        int outputHeight = height / 2;
        var indices = new Tensor<int>(Enumerable.Range(0, outputHeight).Select(i => i * 2).ToArray(), new[] { outputHeight });
        spatial = Engine.TensorGather(spatial, indices, axis: 2);
        return normalization.Forward(SpatialToTokens(spatial));
    }

    private Tensor<T> SpatialToTokens(Tensor<T> spatial)
    {
        int batch = spatial.Shape[0];
        int channels = spatial.Shape[1];
        int height = spatial.Shape[2];
        int width = spatial.Shape[3];
        var nhwc = Engine.TensorPermute(spatial, [0, 2, 3, 1]).Contiguous();
        return Engine.Reshape(nhwc, [batch, height * width, channels]);
    }

    private Tensor<T> TokensToSpatial(Tensor<T> tokens, int batch, int height, int width, int channels)
    {
        var nhwc = Engine.Reshape(tokens, [batch, height, width, channels]);
        return Engine.TensorPermute(nhwc, [0, 3, 1, 2]);
    }

    private void EnsureReferenceLayerBindings()
    {
        if (_hasCustomArchitecture) return;
        if (Layers.Count == 0 ||
            (_options.UseTpsRectification && ReferenceEquals(Layers[0], _tpsRectifier)) ||
            (!_options.UseTpsRectification && ReferenceEquals(Layers[0], _patchConv1)))
            return;

        int index = 0;
        _tpsRectifier = _options.UseTpsRectification
            ? BindLayer<SVTRThinPlateSplineLayer<T>>(ref index)
            : null;
        _patchConv1 = BindLayer<ConvolutionalLayer<T>>(ref index);
        _patchNorm1 = BindLayer<BatchNormalizationLayer<T>>(ref index);
        _patchAct1 = BindLayer<ActivationLayer<T>>(ref index);
        _patchConv2 = BindLayer<ConvolutionalLayer<T>>(ref index);
        _patchNorm2 = BindLayer<BatchNormalizationLayer<T>>(ref index);
        _patchAct2 = BindLayer<ActivationLayer<T>>(ref index);
        _positionLayer = BindLayer<LearnedPositionalEmbeddingLayer<T>>(ref index);
        _referenceBlocks.Clear();
        for (int stage = 0; stage < 3; stage++)
        {
            for (int block = 0; block < _options.StageDepths[stage]; block++)
                _referenceBlocks.Add(BindLayer<SVTRMixingBlockLayer<T>>(ref index));
            if (stage == 0)
            {
                _merge1 = BindLayer<ConvolutionalLayer<T>>(ref index);
                _mergeNorm1 = BindLayer<LayerNormalizationLayer<T>>(ref index);
            }
            else if (stage == 1)
            {
                _merge2 = BindLayer<ConvolutionalLayer<T>>(ref index);
                _mergeNorm2 = BindLayer<LayerNormalizationLayer<T>>(ref index);
            }
        }
        _encoderNorm = BindLayer<LayerNormalizationLayer<T>>(ref index);
        _heightCollapse = BindLayer<AdaptiveAveragePoolingLayer<T>>(ref index);
        _lastProjection = BindLayer<BiasFreeLinearLayer<T>>(ref index);
        _lastActivation = BindLayer<ActivationLayer<T>>(ref index);
        _lastDropout = BindLayer<DropoutLayer<T>>(ref index);
        _ctcHead = BindLayer<DenseLayer<T>>(ref index);
        if (index != Layers.Count)
            throw new InvalidDataException($"SVTR reference topology expected {index} layers, found {Layers.Count}.");
    }

    private TLayer BindLayer<TLayer>(ref int index) where TLayer : class, ILayer<T>
    {
        int currentIndex = index;
        if ((uint)currentIndex >= (uint)Layers.Count)
            throw new InvalidDataException(
                $"SVTR reference topology expected {typeof(TLayer).Name} at index {currentIndex}, " +
                $"but only {Layers.Count} layers were available.");
        if (Layers[currentIndex] is not TLayer layer)
            throw new InvalidDataException(
                $"SVTR reference topology expected {typeof(TLayer).Name} at index {currentIndex}, " +
                $"found {Layers[currentIndex].GetType().Name}.");
        index++;
        return layer;
    }

    #endregion

    #region ITextRecognizer Implementation

    /// <inheritdoc/>
    public TextRecognitionResult<T> RecognizeText(Tensor<T> croppedImage)
    {
        var startTime = DateTime.UtcNow;

        var preprocessed = PreprocessTextImage(croppedImage);
        var output = SqueezeSingleBatch(
            _useNativeMode ? RunNativeForward(preprocessed) : RunOnnxInference(preprocessed));

        var (text, confidence, characterConfidences) = CTCDecode(output);

        return new TextRecognitionResult<T>
        {
            Text = text,
            Confidence = confidence,
            Characters = GetCharacterConfidences(text, characterConfidences),
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
    }

    /// <inheritdoc/>
    public IEnumerable<TextRecognitionResult<T>> RecognizeTextBatch(IEnumerable<Tensor<T>> croppedImages)
    {
        foreach (var image in croppedImages)
            yield return RecognizeText(image);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The CTC head's softmax over the last recognition, <c>[steps, charset + 1]</c> (index 0 is the CTC blank):
    /// the probabilities <see cref="CTCDecode"/> read. All zeros before the first recognition. This returned a
    /// zero tensor whatever had been recognized (#3009).
    /// </remarks>
    public Tensor<T> GetCharacterProbabilities()
    {
        return _lastProbabilities?.Clone()
            ?? Tensor<T>.CreateDefault([MaxSequenceLength, _charset.Length + 1], NumOps.Zero);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The self-attention map of the last mixing block from the last forward, first batch item,
    /// <c>[heads, tokens, tokens]</c> over the final stage's token grid. The stages have different token
    /// counts and head counts, so their maps cannot share one tensor. Null before the first forward, and for a
    /// custom architecture without SVTR mixing blocks.
    /// </remarks>
    public Tensor<T>? GetAttentionWeights()
    {
        for (int i = _referenceBlocks.Count - 1; i >= 0; i--)
        {
            if (_referenceBlocks[i].LastAttentionWeights is { } weights)
                return weights.Clone();
        }

        return null;
    }

    /// <summary>The last <see cref="CTCDecode"/>'s softmax probabilities, <c>[steps, charset + 1]</c>.</summary>
    private Tensor<T>? _lastProbabilities;

    /// <summary>
    /// PaddleOCR's <c>CTCLabelDecode</c>: the softmax of each step's logits (the CTC head's inference softmax),
    /// its argmax and probability, consecutive repeats collapsed and the blank (index 0) dropped. The text's
    /// confidence is the mean probability of the characters kept (0 when none), and each character carries its
    /// own step's probability.
    /// </summary>
    internal (string text, T confidence, T[] characterConfidences) CTCDecode(Tensor<T> output)
    {
        var chars = new List<char>();
        var keptSteps = new List<int>();
        int seqLen = output.Shape[0];
        int vocabSize = output.Shape.Length > 1 ? output.Shape[1] : _charset.Length + 1;
        if (seqLen == 0 || vocabSize == 0)
            return (string.Empty, NumOps.Zero, Array.Empty<T>());

        var logits = Engine.Reshape(output, new[] { seqLen, output.Length / seqLen });
        if (logits.Shape[1] != vocabSize)
            logits = Engine.TensorSlice(logits, new[] { 0, 0 }, new[] { seqLen, vocabSize });
        // The token is the argmax of the logits: a narrow T can round distinct logits' softmax to equal probabilities
        // (Half [0, 2^-14, 2^-13] all give 0.33325), and the first-index tie then picks the blank. The softmax gives
        // only the probability.
        int[] best = DocumentTensorOps.RowArgMax(Engine, logits);
        var softmax = Engine.Softmax(logits, 1);
        _lastProbabilities = softmax.Clone();
        var probability = Engine.ReduceMax(softmax, new[] { 1 }, false);

        int prevIdx = -1;
        for (int t = 0; t < seqLen; t++)
        {
            int maxIdx = best[t];
            if (maxIdx != 0 && maxIdx != prevIdx && maxIdx - 1 < _charset.Length)
            {
                chars.Add(_charset[maxIdx - 1]);
                keptSteps.Add(t);
            }
            prevIdx = maxIdx;
        }

        T[] characterConfidences = DocumentTensorOps.Pick(Engine, probability, keptSteps.ToArray());
        return (new string([.. chars]), DocumentTensorOps.Mean(Engine, characterConfidences), characterConfidences);
    }

    private static List<CharacterRecognition<T>> GetCharacterConfidences(string text, T[] confidences)
        => text.Select((c, i) => new CharacterRecognition<T>
        {
            Character = c,
            Confidence = confidences[i],
            Position = i
        }).ToList();

    private Tensor<T> PreprocessTextImage(Tensor<T> image)
    {
        var processed = EnsureBatchDimension(image);
        if (!_options.UseTpsRectification &&
            (processed.Shape[^2] != _options.InputHeight || processed.Shape[^1] != _options.InputWidth))
            processed = Engine.Interpolate(
                processed, [_options.InputHeight, _options.InputWidth],
                InterpolateMode.Bilinear, alignCorners: false);
        var scaled = Engine.TensorMultiplyScalar(processed, NumOps.FromDouble(1.0 / 127.5));
        return Engine.TensorSubtract(
            scaled, Tensor<T>.CreateDefault(scaled.Shape.ToArray(), NumOps.One));
    }

    #endregion

    #region IDocumentModel Implementation

    /// <inheritdoc/>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage)
    {
        var preprocessed = PreprocessTextImage(documentImage);
        return SqueezeSingleBatch(
            _useNativeMode ? RunNativeForward(preprocessed) : RunOnnxInference(preprocessed));
    }

    private Tensor<T> SqueezeSingleBatch(Tensor<T> output)
        => output.Rank == 3 && output.Shape[0] == 1
            ? Engine.Reshape(output, [output.Shape[1], output.Shape[2]])
            : output;

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
    }

    /// <inheritdoc/>
    public string GetModelSummary()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("SVTR Model Summary");
        sb.AppendLine("==================");
        sb.AppendLine($"Mode: {(_useNativeMode ? "Native (Trainable)" : "ONNX (Inference)")}");
        sb.AppendLine($"Architecture: Single Visual Transformer");
        sb.AppendLine($"Embedding Dimension: {_embedDim}");
        sb.AppendLine($"Number of Layers: {_numLayers}");
        sb.AppendLine($"Attention Heads: {_numHeads}");
        sb.AppendLine($"Image Size: {ImageSize}x{_imageHeight}");
        sb.AppendLine($"Max Sequence Length: {MaxSequenceLength}");
        sb.AppendLine($"Charset Size: {_charset.Length}");
        sb.AppendLine($"Decoder: CTC");
        sb.AppendLine($"Total Layers: {Layers.Count}");
        return sb.ToString();
    }

    #endregion

    #region Preprocessing

    /// <summary>
    /// Applies SVTR's industry-standard preprocessing: text image preprocessing.
    /// </summary>
    /// <remarks>
    /// SVTR (Scene Vision Transformer for Text Recognition) uses text-specific preprocessing
    /// with height normalization and patch-based encoding.
    /// </remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage) => PreprocessTextImage(rawImage);

    /// <summary>
    /// Applies SVTR's industry-standard postprocessing: pass-through (transformer outputs are already final).
    /// </summary>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => modelOutput;

    #endregion

    #region Serialization

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "SVTR",
            Description = "SVTR for scene text recognition (IJCAI 2022)",
            FeatureCount = _embedDim,
            Complexity = _numLayers,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "embed_dim", _embedDim },
                { "num_layers", _numLayers },
                { "num_heads", _numHeads },
                { "image_height", _imageHeight },
                { "image_width", ImageSize },
                { "charset_size", _charset.Length },
                { "use_native_mode", _useNativeMode },
                { "paper_variant", "SVTR-Tiny" },
                { "input_geometry", _options.UseTpsRectification
                    ? $"TPS {_options.TpsInputHeight}x{_options.TpsInputWidth} -> {_options.InputHeight}x{_options.InputWidth}"
                    : $"{_options.InputHeight}x{_options.InputWidth}" },
                { "stage_dimensions", string.Join(",", _options.EmbedDimensions) },
                { "stage_depths", string.Join(",", _options.StageDepths) },
                { "stage_heads", string.Join(",", _options.StageHeads) },
                { "mixers", $"{_options.LocalMixingBlocks} local {_options.LocalWindowHeight}x{_options.LocalWindowWidth}; " +
                    $"{_options.StageDepths.Sum() - _options.LocalMixingBlocks} global" },
                { "drop_path_schedule", $"linear 0.0 -> {_options.DropPathRate}" },
                { "layer_count", Layers.Count },
                { "ctc_positions", _options.OutputCharacterPositions }
            },
            ModelDataProvider = () => SafeSerialize()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region NeuralNetworkBase Implementation

    /// <summary>
    /// Deferred on purpose. The base walk resolves each lazy layer's shape from the architecture's
    /// DECLARED input shape and, in doing so, pins the conv patch-embed's input channel count. That
    /// declared channel count does not match the RGB image actually fed at inference/training, so the
    /// eager walk would lock the conv to the wrong depth and throw "Expected input depth N, but got M"
    /// on the first forward. SVTR's conv stem is channel- and resolution-agnostic and resolves
    /// correctly from the FIRST real forward, so we skip the eager shape walk (pre-#1688 behavior:
    /// every layer resolves lazily on first Forward).
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var preprocessed = PreprocessTextImage(input);
        return _useNativeMode ? RunNativeForward(preprocessed) : RunOnnxInference(preprocessed);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        EnsureLayerRandomSeedsWired();
        return _useNativeMode
            ? RunNativeForward(PreprocessTextImage(input))
            : base.ForwardForTraining(input);
    }

    /// <inheritdoc />
    /// <remarks>The weights belong to the loaded graph in this mode. The base refuses
    /// the write on every parameter surface, so the guard is stated once, here.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    #endregion

    #region Disposal

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        // The ONNX model is owned by the base (DocumentNeuralNetworkBase.OnnxModel) and disposed there.
        base.Dispose(disposing);
    }

    #endregion
}
