using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Foundational;

/// <summary>
/// BridgeTower: cross-modal alignment through bridge layers connecting vision and text encoder layers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// BridgeTower (Xu et al., AAAI 2023) introduces bridge layers that connect vision and text encoder
/// layers at multiple levels, enabling fine-grained cross-modal alignment. Each bridge layer consists
/// of cross-attention between corresponding encoder layers, creating bidirectional information flow
/// throughout the encoding process.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "BridgeTower: Building Bridges Between Encoders in Vision-Language Representation Learning" (Xu et al., AAAI 2023)</item></list></para>
/// <para><b>For Beginners:</b> BridgeTower is a vision-language model. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
/// var trainModel = new BridgeTower&lt;double&gt;(architecture, new BridgeTowerOptions());
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "BridgeTower: Building Bridges Between Encoders in Vision-Language Representation Learning",
    "https://arxiv.org/abs/2206.08657",
    Year = 2023,
    Authors = "Xu et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, WeightDecay = 0.01, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-8,
                ReferenceBatchSize = 4096,
                Source = "Xu et al. 2023, appendix G, pre-training hyperparameters of BridgeTower-Base: AdamW, learning "
                        + "rate 1e-5, weight decay 0.01, Adam epsilon 1e-8, beta1 0.9, beta2 0.98, batch size 4,096, 100k "
                        + "steps with 10k warmup and linear decay. Sec. 4.1 says 2e-5, but the appendix table and the "
                        + "released scripts/pre_train.sh (microsoft/BridgeTower 90f4bac, learning_rate=1e-5) agree on 1e-5. "
                        + "The model keeps its own optimizer and is verified against this record; the five-times rate of "
                        + "the cross-modal layers is not applied.")]
public partial class BridgeTower<T> : VisionLanguageModelBase<T>, IVisionLanguageFusionModel<T>
{
    private readonly BridgeTowerOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    // Foundational fusion split: vision in Layers, text + bridge fusion as auxiliaries.
    private readonly List<ILayer<T>> _bridgeFusionLayers = new List<ILayer<T>>();

    public BridgeTower(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        BridgeTowerOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new BridgeTowerOptions();
        Options = _options;
        SyncImageSizeWithArchitecture();
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.FusionDim;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public BridgeTower(
        NeuralNetworkArchitecture<T> architecture,
        BridgeTowerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new BridgeTowerOptions();
        Options = _options;
        SyncImageSizeWithArchitecture();
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                // The rate and the weight decay come from the options; the moments from the paper.
                new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    Beta2 = 0.98,
                    Epsilon = 1e-8,
                }));
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.FusionDim;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    private void SyncImageSizeWithArchitecture()
    {
        int h = Architecture.InputHeight;
        int w = Architecture.InputWidth;
        if (h > 0 && w > 0 && h == w)
            _options.ImageSize = h;
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.FusionDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int FusionEmbeddingDim => _options.FusionDim;
    /// <inheritdoc />
    public int MaxSequenceLength => _options.MaxSequenceLength;

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(p));
        var c = p;
        foreach (var l in Layers)
            c = l.Forward(c);
        return L2Normalize(c);
    }

    /// <inheritdoc />
    public Tensor<T> FuseImageText(Tensor<T> image, string text)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        // Vision encoder with bridge cross-attention layers (Layers).
        var visionOut = p;
        foreach (var l in Layers)
            visionOut = l.Forward(visionOut);

        // Text encoder + bridge fusion (auxiliary stream). The auxiliary
        // stream contains both the text encoder layers and the bridge fusion
        // layers concatenated; we feed the text tokens through the text
        // portion, then concatenate with vision and run through the fusion.
        var textTokens = TokenizeText(text);
        var current = textTokens;
        foreach (var l in _bridgeFusionLayers)
            current = l.Forward(current);

        var fused = visionOut.ConcatenateTensors(current);
        return fused;
    }

    /// <inheritdoc />
    public T ComputeMatchingScore(Tensor<T> image, string text)
    {
        var imageEmb = EncodeImage(image);
        var textTokens = TokenizeText(text);
        Tensor<T> textEmb;
        if (IsOnnxMode && OnnxModel is not null)
        {
            textEmb = L2Normalize(OnnxModel.Run(textTokens));
        }
        else
        {
            var c = textTokens;
            foreach (var l in _bridgeFusionLayers)
                c = l.Forward(c);
            textEmb = L2Normalize(c);
        }
        return CosineSimilarity(imageEmb, textEmb);
    }

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture is DualStreamArchitecture<T> dual)
        {
            Layers.AddRange(dual.VisionLayers);
            _bridgeFusionLayers.AddRange(dual.TextLayers);
            RegisterAuxiliaryEncoderStream(_bridgeFusionLayers);
            return;
        }

        int blockSize = _options.DropoutRate > 0 ? 6 : 5;
        // Vision encoder: LN + N vision blocks, with bridge cross-attention at evenly-spaced intervals
        int bridgeInterval =
            _options.NumVisionLayers > 0
                ? Math.Max(1, _options.NumVisionLayers / Math.Max(1, _options.NumBridgeLayers))
                : 1;
        int numVisionBridges =
            _options.NumVisionLayers > 1 ? ((_options.NumVisionLayers - 1) / bridgeInterval) : 0;
        int bridgeCrossAttnLayers = _options.DropoutRate > 0 ? 3 : 2; // MHA + LN + optional Dropout
        int visionLayerEnd =
            2
            + _options.NumVisionLayers * blockSize
            + numVisionBridges * bridgeCrossAttnLayers
            + (_options.VisionDim != _options.FusionDim ? 1 : 0);

        var allLayers = LayerHelper<T>.CreateDefaultBridgeFusionLayers(
            _options.VisionDim,
            _options.TextDim,
            _options.FusionDim,
            _options.NumVisionLayers,
            _options.NumTextLayers,
            _options.NumBridgeLayers,
            _options.NumHeads,
            _options.DropoutRate,
            _options.PatchSize
        );

        int idx = 0;
        foreach (var layer in allLayers)
        {
            if (idx < visionLayerEnd)
                Layers.Add(layer);
            else
                _bridgeFusionLayers.Add(layer);
            idx++;
        }

        RegisterAuxiliaryEncoderStream(_bridgeFusionLayers);
    }

    private Tensor<T> TokenizeText(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        var encoding = _tokenizer.Encode(text);
        int seqLen = Math.Min(encoding.TokenIds.Count, _options.MaxSequenceLength);
        var tokens = TokenIdsToTensor(encoding.TokenIds, seqLen);
        return tokens;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        SetTrainingMode(false);
        var c = PreprocessImage(input);
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    // This forwarded to a helper the base now calls from its own
    // GetExtraTrainableLayers, so the override restated it. Removed under AIDN082.

    /// <inheritdoc />
    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "BridgeTower-Native" : "BridgeTower-ONNX",
            Description =
                "BridgeTower: Building Bridges Between Encoders in Vision-Language Representation Learning (Xu et al., AAAI 2023)",
            FeatureCount = _options.FusionDim,
            Complexity =
                _options.NumVisionLayers + _options.NumTextLayers + _options.NumBridgeLayers,
        };
        m.AdditionalInfo["Architecture"] = "BridgeTower";
        m.AdditionalInfo["FusionType"] = _options.FusionType.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(BridgeTower<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        if (disposing)
        {
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
