using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Robotics;

/// <summary>
/// Octo: open-source generalist robot policy trained on 800K demonstrations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Octo (Berkeley, 2024) is an open-source generalist robot policy trained on 800K demonstrations
/// from the Open X-Embodiment dataset. It uses a transformer backbone that processes interleaved
/// image observations and language task specifications, outputting continuous robot actions
/// that generalize across different robot embodiments and manipulation tasks.
/// </para>
/// <para>
/// The published language model is not implemented yet: training, <c>Predict</c> and <c>EncodeImage</c> run a generic
/// vision-language layer stack, and the methods that would give this model's answer throw <see cref="NotSupportedException"/>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Octo: An Open-Source Generalist Robot Policy (Berkeley, 2024)"</item></list></para>
/// <para><b>For Beginners:</b> Octo is an open-source vision-language-action model for generalist
/// robot control across different robot platforms. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an Octo model for generalist robot policy
/// // open-source model trained on 800K robot demonstrations
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new Octo&lt;double&gt;(architecture, new OctoOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; features = model.EncodeImage(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Robotics)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Octo: An Open-Source Generalist Robot Policy",
    "https://arxiv.org/abs/2405.12213",
    Year = 2024,
    Authors = "Ghosh et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-4, WeightDecay = 0.1,
                ReferenceBatchSize = 2048, WarmupSteps = 2000, MaxGradientNorm = 1.0,
                Schedule = LearningRateSchedulerType.Noam,
                Source = "Octo Model Team 2024, Table IV: AdamW with a learning rate of 3e-4, 2000 "
                        + "warmup steps, a reciprocal square-root scheduler, a weight decay of 0.1, a "
                        + "gradient clip threshold of 1 and a batch size of 2048. The reciprocal "
                        + "square-root decay is declared as the Noam schedule, which is that same "
                        + "inverse-square-root shape with a linear warmup. The factory call is already "
                        + "present at the construction site; only the declaration was missing.")]
public partial class Octo<T> : VisionLanguageModelBase<T>, IVisionLanguageAction<T>
{
    private readonly OctoOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public Octo(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        OctoOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new OctoOptions();
        Options = _options;
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public Octo(
        NeuralNetworkArchitecture<T> architecture,
        OctoOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new OctoOptions();
        Options = _options;
        _useNativeMode = true;
        // Honor the configured (paper-aligned) learning rate. OctoOptions falls back to 1e-4
        // — the AdamW rate Octo (Octo Model Team 2024) and VLA transformers train at — but the optimizer
        // previously ignored it and used AdamW's built-in default (~1e-3), which overshoots and DIVERGES
        // on the smaller-scale configurations (MoreData_ShouldNotDegrade: 200-iter loss > 50-iter loss).
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = PaperOptimizerFactory.LearningRateFor(this, _options) });
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        InitializeLayers();
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int MaxGenerationLength => _options.MaxGenerationLength;
    /// <inheritdoc />
    public int DecoderEmbeddingDim => _options.DecoderDim;
    /// <inheritdoc />
    public string LanguageModelName => _options.LanguageModelName;
    /// <inheritdoc />
    public int ActionDimension => _options.ActionDimension;

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(p));
        var c = p;
        for (int i = 0; i < _encoderLayerEnd; i++)
            c = Layers[i].Forward(c);
        return L2Normalize(c);
    }

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">In native mode, because this model's published language model is not
    /// implemented; in ONNX mode when a prompt is given, because the graph receives only the image.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        return RunAnswerGraph(image, prompt);
    }

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always, until the published architecture is implemented.</exception>
    public Tensor<T> PredictAction(Tensor<T> observation, string instruction) =>
        throw NotImplementedToPaper(nameof(PredictAction));

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Layers.Count / 2;
        }
        else
        {
            // Learnable input PROJECTION of the observation tokens, applied BEFORE the transformer
            // backbone. Octo (Octo Model Team 2024) tokenizes observations via a patch/linear embedding
            // and adds positional embeddings before the backbone; CreateDefaultRoboticsActionLayers omits
            // that leading projection and starts with a LayerNorm. A LayerNorm removes each token's mean,
            // so a CONSTANT observation input collapses to a position-only value INDEPENDENT of the input
            // value — different observations (e.g. all-0.1 vs all-0.9) then produce identical embeddings
            // and outputs (DifferentInputs / DifferentImages collapse). A learnable linear projection
            // breaks that symmetry (Dense(x) differs for constant 0.1 vs 0.9), matching the paper's
            // token-embedding stage.
            Layers.Add(new DenseLayer<T>(_options.VisionDim, new IdentityActivation<T>() as IActivationFunction<T>));
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultRoboticsActionLayers(
                    _options.VisionDim,
                    _options.DecoderDim,
                    256,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers,
                    2,
                    _options.NumHeads,
                    _options.DropoutRate
                )
            );
            ComputeEncoderDecoderBoundary();
        }
    }

    private void ComputeEncoderDecoderBoundary()
    {
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        // +1 leading input projection, +1 leading vision LayerNorm, + numVisionLayers blocks, + 2 for the
        // MLP projection (Dense + LayerNorm) that bridges the vision encoder to the decoder.
        // The input projection (Dense), the vision blocks, then the MLP projection (Dense + LayerNorm).
        _encoderLayerEnd = 1 + _options.NumVisionLayers * lpb + 2;
    }


    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var c = NormalizePredictInput(input, _options.ImageMean, _options.ImageStd);
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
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
            Name = _useNativeMode ? "Octo-Native" : "Octo-ONNX",
            Description =
                "Octo: open-source generalist robot policy trained on 800K demonstrations.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Octo";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(Octo<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
