using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// What the Grounding DINO detectors share: finding the regions a caption's phrases name, detection by category, and
/// training on grounded phrases, over the network their options describe.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Use one of the models derived from this class, such as <see cref="GroundingDINO{T}"/>. They
/// are all used the same way: describe objects in words, and get their boxes.</para>
/// </remarks>
public abstract partial class GroundingDetectorBase<T> : VisionLanguageModelBase<T>, IVisualGroundingModel<T>, IGroundingTrainable<T>,
    ISampleObjectiveModel<T, GroundingSample<T>>
{
    private readonly GroundingDetectorOptions _detectorOptions;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _disposed;
    private IGroundingDetector<T>? _detector;
    private HashSet<Tensor<T>>? _trained;

    private protected IGroundingDetector<T> Detector => _detector ?? throw new InvalidOperationException("The network is not initialized.");

    /// <summary>The Grounding DINO network.</summary>
    internal virtual GroundingDinoNetwork<T> Network => Detector is GroundingDinoDetector<T> detector
        ? detector.Network
        : throw new InvalidOperationException("This model runs another detector.");

    /// <summary>Builds the detector and its layers. It runs inside this class's constructor, before a derived class's.</summary>
    private protected virtual IGroundingDetector<T> CreateDetector(List<LayerBase<T>> layers, GroundingDetectorOptions options, int seed)
        => new GroundingDinoDetector<T>(Engine, layers, (IGroundingDetectorOptions)options, seed);

    private protected TResult Evaluate<TResult>(Func<TResult> run) => GroundingDinoDetector<T>.Evaluate(Detector, run);

    private protected GroundingDetectorBase(NeuralNetworkArchitecture<T> architecture, GroundingDetectorOptions options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
        : base(architecture)
    {
        _detectorOptions = options;
        Options = options;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: options.LearningRate,
                weightDecayOverride: options.WeightDecay)
            ?? throw new InvalidOperationException($"{GetType().Name} declares its paper recipe.");
        base.ImageSize = options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = options.DecoderDim;
        InitializeLayers();
    }

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <summary>The width of the image tokens <see cref="EncodeImage"/> returns.</summary>
    public int EmbeddingDimension => _detectorOptions.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _detectorOptions.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;

    /// <summary>The most detections <see cref="GroundText"/> returns (the highest scoring ones).</summary>
    public int MaxDetections => _detectorOptions.MaxDetections;

    protected override void InitializeLayers()
    {
        if (_detectorOptions is null || _detector is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException($"{GetType().Name.Split('`')[0]} builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _detector = CreateDetector(layers, _detectorOptions, _detectorOptions.Seed ?? 42);
        Layers.AddRange(layers);
    }

    /// <summary>Loads an official checkpoint's state dict (Hugging Face names).</summary>
    internal void LoadTorchWeights(Func<string, int[], double[]> read)
        => Detector.LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));

    /// <summary>The same, straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Detector.LoadTorchWeights(source);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (_detector is not null) _detector.Training = isTraining;
    }

    /// <summary>The parts the detector's stage trains.</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        if (Detector.TrainedLayers is not { } trained) return candidates;
        _trained ??= new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(trained), TensorReferenceComparer<Tensor<T>>.Instance);
        return candidates.Where(_trained.Contains).ToList();
    }

    /// <summary>
    /// The image tokens before they meet the text: every feature level (the backbone's and the extra stride-2 level),
    /// projected to the model width and group-normalized, flattened and concatenated, <c>[tokens, DecoderDim]</c> (or
    /// <c>[B, tokens, DecoderDim]</c>), from images in 0..1.
    /// </summary>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        return Evaluate(() => Tokens(image));
    }

    private Tensor<T> Tokens(Tensor<T> image)
    {
        var tokens = Detector.ImageTokens(GroundingDinoDetector<T>.Batched(Engine, image));
        return image.Rank == 3 ? Engine.Reshape(tokens, new[] { tokens.Shape[1], tokens.Shape[2] }) : tokens;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Tokens(input);

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Tokens(input);

    /// <summary>
    /// The regions the caption's phrases name (the official <c>predict</c>): each query whose best token probability
    /// exceeds the box threshold (<see cref="GroundingDetectorOptions.ConfidenceThreshold"/>), with that probability, its box
    /// as fractions of the image, and the words whose tokens exceed the text threshold.
    /// </summary>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="caption">Period-separated phrases, such as "cat . remote control .".</param>
    public IReadOnlyList<GroundingDetection<T>> Ground(Tensor<T> image, string caption)
    {
        ThrowIfDisposed();
        return Detector.Ground(GroundingDinoDetector<T>.Batched(Engine, image), caption);
    }

    /// <summary>
    /// <see cref="Ground"/> as a tensor <c>[n, 5]</c> of (x1, y1, x2, y2, score) rows, the highest-scoring
    /// <see cref="MaxDetections"/> in query order.
    /// </summary>
    public Tensor<T> GroundText(Tensor<T> image, string textQuery)
        => GroundingRows<T>.Boxes(GroundingDinoDetector<T>.Strongest(Ground(image, textQuery), MaxDetections));

    /// <summary>
    /// The official <c>predict_with_classes</c>: the categories joined as "a. b" into one caption, and each detection's
    /// class the first category its phrase contains (-1 when none does). Rows <c>[n, 6]</c> of (x1, y1, x2, y2, class,
    /// score).
    /// </summary>
    public Tensor<T> DetectObjects(Tensor<T> image, IReadOnlyList<string> categories)
    {
        if (categories is null || categories.Count == 0) throw new ArgumentException("Name at least one category.", nameof(categories));
        return GroundingRows<T>.Classified(
            GroundingDinoDetector<T>.Strongest(Ground(image, string.Join(". ", categories)), MaxDetections), categories, Detector.ClassOf);
    }

    /// <summary>
    /// One training step on an image, its caption and the boxes its phrases name, with the paper's loss (Hungarian
    /// matching; contrastive focal, L1 and GIoU losses on every decoder layer and the encoder's selected queries).
    /// </summary>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="caption">Period-separated phrases, such as "cat . remote control .".</param>
    /// <param name="boxes">The boxes, each naming one of the caption's phrases.</param>
    public void TrainGrounding(Tensor<T> image, string caption, IReadOnlyList<GroundingBox> boxes)
        => Train(new GroundingSample<T>(image, caption, boxes));

    private T Step(GroundingSample<T> sample)
    {
        ThrowIfDisposed();
        var batch = GroundingDinoDetector<T>.Batched(Engine, sample.Image);
        var objective = Detector.Objective(sample, training: true);
        return TrainWithCustomObjective(batch, batch, (x, _) => objective(x), _optimizer);
    }

    /// <summary><see cref="TrainGrounding"/> on a sample, which is how <c>AiModelBuilder.Build(samples)</c> trains these models.</summary>
    /// <returns>The loss of the step.</returns>
    public T Train(GroundingSample<T> sample)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        return Step(sample);
    }

    /// <summary><see cref="EvaluateGroundingLoss"/> on a sample.</summary>
    public T EvaluateTrainingObjective(GroundingSample<T> sample)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        ThrowIfDisposed();
        var batch = GroundingDinoDetector<T>.Batched(Engine, sample.Image);
        var objective = Detector.Objective(sample, training: false);
        return Evaluate(() => objective(batch)[0]);
    }

    /// <summary>The paper's loss on an image, its caption and boxes, without training (dropout off).</summary>
    public T EvaluateGroundingLoss(Tensor<T> image, string caption, IReadOnlyList<GroundingBox> boxes)
        => EvaluateTrainingObjective(new GroundingSample<T>(image, caption, boxes));

    /// <summary>These detectors train on grounded phrases, which a tensor target cannot carry.</summary>
    /// <exception cref="NotSupportedException">Always: use <see cref="TrainGrounding"/>.</exception>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
        => throw new NotSupportedException(
            $"{GetType().Name.Split('`')[0]} trains on an image, a caption and the boxes its phrases name: use TrainGrounding(image, caption, boxes), or AiModelBuilder.Build(samples) with GroundingSample.");

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">The file holds another network: the options differ, or an earlier release saved
    /// it, before the model had its published layers. The model stays as it was.</exception>
    public override void Deserialize(Stream source)
    {
        if (!SerializedArchitectureAdoption.IsActive && Layers.Count > 0 && SavedNetworkHeader.Read(Architecture, source) is { } saved)
        {
            var first = Layers[0].GetType();
            if (saved.Layers != Layers.Count || saved.FirstType != DeserializationHelper.GetLayerTypeIdentity(
                    first.IsGenericType ? first.GetGenericTypeDefinition() : first))
                throw new NotSupportedException(
                    $"The file holds a network of {saved.Layers} layers, but {GetType().Name.Split('`')[0]} with these options has {Layers.Count}. "
                    + "Either the options differ from the saved model's, or the file comes from an earlier release, whose network was a "
                    + "different one: its weights cannot be used, so train the model again.");
        }
        base.Deserialize(source);
    }

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => true;

    /// <summary>Normalizes images in 0..1 with the options' mean and deviation (ImageNet's).</summary>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => Detector.Normalize(GroundingDinoDetector<T>.Batched(Engine, image));

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    private protected void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(GroundingDetectorBase<T>));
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
