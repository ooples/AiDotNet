using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.PointCloud;

/// <summary>
/// Concerto: joint 2D-3D self-supervised learning on a Point Transformer V3 backbone, read out per point.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> High-accuracy 3D point cloud segmentation. Multi-modal 3D scene understanding.
///
/// Common use cases:
/// - High-accuracy 3D point cloud segmentation
/// - Multi-modal 3D scene understanding
/// - Dense 3D prediction tasks
/// - Advanced LiDAR perception
/// </para>
/// <para>
/// <b>Backbone:</b> Concerto pretrains Sonata's encoder-only Point Transformer V3 (Pointcept PT-v3m2,
/// coordinates as features), built by <see cref="PointTransformerV3Encoder{T}"/> from the backbone
/// settings on <see cref="ConcertoOptions"/>. Its features are up-cast to full resolution and a linear
/// probe maps each point's feature to class logits.
/// </para>
/// <para>
/// <b>Input</b>: <c>[points, InputChannels]</c> or <c>[batch, points, InputChannels]</c> whose first three
/// channels are xyz in metres. <b>Output</b>: class logits <c>[..., points, NumClasses]</c>, one row per
/// point and equivariant to the order of the points. (The previous backbone convolved the cloud as a
/// one-channel image, so <c>[1, 128, 6]</c> came back as <c>[40, 128, 6]</c> - logits per point per
/// coordinate - and shuffling the points changed the answer.)
/// </para>
/// <para>
/// <b>Reference:</b> "Concerto: Joint 2D-3D Self-Supervised Learning Emerges Spatial
/// Representations" (arXiv:2510.23607).
/// </para>
/// <para>
/// <see cref="Pretrain"/> runs the paper's two objectives on this backbone: 3D intra-modal
/// self-distillation against an EMA teacher and 2D-3D cross-modal joint embedding against paired image
/// patch features, at the configured up-cast levels.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.ThreeDimensional, NeuralNetworkTaskType.ImageSegmentation,
///     inputSize: 6, outputSize: 40);
///
/// var trainPoints = Tensor&lt;float&gt;.CreateRandom(4, 128, 6);   // xyz then colour
/// var trainLabels = Tensor&lt;float&gt;.CreateRandom(4, 128, 40);
///
/// // Every tunable is set through the options object.
/// var options = new ConcertoOptions { NumClasses = 40, InputChannels = 6 };
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new Concerto&lt;float&gt;(architecture, options: options))
///     .Build(trainPoints, trainLabels);
///
/// var pointCloudTensor = Tensor&lt;float&gt;.CreateRandom(1, 128, 6);
/// Tensor&lt;float&gt; logits = result.Predict(pointCloudTensor);    // [1, 128, 40]
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Concerto: Joint 2D-3D Self-Supervised Learning Emerges Spatial Representations", "https://arxiv.org/abs/2510.23607", Year = 2025)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features, Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Classes, Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class Concerto<T> : Common.SemanticSegmentationBase<T>
{
    private readonly ConcertoOptions _options;

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are all inherited and
    // say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The backbone, or null in ONNX mode or with custom architecture layers.</summary>
    /// <remarks>Read from the layer list, so it follows a deserialized or cloned model.</remarks>
    internal PointTransformerV3Encoder<T>? Encoder => _useNativeMode && Layers.Count > 0 ? Layers[0] as PointTransformerV3Encoder<T> : null;

    /// <summary>The data-dependent serialization and pooling indices cannot be fused into a compiled plan.</summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <summary>Per-point logits are not an image-aligned map, so Predict does not resample them.</summary>
    private protected override bool ResamplesToInputResolution => false;

    /// <inheritdoc />
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => PointTransformerV3<T>.PointCloudContract(inputRank, _numClasses);

    /// <summary>Argmax over the class (last) axis: one class index per point.</summary>
    public override Tensor<T> GetClassMap(Tensor<T> image) => PointTransformerV3<T>.LastAxisArgMax(Segment(image));

    /// <summary>Softmax over the class (last) axis.</summary>
    public override Tensor<T> GetProbabilityMap(Tensor<T> image) => Engine.TensorSoftmax(Segment(image), -1);
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes Concerto in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: per-point cross-entropy over the last axis).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable Concerto model.
    /// </para>
    /// </remarks>
    public Concerto(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ConcertoOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and
        // defaults `optimizer` lazily via CreateDefaultOptimizer(), so null is passed straight through.
        : base(architecture, optimizer, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(-1),
            (options ??= new ConcertoOptions()).NumClasses)
    {
        _options = options; Options = _options;
        _options.Validate();
        _channels = _options.InputChannels;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes Concerto in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained Concerto from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public Concerto(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ConcertoOptions? options = null)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession.
        : base(architecture, onnxModelPath, (options ??= new ConcertoOptions()).NumClasses)
    {
        _options = options; Options = _options;
        _options.Validate();
        _channels = _options.InputChannels;
        InitializeLayers();
    }
    #endregion

    #region Public Methods
    /// <summary>
    /// Runs a forward pass to produce per-point segmentation logits.
    /// </summary>
    /// <param name="input">The point cloud <c>[points, InputChannels]</c> or <c>[batch, points, InputChannels]</c>, xyz first.</param>
    /// <returns>Logits <c>[..., points, NumClasses]</c>.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass a point cloud to get a class score for every point.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <summary>
    /// Runs Concerto's self-supervised pretraining: cross-modal distillation from paired camera
    /// views plus intra-modal self-distillation against a momentum teacher.
    /// </summary>
    /// <param name="samples">Point clouds with their paired views.</param>
    /// <param name="optimizer">Optimizer to use; when null one is built at the configured LearningRate.</param>
    /// <returns>The mean loss over the final epoch.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This teaches the model without any labels. It shows the network a
    /// point cloud and photographs of the same scene, and asks the point features to agree with
    /// what the camera sees at the same place. At the same time a slowly-moving copy of the network
    /// (the "teacher") supplies a second opinion the network must match. After pretraining, the
    /// usual labelled training needs far fewer examples.
    /// </para>
    /// <para>
    /// The teacher forward pass runs BEFORE the gradient tape is opened, and the teacher branch is
    /// additionally stop-gradiented inside the objective. The teacher is an exponential moving
    /// average of the student, so back-propagating into it lets the pair satisfy the loss by both
    /// drifting to a constant -- the standard collapse this formulation exists to avoid.
    /// </para>
    /// <para>
    /// <c>IntraModalUpcastLevel</c> and <c>CrossModalUpcastLevel</c> select how many poolings each
    /// objective's features are up-cast back through (Sonata's feature up-casting: every step concatenates
    /// the finer level's features with its cell's coarse ones), clamped to the encoder depth. The up-cast
    /// features are then carried to every input point, so each point of <see cref="ConcertoPretrainingSample{T}.Input"/>
    /// has one feature row. The cross-modal level must produce as many channels as the paired views carry
    /// per patch, because the objective takes a cosine similarity between the two; a mismatch throws here
    /// rather than silently comparing vectors of different widths.
    /// </para>
    /// </remarks>
    public T Pretrain(
        IReadOnlyList<ConcertoPretrainingSample<T>> samples,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Pretraining is not supported in ONNX mode. Use the native mode constructor.");
        if (samples is null) throw new ArgumentNullException(nameof(samples));
        if (samples.Count == 0)
            throw new ArgumentException("At least one pretraining sample is required.", nameof(samples));

        var opt = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate
            });

        var teacher = new Vector<T>(GetParameters().ToArray());
        Tensor<T>? center = null;
        T lastEpochLoss = NumOps.Zero;
        T intraModalWeight = NumOps.FromDouble(_options.IntraModalLossWeight);
        T crossModalWeight = NumOps.FromDouble(_options.CrossModalLossWeight);
        var sampleLosses = new T[samples.Count];
        bool anyEpoch = false;

        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < _options.PretrainingEpochs; epoch++)
            {
                for (int sampleIndex = 0; sampleIndex < samples.Count; sampleIndex++)
                {
                    var sample = samples[sampleIndex];
                    if (sample is null) throw new ArgumentException("A pretraining sample was null.", nameof(samples));

                    // Teacher pass first, outside any tape: swapping parameters mid-tape would
                    // record the teacher's ops against the student's graph.
                    var studentParameters = GetParameters();
                    Tensor<T> teacherLogits;
                    UpdateParameters(teacher);
                    try
                    {
                        teacherLogits = ForwardToUpcastLevel(sample.Input, _options.IntraModalUpcastLevel);
                    }
                    finally
                    {
                        UpdateParameters(studentParameters);
                    }

                    // The student objective on the shared eager tape step. The teacher logits and the center are
                    // this sample's constants, so a line-searching optimizer's re-evaluation sees the same objective.
                    var teacherTargets = teacherLogits;
                    var currentCenter = center;
                    Tensor<T> StudentObjective()
                    {
                        var studentIntra = ForwardToUpcastLevel(sample.Input, _options.IntraModalUpcastLevel);
                        var studentCross = ForwardToUpcastLevel(sample.Input, _options.CrossModalUpcastLevel);

                        ValidateCrossModalWidth(studentCross, sample);
                        ValidatePointCount(studentCross, sample);
                        ValidateViewCount(sample);

                        var intraLoss = ConcertoIntraModalObjective<T>.ComputeTapeLoss(
                            studentIntra, teacherTargets, currentCenter);
                        var crossLoss = ConcertoCrossModalObjective<T>.ComputeTapeLoss(
                            studentCross, sample.PointCoordinates, sample.Views,
                            _options.VisibilityDepthToleranceMeters);

                        return Engine.TensorAdd(
                            Engine.TensorMultiplyScalar(intraLoss, intraModalWeight),
                            Engine.TensorMultiplyScalar(crossLoss, crossModalWeight));
                    }

                    T lossValue = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
                        CollectModelTrainableTensors,
                        StudentObjective,
                        opt,
                        beforeUpdate: MarkTrainMutationStarted);
                    sampleLosses[sampleIndex] = lossValue;
                    InvalidateWeightCachesAfterSuccessfulWeightUpdate();

                    // EMA teacher and DINO centering, both AFTER the student moved -- updating the
                    // teacher first would make it track the pre-step student and lag by one sample.
                    ConcertoIntraModalObjective<T>.UpdateTeacher(
                        teacher, GetParameters(), _options.TeacherMomentum);

                    center ??= new Tensor<T>(new[] { teacherLogits.Shape[^1] });
                    ConcertoIntraModalObjective<T>.UpdateCenter(center, teacherLogits);
                }

                anyEpoch = true;
            }

            // The mean loss over the final epoch's samples.
            if (anyEpoch)
            {
                lastEpochLoss = MeanOfLosses(sampleLosses);
            }
        }
        finally
        {
            SetTrainingMode(false);
            // The DINO centering buffer lives only for this run: every step's tape is consumed inside the loop.
            center?.Dispose();
        }

        return lastEpochLoss;
    }
    #endregion

    #region Private Methods

    /// <summary>
    /// The mean of <paramref name="losses"/>, accumulated in double for a narrow <typeparamref name="T"/> and
    /// rounded to <typeparamref name="T"/> once (<see cref="ConcertoWideAccumulation{T}.MeanOverRows"/>).
    /// </summary>
    /// <remarks>
    /// Summing in Half overflows once the losses add up past 65504 (6554 samples at a loss of 10). Pre-scaling by
    /// <c>1 / sqrt(count)</c> only moves that limit (10000 losses of 30000 still sum to 3e6 after scaling by 0.01),
    /// and scaling by the full <c>1 / count</c> pushes small losses into Half's subnormal range (10000 losses of
    /// 0.001 become 1e-7 each and the mean comes out about 19% high).
    /// </remarks>
    internal static T MeanOfLosses(T[] losses)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (losses.Length == 0) return numOps.Zero;
        var mean = ConcertoWideAccumulation<T>.MeanOverRows(
            new Tensor<T>(new[] { losses.Length }, new Vector<T>(losses)));
        return mean.ToArray()[0];
    }

    /// <summary>
    /// Runs the encoder, up-casts its features through <paramref name="upcastLevel"/> poolings and carries
    /// them to every input point: <c>[total points, channels]</c>.
    /// </summary>
    /// <remarks>
    /// The level is clamped to the encoder depth rather than throwing: a published upcast level describes
    /// the paper's hierarchy, and a smaller configured backbone may have fewer poolings, in which case the
    /// deepest available up-cast is the honest answer.
    /// </remarks>
    private Tensor<T> ForwardToUpcastLevel(Tensor<T> input, int upcastLevel)
    {
        var encoder = Encoder ?? throw new InvalidOperationException(
            "Pretraining needs the built-in Concerto encoder, not custom architecture layers.");
        var (level, _, _, voxelInverse) = encoder.PrepareInput(input, IsTrainingMode);
        var levels = encoder.Encode(level, IsTrainingMode);
        int steps = Math.Max(0, Math.Min(upcastLevel, levels.Count - 1));
        var current = encoder.UpCast(levels, steps);

        // Carry the up-cast features to full resolution: each pooled level's inverse map sends every
        // parent point to its cell.
        var features = current.Features;
        while (current.Parent is not null)
        {
            var inverse = current.PoolingInverse ?? throw new InvalidOperationException("Missing pooling cluster map.");
            features = Engine.TensorIndexSelect(features, PtOps.Indices(inverse), 0);
            current = current.Parent;
        }

        // Points that shared a voxel were encoded once, as their voxel (see PrepareInput): each takes its voxel's row.
        return voxelInverse is null ? features : Engine.TensorIndexSelect(features, PtOps.Indices(voxelInverse), 0);
    }

    /// <summary>
    /// Rejects a sample whose coordinate count does not match the points of its input.
    /// </summary>
    /// <remarks>
    /// Each input point supplies exactly one feature vector, so the coordinates must line up
    /// one-to-one. Without this check the mismatch surfaces deep inside the engine as "Source array was
    /// not long enough", which says nothing about the real cause.
    /// </remarks>
    private static void ValidatePointCount(Tensor<T> studentCross, ConcertoPretrainingSample<T> sample)
    {
        int positions = studentCross.Shape[0];
        int points = sample.PointCoordinates.Shape[0];
        if (positions == points) return;

        throw new ArgumentException(
            $"The sample's input has {positions} points but it supplies {points} point coordinates. "
            + "Each input point is one feature vector of the cross-modal objective, so the two must match.",
            nameof(sample));
    }

    /// <summary>
    /// Rejects a sample that pairs a different number of images with the point cloud than
    /// <see cref="ConcertoOptions.ImagesPerPointCloud"/> configures.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Concerto does not sample the views itself -- the caller renders or selects them and hands
    /// them over on the sample -- so holding the caller to the configured pairing count is the one
    /// thing the model can do with the number. Without this, a sample carrying two views where the
    /// options say four trains on a quarter less cross-modal signal per cloud than configured and
    /// reports nothing.
    /// </para>
    /// </remarks>
    private void ValidateViewCount(ConcertoPretrainingSample<T> sample)
    {
        int configured = _options.ImagesPerPointCloud;
        if (sample.Views.Count == configured) return;

        throw new ArgumentException(
            $"The sample pairs {sample.Views.Count} view(s) with its point cloud, but "
            + $"ImagesPerPointCloud is {configured}. Supply that many views, or set "
            + "ImagesPerPointCloud to the number you intend to pair.",
            nameof(sample));
    }

    /// <summary>
    /// Rejects a sample whose paired views carry a different feature width than the decoder level
    /// feeding the cross-modal objective.
    /// </summary>
    private static void ValidateCrossModalWidth(Tensor<T> studentCross, ConcertoPretrainingSample<T> sample)
    {
        if (sample.Views.Count == 0) return;

        int pointWidth = studentCross.Shape[^1];
        int patchWidth = sample.Views[0].ImagePatchFeatures.Shape[^1];
        if (pointWidth == patchWidth) return;

        throw new ArgumentException(
            $"CrossModalUpcastLevel produces {pointWidth} channels but the paired views carry "
            + $"{patchWidth} per patch. The cross-modal objective is a cosine similarity between "
            + "the two, so they must match: either select a decoder level of the right width or "
            + "supply image features from an encoder of that width.",
            nameof(sample));
    }

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var features = input;
        foreach (var layer in Layers) features = layer.Forward(features);
        return features;
    }

    /// <inheritdoc />
    /// <remarks>Point clouds, not images: see <see cref="PointTransformerV3{T}.PredictPointCloudOnnx"/>.</remarks>
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
        => PointTransformerV3<T>.PredictPointCloudOnnx(_onnxSession, input);
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Initializes the encoder and decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the neural network layers.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Math.Max(0, Architecture.Layers.Count - 1);
            return;
        }

        // The Sonata-style PTv3 encoder (features up-cast to every point), then the linear probe.
        Layers.AddRange(LayerHelper<T>.CreateDefaultConcertoLayers(_options, _numClasses));
        _encoderLayerEnd = 1;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "Concerto" },
            { "Revision", PointTransformerV3Revision.M2Sonata.ToString() },
            { "InputChannels", _options.InputChannels },
            { "NumClasses", _numClasses },
            { "EncoderDepths", string.Join(",", _options.EncoderDepths) },
            { "EncoderChannels", string.Join(",", _options.EncoderChannels) },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };
    #endregion

    // NumClasses, IsOnnxMode and Segment come from SegmentationModelBase. GetClassMap and
    // GetProbabilityMap reduce over the class (LAST) axis, since the logits are per point.
}
