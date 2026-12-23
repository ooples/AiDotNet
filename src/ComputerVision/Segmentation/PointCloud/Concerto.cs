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

    /// <inheritdoc />
    /// <remarks>
    /// Voxels, serialized orders, attention patches and pooling cells follow from the coordinates and this step's
    /// shuffles, never from a weight. The encoder computes them before the step (<see
    /// cref="PointTransformerV3Encoder{T}.StageTrainingStep"/>) and the compiled plan reads them as inputs.
    /// </remarks>
    private protected override bool StagesCompiledTrainingStep => true;

    /// <inheritdoc />
    private protected override AiDotNet.Training.StagedTrainingStep<T>? StageCompiledTrainingStep(Tensor<T> input, Tensor<T> expected)
        => _useNativeMode
            ? PointTransformerV3Encoder<T>.StageableIn(Layers)?.StageTrainingStep(input, expected, LossFunction, _numClasses)
            : null;

    /// <inheritdoc />
    private protected override AiDotNet.Training.StagedTrainingStep<T>? StageCompiledForward(Tensor<T> input)
        => _useNativeMode ? PointTransformerV3Encoder<T>.StageableIn(Layers)?.StageForward(input) : null;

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
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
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
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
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
                InitialLearningRate = _options.LearningRate,
                // The official pretraining clips at norm 3 (clip_grad = 3.0,
                // https://github.com/Pointcept/Pointcept/blob/main/configs/concerto/pretrain-concerto-v1m1-0-base.py#L11),
                // carried by ConcertoOptions.MaxGradNorm.
                EnableGradientClipping = _options.MaxGradNorm > 0,
                MaxGradientNorm = Math.Max(0.0, _options.MaxGradNorm)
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

                    if (CompilesPretraining)
                    {
                        // The same objective with everything the host decides computed up front, on a compiled plan.
                        var staged = OnGradientPlanWhenDeclined(
                            StagePretrainingObjective(sample, teacherLogits, center), opt, EncoderParameters);
                        MarkTrainMutationStarted();
                        sampleLosses[sampleIndex] = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
                            EncoderParameters, staged, opt);
                    }
                    else
                    {
                        // The student objective on the shared eager tape step. The teacher logits and the center are
                        // this sample's constants, so a line-searching optimizer's re-evaluation sees the same objective.
                        var teacherTargets = teacherLogits;
                        var currentCenter = center;
                        Tensor<T> StudentObjective()
                        {
                            var studentIntra = ForwardToUpcastLevel(sample.Input, _options.IntraModalUpcastLevel);
                            var studentCross = ForwardToUpcastLevel(sample.Input, _options.CrossModalUpcastLevel);

                            ValidateCrossModalWidth(studentCross.Shape[^1], sample);
                            ValidatePointCount(studentCross.Shape[0], sample);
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
                    }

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
        var encoder = RequireEncoder();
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

    /// <summary>Whether a pretraining step can run on a compiled plan; otherwise it takes the eager tape as it is.</summary>
    private static bool CompilesPretraining
        => AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double));

    /// <summary>The buckets of the compiled pretraining step, with their hit and miss counts.</summary>
    internal PointCloudBuckets PretrainingBuckets { get; } = new();

    // The linear probe takes no part in pretraining, and a plan would apply weight decay to it.
    private IReadOnlyList<Tensor<T>> EncoderParameters() => RequireEncoder().GetTrainableParameters();

    private PointTransformerV3Encoder<T> RequireEncoder() => Encoder ?? throw new InvalidOperationException(
        "Pretraining needs the built-in Concerto encoder, not custom architecture layers.");

    /// <summary>
    /// The student objective of one sample as a function of the weights alone: both student forwards' geometry and draws
    /// (intra-modal first, as the eager objective runs them), the teacher's probabilities and the points each image patch
    /// sees are computed here, so every sample of a bucket is the same graph over other tensors.
    /// </summary>
    private Func<Tensor<T>> StagePretrainingObjective(ConcertoPretrainingSample<T> sample, Tensor<T> teacherLogits,
        Tensor<T>? center)
    {
        var encoder = RequireEncoder();
        var (intra, _, pointsPerCloud) = encoder.StageInput(sample.Input);
        var (cross, _, _) = encoder.StageInput(sample.Input);
        int deepest = intra.Levels.Count - 1;
        int intraSteps = Math.Max(0, Math.Min(_options.IntraModalUpcastLevel, deepest));
        int crossSteps = Math.Max(0, Math.Min(_options.CrossModalUpcastLevel, deepest));
        int crossWidth = 0;
        for (int s = deepest - crossSteps; s <= deepest; s++) crossWidth += encoder.EncoderChannels[s];
        ValidateCrossModalWidth(crossWidth, sample);
        ValidatePointCount(cross.Points, sample);
        ValidateViewCount(sample);

        int clouds = intra.BatchCount;
        var sizes = new[] { pointsPerCloud }.Concat(intra.Sizes()).ToArray();
        var limits = Enumerable.Repeat(int.MaxValue, sizes.Length).ToArray();
        // Both forwards see the same voxels and differ only in their shuffles and drop paths.
        var capacities = PretrainingBuckets.Select(new[] { clouds }, sizes, limits,
            new[] { 1 }.Concat(intra.SizeLimits(1)).ToArray());
        int pointCapacity = capacities[0];
        var intraCloud = new PaddedPointCloud<T>(intra, capacities, offset: 1, pointCapacity);
        var crossCloud = new PaddedPointCloud<T>(cross, capacities, offset: 1, pointCapacity);
        // A padded point has no teacher probabilities and no weight in either objective's mean.
        int teacherWidth = teacherLogits.Shape[^1];
        var teacherProbabilities = PointCloudLeaves.PadPoints(ConcertoIntraModalObjective<T>.StageTeacher(teacherLogits, center),
            clouds, pointCapacity, teacherWidth, NumOps.Zero, new[] { clouds * pointCapacity, teacherWidth });
        var pointWeights = PointCloudLeaves.Values<T>(PointCloudLeaves.PadPoints(
            Enumerable.Repeat(1.0 / intra.Points, intra.Points).ToArray(), clouds, pointCapacity, 1, 0.0),
            new[] { clouds * pointCapacity, 1 });
        var matches = ConcertoCrossModalObjective<T>.Stage(sample.PointCoordinates, sample.Views,
            _options.VisibilityDepthToleranceMeters, clouds, pointCapacity);
        T intraModalWeight = NumOps.FromDouble(_options.IntraModalLossWeight);
        T crossModalWeight = NumOps.FromDouble(_options.CrossModalLossWeight);

        return () =>
        {
            var studentIntra = PointFeatures(encoder, intraCloud, intraSteps);
            var loss = Engine.TensorMultiplyScalar(Engine.Reshape(
                ConcertoIntraModalObjective<T>.CrossEntropy(studentIntra, teacherProbabilities, pointWeights), new[] { 1 }), intraModalWeight);
            if (matches.Views.Count == 0) return loss;
            var studentCross = PointFeatures(encoder, crossCloud, crossSteps);
            return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(
                ConcertoCrossModalObjective<T>.ComputeStagedLoss(studentCross, matches), crossModalWeight));
        };
    }

    // ForwardToUpcastLevel on a padded cloud: the up-cast features of every input point.
    private Tensor<T> PointFeatures(PointTransformerV3Encoder<T> encoder, PaddedPointCloud<T> cloud, int steps)
    {
        var features = encoder.ForwardPadded(cloud);
        return Engine.TensorIndexSelect(encoder.UpCastPadded(cloud, features, steps),
            cloud.PointRows(features.Length - 1 - steps), 0);
    }

    /// <summary>
    /// Rejects a sample whose coordinate count does not match the points of its input.
    /// </summary>
    /// <remarks>
    /// Each input point supplies exactly one feature vector, so the coordinates must line up
    /// one-to-one. Without this check the mismatch surfaces deep inside the engine as "Source array was
    /// not long enough", which says nothing about the real cause.
    /// </remarks>
    private static void ValidatePointCount(int positions, ConcertoPretrainingSample<T> sample)
    {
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
    private static void ValidateCrossModalWidth(int pointWidth, ConcertoPretrainingSample<T> sample)
    {
        if (sample.Views.Count == 0) return;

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
