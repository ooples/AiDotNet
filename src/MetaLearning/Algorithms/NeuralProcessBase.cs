using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors;
using AiDotNet.Data.Structures;
using AiDotNet.Tensors.Engines.Autodiff;

using AiDotNet.Models.Parameters;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Base class for the Neural Process family of meta-learning algorithms.
/// Provides shared infrastructure for encoding context sets, aggregating representations,
/// and decoding target predictions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Neural Processes (NPs) are a family of models that define a distribution over functions.
/// They encode a context set (observed points) into a representation and use it to make
/// predictions at target points. Unlike gradient-based meta-learners (MAML), NPs perform
/// adaptation through a single forward pass via amortized inference.
/// </para>
/// <para><b>For Beginners:</b> Neural Processes are like learning a recipe for making predictions:
///
/// 1. **Context set** = examples you've already seen (like support set in few-shot learning)
/// 2. **Encoder** = summarizes what you've seen into a compact representation
/// 3. **Aggregator** = combines individual summaries into one global summary
/// 4. **Decoder** = uses the summary to make predictions at new points
///
/// Different NP variants differ in how they encode, aggregate, and decode:
/// - CNP: Simple mean aggregation, point predictions
/// - NP: Adds a latent variable for uncertainty
/// - ANP: Adds attention for better predictions
/// </para>
/// </remarks>
public abstract partial class NeuralProcessBase<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    /// <summary>
    /// Learned encoder-side parameters: the context encoder and, when the variant has them, its attention and latent
    /// encoder. Sized by the first episode for its embedding and target widths.
    /// </summary>
    [TrainableParameter]
    protected Vector<T> EncoderParams;

    /// <summary>Learned decoder parameters, sized by the first episode with the encoder.</summary>
    [TrainableParameter]
    protected Vector<T> DecoderParams;

    /// <summary>Dimensionality of the representation space.</summary>
    protected readonly int RepresentationDim;

    /// <summary>Initializes shared NP infrastructure.</summary>
    protected NeuralProcessBase(
        IFullModel<T, TInput, TOutput> metaModel,
        ILossFunction<T> lossFunction,
        IMetaLearnerOptions<T> options,
        IEpisodicDataLoader<T, TInput, TOutput>? dataLoader,
        IGradientBasedOptimizer<T, TInput, TOutput>? metaOptimizer,
        IGradientBasedOptimizer<T, TInput, TOutput>? innerOptimizer,
        int representationDim = 128)
        : base(metaModel, lossFunction, options, dataLoader, metaOptimizer, innerOptimizer,
               optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        if (representationDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(representationDim), "Representation dimension must be positive.");

        RepresentationDim = representationDim;
        EncoderParams = InitializeParams(representationDim * 2);
        DecoderParams = InitializeParams(representationDim * 2);
    }

    /// <summary>Base value for the modulation scale sigmoid.</summary>
    private const double ModScaleBase = 0.5;

    /// <summary>Range of the modulation scale sigmoid output.</summary>
    private const double ModScaleRange = 0.5;

    /// <summary>Center of the sigmoid for modulation scale computation.</summary>
    private const double ModScaleSigmoidCenter = 1.0;

    /// <summary>
    /// Builds context representations from support features and labels by encoding each
    /// example as a context pair via <see cref="EncodeContextPair"/>.
    /// </summary>
    protected List<Vector<T>> BuildContextRepresentations(Vector<T>? supportFeatures, Vector<T>? supportLabels)
        => BuildContextRepresentations(supportFeatures, supportLabels, supportLabels?.Length ?? 0);

    /// <summary>
    /// Encodes <paramref name="exampleCount"/> context pairs: example i takes its run of the flattened features and
    /// its run of the flattened labels, so a multi-output episode keeps one representation per example rather than
    /// one per output value.
    /// </summary>
    protected List<Vector<T>> BuildContextRepresentations(Vector<T>? supportFeatures, Vector<T>? supportLabels, int exampleCount)
    {
        var contextReps = new List<Vector<T>>();
        if (supportFeatures != null && supportLabels != null && supportFeatures.Length > 0 && supportLabels.Length > 0)
        {
            int numEx = Math.Max(1, exampleCount);
            int fDim = Math.Max(1, supportFeatures.Length / numEx);
            int lDim = Math.Max(1, supportLabels.Length / numEx);
            for (int i = 0; i < numEx; i++)
            {
                int fStart = i * fDim;
                int fLen = Math.Min(fDim, supportFeatures.Length - fStart);
                if (fLen <= 0) break;
                int lStart = Math.Min(i * lDim, supportLabels.Length - 1);
                int lLen = Math.Max(1, Math.Min(lDim, supportLabels.Length - lStart));
                contextReps.Add(EncodeContextPair(
                    supportFeatures.GetSubVector(fStart, fLen), supportLabels.GetSubVector(lStart, lLen)));
            }
        }
        return contextReps;
    }

    /// <summary>
    /// Computes a modulation scale from a representation vector using a shifted sigmoid
    /// that maps representation norm to [ModScaleBase, ModScaleBase + ModScaleRange].
    /// </summary>
    protected double ComputeModScale(Vector<T> rep)
    {
        double norm = rep.Length > 0
            ? Math.Sqrt(NumOps.ToDouble(Engine.DotProduct(rep, rep)) / rep.Length)
            : 0.0;
        return ModScaleBase + ModScaleRange / (1.0 + Math.Exp(-norm + ModScaleSigmoidCenter));
    }

    /// <summary>Initializes parameter vector with small random values.</summary>
    protected Vector<T> InitializeParams(int size)
    {
        if (size <= 0) return new Vector<T>(0);
        return Engine.TensorRandomUniformRange<T>(
            new[] { size }, NumOps.FromDouble(-0.05), NumOps.FromDouble(0.05), RandomGenerator.Next()).ToVector();
    }

    /// <summary>
    /// Encodes a single context pair (x, y) into a representation vector.
    /// Uses a simple linear projection: r = tanh(W * concat(features, label_features)).
    /// </summary>
    protected Vector<T> EncodeContextPair(Vector<T> features, Vector<T> labelFeatures)
    {
        int inputDim = features.Length + labelFeatures.Length;
        int fLen = Math.Min(features.Length, RepresentationDim);
        int lLen = Math.Min(labelFeatures.Length, RepresentationDim);
        if (RepresentationDim <= 0 || EncoderParams.Length == 0 || (fLen == 0 && lLen == 0))
            return new Vector<T>(Math.Max(0, RepresentationDim));

        int totalNeeded = RepresentationDim * inputDim;
        int repeats = (totalNeeded + EncoderParams.Length - 1) / EncoderParams.Length;
        var tiled = Vector<T>.Concatenate(Enumerable.Repeat(EncoderParams, repeats).ToArray())
            .GetSubVector(0, totalNeeded);
        var weights = Tensor<T>.FromVector(tiled, new[] { RepresentationDim, inputDim });

        var preActivation = new Vector<T>(RepresentationDim);
        if (fLen > 0)
        {
            var wf = Engine.TensorSlice(weights, new[] { 0, 0 }, new[] { RepresentationDim, fLen });
            var fVec = features.Length == fLen ? features : features.GetSubVector(0, fLen);
            preActivation = Engine.Add(preActivation, Engine.TensorMatMul(wf, Tensor<T>.FromVector(fVec, new[] { fLen, 1 })).ToVector());
        }
        if (lLen > 0)
        {
            var wl = Engine.TensorSlice(weights, new[] { 0, features.Length }, new[] { RepresentationDim, lLen });
            var lVec = labelFeatures.Length == lLen ? labelFeatures : labelFeatures.GetSubVector(0, lLen);
            preActivation = Engine.Add(preActivation, Engine.TensorMatMul(wl, Tensor<T>.FromVector(lVec, new[] { lLen, 1 })).ToVector());
        }

        // SIMD tanh on entire vector at once
        return VectorTanh(preActivation);
    }

    /// <summary>
    /// Aggregates multiple context representations into a single representation via mean pooling.
    /// </summary>
    protected Vector<T> AggregateRepresentations(List<Vector<T>> representations)
    {
        if (representations.Count == 0 || RepresentationDim <= 0)
            return new Vector<T>(Math.Max(0, RepresentationDim));

        var agg = new Vector<T>(RepresentationDim);
        foreach (var r in representations)
        {
            int len = Math.Min(RepresentationDim, r.Length);
            if (len == 0) continue;
            var slice = len == RepresentationDim
                ? (r.Length == RepresentationDim ? r : r.GetSubVector(0, RepresentationDim))
                : Vector<T>.Concatenate(r.GetSubVector(0, len), new Vector<T>(RepresentationDim - len));
            agg = Engine.Add(agg, slice);
        }

        return Engine.Multiply(agg, NumOps.FromDouble(1.0 / representations.Count));
    }

    /// <summary>
    /// Decodes a representation + target features into a prediction.
    /// Uses a simple linear projection: output = W * concat(representation, target_features).
    /// </summary>
    protected Vector<T> DecodeTarget(Vector<T> representation, Vector<T> targetFeatures)
    {
        int outputDim = Math.Max(1, targetFeatures.Length);
        int inputDim = representation.Length + targetFeatures.Length;
        if (inputDim == 0 || DecoderParams.Length == 0)
            return new Vector<T>(outputDim);

        int totalNeeded = outputDim * inputDim;
        int repeats = (totalNeeded + DecoderParams.Length - 1) / DecoderParams.Length;
        var tiled = Vector<T>.Concatenate(Enumerable.Repeat(DecoderParams, repeats).ToArray())
            .GetSubVector(0, totalNeeded);
        var weights = Tensor<T>.FromVector(tiled, new[] { outputDim, inputDim });
        var input = Vector<T>.Concatenate(representation, targetFeatures);
        return Engine.TensorMatMul(weights, Tensor<T>.FromVector(input, new[] { inputDim, 1 })).ToVector();
    }

    /// <summary>
    /// Computes the KL divergence between two diagonal Gaussian distributions parameterized by
    /// (mean1, logvar1) and (mean2, logvar2), summed over dimensions.
    /// </summary>
    /// <remarks>
    /// Per dimension, KL(N(m1, s1^2) || N(m2, s2^2)) = log(s2 / s1) + (s1^2 + (m1 - m2)^2) / (2 s2^2) - 1/2, and
    /// log(s2 / s1) = (logvar2 - logvar1) / 2. The log term used to miss the 1/2, doubling it.
    /// </remarks>
    protected double KLDivergenceGaussian(Vector<T> mean1, Vector<T> logvar1, Vector<T> mean2, Vector<T> logvar2)
    {
        int dim = Math.Min(mean1.Length, mean2.Length);
        if (dim == 0) return 0;

        var m1 = Tensor<T>.FromVector(mean1.Length == dim ? mean1 : mean1.GetSubVector(0, dim)).Cast<double>().ToVector();
        var lv1 = Tensor<T>.FromVector(logvar1.Length == dim ? logvar1 : logvar1.GetSubVector(0, dim)).Cast<double>().ToVector();
        var m2 = Tensor<T>.FromVector(mean2.Length == dim ? mean2 : mean2.GetSubVector(0, dim)).Cast<double>().ToVector();
        var lv2 = Tensor<T>.FromVector(logvar2.Length == dim ? logvar2 : logvar2.GetSubVector(0, dim)).Cast<double>().ToVector();

        var diff = Engine.Subtract(m1, m2);
        var v1 = Engine.Exp(lv1);
        var v2 = Engine.Exp(lv2);
        var term1 = Engine.Multiply(Engine.Subtract(lv2, lv1), 0.5);
        var term2 = Engine.Divide(Engine.Add(v1, Engine.Multiply(diff, diff)), Engine.Multiply(v2, 2.0));
        var klVec = Engine.Subtract(Engine.Add(term1, term2), Vector<double>.CreateDefault(dim, 0.5));
        return Math.Max(Engine.Sum(klVec), 0);
    }

    /// <summary>The Gaussian KL divergence of <see cref="KLDivergenceGaussian"/> (for tests).</summary>
    internal double KLDivergenceGaussianForTesting(Vector<T> mean1, Vector<T> logvar1, Vector<T> mean2, Vector<T> logvar2)
        => KLDivergenceGaussian(mean1, logvar1, mean2, logvar2);

    /// <summary>
    /// Samples from a Gaussian distribution using the reparameterization trick:
    /// z = mean + exp(0.5 * logvar) * epsilon, where epsilon ~ N(0,1).
    /// </summary>
    protected Vector<T> ReparameterizeSample(Vector<T> mean, Vector<T> logvar)
    {
        if (mean.Length == 0) return new Vector<T>(0);
        var epsTensor = new Tensor<T>(new[] { mean.Length });
        Engine.TensorNormalInPlace(epsTensor, 0.0, 1.0, RandomGenerator.Next());
        var eps = epsTensor.ToVector();
        var lv = logvar.Length == mean.Length ? logvar : logvar.GetSubVector(0, mean.Length);
        var std = Engine.Exp(Engine.Multiply(lv, NumOps.FromDouble(0.5)));
        return Engine.Add(mean, Engine.Multiply(std, eps));
    }

    /// <summary>
    /// Modulates backbone parameters by a scale derived from the context representation,
    /// then sets them on the model.
    /// </summary>
    protected void ModulateParameters(Vector<T> initParams, double scale)
    {
        ParamModel.SetParameters(ScaleVector(initParams, scale));
    }

    /// <summary>
    /// The architecture of this learner's neural process head. The conditional neural process (Garnelo et al. 2018a)
    /// has a deterministic path only; latent and attentive variants override this.
    /// </summary>
    private protected virtual NeuralProcessSpec ProcessSpec => new NeuralProcessSpec(RepresentationDim);

    /// <summary>The head built for the current widths, or null before the first episode.</summary>
    [Scratch]
    private NeuralProcessHead<T>? _processHead;

    /// <summary>The head built for the current widths, or null before the first episode.</summary>
    private protected NeuralProcessHead<T>? ProcessHead => _processHead;

    /// <inheritdoc />
    /// <remarks>
    /// The layout is <c>{ embeddingWidth, targetWidth, kind }</c>: encoder and decoder are sized for it once. A
    /// classification head (kind <see cref="ClassificationHead"/>) emits one logit per class, trained with softmax
    /// cross-entropy.
    /// </remarks>
    private protected override void AllocateHead(int[] layout)
    {
        var head = new NeuralProcessHead<T>(
            layout[0], layout[1], ProcessSpec, layout[2] == ClassificationHead ? ClassScoreLoss() : null);
        _processHead = head;
        EncoderParams = head.InitializeEncoder(RandomGenerator);
        DecoderParams = head.InitializeDecoder(RandomGenerator);
    }

    /// <summary>The head-layout kind of a regression head (a Gaussian per target).</summary>
    private const int RegressionHead = 1;

    /// <summary>The head-layout kind of a classification head (one logit per class).</summary>
    private const int ClassificationHead = 2;

    /// <summary>
    /// The embedding width, target width and head kind of <paramref name="task"/>. A classification task
    /// (<see cref="TaskClasses"/>) has one target column per class.
    /// </summary>
    private int[] ProcessWidths(IMetaLearningTask<T, TInput, TOutput> task)
    {
        int classes = TaskClasses(task);
        return new[]
        {
            EmbeddingWidth(task.SupportInput),
            NeuralProcessClasses<T>.Targets(task.SupportOutput, classes).Shape[1],
            classes > 0 ? ClassificationHead : RegressionHead
        };
    }

    /// <summary>
    /// The number of classes of <paramref name="task"/>, or 0 when it is regression: a task of at least two ways whose
    /// labels are one-hot rows or class indices is classification, as in the conditional neural process's
    /// classification experiments (Garnelo et al. 2018a, section 4.2). Regression stays the default.
    /// </summary>
    private static int TaskClasses(IMetaLearningTask<T, TInput, TOutput> task)
        => NeuralProcessClasses<T>.Detect(task.SupportOutput, task.QueryOutput, task.NumWays);

    /// <summary>The head, allocated for <paramref name="widths"/> if this is the first episode.</summary>
    private NeuralProcessHead<T> ProcessHeadFor(int[] widths)
    {
        EnsureHeadLayout(widths);
        return _processHead ?? throw new InvalidOperationException("The neural process head was not allocated.");
    }

    /// <summary>
    /// Neural process meta-training: each task's support set is the context and its query set the target. Support and
    /// query examples are embedded together in one training forward of <c>z = MetaModel(x)</c>; the head's
    /// likelihood (and, for a latent process, the ELBO) of the query targets is the loss, and it trains the encoder,
    /// the decoder and the embedding network together.
    /// </summary>
    /// <remarks>
    /// The Gaussian likelihood is the neural process's training objective (Garnelo et al. 2018, eq. 4); the
    /// configured loss function is not part of it. On a classification task (see <see cref="TaskClasses"/>) the
    /// decoder's class logits are trained with softmax cross-entropy instead, as in the paper's classification
    /// experiments. Every task of the batch must have the widths of the first, and a
    /// trained learner keeps its widths: an episode of other widths is rejected before anything changes.
    /// </remarks>
    protected T StandardNPMetaTrain(TaskBatch<T, TInput, TOutput> taskBatch, double outerLR)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) throw new ArgumentException("The task batch is empty.", nameof(taskBatch));
        PreflightHeadLayout(taskBatch, ProcessWidths);
        var head = ProcessHeadFor(ProcessWidths(taskBatch.Tasks[0]));

        var losses = new List<T>();
        var backboneGradients = new List<Vector<T>>();
        var encoderGradients = new List<Vector<T>>();
        var decoderGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        var encoder = Tensor<T>.FromVector(EncoderParams);
        var decoder = Tensor<T>.FromVector(DecoderParams);

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(initParams);
            var contextY = NeuralProcessClasses<T>.Targets(task.SupportOutput, head.Classes);
            var targetY = NeuralProcessClasses<T>.Targets(task.QueryOutput, head.Classes);
            int n = contextY.Shape[0];
            int m = targetY.Shape[0];
            if (n == 0 || m == 0) throw new ArgumentException("Every task needs context (support) and target (query) examples.", nameof(taskBatch));

            // One draw of the posterior noise per task, shared by every forward of this task so a numerical gradient
            // differentiates one objective.
            var epsilons = NeuralProcessHead<T>.Noise(head.Spec.TrainingSamples, head.NoiseWidth, RandomGenerator.Next());
            var positions = head.Spec.RelativeBands > 0 ? NeuralProcessHead<T>.Positions(task.SupportInput, n) : null;
            var stackedInput = ClassifierOutputs<T>.StackRows(task.SupportInput, task.QueryInput);
            var episode = EmbeddingObjectiveEpisode(
                stackedInput,
                n + m,
                new[] { encoder, decoder },
                embeddings => head.Loss(
                    encoder, decoder, HeadOps<T>.Rows(embeddings, 0, n), contextY, HeadOps<T>.Rows(embeddings, n, m), targetY,
                    epsilons, positions));
            losses.Add(episode.Loss);
            backboneGradients.Add(ClipGradients(episode.Gradient));
            encoderGradients.Add(episode.HeadGradients[0]);
            decoderGradients.Add(episode.HeadGradients[1]);
        }

        ParamModel.SetParameters(initParams);
        var updated = ApplyOuterGradients(
            outerLR,
            (initParams, AverageVectors(backboneGradients)),
            (EncoderParams, AverageVectors(encoderGradients)),
            (DecoderParams, AverageVectors(decoderGradients)));
        ParamModel.SetParameters(updated[0]);
        EncoderParams = updated[1];
        DecoderParams = updated[2];
        return ComputeMean(losses);
    }

    /// <summary>
    /// Neural process adaptation: the adapted model keeps a copy of the support set as its context and predicts the
    /// mean of <c>p(y | x, context)</c>; <see cref="NeuralProcessModel{T, TInput, TOutput}"/> also reports the
    /// predictive standard deviation.
    /// </summary>
    /// <exception cref="ArgumentException">The task's widths differ from those the head was trained for.</exception>
    protected IModel<TInput, TOutput, ModelMetadata<T>> StandardNPAdapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var widths = ProcessWidths(task);
        var head = ProcessHeadFor(widths);
        if (EncoderParams.Length != head.EncoderLength || DecoderParams.Length != head.DecoderLength)
        {
            // Support checkpoints saved before a derived NP (such as TNP) added cross-attention blocks by
            // falling back to the legacy mean-pooling spec when its parameter lengths match exactly.
            var legacyHead = new NeuralProcessHead<T>(
                widths[0], widths[1], new NeuralProcessSpec(RepresentationDim),
                widths[2] == ClassificationHead ? ClassScoreLoss() : null);
            if (EncoderParams.Length == legacyHead.EncoderLength && DecoderParams.Length == legacyHead.DecoderLength)
            {
                head = legacyHead;
                _processHead = legacyHead;
            }
            else
            {
                throw new System.IO.InvalidDataException(
                    $"Saved neural process head parameters (encoder={EncoderParams.Length}, decoder={DecoderParams.Length}) " +
                    $"do not match the current head specification (encoder={head.EncoderLength}, decoder={head.DecoderLength}).");
            }
        }
        return new NeuralProcessModel<T, TInput, TOutput>(
            MetaModel, ParamModel.GetParameters(), head, EncoderParams, DecoderParams,
            task.SupportInput, task.SupportOutput, RandomGenerator.Next());
    }
}

/// <summary>Adapted model for Neural Process family algorithms.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> This is the output of a Neural Process after it has seen
/// some context examples. It keeps those examples and uses them to make predictions at new target points. Unlike
/// gradient-based approaches, adaptation happens in a single forward pass.</para>
/// </remarks>
/// <example>
/// <code>
/// var baseModel = new SimpleRegression&lt;float&gt;();
/// var parameters = new Vector&lt;float&gt;((int)baseModel.ParameterCount);
///
/// // the context examples, encoded and aggregated into one representation
/// var aggregatedRepresentation = new Vector&lt;float&gt;(new float[] { 0.2f, -0.1f, 0.4f });
///
/// var targetInputs = new Matrix&lt;float&gt;(new float[,] { { 1.0f, 2.0f }, { 3.0f, 4.0f } });
/// var targetOutputs = new Vector&lt;float&gt;(new float[] { 3.1f, 7.2f });
///
/// var result = new AiModelBuilder&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;()
///     .ConfigureModel(new NeuralProcessModel&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;(
///         baseModel, parameters, aggregatedRepresentation))
///     .Build(targetInputs, targetOutputs);
///
/// Vector&lt;float&gt; prediction = result.Predict(targetInputs);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Neural Processes", "https://arxiv.org/abs/1807.01622")]
public partial class NeuralProcessModel<T, TInput, TOutput> : MetaLearningModelBase<T, TInput, TOutput>, IAdaptedMetaModel<T>,
    IPredictiveDistributionModel<T, TInput>, AiDotNet.Models.IInternalStateRegistrar<T>
{

    /// <inheritdoc />
    /// <remarks>
    /// The embedding network's parameters. Setting them drops the embedded context, so the next prediction embeds the
    /// support set again with the new parameters.
    /// </remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VectorFieldParameterSource<T>(
            () => _parameters,
            value =>
            {
                _parameters = value;
                _context = null;
            }));
    }

    private Vector<T> _parameters;
    [ExternalState] private Vector<T>? _contextRepresentation;

    /// <inheritdoc />
    public Vector<T>? AdaptedSupportFeatures => _contextRepresentation ?? Context()?.Z.ToVector();
    /// <inheritdoc />
    public Vector<T>? ParameterModulationFactors => null;

    /// <summary>
    /// Initializes the adapted model from the meta-model and the parameters conditioned on the context set.
    /// </summary>
    /// <remarks>
    /// <see cref="Predict"/> pushes the conditioned parameters into the base model, so the base model is a copy of
    /// <paramref name="model"/>: handing over the meta-learner's own meta-model would let every prediction overwrite
    /// it, and the next adaptation would start from another task's parameters. The parameter vector is copied for the
    /// same reason.
    /// </remarks>
    /// <param name="model">The meta-model; this adapted model works on its own copy.</param>
    /// <param name="parameters">The parameters conditioned on the context set.</param>
    /// <param name="contextRepresentation">The aggregated context representation, or null.</param>
    public NeuralProcessModel(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> parameters,
        Vector<T>? contextRepresentation)
        : base((model ?? throw new ArgumentNullException(nameof(model))).Clone())
    {
        _parameters = (parameters ?? throw new ArgumentNullException(nameof(parameters))).Clone();
        _contextRepresentation = contextRepresentation?.Clone();
    }

    // The neural process state (Garnelo et al. 2018): the head, its encoder and decoder weights, a copy of the context
    // set and the seed of the predictive draws. Null for a model built through the public constructor, which predicts
    // with the backbone alone. Each field has its constructor parameter's name and type, so a clone rebuilds it.
    private readonly NeuralProcessHead<T>? _head;
    [ExternalState] private Vector<T>? _encoder;
    [ExternalState] private Vector<T>? _decoder;
    [ExternalState] private TInput? _supportInput;
    [ExternalState] private TOutput? _supportOutput;
    [ExternalState] private int _seed;

    void AiDotNet.Models.IInternalStateRegistrar<T>.RegisterInternalState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        state.Declare("NpEncoder", () => _encoder, v =>
        {
            if (_head is not null && v is not null && v.Length != _head.EncoderLength)
                throw new ArgumentException($"Restored NpEncoder length {v.Length} does not match head encoder length {_head.EncoderLength}.", nameof(v));
            _encoder = v;
            _context = null;
        });
        state.Declare("NpDecoder", () => _decoder, v =>
        {
            if (_head is not null && v is not null && v.Length != _head.DecoderLength)
                throw new ArgumentException($"Restored NpDecoder length {v.Length} does not match head decoder length {_head.DecoderLength}.", nameof(v));
            _decoder = v;
            _context = null;
        });
        state.Declare("NpContextRepresentation", () => _contextRepresentation, v => _contextRepresentation = v);
        // Two heads can have weights of the same length and still read them differently, so the layout is compared as well.
        // Files written before it was recorded keep opening: their weight lengths are checked as before.
        state.Declare("NpHeadLayout", HeadLayout, _ => { }, saved =>
        {
            if (saved is not null && HeadLayout() is { } own && !saved.SequenceEqual(own))
                throw new System.IO.InvalidDataException(
                    "The saved neural process has another head than this model. Adapt a model with the same settings and load it into that.");
        });
        state.Declare("NpSeed", () => new[] { _seed }, v => { if (v is { Length: > 0 }) _seed = v[0]; });
        if (typeof(TInput) == typeof(Matrix<T>))
            state.Declare("NpSupportInputMatrix", () => _supportInput as Matrix<T>, v => { _supportInput = (TInput?)(object?)v; _context = null; });
        else if (typeof(TInput) == typeof(Tensor<T>))
            state.Declare("NpSupportInputTensor", () => _supportInput as Tensor<T>, v => { _supportInput = (TInput?)(object?)v; _context = null; });
        else if (typeof(TInput) == typeof(Vector<T>))
            state.Declare("NpSupportInputVector", () => _supportInput as Vector<T>, v => { _supportInput = (TInput?)(object?)v; _context = null; });
        else if (typeof(TInput) == typeof(T[]))
            state.Declare("NpSupportInputArray", () => _supportInput is T[] a ? new Vector<T>(a) : null, v => { _supportInput = (TInput?)(object?)v?.ToArray(); _context = null; });
        if (typeof(TOutput) == typeof(Matrix<T>))
            state.Declare("NpSupportOutputMatrix", () => _supportOutput as Matrix<T>, v => { _supportOutput = (TOutput?)(object?)v; _context = null; });
        else if (typeof(TOutput) == typeof(Tensor<T>))
            state.Declare("NpSupportOutputTensor", () => _supportOutput as Tensor<T>, v => { _supportOutput = (TOutput?)(object?)v; _context = null; });
        else if (typeof(TOutput) == typeof(Vector<T>))
            state.Declare("NpSupportOutputVector", () => _supportOutput as Vector<T>, v => { _supportOutput = (TOutput?)(object?)v; _context = null; });
        else if (typeof(TOutput) == typeof(T[]))
            state.Declare("NpSupportOutputArray", () => _supportOutput is T[] a ? new Vector<T>(a) : null, v => { _supportOutput = (TOutput?)(object?)v?.ToArray(); _context = null; });
    }

    private int[]? HeadLayout()
    {
        if (_head is null) return null;
        var spec = _head.Spec;
        return new[]
        {
            _head.InputWidth, _head.OutputWidth, _head.Classes, spec.Representation, spec.Latent,
            spec.AttentionHeads, spec.RelativeBands, spec.RelativeHeads,
            spec.PredictiveSamples
        };
    }

    /// <summary>The context set embedded with the current parameters; rebuilt after the parameters change.</summary>
    [Scratch]
    private (Tensor<T> Z, Tensor<T> Y, Tensor<T>? Positions)? _context;

    /// <summary>An adapted neural process conditioned on a copy of the support set.</summary>
    internal NeuralProcessModel(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> parameters,
        NeuralProcessHead<T> head,
        Vector<T> encoder,
        Vector<T> decoder,
        TInput supportInput,
        TOutput supportOutput,
        int seed)
        : this(model, parameters, null)
    {
        _head = head ?? throw new ArgumentNullException(nameof(head));
        _encoder = (encoder ?? throw new ArgumentNullException(nameof(encoder))).Clone();
        _decoder = (decoder ?? throw new ArgumentNullException(nameof(decoder))).Clone();
        if (_encoder.Length != head.EncoderLength || _decoder.Length != head.DecoderLength)
            throw new ArgumentException("The encoder and decoder do not match the head's layout.", nameof(encoder));
        _supportInput = NeuralProcessHead<T>.Copy(supportInput ?? throw new ArgumentNullException(nameof(supportInput)));
        _supportOutput = NeuralProcessHead<T>.Copy(supportOutput ?? throw new ArgumentNullException(nameof(supportOutput)));
        _seed = seed;
        if (NeuralProcessClasses<T>.Targets(_supportOutput, head.Classes).Shape[1] != head.OutputWidth)
            throw new ArgumentException("The support targets do not match the head's target width.", nameof(supportOutput));
    }

    /// <summary>The embedded context set, or null for a model without a neural process head.</summary>
    private (Tensor<T> Z, Tensor<T> Y, Tensor<T>? Positions)? Context()
    {
        if (_head is null || _supportInput is null || _supportOutput is null) return null;
        if (_context is { } cached) return cached;
        using var noGrad = new NoGradScope<T>();
        InterfaceGuard.Parameterizable(BaseModel).SetParameters(_parameters);
        var contextZ = FewShotEpisodeObjective<T>.Snapshot(ClassifierOutputs<T>.AsRows(BaseModel.Predict(_supportInput)));
        var contextY = NeuralProcessClasses<T>.Targets(_supportOutput, _head.Classes);
        if (contextZ.Shape[0] != contextY.Shape[0])
            throw new InvalidOperationException(
                $"The support set has {contextY.Shape[0]} targets but the embedding network produced {contextZ.Shape[0]} rows.");
        var positions = _head.Spec.RelativeBands > 0 ? NeuralProcessHead<T>.Positions(_supportInput, contextZ.Shape[0]) : null;
        var context = (contextZ, contextY, positions);
        _context = context;
        return context;
    }

    /// <summary>
    /// The predictive distribution <c>N(mean, std^2)</c> for each input row, each <c>[rows, targetWidth]</c>; it depends
    /// on the context set and not on its order.
    /// </summary>
    internal (Tensor<T> Mean, Tensor<T> Std) PredictDistribution(TInput input)
    {
        var context = Context();
        if (context is not { } c || _head is null || _encoder is null || _decoder is null)
            throw new InvalidOperationException("This model was not adapted by a neural process, so it has no context set.");
        using var noGrad = new NoGradScope<T>();
        InterfaceGuard.Parameterizable(BaseModel).SetParameters(_parameters);
        var targetZ = ClassifierOutputs<T>.AsRows(BaseModel.Predict(input));
        var noise = NeuralProcessHead<T>.Noise(_head.Spec.PredictiveSamples, _head.NoiseWidth, _seed);
        return _head.Predict(
            Tensor<T>.FromVector(_encoder), Tensor<T>.FromVector(_decoder), c.Z, c.Y, targetZ, noise, c.Positions);
    }

    /// <inheritdoc />
    (Tensor<T> Mean, Tensor<T> Std) IPredictiveDistributionModel<T, TInput>.PredictDistribution(TInput input)
        => PredictDistribution(input);

    /// <inheritdoc />
    public override TOutput Predict(TInput input)
    {
        if (_head is null || _supportOutput is null)
        {
            InterfaceGuard.Parameterizable(BaseModel).SetParameters(_parameters);
            return BaseModel.Predict(input);
        }

        // The predictive mean, shaped like the targets the process was conditioned on; for classification the class
        // logits, [rows, classes], or in a Vector, which has no class axis, the predicted class of each row.
        var mean = PredictDistribution(input).Mean;
        if (_head.Classes > 0 && typeof(TOutput) == typeof(Vector<T>))
            return (TOutput)(object)AiDotNetEngine.Current.TensorArgMax(mean, 1).Cast<T>().ToVector();
        return NeuralProcessHead<T>.ToOutput<TOutput>(mean, NeuralProcessClasses<T>.PredictionShape(_supportOutput, _head.Classes));
    }

    /// <summary>
    /// The cross-entropy of the class logits on labeled examples, as meta-training computes it, and the fraction of rows
    /// whose highest logit is the row's label; null for a regression process.
    /// </summary>
    internal (T Loss, T Accuracy)? ScoreClasses(TInput input, TOutput expected)
    {
        if (_head?.ClassLoss is not { } loss) return null;
        using var noGrad = new NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var logits = PredictDistribution(input).Mean;
        var oneHot = NeuralProcessClasses<T>.Targets(expected, _head.Classes);
        int correct = engine.TensorArgMax(logits, 1).ToArray().Zip(engine.TensorArgMax(oneHot, 1).ToArray(), (p, y) => p == y).Count(hit => hit);
        return (NeuralProcessClasses<T>.Loss(loss, logits, oneHot)[0],
            MathHelper.GetNumericOperations<T>().FromDouble((double)correct / Math.Max(1, oneHot.Shape[0])));
    }

    /// <inheritdoc />
    public override IFullModel<T, TInput, TOutput> WithParameters(Vector<T> parameters)
    {
        if (_head is not null && _encoder is not null && _decoder is not null && _supportInput is not null && _supportOutput is not null)
            return new NeuralProcessModel<T, TInput, TOutput>(
                BaseModel, parameters, _head, _encoder, _decoder, _supportInput, _supportOutput, _seed);
        return new NeuralProcessModel<T, TInput, TOutput>(BaseModel, parameters, _contextRepresentation);
    }
}
