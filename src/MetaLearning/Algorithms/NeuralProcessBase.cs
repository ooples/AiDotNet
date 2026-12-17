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

    /// <summary>Learned encoder parameters for mapping context pairs to representations.</summary>
    protected Vector<T> EncoderParams;

    /// <summary>Learned decoder parameters for mapping representations to predictions.</summary>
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
        double norm = 0;
        for (int i = 0; i < rep.Length; i++) norm += NumOps.ToDouble(rep[i]) * NumOps.ToDouble(rep[i]);
        norm = Math.Sqrt(norm / Math.Max(rep.Length, 1));
        return ModScaleBase + ModScaleRange / (1.0 + Math.Exp(-norm + ModScaleSigmoidCenter));
    }

    /// <summary>Initializes parameter vector with small random values.</summary>
    protected Vector<T> InitializeParams(int size)
    {
        var rng = RandomGenerator;
        var p = new Vector<T>(size);
        for (int i = 0; i < size; i++)
            p[i] = NumOps.FromDouble(rng.NextDouble() * 0.1 - 0.05);
        return p;
    }

    /// <summary>
    /// Encodes a single context pair (x, y) into a representation vector.
    /// Uses a simple linear projection: r = tanh(W * concat(features, label_features)).
    /// </summary>
    protected Vector<T> EncodeContextPair(Vector<T> features, Vector<T> labelFeatures)
    {
        var preActivation = new Vector<T>(RepresentationDim);
        int inputDim = features.Length + labelFeatures.Length;

        for (int i = 0; i < RepresentationDim; i++)
        {
            T sum = NumOps.Zero;
            for (int j = 0; j < features.Length && j < RepresentationDim; j++)
            {
                int paramIdx = (i * inputDim + j) % EncoderParams.Length;
                sum = NumOps.Add(sum, NumOps.Multiply(features[j], EncoderParams[paramIdx]));
            }
            for (int j = 0; j < labelFeatures.Length && j < RepresentationDim; j++)
            {
                int paramIdx = (i * inputDim + features.Length + j) % EncoderParams.Length;
                sum = NumOps.Add(sum, NumOps.Multiply(labelFeatures[j], EncoderParams[paramIdx]));
            }
            preActivation[i] = sum;
        }

        // SIMD tanh on entire vector at once
        return VectorTanh(preActivation);
    }

    /// <summary>
    /// Aggregates multiple context representations into a single representation via mean pooling.
    /// </summary>
    protected Vector<T> AggregateRepresentations(List<Vector<T>> representations)
    {
        if (representations.Count == 0)
            return new Vector<T>(RepresentationDim);

        var agg = new Vector<T>(RepresentationDim);
        foreach (var r in representations)
        {
            for (int i = 0; i < Math.Min(RepresentationDim, r.Length); i++)
                agg[i] = NumOps.Add(agg[i], r[i]);
        }

        double invCount = 1.0 / representations.Count;
        for (int i = 0; i < RepresentationDim; i++)
            agg[i] = NumOps.Multiply(agg[i], NumOps.FromDouble(invCount));

        return agg;
    }

    /// <summary>
    /// Decodes a representation + target features into a prediction.
    /// Uses a simple linear projection: output = W * concat(representation, target_features).
    /// </summary>
    protected Vector<T> DecodeTarget(Vector<T> representation, Vector<T> targetFeatures)
    {
        int outputDim = Math.Max(1, targetFeatures.Length);
        var result = new Vector<T>(outputDim);
        int inputDim = representation.Length + targetFeatures.Length;

        for (int i = 0; i < outputDim; i++)
        {
            double sum = 0;
            for (int j = 0; j < representation.Length; j++)
            {
                int paramIdx = (i * inputDim + j) % DecoderParams.Length;
                sum += NumOps.ToDouble(representation[j]) * NumOps.ToDouble(DecoderParams[paramIdx]);
            }
            for (int j = 0; j < targetFeatures.Length; j++)
            {
                int paramIdx = (i * inputDim + representation.Length + j) % DecoderParams.Length;
                sum += NumOps.ToDouble(targetFeatures[j]) * NumOps.ToDouble(DecoderParams[paramIdx]);
            }
            result[i] = NumOps.FromDouble(sum);
        }

        return result;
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
        double kl = 0;
        int dim = Math.Min(mean1.Length, mean2.Length);

        for (int i = 0; i < dim; i++)
        {
            double m1 = NumOps.ToDouble(mean1[i]);
            double lv1 = NumOps.ToDouble(logvar1[i]);
            double m2 = NumOps.ToDouble(mean2[i]);
            double lv2 = NumOps.ToDouble(logvar2[i]);

            double v1 = Math.Exp(lv1);
            double v2 = Math.Exp(lv2);

            kl += 0.5 * (lv2 - lv1) + (v1 + (m1 - m2) * (m1 - m2)) / (2 * v2) - 0.5;
        }

        return Math.Max(kl, 0);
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
        var z = new Vector<T>(mean.Length);

        for (int i = 0; i < mean.Length; i++)
        {
            double eps = SampleNormal();
            double std = Math.Exp(0.5 * NumOps.ToDouble(logvar[i]));
            z[i] = NumOps.FromDouble(NumOps.ToDouble(mean[i]) + std * eps);
        }

        return z;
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
    /// Conditional neural process meta-training (Garnelo et al. 2018): each task's support set is the context and its
    /// query set the target. The deterministic encoder <c>r_i = tanh([z_i, y_i] W_e + b_e)</c> is averaged over the
    /// context, the decoder maps <c>[z_t, r]</c> to a mean and a standard deviation
    /// <c>0.1 + 0.9 softplus(.)</c> (Le et al. 2018), and the Gaussian negative log-likelihood of the targets trains the
    /// encoder, the decoder and the embedding network <c>z = MetaModel(x)</c> together.
    /// </summary>
    protected T StandardNPMetaTrain(TaskBatch<T, TInput, TOutput> taskBatch, double outerLR)
    {
        var losses = new List<T>();
        var backboneGradients = new List<Vector<T>>();
        var encoderGradients = new List<Vector<T>>();
        var decoderGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        var engine = Engine;

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(initParams);
            var contextY = ConditionalNeuralProcess<T>.Rows(task.SupportOutput);
            var targetY = ConditionalNeuralProcess<T>.Rows(task.QueryOutput);
            int n = contextY.Shape[0];
            int m = targetY.Shape[0];

            Tensor<T> contextZ, targetZ;
            using (new NoGradScope<T>())
            {
                contextZ = ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.SupportInput));
                targetZ = ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.QueryInput));
            }

            EnsureProcessShapes(contextZ.Shape[1], contextY.Shape[1]);
            var encoder = Tensor<T>.FromVector(EncoderParams);
            var decoder = Tensor<T>.FromVector(DecoderParams);

            // The encoder's and decoder's gradients, with the embeddings held fixed.
            T loss;
            Dictionary<Tensor<T>, Tensor<T>> gradients;
            using (var tape = new GradientTape<T>())
            {
                var nll = ConditionalNeuralProcess<T>.NegativeLogLikelihood(
                    encoder, decoder, contextZ, contextY, targetZ, targetY, RepresentationDim);
                var meanNll = engine.TensorMean(nll);
                var lossTensor = engine.Reshape(engine.ReduceMean(nll, new[] { 0, 1 }, keepDims: false), new[] { 1 });
                gradients = tape.ComputeGradients(lossTensor, new[] { encoder, decoder });
                loss = meanNll;
            }

            losses.Add(loss);
            encoderGradients.Add(gradients.TryGetValue(encoder, out var ge) ? ge.ToVector() : new Vector<T>(EncoderParams.Length));
            decoderGradients.Add(gradients.TryGetValue(decoder, out var gd) ? gd.ToVector() : new Vector<T>(DecoderParams.Length));

            // The embedding network's gradient: the same likelihood over embeddings on the tape. Mean bias error against
            // zero of -NLL is the mean NLL.
            var stackedInput = ClassifierOutputs<T>.StackRows(task.SupportInput, task.QueryInput);
            var placeholder = new Tensor<T>(new[] { n + m, 1 });
            var identity = engine.TensorEye<T>(n + m);
            var contextSelector = engine.TensorSlice(identity, new[] { 0, 0 }, new[] { n, n + m });
            var targetSelector = engine.TensorSlice(identity, new[] { n, 0 }, new[] { m, n + m });
            var composed = new EmbeddingClassificationLoss<T>(
                embeddings => engine.TensorNegate(ConditionalNeuralProcess<T>.NegativeLogLikelihood(
                    encoder, decoder, engine.TensorMatMul(contextSelector, embeddings), contextY,
                    engine.TensorMatMul(targetSelector, embeddings), targetY, RepresentationDim)),
                new AiDotNet.LossFunctions.MeanBiasErrorLoss<T>(),
                new Tensor<T>(targetY._shape));
            backboneGradients.Add(ClipGradients(ComputeGradients(
                MetaModel, stackedInput, ClassifierOutputs<T>.ToOutput<TOutput>(placeholder), composed)));
        }

        ParamModel.SetParameters(initParams);
        if (backboneGradients.Count > 0)
        {
            var updated = ApplyOuterGradients(
                outerLR,
                (initParams, AverageVectors(backboneGradients)),
                (EncoderParams, AverageVectors(encoderGradients)),
                (DecoderParams, AverageVectors(decoderGradients)));
            ParamModel.SetParameters(updated[0]);
            EncoderParams = updated[1];
            DecoderParams = updated[2];
        }

        return ComputeMean(losses);
    }

    /// <summary>
    /// Conditional neural process adaptation: the adapted model keeps the support set as its context and predicts the
    /// mean of <c>p(y | x, context)</c>; <see cref="NeuralProcessModel{T, TInput, TOutput}"/> also reports the
    /// predictive standard deviation.
    /// </summary>
    protected IModel<TInput, TOutput, ModelMetadata<T>> StandardNPAdapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var contextY = ConditionalNeuralProcess<T>.Rows(task.SupportOutput);
        Tensor<T> contextZ;
        using (new NoGradScope<T>())
        {
            contextZ = ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.SupportInput));
        }

        EnsureProcessShapes(contextZ.Shape[1], contextY.Shape[1]);
        return new NeuralProcessModel<T, TInput, TOutput>(
            MetaModel, ParamModel.GetParameters(), EncoderParams.Clone(), DecoderParams.Clone(), contextZ, contextY, RepresentationDim);
    }

    private int _processInputDim = -1;
    private int _processOutputDim = -1;

    /// <summary>
    /// Sizes the encoder <c>[(d + dy) R + R]</c> and decoder <c>[(d + R) 2 dy + 2 dy]</c> for embedding width d and
    /// target width dy, re-initializing them (Glorot-uniform weights, zero biases) when the widths change.
    /// </summary>
    private void EnsureProcessShapes(int inputDim, int outputDim)
    {
        int encoderSize = (inputDim + outputDim) * RepresentationDim + RepresentationDim;
        int decoderSize = (inputDim + RepresentationDim) * 2 * outputDim + 2 * outputDim;
        if (inputDim == _processInputDim && outputDim == _processOutputDim
            && EncoderParams.Length == encoderSize && DecoderParams.Length == decoderSize)
        {
            return;
        }

        _processInputDim = inputDim;
        _processOutputDim = outputDim;
        EncoderParams = GlorotBlock(inputDim + outputDim, RepresentationDim);
        DecoderParams = GlorotBlock(inputDim + RepresentationDim, 2 * outputDim);
    }

    private Vector<T> GlorotBlock(int fanIn, int fanOut)
    {
        double limit = Math.Sqrt(6.0 / (fanIn + fanOut));
        var uniform = InitializeParams(fanIn * fanOut);
        // InitializeParams draws from U(-0.05, 0.05); rescale to U(-limit, limit).
        var weights = Engine.Multiply(uniform, NumOps.FromDouble(limit / 0.05));
        return Vector<T>.Concatenate(weights, new Vector<T>(fanOut));
    }
}

/// <summary>
/// The conditional neural process computation shared by meta-training and the adapted model (Garnelo et al. 2018).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class ConditionalNeuralProcess<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    /// <summary>Targets as rows: a vector of n values is <c>[n, 1]</c>; matrices and 2-D tensors keep their shape.</summary>
    internal static Tensor<T> Rows(object? output) => output switch
    {
        Vector<T> vector => Tensor<T>.FromVector(vector, new[] { vector.Length, 1 }),
        Matrix<T> matrix => Tensor<T>.FromMatrix(matrix),
        Tensor<T> tensor when tensor.Shape.Length == 1 => tensor.Reshape(tensor.Length, 1),
        Tensor<T> tensor when tensor.Shape.Length == 2 => tensor,
        Tensor<T> tensor => tensor.Reshape(tensor.Shape[0], tensor.Length / Math.Max(tensor.Shape[0], 1)),
        _ => throw new NotSupportedException(
            $"Neural processes need Vector, Matrix or Tensor targets, not '{output?.GetType().Name ?? "null"}'.")
    };

    /// <summary>The predictive mean and standard deviation for the targets, each <c>[m, dy]</c>.</summary>
    internal static (Tensor<T> Mean, Tensor<T> Std) Predict(
        Tensor<T> encoder, Tensor<T> decoder, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, int representationDim)
    {
        var engine = AiDotNetEngine.Current;
        int d = contextZ.Shape[1];
        int dy = contextY.Shape[1];
        int r = representationDim;
        int m = targetZ.Shape[0];

        var encoderWeights = engine.Reshape(engine.TensorSlice(encoder, new[] { 0 }, new[] { (d + dy) * r }), new[] { d + dy, r });
        var encoderBias = engine.Reshape(engine.TensorSlice(encoder, new[] { (d + dy) * r }, new[] { r }), new[] { 1, r });
        var pairs = engine.TensorConcatenate(new[] { contextZ, contextY }, 1);
        var perContext = engine.TensorTanh(engine.TensorAdd(
            engine.TensorMatMul(pairs, encoderWeights), engine.TensorBroadcastTo(encoderBias, new[] { pairs.Shape[0], r })));
        // The mean over the context: invariant to its order (eq. 3).
        var representation = engine.ReduceMean(perContext, new[] { 0 }, keepDims: true);

        var decoderWeights = engine.Reshape(engine.TensorSlice(decoder, new[] { 0 }, new[] { (d + r) * 2 * dy }), new[] { d + r, 2 * dy });
        var decoderBias = engine.Reshape(engine.TensorSlice(decoder, new[] { (d + r) * 2 * dy }, new[] { 2 * dy }), new[] { 1, 2 * dy });
        var hidden = engine.TensorConcatenate(new[] { targetZ, engine.TensorBroadcastTo(representation, new[] { m, r }) }, 1);
        var output = engine.TensorAdd(engine.TensorMatMul(hidden, decoderWeights), engine.TensorBroadcastTo(decoderBias, new[] { m, 2 * dy }));
        var mean = engine.TensorSlice(output, new[] { 0, 0 }, new[] { m, dy });
        var raw = engine.TensorClamp(engine.TensorSlice(output, new[] { 0, dy }, new[] { m, dy }), Ops.FromDouble(-20), Ops.FromDouble(20));
        var softplus = engine.TensorLog(engine.TensorAddScalar(engine.TensorExp(raw), Ops.One));
        var std = engine.TensorAddScalar(engine.TensorMultiplyScalar(softplus, Ops.FromDouble(0.9)), Ops.FromDouble(0.1));
        return (mean, std);
    }

    /// <summary>Elementwise Gaussian negative log-likelihood <c>log sigma + (y - mu)^2 / (2 sigma^2)</c>, <c>[m, dy]</c>.</summary>
    internal static Tensor<T> NegativeLogLikelihood(
        Tensor<T> encoder, Tensor<T> decoder, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T> targetY,
        int representationDim)
    {
        var engine = AiDotNetEngine.Current;
        var (mean, std) = Predict(encoder, decoder, contextZ, contextY, targetZ, representationDim);
        var error = engine.TensorSubtract(targetY, mean);
        var scaled = engine.TensorDivide(engine.TensorMultiply(error, error), engine.TensorMultiplyScalar(engine.TensorMultiply(std, std), Ops.FromDouble(2.0)));
        return engine.TensorAdd(engine.TensorLog(std), scaled);
    }
}

/// <summary>Adapted model for Neural Process family algorithms.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> This is the output of a Neural Process after it has seen
/// some context examples. It stores the aggregated representation of what the model learned
/// from those examples and uses it to make predictions at new target points. Unlike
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
public partial class NeuralProcessModel<T, TInput, TOutput> : MetaLearningModelBase<T, TInput, TOutput>, IAdaptedMetaModel<T>
{

    /// <inheritdoc />
    /// <remarks>The parameter vector conditioned on the context set. Predict pushes it into BaseModel on the way past, and that is unchanged.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VectorFieldParameterSource<T>(
            () => _parameters,
            value => _parameters = value));
    }
    private Vector<T> _parameters;
    private readonly Vector<T>? _contextRepresentation;

    /// <inheritdoc />
    public Vector<T>? AdaptedSupportFeatures => _contextRepresentation;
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
        _contextRepresentation = contextRepresentation;
    }

    // The conditional neural process state (Garnelo et al. 2018): encoder and decoder weights and the context set,
    // embedded. Null for a model built through the public constructor, which predicts with the backbone alone.
    private readonly Tensor<T>? _encoder;
    private readonly Tensor<T>? _decoder;
    private readonly Tensor<T>? _contextZ;
    private readonly Tensor<T>? _contextY;
    private readonly int _representationDim;

    /// <summary>An adapted conditional neural process conditioned on <paramref name="contextZ"/> and <paramref name="contextY"/>.</summary>
    internal NeuralProcessModel(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> parameters,
        Vector<T> encoder,
        Vector<T> decoder,
        Tensor<T> contextZ,
        Tensor<T> contextY,
        int representationDim)
        : this(model, parameters, contextZ.ToVector())
    {
        _encoder = Tensor<T>.FromVector(encoder);
        _decoder = Tensor<T>.FromVector(decoder);
        _contextZ = contextZ;
        _contextY = contextY;
        _representationDim = representationDim;
    }

    /// <summary>
    /// The predictive distribution <c>N(mean, std^2)</c> for each input row, each <c>[rows, targetWidth]</c>; it depends
    /// on the context set and not on its order.
    /// </summary>
    internal (Tensor<T> Mean, Tensor<T> Std) PredictDistribution(TInput input)
    {
        if (_encoder is null || _decoder is null || _contextZ is null || _contextY is null)
            throw new InvalidOperationException("This model was not adapted by a neural process, so it has no context set.");
        using var noGrad = new NoGradScope<T>();
        InterfaceGuard.Parameterizable(BaseModel).SetParameters(_parameters);
        var targetZ = ClassifierOutputs<T>.AsRows(BaseModel.Predict(input));
        return ConditionalNeuralProcess<T>.Predict(_encoder, _decoder, _contextZ, _contextY, targetZ, _representationDim);
    }

    /// <inheritdoc />
    public override TOutput Predict(TInput input)
    {
        if (_encoder is null)
        {
            InterfaceGuard.Parameterizable(BaseModel).SetParameters(_parameters);
            return BaseModel.Predict(input);
        }

        // The predictive mean, shaped like the targets the process was conditioned on.
        var mean = PredictDistribution(input).Mean;
        if (typeof(TOutput) == typeof(Vector<T>)) return (TOutput)(object)mean.ToVector();
        if (typeof(TOutput) == typeof(Matrix<T>)) return (TOutput)(object)PrototypeMetric<T>.ToMatrix(mean);
        if (typeof(TOutput) == typeof(Tensor<T>)) return (TOutput)(object)mean;
        throw new NotSupportedException($"Neural process predictions cannot be returned as '{typeof(TOutput).Name}'.");
    }

    /// <inheritdoc />
    public override IFullModel<T, TInput, TOutput> WithParameters(Vector<T> parameters)
    {
        if (_encoder is not null && _decoder is not null && _contextZ is not null && _contextY is not null)
            return new NeuralProcessModel<T, TInput, TOutput>(
                BaseModel, parameters, _encoder.ToVector(), _decoder.ToVector(), _contextZ, _contextY, _representationDim);
        return new NeuralProcessModel<T, TInput, TOutput>(BaseModel, parameters, _contextRepresentation);
    }
}
