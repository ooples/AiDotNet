using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of NPBML (Neural Process-Based Meta-Learning): a latent-variable neural process (Garnelo et al.
/// 2018) over the embeddings of a shared backbone.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// NPBML encodes the labelled support set into a distribution over a task latent z and predicts each query from its
/// embedding and z. Sampling z gives a predictive distribution, so the model reports how uncertain it is about the
/// task as well as its prediction.
/// </para>
/// <para><b>For Beginners:</b> NPBML is a probabilistic meta-learner that knows when it's uncertain:
/// few or ambiguous support examples give a wide latent distribution, and the predictions sampled from it disagree.
/// </para>
/// <para><b>Algorithm</b> (the latent path of Neural Processes, as in the authors' reference implementation):
/// <code>
/// z_i = f_theta(x_i)                                       # shared embedding network
/// s   = mean_i tanh([z_i, y_i] W_s + b_s)                  # permutation-invariant set encoding
/// q(z | set) = N(mu, sigma^2), mu = s W_mu + b_mu, sigma = 0.1 + 0.9 sigmoid(s W_sigma + b_sigma)
/// p(y | x, z) = N(mean, std^2), [mean, raw] = [f_theta(x), z] W_d + b_d, std = 0.1 + 0.9 softplus(raw)
///
/// Meta-training (ELBO), context C = support, targets T = query:
///   z ~ q(z | C u T)  (reparameterized)
///   loss = -mean_t sum_y log p(y_t | x_t, z) + KLWeight * KL(q(z | C u T) || q(z | C)) / |T|
///
/// Prediction: z_s = mu_C + sigma_C eps_s for NumSamples fixed draws eps_s; the predictive mean is the average decoder
/// mean and the variance follows the law of total variance.
/// </code>
/// </para>
/// <para>
/// Before this rewrite the encoder ignored the support labels and the adapted model only rescaled the backbone's
/// parameters by one factor, so <c>Predict</c> returned <c>c * f_theta(x)</c> (#2979).
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Neural Processes",
    "https://arxiv.org/abs/1807.01622",
    Year = 2018,
    Authors = "Marta Garnelo, Jonathan Schwarz, Dan Rosenbaum, Fabio Viola, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class NPBMLAlgorithm<T, TInput, TOutput> : NeuralProcessBase<T, TInput, TOutput>
{
    private readonly NPBMLOptions<T, TInput, TOutput> _npbmlOptions;
    private readonly int _latentDim;
    private readonly int _numSamples;
    private readonly double _klWeight;

    // The neural process base's EncoderParams hold the latent encoder: W_s [(d + dy), L], b_s [L], W_mu [L, L],
    // b_mu [L], W_sigma [L, L], b_sigma [L]. Its DecoderParams hold the decoder: W_d [(d + L), 2 dy], b_d [2 dy], or
    // W_d [(d + L), C], b_d [C] class logits for a classification task.

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.NPBML;

    /// <summary>Initializes a new NPBML meta-learner.</summary>
    /// <param name="options">Configuration options for NPBML.</param>
    /// <remarks>
    /// The negative ELBO is the training objective (Garnelo et al. 2018, eq. 4); the configured loss function, mean
    /// squared error unless set, only scores the adapted model's predictions.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <c>LatentDim</c> or <c>NumSamples</c> is not positive, or <c>KLWeight</c> is negative or not finite.
    /// </exception>
    public NPBMLAlgorithm(NPBMLOptions<T, TInput, TOutput> options)
        : base(
            (options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Regression),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        if (options.LatentDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "LatentDim must be positive.");
        if (options.NumSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumSamples must be positive.");
        if (double.IsNaN(options.KLWeight) || double.IsInfinity(options.KLWeight) || options.KLWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "KLWeight must be finite and not negative.");
        _npbmlOptions = options;
        _latentDim = options.LatentDim;
        _numSamples = options.NumSamples;
        _klWeight = options.KLWeight;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// For each task, the negative ELBO of the query targets with the support set as context. Support and query are
    /// embedded together in one training forward, and the loss over those embeddings is differentiated with respect
    /// to the latent encoder, the decoder and the embedding network. One outer step on the batch-mean gradients.
    /// Every task must have the embedding and target widths of the first (and of a trained head); a batch that does
    /// not is rejected before anything changes.
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) throw new ArgumentException("The task batch is empty.", nameof(taskBatch));
        PreflightHeadLayout(taskBatch, ProcessWidths);
        EnsureHeadLayout(ProcessWidths(taskBatch.Tasks[0]));
        var classLoss = HeadClassLoss();
        int classes = classLoss is null ? 0 : HeadWidths[1];

        var losses = new List<T>();
        var backboneGradients = new List<Vector<T>>();
        var encoderGradients = new List<Vector<T>>();
        var decoderGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        int latent = _latentDim;
        double klWeight = _klWeight;
        var encoder = Tensor<T>.FromVector(EncoderParams);
        var decoder = Tensor<T>.FromVector(DecoderParams);

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(initParams);
            var contextY = NeuralProcessClasses<T>.Targets(task.SupportOutput, classes);
            var targetY = NeuralProcessClasses<T>.Targets(task.QueryOutput, classes);
            int n = contextY.Shape[0];
            int m = targetY.Shape[0];
            if (n == 0 || m == 0) throw new ArgumentException("Every task needs support and query examples.", nameof(taskBatch));
            var epsilon = StandardNormalRows(1, latent);

            var episode = EmbeddingObjectiveEpisode(
                ClassifierOutputs<T>.StackRows(task.SupportInput, task.QueryInput),
                n + m,
                new[] { encoder, decoder },
                embeddings => LatentNeuralProcess<T>.Loss(
                    encoder, decoder, HeadOps<T>.Rows(embeddings, 0, n), contextY, HeadOps<T>.Rows(embeddings, n, m), targetY,
                    latent, epsilon, klWeight, classLoss));
            losses.Add(episode.Loss);
            backboneGradients.Add(ClipGradients(episode.Gradient));
            encoderGradients.Add(episode.HeadGradients[0]);
            decoderGradients.Add(episode.HeadGradients[1]);
        }

        ParamModel.SetParameters(initParams);
        var updated = ApplyOuterGradients(
            _npbmlOptions.OuterLearningRate,
            (initParams, AverageVectors(backboneGradients)),
            (EncoderParams, AverageVectors(encoderGradients)),
            (DecoderParams, AverageVectors(decoderGradients)));
        ParamModel.SetParameters(updated[0]);
        EncoderParams = updated[1];
        DecoderParams = updated[2];
        return ComputeMean(losses);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The adapted model keeps a copy of the support set as its context and predicts with the latent drawn from
    /// q(z | context): the mixture over <c>NumSamples</c> fixed draws. A task whose widths differ from the trained
    /// head's is rejected.
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(ProcessWidths(task));
        return new NPBMLModel<T, TInput, TOutput>(
            MetaModel, ParamModel.GetParameters(), EncoderParams, DecoderParams, task.SupportInput, task.SupportOutput,
            _latentDim, StandardNormalRows(_numSamples, _latentDim), HeadClassLoss() is null ? 0 : HeadWidths[1]);
    }

    /// <summary>The class loss of a classification head, or null for a regression head.</summary>
    private ILossFunction<T>? HeadClassLoss() => HeadWidths[2] == ClassificationHead ? ClassScoreLoss() : null;

    /// <summary>[rows, cols] standard normal draws (Box-Muller) from this learner's random generator.</summary>
    private Tensor<T> StandardNormalRows(int rows, int cols)
    {
        var values = new double[rows * cols];
        for (int i = 0; i < values.Length; i++)
        {
            double u1 = 1.0 - RandomGenerator.NextDouble();
            double u2 = RandomGenerator.NextDouble();
            values[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        return new Tensor<double>(values, new[] { rows, cols }).Cast<T>();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The layout is <c>{ embeddingWidth d, targetWidth dy }</c>: the encoder and decoder are sized once
    /// (Glorot-uniform weights, zero biases). It also runs when a saved learner is loaded, before its saved values.
    /// </remarks>
    private protected override void AllocateHead(int[] layout)
    {
        int inputDim = layout[0];
        int outputDim = layout[1];
        int l = _latentDim;
        EncoderParams = Vector<T>.Concatenate(
            Vector<T>.Concatenate(Glorot(inputDim + outputDim, l), Glorot(l, l)), Glorot(l, l));
        DecoderParams = Glorot(inputDim + l, layout[2] == ClassificationHead ? outputDim : 2 * outputDim);
    }

    private Vector<T> Glorot(int fanIn, int fanOut)
    {
        var weights = UniformSymmetricVector(fanIn * fanOut, Math.Sqrt(6.0 / (fanIn + fanOut)));
        return Vector<T>.Concatenate(weights, new Vector<T>(fanOut));
    }
}

/// <summary>
/// The latent-variable neural process computation of <see cref="NPBMLAlgorithm{T, TInput, TOutput}"/> (Garnelo et al.
/// 2018), shared by meta-training and the adapted model.
/// </summary>
internal static class LatentNeuralProcess<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    internal static int EncoderParameterCount(int inputDim, int outputDim, int latent)
        => (inputDim + outputDim) * latent + latent + 2 * (latent * latent + latent);

    internal static int DecoderParameterCount(int inputDim, int outputDim, int latent)
        => (inputDim + latent) * 2 * outputDim + 2 * outputDim;

    private static (Tensor<T> Weights, Tensor<T> Bias) Linear(Tensor<T> packed, ref int offset, int fanIn, int fanOut)
    {
        var engine = AiDotNetEngine.Current;
        var weights = engine.Reshape(engine.TensorSlice(packed, new[] { offset }, new[] { fanIn * fanOut }), new[] { fanIn, fanOut });
        offset += fanIn * fanOut;
        var bias = engine.Reshape(engine.TensorSlice(packed, new[] { offset }, new[] { fanOut }), new[] { 1, fanOut });
        offset += fanOut;
        return (weights, bias);
    }

    private static Tensor<T> Affine(Tensor<T> rows, (Tensor<T> Weights, Tensor<T> Bias) layer)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorAdd(engine.TensorMatMul(rows, layer.Weights),
            engine.TensorBroadcastTo(layer.Bias, new[] { rows.Shape[0], layer.Bias.Shape[1] }));
    }

    /// <summary>q(z | set): the mean <c>[1, L]</c> and standard deviation <c>0.1 + 0.9 sigmoid(.)</c>, <c>[1, L]</c>.</summary>
    internal static (Tensor<T> Mean, Tensor<T> Std) Latent(Tensor<T> encoder, Tensor<T> z, Tensor<T> y, int latent)
    {
        var engine = AiDotNetEngine.Current;
        int offset = 0;
        var set = Linear(encoder, ref offset, z.Shape[1] + y.Shape[1], latent);
        var meanLayer = Linear(encoder, ref offset, latent, latent);
        var stdLayer = Linear(encoder, ref offset, latent, latent);
        var perExample = engine.TensorTanh(Affine(engine.TensorConcatenate(new[] { z, y }, 1), set));
        // The mean over the set: invariant to its order.
        var summary = engine.ReduceMean(perExample, new[] { 0 }, keepDims: true);
        var mean = Affine(summary, meanLayer);
        var std = engine.TensorAddScalar(
            engine.TensorMultiplyScalar(engine.TensorSigmoid(Affine(summary, stdLayer)), Ops.FromDouble(0.9)), Ops.FromDouble(0.1));
        return (mean, std);
    }

    /// <summary>p(y | x, z): the mean and standard deviation <c>0.1 + 0.9 softplus(.)</c>, each <c>[m, dy]</c>.</summary>
    internal static (Tensor<T> Mean, Tensor<T> Std) Decode(Tensor<T> decoder, Tensor<T> targetZ, Tensor<T> latentSample, int outputDim)
        => Decode(decoder, targetZ, latentSample, outputDim, classification: false);

    /// <summary>
    /// The decoder output for each target: a Gaussian mean and standard deviation, or with
    /// <paramref name="classification"/> one logit per class (the spread is then zero).
    /// </summary>
    internal static (Tensor<T> Mean, Tensor<T> Std) Decode(
        Tensor<T> decoder, Tensor<T> targetZ, Tensor<T> latentSample, int outputDim, bool classification)
    {
        var engine = AiDotNetEngine.Current;
        int m = targetZ.Shape[0];
        int latent = latentSample.Shape[1];
        int offset = 0;
        var layer = Linear(decoder, ref offset, targetZ.Shape[1] + latent, classification ? outputDim : 2 * outputDim);
        var hidden = engine.TensorConcatenate(new[] { targetZ, engine.TensorBroadcastTo(latentSample, new[] { m, latent }) }, 1);
        var output = Affine(hidden, layer);
        if (classification) return (output, NeuralProcessClasses<T>.NoSpread(output));
        var mean = engine.TensorSlice(output, new[] { 0, 0 }, new[] { m, outputDim });
        var raw = engine.TensorClamp(engine.TensorSlice(output, new[] { 0, outputDim }, new[] { m, outputDim }), Ops.FromDouble(-20), Ops.FromDouble(20));
        var softplus = engine.TensorLog(engine.TensorAddScalar(engine.TensorExp(raw), Ops.One));
        var std = engine.TensorAddScalar(engine.TensorMultiplyScalar(softplus, Ops.FromDouble(0.9)), Ops.FromDouble(0.1));
        return (mean, std);
    }

    /// <summary>
    /// The negative ELBO, <c>[1]</c>: <c>-mean_t sum_y log N(y_t; mean_t, std_t^2) + klWeight * KL(q(z|C u T) || q(z|C)) / |T|</c>
    /// with <c>z = mu_post + sigma_post * epsilon</c> (the reference implementation's loss).
    /// </summary>
    internal static Tensor<T> Loss(
        Tensor<T> encoder, Tensor<T> decoder, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T> targetY,
        int latent, Tensor<T> epsilon, double klWeight, ILossFunction<T>? classLoss = null)
    {
        var engine = AiDotNetEngine.Current;
        int m = targetY.Shape[0];
        int dy = targetY.Shape[1];
        var (priorMean, priorStd) = Latent(encoder, contextZ, contextY, latent);
        var (postMean, postStd) = Latent(encoder,
            engine.TensorConcatenate(new[] { contextZ, targetZ }, 0), engine.TensorConcatenate(new[] { contextY, targetY }, 0), latent);
        var sample = engine.TensorAdd(postMean, engine.TensorMultiply(postStd, epsilon));
        var (mean, std) = Decode(decoder, targetZ, sample, dy, classification: classLoss is not null);
        var kl = KL(postMean, postStd, priorMean, priorStd);

        // A classification task scores the class logits with the class loss (softmax cross-entropy).
        if (classLoss is not null)
            return engine.TensorAdd(NeuralProcessClasses<T>.Loss(classLoss, mean, targetY), engine.TensorMultiplyScalar(kl, Ops.FromDouble(klWeight / m)));

        // -log N(y; mean, std^2) = log std + (y - mean)^2 / (2 std^2) + log(2 pi) / 2, summed over y, averaged over T.
        var error = engine.TensorSubtract(targetY, mean);
        var squared = engine.TensorDivide(engine.TensorMultiply(error, error),
            engine.TensorMultiplyScalar(engine.TensorMultiply(std, std), Ops.FromDouble(2.0)));
        var negLogLik = engine.TensorAddScalar(engine.TensorAdd(engine.TensorLog(std), squared), Ops.FromDouble(0.5 * Math.Log(2.0 * Math.PI)));
        var reconstruction = engine.TensorMultiplyScalar(
            engine.Reshape(engine.ReduceSum(engine.Reshape(negLogLik, new[] { 1, m * dy }), new[] { 1 }, keepDims: false), new[] { 1 }),
            Ops.FromDouble(1.0 / m));

        return engine.TensorAdd(reconstruction, engine.TensorMultiplyScalar(kl, Ops.FromDouble(klWeight / m)));
    }

    /// <summary>
    /// <c>KL(N(mu_q, s_q^2) || N(mu_p, s_p^2)) = sum log(s_p / s_q) + (s_q^2 + (mu_q - mu_p)^2) / (2 s_p^2) - 1/2</c>,
    /// a one-element tensor.
    /// </summary>
    private static Tensor<T> KL(Tensor<T> postMean, Tensor<T> postStd, Tensor<T> priorMean, Tensor<T> priorStd)
    {
        var engine = AiDotNetEngine.Current;
        var meanGap = engine.TensorSubtract(postMean, priorMean);
        var klTerms = engine.TensorAddScalar(engine.TensorAdd(
            engine.TensorSubtract(engine.TensorLog(priorStd), engine.TensorLog(postStd)),
            engine.TensorDivide(engine.TensorAdd(engine.TensorMultiply(postStd, postStd), engine.TensorMultiply(meanGap, meanGap)),
                engine.TensorMultiplyScalar(engine.TensorMultiply(priorStd, priorStd), Ops.FromDouble(2.0)))), Ops.FromDouble(-0.5));
        return engine.Reshape(engine.ReduceSum(klTerms, new[] { 1 }, keepDims: false), new[] { 1 });
    }

    /// <summary>
    /// The predictive mean and standard deviation, each <c>[m, dy]</c>, under z = mu_C + sigma_C * eps_s for each row of
    /// <paramref name="epsilons"/>: the average decoder mean, and the total variance mean(std^2) + mean((mean_s - mean)^2).
    /// </summary>
    internal static (Tensor<T> Mean, Tensor<T> Std) Predict(
        Tensor<T> encoder, Tensor<T> decoder, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, int latent, Tensor<T> epsilons,
        bool classification = false)
    {
        var engine = AiDotNetEngine.Current;
        int dy = contextY.Shape[1];
        int samples = epsilons.Shape[0];
        var (priorMean, priorStd) = Latent(encoder, contextZ, contextY, latent);
        var means = new Tensor<T>[samples];
        var variances = new Tensor<T>[samples];
        for (int s = 0; s < samples; s++)
        {
            var eps = engine.TensorSlice(epsilons, new[] { s, 0 }, new[] { 1, latent });
            var sample = engine.TensorAdd(priorMean, engine.TensorMultiply(priorStd, eps));
            var (mean, std) = Decode(decoder, targetZ, sample, dy, classification);
            means[s] = mean;
            variances[s] = engine.TensorMultiply(std, std);
        }

        if (means.Length == 0)
            throw new ArgumentException("At least one latent sample is needed.", nameof(epsilons));

        // Classification: the logarithm of the draws' averaged class probabilities, and their spread.
        if (classification) return NeuralProcessClasses<T>.Mixture(means);
        var scale = Ops.FromDouble(1.0 / samples);
        var predictiveMean = engine.TensorMultiplyScalar(Sum(means), scale);

        // Law of total variance with the spread of the draws' means taken about the predictive mean: subtracting the
        // squared mean from the averaged second moment cancels catastrophically when the means are large.
        var spread = new Tensor<T>[samples];
        for (int s = 0; s < samples; s++)
        {
            var gap = engine.TensorSubtract(means[s], predictiveMean);
            spread[s] = engine.TensorMultiply(gap, gap);
        }

        var variance = engine.TensorMultiplyScalar(engine.TensorAdd(Sum(variances), Sum(spread)), scale);
        var predictiveStd = engine.TensorSqrt(engine.TensorClamp(variance, Ops.FromDouble(1e-12), Ops.FromDouble(1e30)));
        return (predictiveMean, predictiveStd);
    }

    private static Tensor<T> Sum(Tensor<T>[] terms)
    {
        var engine = AiDotNetEngine.Current;
        var total = terms[0];
        for (int i = 1; i < terms.Length; i++) total = engine.TensorAdd(total, terms[i]);
        return total;
    }
}

/// <summary>Adapted NPBML model: a latent neural process conditioned on the support set.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> This model remembers the support set. For new inputs it embeds them with the backbone,
/// draws a few task latents from the distribution the support set implies, and averages the predictions.
/// </para>
/// </remarks>
internal class NPBMLModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>, IAdaptedMetaModel<T>,
    IPredictiveDistributionModel<T, TInput>
{
    private readonly IFullModel<T, TInput, TOutput> _model;
    private readonly Vector<T> _backboneParams;
    private readonly Tensor<T> _encoder;
    private readonly Tensor<T> _decoder;
    private readonly Tensor<T> _contextZ;
    private readonly Tensor<T> _contextY;
    private readonly int[] _targetShape;
    private readonly int _latentDim;
    private readonly Tensor<T> _epsilons;
    private readonly bool _classification;

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <inheritdoc/>
    public Vector<T>? AdaptedSupportFeatures => _contextZ.ToVector();

    /// <inheritdoc/>
    public Vector<T>? ParameterModulationFactors => null;

    /// <summary>
    /// An adapted model conditioned on <paramref name="supportInput"/> and <paramref name="supportOutput"/>. The
    /// model, the parameters and the support set are copied, so later changes by the caller or the meta-learner do not
    /// reach it.
    /// </summary>
    internal NPBMLModel(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> backboneParams,
        Vector<T> encoder,
        Vector<T> decoder,
        TInput supportInput,
        TOutput supportOutput,
        int latentDim,
        Tensor<T> epsilons,
        int classes = 0)
    {
        // Predict pushes the backbone parameters into this model, so it is a copy: holding the meta-learner's
        // MetaModel would let every prediction overwrite the meta-model.
        _model = (model ?? throw new ArgumentNullException(nameof(model))).Clone();
        _backboneParams = (backboneParams ?? throw new ArgumentNullException(nameof(backboneParams))).Clone();
        _encoder = Tensor<T>.FromVector((encoder ?? throw new ArgumentNullException(nameof(encoder))).Clone());
        _decoder = Tensor<T>.FromVector((decoder ?? throw new ArgumentNullException(nameof(decoder))).Clone());
        // A classification head is conditioned on one-hot labels and predicts one logit per class.
        _classification = classes > 0;
        _contextY = NeuralProcessClasses<T>.Targets(supportOutput, classes);
        _targetShape = NeuralProcessClasses<T>.PredictionShape(supportOutput, classes);
        using (new NoGradScope<T>())
        {
            InterfaceGuard.Parameterizable(_model).SetParameters(_backboneParams);
            _contextZ = FewShotEpisodeObjective<T>.Snapshot(ClassifierOutputs<T>.AsRows(_model.Predict(supportInput)));
        }

        if (_contextZ.Shape[0] != _contextY.Shape[0])
            throw new ArgumentException(
                $"The support set has {_contextY.Shape[0]} targets but the embedding network produced {_contextZ.Shape[0]} rows.",
                nameof(supportOutput));
        _latentDim = latentDim;
        _epsilons = Tensor<T>.FromVector((epsilons ?? throw new ArgumentNullException(nameof(epsilons))).ToVector().Clone(),
            epsilons.Shape.ToArray());
    }

    /// <summary>The predictive mean and standard deviation for each input row, each <c>[rows, targetWidth]</c>.</summary>
    internal (Tensor<T> Mean, Tensor<T> Std) PredictDistribution(TInput input)
    {
        using var noGrad = new NoGradScope<T>();
        InterfaceGuard.Parameterizable(_model).SetParameters(_backboneParams);
        var targetZ = ClassifierOutputs<T>.AsRows(_model.Predict(input));
        return LatentNeuralProcess<T>.Predict(_encoder, _decoder, _contextZ, _contextY, targetZ, _latentDim, _epsilons, _classification);
    }

    /// <inheritdoc/>
    (Tensor<T> Mean, Tensor<T> Std) IPredictiveDistributionModel<T, TInput>.PredictDistribution(TInput input)
        => PredictDistribution(input);

    /// <inheritdoc/>
    /// <remarks>The predictive mean, shaped like the support targets.</remarks>
    public TOutput Predict(TInput input)
        => NeuralProcessHead<T>.ToOutput<TOutput>(PredictDistribution(input).Mean, _targetShape);

    /// <inheritdoc/>
    public void Train(TInput inputs, TOutput targets) =>
        throw new NotSupportedException("Adapted meta-learning models do not support direct training. Use the meta-learning algorithm's MetaTrain method instead.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
