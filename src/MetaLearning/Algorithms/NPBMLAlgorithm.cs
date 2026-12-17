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
public partial class NPBMLAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{
    private readonly NPBMLOptions<T, TInput, TOutput> _npbmlOptions;
    private readonly int _latentDim;

    /// <summary>Latent encoder: W_s [(d + dy), L], b_s [L], W_mu [L, L], b_mu [L], W_sigma [L, L], b_sigma [L].</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _encoderParams = new Vector<T>(0);

    /// <summary>Decoder: W_d [(d + L), 2 dy], b_d [2 dy].</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _decoderParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.NPBML;

    /// <summary>Initializes a new NPBML meta-learner.</summary>
    /// <param name="options">Configuration options for NPBML.</param>
    public NPBMLAlgorithm(NPBMLOptions<T, TInput, TOutput> options)
        : base(
            (options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        if (options.LatentDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "LatentDim must be positive.");
        if (options.NumSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumSamples must be positive.");
        if (options.KLWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "KLWeight must not be negative.");
        _npbmlOptions = options;
        _latentDim = options.LatentDim;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// For each task, the negative ELBO of the query targets with the support set as context, differentiated with respect
    /// to the latent encoder and the decoder (embeddings held fixed) and, through the embeddings, the embedding network.
    /// One outer step on the batch-mean gradients.
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var losses = new List<T>();
        var backboneGradients = new List<Vector<T>>();
        var encoderGradients = new List<Vector<T>>();
        var decoderGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        var engine = Engine;
        int latent = _latentDim;
        double klWeight = _npbmlOptions.KLWeight;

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

            EnsureShapes(contextZ.Shape[1], contextY.Shape[1]);
            var encoder = Tensor<T>.FromVector(_encoderParams);
            var decoder = Tensor<T>.FromVector(_decoderParams);
            var epsilon = StandardNormalRows(1, latent);

            T loss;
            Dictionary<Tensor<T>, Tensor<T>> gradients;
            using (var tape = new GradientTape<T>())
            {
                var lossTensor = LatentNeuralProcess<T>.Loss(
                    encoder, decoder, contextZ, contextY, targetZ, targetY, latent, epsilon, klWeight);
                gradients = tape.ComputeGradients(lossTensor, new[] { encoder, decoder });
                loss = lossTensor.GetFlat(0);
            }

            losses.Add(loss);
            encoderGradients.Add(gradients.TryGetValue(encoder, out var ge) ? ge.ToVector() : new Vector<T>(_encoderParams.Length));
            decoderGradients.Add(gradients.TryGetValue(decoder, out var gd) ? gd.ToVector() : new Vector<T>(_decoderParams.Length));

            // The embedding network's gradient: the same loss over embeddings on the tape. Mean bias error against zero
            // of -loss is the loss.
            var stackedInput = ClassifierOutputs<T>.StackRows(task.SupportInput, task.QueryInput);
            var placeholder = new Tensor<T>(new[] { n + m, 1 });
            var identity = engine.TensorEye<T>(n + m);
            var contextSelector = engine.TensorSlice(identity, new[] { 0, 0 }, new[] { n, n + m });
            var targetSelector = engine.TensorSlice(identity, new[] { n, 0 }, new[] { m, n + m });
            var encoderFixed = Tensor<T>.FromVector(_encoderParams);
            var decoderFixed = Tensor<T>.FromVector(_decoderParams);
            var composed = new EmbeddingClassificationLoss<T>(
                embeddings => engine.Reshape(engine.TensorNegate(LatentNeuralProcess<T>.Loss(
                    encoderFixed, decoderFixed, engine.TensorMatMul(contextSelector, embeddings), contextY,
                    engine.TensorMatMul(targetSelector, embeddings), targetY, latent, epsilon, klWeight)), new[] { 1, 1 }),
                new AiDotNet.LossFunctions.MeanBiasErrorLoss<T>(),
                new Tensor<T>(new[] { 1, 1 }));
            backboneGradients.Add(ClipGradients(ComputeGradients(
                MetaModel, stackedInput, ClassifierOutputs<T>.ToOutput<TOutput>(placeholder), composed)));
        }

        ParamModel.SetParameters(initParams);
        if (backboneGradients.Count > 0)
        {
            var updated = ApplyOuterGradients(
                _npbmlOptions.OuterLearningRate,
                (initParams, AverageVectors(backboneGradients)),
                (_encoderParams, AverageVectors(encoderGradients)),
                (_decoderParams, AverageVectors(decoderGradients)));
            ParamModel.SetParameters(updated[0]);
            _encoderParams = updated[1];
            _decoderParams = updated[2];
        }

        return ComputeMean(losses);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The adapted model keeps the support set as its context and predicts with the latent drawn from q(z | context):
    /// the mean over <c>NumSamples</c> fixed draws of the decoder mean.
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var contextY = ConditionalNeuralProcess<T>.Rows(task.SupportOutput);
        Tensor<T> contextZ;
        using (new NoGradScope<T>())
        {
            contextZ = ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.SupportInput));
        }

        EnsureShapes(contextZ.Shape[1], contextY.Shape[1]);
        return new NPBMLModel<T, TInput, TOutput>(
            MetaModel, ParamModel.GetParameters(), _encoderParams.Clone(), _decoderParams.Clone(), contextZ, contextY,
            _latentDim, StandardNormalRows(_npbmlOptions.NumSamples, _latentDim));
    }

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

    /// <summary>
    /// Sizes the encoder and decoder for embedding width d and target width dy (Glorot-uniform weights, zero biases),
    /// keeping parameters whose lengths already match (trained or restored).
    /// </summary>
    private void EnsureShapes(int inputDim, int outputDim)
    {
        int l = _latentDim;
        int encoderSize = LatentNeuralProcess<T>.EncoderParameterCount(inputDim, outputDim, l);
        int decoderSize = LatentNeuralProcess<T>.DecoderParameterCount(inputDim, outputDim, l);
        if (_encoderParams.Length == encoderSize && _decoderParams.Length == decoderSize)
            return;

        _encoderParams = Vector<T>.Concatenate(
            Vector<T>.Concatenate(Glorot(inputDim + outputDim, l), Glorot(l, l)), Glorot(l, l));
        _decoderParams = Glorot(inputDim + l, 2 * outputDim);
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
    {
        var engine = AiDotNetEngine.Current;
        int m = targetZ.Shape[0];
        int latent = latentSample.Shape[1];
        int offset = 0;
        var layer = Linear(decoder, ref offset, targetZ.Shape[1] + latent, 2 * outputDim);
        var hidden = engine.TensorConcatenate(new[] { targetZ, engine.TensorBroadcastTo(latentSample, new[] { m, latent }) }, 1);
        var output = Affine(hidden, layer);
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
        int latent, Tensor<T> epsilon, double klWeight)
    {
        var engine = AiDotNetEngine.Current;
        int m = targetY.Shape[0];
        int dy = targetY.Shape[1];
        var (priorMean, priorStd) = Latent(encoder, contextZ, contextY, latent);
        var (postMean, postStd) = Latent(encoder,
            engine.TensorConcatenate(new[] { contextZ, targetZ }, 0), engine.TensorConcatenate(new[] { contextY, targetY }, 0), latent);
        var sample = engine.TensorAdd(postMean, engine.TensorMultiply(postStd, epsilon));
        var (mean, std) = Decode(decoder, targetZ, sample, dy);

        // -log N(y; mean, std^2) = log std + (y - mean)^2 / (2 std^2) + log(2 pi) / 2, summed over y, averaged over T.
        var error = engine.TensorSubtract(targetY, mean);
        var squared = engine.TensorDivide(engine.TensorMultiply(error, error),
            engine.TensorMultiplyScalar(engine.TensorMultiply(std, std), Ops.FromDouble(2.0)));
        var negLogLik = engine.TensorAddScalar(engine.TensorAdd(engine.TensorLog(std), squared), Ops.FromDouble(0.5 * Math.Log(2.0 * Math.PI)));
        var reconstruction = engine.TensorMultiplyScalar(
            engine.Reshape(engine.ReduceSum(engine.Reshape(negLogLik, new[] { 1, m * dy }), new[] { 1 }, keepDims: false), new[] { 1 }),
            Ops.FromDouble(1.0 / m));

        // KL(N(mu_q, s_q^2) || N(mu_p, s_p^2)) = sum log(s_p / s_q) + (s_q^2 + (mu_q - mu_p)^2) / (2 s_p^2) - 1/2.
        var meanGap = engine.TensorSubtract(postMean, priorMean);
        var klTerms = engine.TensorAddScalar(engine.TensorAdd(
            engine.TensorSubtract(engine.TensorLog(priorStd), engine.TensorLog(postStd)),
            engine.TensorDivide(engine.TensorAdd(engine.TensorMultiply(postStd, postStd), engine.TensorMultiply(meanGap, meanGap)),
                engine.TensorMultiplyScalar(engine.TensorMultiply(priorStd, priorStd), Ops.FromDouble(2.0)))), Ops.FromDouble(-0.5));
        var kl = engine.Reshape(engine.ReduceSum(klTerms, new[] { 1 }, keepDims: false), new[] { 1 });
        return engine.TensorAdd(reconstruction, engine.TensorMultiplyScalar(kl, Ops.FromDouble(klWeight / m)));
    }

    /// <summary>
    /// The predictive mean and standard deviation, each <c>[m, dy]</c>, under z = mu_C + sigma_C * eps_s for each row of
    /// <paramref name="epsilons"/>: the average decoder mean, and the total variance mean(std^2 + mean^2) - mean^2.
    /// </summary>
    internal static (Tensor<T> Mean, Tensor<T> Std) Predict(
        Tensor<T> encoder, Tensor<T> decoder, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, int latent, Tensor<T> epsilons)
    {
        var engine = AiDotNetEngine.Current;
        int dy = contextY.Shape[1];
        int samples = epsilons.Shape[0];
        var (priorMean, priorStd) = Latent(encoder, contextZ, contextY, latent);
        Tensor<T>? meanSum = null, secondMomentSum = null;
        for (int s = 0; s < samples; s++)
        {
            var eps = engine.TensorSlice(epsilons, new[] { s, 0 }, new[] { 1, latent });
            var sample = engine.TensorAdd(priorMean, engine.TensorMultiply(priorStd, eps));
            var (mean, std) = Decode(decoder, targetZ, sample, dy);
            var second = engine.TensorAdd(engine.TensorMultiply(std, std), engine.TensorMultiply(mean, mean));
            meanSum = meanSum is null ? mean : engine.TensorAdd(meanSum, mean);
            secondMomentSum = secondMomentSum is null ? second : engine.TensorAdd(secondMomentSum, second);
        }

        if (meanSum is null || secondMomentSum is null)
            throw new ArgumentException("At least one latent sample is needed.", nameof(epsilons));
        var scale = Ops.FromDouble(1.0 / samples);
        var predictiveMean = engine.TensorMultiplyScalar(meanSum, scale);
        var variance = engine.TensorSubtract(engine.TensorMultiplyScalar(secondMomentSum, scale), engine.TensorMultiply(predictiveMean, predictiveMean));
        var predictiveStd = engine.TensorSqrt(engine.TensorClamp(variance, Ops.FromDouble(1e-12), Ops.FromDouble(1e30)));
        return (predictiveMean, predictiveStd);
    }
}

/// <summary>Adapted NPBML model: a latent neural process conditioned on the support set.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> This model remembers the support set. For new inputs it embeds them with the backbone,
/// draws a few task latents from the distribution the support set implies, and averages the predictions.
/// </para>
/// </remarks>
internal class NPBMLModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>, IAdaptedMetaModel<T>
{
    private readonly IFullModel<T, TInput, TOutput> _model;
    private readonly Vector<T> _backboneParams;
    private readonly Tensor<T> _encoder;
    private readonly Tensor<T> _decoder;
    private readonly Tensor<T> _contextZ;
    private readonly Tensor<T> _contextY;
    private readonly int _latentDim;
    private readonly Tensor<T> _epsilons;

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <inheritdoc/>
    public Vector<T>? AdaptedSupportFeatures => _contextZ.ToVector();

    /// <inheritdoc/>
    public Vector<T>? ParameterModulationFactors => null;

    internal NPBMLModel(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> backboneParams,
        Vector<T> encoder,
        Vector<T> decoder,
        Tensor<T> contextZ,
        Tensor<T> contextY,
        int latentDim,
        Tensor<T> epsilons)
    {
        // Predict pushes the backbone parameters into this model, so it is a copy: holding the meta-learner's
        // MetaModel would let every prediction overwrite the meta-model.
        _model = (model ?? throw new ArgumentNullException(nameof(model))).Clone();
        _backboneParams = backboneParams.Clone();
        _encoder = Tensor<T>.FromVector(encoder);
        _decoder = Tensor<T>.FromVector(decoder);
        _contextZ = contextZ;
        _contextY = contextY;
        _latentDim = latentDim;
        _epsilons = epsilons;
    }

    /// <summary>The predictive mean and standard deviation for each input row, each <c>[rows, targetWidth]</c>.</summary>
    internal (Tensor<T> Mean, Tensor<T> Std) PredictDistribution(TInput input)
    {
        using var noGrad = new NoGradScope<T>();
        InterfaceGuard.Parameterizable(_model).SetParameters(_backboneParams);
        var targetZ = ClassifierOutputs<T>.AsRows(_model.Predict(input));
        return LatentNeuralProcess<T>.Predict(_encoder, _decoder, _contextZ, _contextY, targetZ, _latentDim, _epsilons);
    }

    /// <inheritdoc/>
    public TOutput Predict(TInput input)
    {
        var mean = PredictDistribution(input).Mean;
        if (typeof(TOutput) == typeof(Vector<T>)) return (TOutput)(object)mean.ToVector();
        if (typeof(TOutput) == typeof(Matrix<T>)) return (TOutput)(object)PrototypeMetric<T>.ToMatrix(mean);
        if (typeof(TOutput) == typeof(Tensor<T>)) return (TOutput)(object)mean;
        throw new NotSupportedException($"NPBML predictions cannot be returned as '{typeof(TOutput).Name}'.");
    }

    /// <summary>Training not supported on adapted models.</summary>
    public void Train(TInput inputs, TOutput targets) =>
        throw new NotSupportedException("Adapted meta-learning models do not support direct training. Use the meta-learning algorithm's MetaTrain method instead.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
