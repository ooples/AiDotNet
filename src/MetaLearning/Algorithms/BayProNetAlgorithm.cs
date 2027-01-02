using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of BayProNet: Bayesian Prototypical Networks with uncertainty-aware
/// prototype distributions for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// BayProNet extends Prototypical Networks by modeling class prototypes as Gaussian
/// distributions rather than point estimates. In the parameter-space formulation,
/// adaptation produces a posterior distribution N(θ_adapted, σ²) over parameters,
/// and predictions are made by ensembling over parameter samples. The variance σ² is
/// meta-learned per parameter dimension, enabling uncertainty-aware few-shot learning.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Meta-learned state: θ_0 (meta params), log(σ²) (per-param log-variance)
///
/// Inner loop (Bayesian adaptation for each task):
///   1. θ_adapted = gradient descent on support from θ_0
///   2. Sample S parameter vectors: θ_s ~ N(θ_adapted, σ²)
///   3. Ensemble prediction: ŷ = (1/S) Σ_s f(x; θ_s)
///   4. Predictive uncertainty from ensemble variance
///
/// Outer loop:
///   L = (1/T) Σ_τ [ensemble_loss_τ + KL_weight * KL(N(θ_adapted, σ²) || N(θ_0, I))]
///   Update θ_0 via gradient descent
///   Update log(σ²) via SPSA
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Bayesian Few-Shot Classification with One-vs-Each Polya-Gamma Augmented Gaussian Processes",
    "https://arxiv.org/abs/2007.10417",
    Year = 2021,
    Authors = "Jake Snell, Richard Zemel")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class BayProNetAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly BayProNetOptions<T, TInput, TOutput> _algoOptions;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;

    private const double SpsaLearningRateMultiplier = 0.1;
    private const double MinPosteriorLogVar = -10.0;
    private const double MaxPosteriorLogVar = 2.0;

    /// <summary>Meta-learned per-parameter log-variance for the posterior distribution.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _posteriorLogVar;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.BayProNet;

    public BayProNetAlgorithm(BayProNetOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? ClassificationLossFor(options.MetaModel),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _algoOptions = options;
        if (ParamModel.GetParameters().Length == 0)
            throw new ArgumentException("MetaModel has zero parameters.", nameof(options));

        SizeForMetaModel();
    }

    /// <summary>
    /// Derives the parameter dimension from the meta-model and allocates the per-parameter log-variance.
    /// </summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_posteriorLogVar))]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;

        // Initialize per-parameter log-variance
        _posteriorLogVar = Engine.Fill(_paramDim, NumOps.FromDouble(_algoOptions.InitialPrototypeLogVar));
    }

    /// <inheritdoc />
    /// <remarks>Re-sizes the members this learner derives from the meta-model, exactly as the constructor does.</remarks>
    protected override void RebuildForMetaModel()
    {
        base.RebuildForMetaModel();
        SizeForMetaModel();
    }

    /// <inheritdoc/>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) return NumOps.Zero;

        var ensembleLosses = new List<T>();
        var klPenalties = new List<T>();
        var metaGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        T klWeight = NumOps.FromDouble(_algoOptions.KLWeight);

        foreach (var task in taskBatch.Tasks)
        {
            // Inner loop: adapt backbone on support set
            var adaptedParams = initParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
                adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
            }

            // Sample S parameter vectors from N(θ_adapted, σ²) and compute ensemble loss
            int numSamples = Math.Max(1, _algoOptions.EmbeddingDim / 8); // use EmbeddingDim to control samples
            var sampleLosses = new List<T>();
            var sampleGrads = new List<Vector<T>>();

            for (int s = 0; s < numSamples; s++)
            {
                var sampledParams = SamplePosterior(adaptedParams);
                ParamModel.SetParameters(sampledParams);
                var queryLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);
                sampleLosses.Add(queryLoss);
                sampleGrads.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
            }

            ensembleLosses.Add(ComputeMean(sampleLosses));

            // KL regularization: KL(N(θ_adapted, σ²) || N(θ_0, I))
            klPenalties.Add(ComputeAdaptedKL(adaptedParams, initParams));

            // Include KL gradient so outer update matches totalLoss objective:
            // dKL/dmu = (mu_adapted - mu_prior), scaled by the KL weight
            var avgGrad = AverageVectors(sampleGrads);
            avgGrad = Engine.Add(avgGrad, Engine.Multiply(Engine.Subtract(adaptedParams, initParams), klWeight));
            metaGradients.Add(avgGrad);
        }

        // Outer loop: update meta-parameters
        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

        // Update posterior log-variance via SPSA
        UpdateAuxiliaryParamsSPSA(taskBatch, ref _posteriorLogVar, _algoOptions.OuterLearningRate * SpsaLearningRateMultiplier, ComputeBayProNetLoss);
        ClampPosteriorLogVar();

        var totalLosses = Engine.Add(
            new Vector<T>(ensembleLosses),
            Engine.Multiply(new Vector<T>(klPenalties), klWeight));
        return totalLosses.Length == 0 ? NumOps.Zero : Engine.Mean(totalLosses);
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var initParams = ParamModel.GetParameters();
        var adaptedParams = initParams.Clone();

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedParams);
            var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
        }

        ParamModel.SetParameters(initParams);

        // The adapted model predicts with the posterior N(adapted, exp(logVar)): it averages the predictive over the
        // same number of draws as meta-training, from copies of the mean and log variance taken now.
        int numSamples = Math.Max(1, _algoOptions.EmbeddingDim / 8);
        return new PosteriorPredictiveModel<T, TInput, TOutput>(
            MetaModel, adaptedParams.Clone(), _posteriorLogVar.Clone(), numSamples, RandomGenerator.Next(),
            LossFunction is AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>);
    }

    private void ClampPosteriorLogVar()
    {
        var clamped = Engine.TensorClamp(
            Tensor<T>.FromVector(_posteriorLogVar),
            NumOps.FromDouble(MinPosteriorLogVar),
            NumOps.FromDouble(MaxPosteriorLogVar)).ToVector();
        clamped.CopyTo(_posteriorLogVar.AsWritableSpan());
    }

    /// <summary>
    /// Samples parameters from the posterior: θ_s ~ N(θ_adapted, diag(σ²)).
    /// Uses Box-Muller transform for Gaussian noise.
    /// </summary>
    private Vector<T> SamplePosterior(Vector<T> mean)
    {
        if (_paramDim == 0)
        {
            return new Vector<T>(0);
        }

        var logVarDouble = _posteriorLogVar.AsTensor().Cast<double>().Data.Span;
        var deltaRaw = new double[_paramDim];
        for (int d = 0; d < _paramDim; d++)
        {
            double lv = logVarDouble[d];
            if (double.IsNaN(lv) || double.IsInfinity(lv)) lv = _algoOptions.InitialPrototypeLogVar;
            if (lv < MinPosteriorLogVar) lv = MinPosteriorLogVar;
            else if (lv > MaxPosteriorLogVar) lv = MaxPosteriorLogVar;
            deltaRaw[d] = Math.Sqrt(Math.Exp(lv)) * SampleNormal();
        }

        var delta = new Tensor<double>(deltaRaw, new[] { _paramDim }).Cast<T>().ToVector();
        return Engine.Add(mean, delta);
    }

    /// <summary>
    /// KL(N(μ_post, σ²_post) || N(μ_prior, I)) = 0.5 * Σ_d [σ²_d + (μ_post_d - μ_prior_d)² - 1 - log(σ²_d)]
    /// </summary>
    /// <remarks>
    /// Summed per dimension as expm1(log v) - log v plus the squared shift, accumulated in double: the form
    /// sum(v) + |shift|^2 - (D + sum(log v)) subtracts two sums near D, which loses a small KL to rounding in
    /// float and, for Half, saturates both sums at 2048 (D itself overflows past 65504).
    /// </remarks>
    private T ComputeAdaptedKL(Vector<T> posterior, Vector<T> prior)
        => WideReduction.DiagonalGaussianKL(Engine, _posteriorLogVar, posterior, prior, _paramDim);

    /// <summary>The KL penalty as the double the SPSA objective accumulates.</summary>
    private double ComputeAdaptedKLValue(Vector<T> posterior, Vector<T> prior)
        => NumOps.ToDouble(ComputeAdaptedKL(posterior, prior));

    private double ComputeBayProNetLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        double totalLoss = 0;
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            var adaptedParams = initParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
                adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
            }

            int numSamples = Math.Max(1, _algoOptions.EmbeddingDim / 8);
            double sampleLossSum = 0;
            for (int s = 0; s < numSamples; s++)
            {
                var sampledParams = SamplePosterior(adaptedParams);
                ParamModel.SetParameters(sampledParams);
                sampleLossSum += NumOps.ToDouble(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
            }
            double ensembleLoss = sampleLossSum / numSamples;
            double klPenalty = ComputeAdaptedKLValue(adaptedParams, initParams);
            totalLoss += ensembleLoss + _algoOptions.KLWeight * klPenalty;
        }

        ParamModel.SetParameters(initParams);
        return totalLoss / Math.Max(taskBatch.Tasks.Length, 1);
    }
}

/// <summary>
/// A model that predicts with a diagonal Gaussian posterior over its parameters: the predictive averaged over draws
/// <c>theta_s = mean + exp(logVar / 2) * eps_s</c>. For a classifier that outputs raw scores the class probabilities
/// (row softmax of the scores) are averaged, as a Bayesian model average, and returned as their logarithms: raw scores
/// again, whose softmax is the averaged distribution, so the learner's softmax cross-entropy scores the average as it
/// is. Otherwise (a regressor, or a model that already outputs probabilities) the outputs are averaged. A posterior
/// with zero variance predicts with the mean weights directly.
/// </summary>
internal sealed class PosteriorPredictiveModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>, IAdaptedMetaModel<T>
{
    private readonly IFullModel<T, TInput, TOutput> _model;
    private readonly Vector<T> _mean;
    private readonly Vector<T> _std;
    private readonly int _samples;
    private readonly int _seed;
    private readonly bool _classifier;
    private readonly bool _deterministic;

    /// <summary>Creates the predictor from snapshots of the posterior mean and log variance.</summary>
    internal PosteriorPredictiveModel(
        IFullModel<T, TInput, TOutput> model, Vector<T> mean, Vector<T> logVariance, int samples, int seed, bool classifier)
    {
        // Predict pushes sampled parameters into the model, so it is a copy and the meta-model is never overwritten.
        _model = (model ?? throw new ArgumentNullException(nameof(model))).Clone();
        _mean = mean ?? throw new ArgumentNullException(nameof(mean));
        if (logVariance is null) throw new ArgumentNullException(nameof(logVariance));
        if (logVariance.Length != mean.Length)
            throw new ArgumentException("The posterior mean and log variance must have the same length.", nameof(logVariance));
        var std = Tensor<T>.FromVector(logVariance).Cast<double>().ToVector().ToArray();
        bool deterministic = true;
        for (int i = 0; i < std.Length; i++)
        {
            std[i] = Math.Exp(0.5 * std[i]);
            if (std[i] != 0.0) deterministic = false;
        }

        _std = new Tensor<double>(std, new[] { std.Length }).Cast<T>().ToVector();
        _deterministic = deterministic;
        _samples = Math.Max(1, samples);
        _seed = seed;
        _classifier = classifier;
    }

    /// <inheritdoc/>
    public Vector<T>? AdaptedSupportFeatures => null;

    /// <inheritdoc/>
    public Vector<T>? ParameterModulationFactors => null;

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <inheritdoc/>
    public TOutput Predict(TInput input)
    {
        var parameterizable = InterfaceGuard.Parameterizable(_model);
        if (_deterministic)
        {
            parameterizable.SetParameters(_mean);
            return _model.Predict(input);
        }

        var engine = AiDotNetEngine.Current;
        var random = RandomHelper.CreateSeededRandom(_seed);
        Tensor<T>? total = null;
        int[]? shape = null;
        for (int s = 0; s < _samples; s++)
        {
            var noise = new double[_mean.Length];
            for (int i = 0; i < noise.Length; i++)
            {
                double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
                noise[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            }

            var scaled = engine.TensorMultiply(Tensor<T>.FromVector(_std), new Tensor<double>(noise, new[] { noise.Length }).Cast<T>());
            parameterizable.SetParameters(engine.TensorAdd(Tensor<T>.FromVector(_mean), scaled).ToVector());
            var output = FewShotEpisodeObjective<T>.Snapshot(_model.Predict(input));
            shape ??= output.Shape.ToArray();
            var rows = ClassifierOutputs<T>.AsRows(output);
            var term = _classifier && rows.Shape[1] > 1 ? engine.Softmax(rows, axis: 1) : rows;
            total = total is null ? term : engine.TensorAdd(total, term);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var average = engine.TensorMultiplyScalar(
            total ?? throw new InvalidOperationException("No posterior draws were taken."),
            numOps.FromDouble(1.0 / _samples));
        if (_classifier && average.Shape[1] > 1)
        {
            average = engine.TensorLog(engine.TensorClampMin(average, numOps.FromDouble(1e-12)));
        }

        return ClassifierOutputs<T>.ToOutput<TOutput>(shape is { Length: 1 } ? average.Reshape(shape) : average);
    }

    /// <summary>Training is not supported on adapted models.</summary>
    public void Train(TInput inputs, TOutput targets) =>
        throw new NotSupportedException("Adapted meta-learning models do not support direct training. Use the meta-learning algorithm's MetaTrain method instead.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
