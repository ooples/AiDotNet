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
/// Implementation of PACOH: PAC-Bayesian Meta-Learning with Optimal Hyperparameters
/// (Rothfuss et al., ICLR 2021).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// PACOH meta-learns a Gaussian prior distribution N(μ_prior, diag(σ²_prior)) over model
/// parameters such that the PAC-Bayesian generalization bound is minimized. The key insight
/// is that optimizing the prior (not just the posterior) yields tighter generalization
/// guarantees for meta-learning.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Meta-learned state: prior mean μ_P, prior log-variance log(σ²_P)
///
/// Inner loop (MAP estimation with learned prior):
///   For each task τ:
///     1. Initialize θ_τ = μ_P (from prior mean)
///     2. For each step:
///        grad_task = ∂L(θ_τ; D^s_τ)/∂θ_τ
///        grad_prior = (θ_τ - μ_P) / σ²_P   (prior regularization)
///        θ_τ ← θ_τ - η_inner * (grad_task + λ_KL * grad_prior)
///     3. Loss_τ = E_{θ ~ N(θ_τ, σ²_P)}[L(θ; D^q_τ)], averaged over NumPosteriorSamples draws
///
/// Outer loop (PAC-Bayes bound optimization):
///   L_PACOH = (1/T) Σ_τ Loss_τ + (KL_coeff / T) * (KL(Q_avg || P) + ln(2√T / δ))
///   Where KL(Q_avg || P) = Σ_i [(μ_Q_i - μ_P_i)² / σ²_P_i + σ²_Q_i / σ²_P_i - 1 - ln(σ²_Q_i / σ²_P_i)]
///   Update μ_P, log(σ²_P) via gradient descent on L_PACOH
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
[ResearchPaper("PACOH: Bayes-Optimal Meta-Learning with PAC-Guarantees",
    "https://arxiv.org/abs/2002.05551",
    Year = 2021,
    Authors = "Jonas Rothfuss, Vincent Fortuin, Martin Josifoski, Andreas Krause")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class PACOHAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly PACOHOptions<T, TInput, TOutput> _algoOptions;

    /// <summary>Prior mean (meta-learned). Same as MetaModel parameters.</summary>
    private Vector<T> _priorMean;

    /// <summary>Prior log-variance (meta-learned). Per-parameter log(σ²).</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _priorLogVar;

    /// <summary>The learned prior log-variance log sigma_P^2, one entry per parameter.</summary>
    internal Vector<T> PriorLogVariance => _priorLogVar;

    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;

    // Bounds on the prior log-variance: sigma^2 in [2e-9, 2.2e4], so Exp never overflows or underflows to zero.
    private const double MinLogVariance = -20.0;
    private const double MaxLogVariance = 10.0;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.PACOH;

    public PACOHAlgorithm(PACOHOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               optimizerUse: MetaLearnerOptimizerUse.InnerAndOuter)
    {
        if (double.IsNaN(options.Delta) || options.Delta <= 0 || options.Delta >= 1)
            throw new ArgumentOutOfRangeException(nameof(options), "Delta must lie in (0, 1).");

        _algoOptions = options;
        RequirePlainSgdInnerSteps(!options.UseFirstOrder, "full-order meta-gradients through the MAP adaptation");
        SizeForMetaModel();
    }

    /// <summary>
    /// Derives the parameter dimension from the meta-model and allocates the prior mean and log-variance.
    /// </summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_priorMean), nameof(_priorLogVar))]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;

        _priorMean = ParamModel.GetParameters();
        _priorLogVar = new Vector<T>(_paramDim);
        _priorLogVar.Fill(NumOps.FromDouble(_algoOptions.InitialLogVariance));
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
        var losses = new List<T>();
        var adaptedParamsList = new List<Vector<T>>();
        var metaGradients = new List<Vector<T>>();
        var logVarianceGradients = new List<Vector<T>>();
        bool fullOrder = !_algoOptions.UseFirstOrder;
        var trajectories = new List<AdaptationTrajectory>();

        foreach (var task in taskBatch.Tasks)
        {
            // Inner loop: MAP estimation with prior regularization, from the prior mean
            var trajectory = AdaptTrajectory(task, clipTaskGradients: true);
            var theta = trajectory.Parameters[trajectory.Parameters.Count - 1];
            if (fullOrder) trajectories.Add(trajectory);
            adaptedParamsList.Add(theta);

            // Gibbs risk of the task posterior on the query set, with its reparameterised location and
            // log-variance gradients
            var (queryLoss, gradient, logVarianceGradient) = PosteriorRisk(task, theta, withGradient: true);
            losses.Add(queryLoss);
            if (gradient is not null) metaGradients.Add(gradient);
            if (logVarianceGradient is not null) logVarianceGradients.Add(logVarianceGradient);
        }

        // Compute PAC-Bayesian bound terms (at the prior the risk was measured under)
        var pacBayesLoss = BoundPenalty(ComputeAggregateKL(adaptedParamsList), taskBatch.Tasks.Length);

        // Both prior parameters step along the gradient of the whole objective at the current prior: the mean takes
        // the Gibbs risk's meta-gradient plus the bound penalty's KL gradient (#3034), the log-variance its own below.
        ParamModel.SetParameters(_priorMean);
        if (metaGradients.Count > 0)
        {
            // d(bound)/d(log sigma_P^2) = mean Gibbs-risk gradient + KLCoefficient / n * dKL/d(log sigma_P^2), both
            // analytic, so a unit-variance prior takes a bounded gradient step instead of a zeroth-order jump.
            var logVarianceGradient = Engine.Add(
                AverageVectors(logVarianceGradients),
                ScaleVector(
                    KLLogVarianceGradient(adaptedParamsList),
                    _algoOptions.KLCoefficient / Math.Max(taskBatch.Tasks.Length, 1)));
            Vector<T> meanGradient;
            if (fullOrder)
            {
                // The adapted parameters depend on both prior parameters through every MAP step; differentiate them.
                var (adaptationMean, adaptationLogVariance) = AdaptationPathGradients(
                    taskBatch, trajectories, adaptedParamsList, metaGradients);
                meanGradient = Engine.Add(adaptationMean,
                    BoundPenaltyMeanGradient(adaptedParamsList, taskBatch.Tasks.Length));
                logVarianceGradient = Engine.Add(logVarianceGradient, adaptationLogVariance);
            }
            else
            {
                // First order: the adapted parameters move one-for-one with the prior mean and ignore the variance.
                meanGradient = Engine.Add(AverageVectors(metaGradients),
                    BoundPenaltyMeanGradient(adaptedParamsList, taskBatch.Tasks.Length));
            }
            logVarianceGradient = ClipGradients(logVarianceGradient);

            var updated = ApplyOuterGradients(
                _algoOptions.OuterLearningRate,
                (_priorMean, meanGradient),
                (_priorLogVar, logVarianceGradient));
            _priorMean = updated[0];
            _priorLogVar = Engine.Clamp(
                updated[1], NumOps.FromDouble(MinLogVariance), NumOps.FromDouble(MaxLogVariance));
            ParamModel.SetParameters(_priorMean);
        }

        // Add PAC-Bayes regularization to reported loss
        return NumOps.Add(ComputeMean(losses), pacBayesLoss);
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var trajectory = AdaptTrajectory(task, clipTaskGradients: true);
        var theta = trajectory.Parameters[trajectory.Parameters.Count - 1];
        ParamModel.SetParameters(_priorMean);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, theta);
    }

    /// <summary>
    /// MAP adaptation from the prior mean: each step descends the support loss plus
    /// KLCoefficient * (theta - mu_P) / sigma_P^2, the gradient of the prior's negative log-density.
    /// </summary>
    private AdaptationTrajectory AdaptTrajectory(IMetaLearningTask<T, TInput, TOutput> task, bool clipTaskGradients)
    {
        var theta = _priorMean.Clone();
        var priorVariance = Engine.Exp(_priorLogVar) + NumOps.FromDouble(1e-10);
        var klCoefficient = NumOps.FromDouble(_algoOptions.KLCoefficient);
        var trajectory = new AdaptationTrajectory(task);
        trajectory.Parameters.Add(theta);

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(theta);
            var rawGrad = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
            var taskGrad = clipTaskGradients ? ClipGradients(rawGrad) : rawGrad;
            trajectory.RawGradients.Add(ReferenceEquals(rawGrad, taskGrad) ? null : rawGrad);
            trajectory.ClipScales.Add(ClipScale(rawGrad, taskGrad));

            // Prior gradient: (θ - μ_P) / σ²_P, then combined gradient: task + KL regularization
            var priorGrad = Engine.Divide(Engine.Subtract(theta, _priorMean), priorVariance);
            var stepGradient = Engine.Add(taskGrad, Engine.Multiply(priorGrad, klCoefficient));
            theta = ApplyInnerGradients(theta, stepGradient, _algoOptions.InnerLearningRate, step == 0);
            trajectory.Parameters.Add(theta);
        }

        return trajectory;
    }

    /// <summary>One task's MAP adaptation: θ_0 = μ_P, …, θ_K, and each step's support gradient clipping.</summary>
    private sealed class AdaptationTrajectory
    {
        public AdaptationTrajectory(IMetaLearningTask<T, TInput, TOutput> task) => Task = task;

        public IMetaLearningTask<T, TInput, TOutput> Task { get; }

        public List<Vector<T>> Parameters { get; } = new();

        /// <summary>The raw support gradient of each actively clipped step; null where clipping did not act.</summary>
        public List<Vector<T>?> RawGradients { get; } = new();

        public List<double> ClipScales { get; } = new();
    }

    /// <summary>
    /// The part of d(objective)/dμ_P and d(objective)/d(ln σ²_P) that flows through the adapted parameters θ_K of
    /// every task, by reverse-mode accumulation through the MAP steps
    /// θ_{k+1} = θ_k − α (clip(∇L_support(θ_k)) + c (θ_k − μ_P) / σ²_P), with c = KLCoefficient.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The adjoint at θ_K of task i is (1/n) ∇_θ Gibbs-risk_i plus (c/n) ∂KL/∂θ_i through the posterior moments
    /// μ_Q = mean θ_i and σ²_Q = mean (θ_i − μ_Q)². Each step maps the adjoint λ to
    /// λ − α (H_k P λ · s_k + c λ / σ²_P), where H_k is the support Hessian (a central difference of gradients), and
    /// P and s_k are the projection and scale of an actively norm-clipped step (identity and 1 otherwise). The step's
    /// direct dependence adds α c λ / σ²_P to the mean gradient and α c (θ_k − μ_P) e^s / σ⁴_P ⊙ λ to the
    /// log-variance gradient; θ_0 = μ_P adds the final adjoint to the mean gradient.
    /// </para>
    /// </remarks>
    private (Vector<T> Mean, Vector<T> LogVariance) AdaptationPathGradients(
        TaskBatch<T, TInput, TOutput> taskBatch,
        List<AdaptationTrajectory> trajectories,
        List<Vector<T>> adaptedParams,
        List<Vector<T>> riskGradients)
    {
        int n = Math.Max(taskBatch.Tasks.Length, 1);
        double alpha = _algoOptions.InnerLearningRate;
        double c = _algoOptions.KLCoefficient;
        var exp = Engine.Exp(_priorLogVar);
        var priorVariance = exp + NumOps.FromDouble(1e-10);
        var inversePriorVariance = Engine.Divide(Engine.Fill(_paramDim, NumOps.One), priorVariance);
        // d(1/σ²)/ds = −e^s / σ⁴; the step's log-variance sensitivity is α c (θ_k − μ_P) e^s / σ⁴.
        var varianceSensitivity = Engine.Divide(exp, Engine.Multiply(priorVariance, priorVariance));

        var (posteriorMean, posteriorVariance) = EmpiricalMoments(adaptedParams, _paramDim);
        posteriorVariance = posteriorVariance + NumOps.FromDouble(1e-10);
        // ∂KL/∂θ_i = [(μ_Q − μ_P)/σ²_P + (1/σ²_P − 1/σ²_Q)(θ_i − μ_Q)] / n.
        var meanTerm = Engine.Multiply(Engine.Subtract(posteriorMean, _priorMean), inversePriorVariance);
        var spreadFactor = Engine.Subtract(
            inversePriorVariance, Engine.Divide(Engine.Fill(_paramDim, NumOps.One), posteriorVariance));

        var meanGradient = new Vector<T>(_paramDim);
        var logVarianceGradient = new Vector<T>(_paramDim);
        var resume = ParamModel.GetParameters();
        try
        {
            for (int i = 0; i < trajectories.Count; i++)
            {
                var trajectory = trajectories[i];
                var theta = trajectory.Parameters[trajectory.Parameters.Count - 1];
                var klGradient = ScaleVector(
                    Engine.Add(meanTerm, Engine.Multiply(spreadFactor, Engine.Subtract(theta, posteriorMean))), 1.0 / n);
                var adjoint = Engine.Add(ScaleVector(riskGradients[i], 1.0 / n), ScaleVector(klGradient, c / n));

                for (int k = trajectory.Parameters.Count - 2; k >= 0; k--)
                {
                    var thetaK = trajectory.Parameters[k];
                    var scaledAdjoint = Engine.Multiply(adjoint, inversePriorVariance);
                    meanGradient = Engine.Add(meanGradient, ScaleVector(scaledAdjoint, alpha * c));
                    logVarianceGradient = Engine.Add(logVarianceGradient, ScaleVector(
                        Engine.Multiply(Engine.Multiply(adjoint, Engine.Subtract(thetaK, _priorMean)), varianceSensitivity),
                        alpha * c));

                    var direction = trajectory.RawGradients[k] is { } raw ? ProjectOffDirection(adjoint, raw) : adjoint;
                    var hessianTimesAdjoint = HessianVectorProduct(
                        MetaModel, thetaK, direction, trajectory.Task.SupportInput, trajectory.Task.SupportOutput);
                    adjoint = Engine.Subtract(adjoint, Engine.Add(
                        ScaleVector(hessianTimesAdjoint, alpha * trajectory.ClipScales[k]),
                        ScaleVector(scaledAdjoint, alpha * c)));
                }

                meanGradient = Engine.Add(meanGradient, adjoint);
            }
        }
        finally
        {
            ParamModel.SetParameters(resume);
        }

        return (meanGradient, logVarianceGradient);
    }

    /// <summary>
    /// Monte Carlo estimate of the Gibbs risk E_{θ ~ Q}[L(θ; D^q)] of the task posterior
    /// Q = N(θ_MAP, σ²_P) from <see cref="PACOHOptions{T, TInput, TOutput}.NumPosteriorSamples"/> draws
    /// (Rothfuss et al. 2021, Eq. 1), and the matching reparameterised gradients with respect to the location and
    /// to the prior log-variance s = ln σ²_P.
    /// </summary>
    /// <remarks>
    /// With θ = θ_MAP + exp(s / 2) ⊙ ε, ∂L/∂s = ∇L(θ) ⊙ exp(s / 2) ⊙ ε / 2 = ∇L(θ) ⊙ (θ − θ_MAP) / 2.
    /// </remarks>
    private (T Loss, Vector<T>? Gradient, Vector<T>? LogVarianceGradient) PosteriorRisk(
        IMetaLearningTask<T, TInput, TOutput> task, Vector<T> theta, bool withGradient)
    {
        int samples = Math.Max(1, _algoOptions.NumPosteriorSamples);
        var location = Tensor<T>.FromVector(theta);
        var scale = Tensor<T>.FromVector(Engine.Exp(Engine.Multiply(_priorLogVar, NumOps.FromDouble(0.5))));
        var losses = new List<T>(samples);
        var gradients = new List<Vector<T>>(samples);
        var logVarianceGradients = new List<Vector<T>>(samples);

        for (int s = 0; s < samples; s++)
        {
            var sample = Engine.TensorNormal(location, scale, RandomGenerator.Next()).ToVector();
            ParamModel.SetParameters(sample);
            losses.Add(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
            if (withGradient)
            {
                var gradient = ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput));
                gradients.Add(gradient);
                logVarianceGradients.Add(Engine.Multiply(gradient, Engine.Subtract(sample, theta)));
            }
        }

        return withGradient
            ? (ComputeMean(losses), AverageVectors(gradients), ScaleVector(AverageVectors(logVarianceGradients), 0.5))
            : (ComputeMean(losses), null, null);
    }

    /// <summary>
    /// ∂KL(N(μ_Q, σ²_Q) || N(μ_P, σ²_P)) / ∂(ln σ²_P) = 0.5 (e^s / σ²_P) (1 − ((μ_Q − μ_P)² + σ²_Q) / σ²_P), with the
    /// posterior moments held fixed. σ²_P = e^s + 1e-10, so dσ²_P/ds is e^s and not σ²_P: at a small prior variance
    /// (ln σ²_P = −18) the floor is 0.7% of σ²_P.
    /// </summary>
    private Vector<T> KLLogVarianceGradient(List<Vector<T>> adaptedParams)
    {
        if (adaptedParams.Count == 0) return new Vector<T>(_paramDim);

        var (posteriorMean, posteriorVar) = EmpiricalMoments(adaptedParams, _paramDim);
        posteriorVar = posteriorVar + NumOps.FromDouble(1e-10);
        var exp = Engine.Exp(_priorLogVar);
        var priorVar = exp + NumOps.FromDouble(1e-10);
        var diff = Engine.Subtract(posteriorMean, _priorMean);
        var ratio = Engine.Divide(Engine.Add(Engine.Multiply(diff, diff), posteriorVar), priorVar);
        return ScaleVector(
            Engine.Multiply(Engine.Divide(exp, priorVar), Engine.Subtract(Engine.Fill(_paramDim, NumOps.One), ratio)), 0.5);
    }

    /// <summary>
    /// The PAC-Bayesian complexity term KLCoefficient * (KL(Q || P) + ln(2 sqrt(n) / δ)) / n over n tasks
    /// (Rothfuss et al. 2021, Thm. 1, with the confidence term ln(2 sqrt(n) / δ) of the
    /// <see cref="PACOHOptions{T, TInput, TOutput}.KLCoefficient"/> derivation).
    /// </summary>
    private T BoundPenalty(T kl, int taskCount)
    {
        int n = Math.Max(taskCount, 1);
        double confidence = Math.Log(2.0 * Math.Sqrt(n) / _algoOptions.Delta);
        return NumOps.Multiply(
            NumOps.FromDouble(_algoOptions.KLCoefficient / n), NumOps.Add(kl, NumOps.FromDouble(confidence)));
    }

    /// <summary>
    /// The gradient of <see cref="BoundPenalty"/> with respect to the prior mean, with the posterior moments held
    /// fixed: (KLCoefficient / n) * dKL/dμ_P = (KLCoefficient / n) * (μ_P - μ_Q) / σ²_P.
    /// </summary>
    internal Vector<T> BoundPenaltyMeanGradient(List<Vector<T>> adaptedParams, int taskCount)
    {
        if (adaptedParams.Count == 0) return new Vector<T>(_paramDim);
        var (posteriorMean, _) = EmpiricalMoments(adaptedParams, _paramDim);
        var priorVar = Engine.Exp(_priorLogVar) + NumOps.FromDouble(1e-10);
        var klGradient = Engine.Divide(Engine.Subtract(_priorMean, posteriorMean), priorVar);
        return Engine.Multiply(klGradient, NumOps.FromDouble(_algoOptions.KLCoefficient / Math.Max(taskCount, 1)));
    }

    /// <summary>
    /// KL(N(μ_Q, σ²_Q) || N(μ_P, σ²_P)) where μ_Q and σ²_Q are the empirical mean and (population) variance of the
    /// adapted parameters across tasks.
    /// </summary>
    private T ComputeAggregateKL(List<Vector<T>> adaptedParams)
    {
        if (adaptedParams.Count == 0) return NumOps.Zero;

        var (posteriorMean, posteriorVar) = EmpiricalMoments(adaptedParams, _paramDim);
        posteriorVar = posteriorVar + NumOps.FromDouble(1e-10);

        // 0.5 Σ [((μ_Q - μ_P)² + σ²_Q) / σ²_P - 1 + ln(σ²_P / σ²_Q)]
        var priorVar = Engine.Exp(_priorLogVar) + NumOps.FromDouble(1e-10);
        var diff = Engine.Subtract(posteriorMean, _priorMean);
        var terms = Engine.Add(
            Engine.Divide(Engine.Add(Engine.Multiply(diff, diff), posteriorVar), priorVar),
            VectorLog(Engine.Divide(priorVar, posteriorVar)));
        return NumOps.Multiply(
            NumOps.FromDouble(0.5), NumOps.Subtract(Engine.Sum(terms), NumOps.FromDouble(_paramDim)));
    }

    /// <summary>The per-coordinate mean and population variance of <paramref name="vectors"/>.</summary>
    internal static (Vector<T> Mean, Vector<T> Variance) EmpiricalMoments(List<Vector<T>> vectors, int dimension)
    {
        var engine = AiDotNetEngine.Current;
        var stacked = engine.TensorStack(vectors.Select(v => Tensor<T>.FromVector(v)).ToArray(), 0);
        var mean = engine.ReduceMean(stacked, new[] { 0 }, true);
        var centered = engine.TensorSubtract(stacked, engine.TensorBroadcastTo(mean, new[] { vectors.Count, dimension }));
        var variance = engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 0 }, false);
        return (mean.Reshape(dimension).ToVector(), variance.ToVector());
    }
}
