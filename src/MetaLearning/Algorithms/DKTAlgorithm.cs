using AiDotNet.Tensors.Engines.Autodiff;
using System.Linq;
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

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of DKT (Deep Kernel Transfer) (Patacchiola et al., ICLR 2020).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// DKT combines deep feature extractors with Gaussian processes. The neural network
/// learns a feature space in which a GP classifier provides principled Bayesian
/// predictions with uncertainty estimates.
/// </para>
/// <para><b>For Beginners:</b> DKT pairs a neural network with Gaussian processes:
///
/// **Standard approach:**
/// Neural network extracts features, then a simple classifier (e.g., nearest centroid) classifies.
///
/// **DKT's approach:**
/// 1. Neural network extracts features (learns what to compare)
/// 2. GP kernel computes similarity in feature space (learns how to compare)
/// 3. GP provides predictions WITH uncertainty (knows when it's uncertain)
///
/// **Why Gaussian Processes?**
/// - Principled uncertainty: "I'm 90% confident it's a cat" vs "I have no idea"
/// - Non-parametric: Adapts to any number of support examples
/// - Kernel-based: The deep kernel captures complex, learned similarities
///
/// **The deep kernel:**
/// Instead of a fixed kernel (like RBF), the kernel operates on learned features:
/// k(x, x') = k_base(f(x), f(x'))
/// where f is the neural network and k_base is a standard kernel.
/// Both are trained end-to-end.
/// </para>
/// <para><b>Algorithm - DKT:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor          # Deep network
/// k = kernel(f_theta(x), f_theta(x'))  # Deep kernel
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract features
///         z_s = f_theta(support_x)
///         z_q = f_theta(query_x)
///
///         # 2. Compute kernel matrix K_ss between support features
///         K_ss[i,j] = k(z_s[i], z_s[j])
///
///         # 3. GP predictive distribution
///         K_qs = kernel(z_q, z_s)
///         mean = K_qs @ (K_ss + sigma^2 * I)^-1 @ support_y
///         var = k(z_q, z_q) - K_qs @ (K_ss + sigma^2 * I)^-1 @ K_sq
///
///         # 4. Marginal log-likelihood loss
///         loss = -log_marginal_likelihood(K_ss, support_y)
///
///     theta = theta - lr * grad(loss)
/// </code>
/// </para>
/// <para><b>Implementation Notes:</b>
/// - MetaTrain uses classification loss as a pragmatic approximation of the GP marginal
///   log-likelihood. The full GP-based optimization requires matrix inversions per task
///   which is expensive; the classification loss provides equivalent gradient signal for
///   training the feature extractor end-to-end.
/// - The adapted model predicts with the GP posterior mean on the one-hot support labels; the predictive
///   variance is not returned.
/// </para>
/// <para>
/// Reference: Patacchiola, M., Turner, J., Crowley, E.J., O'Boyle, M., &amp; Sherron, A. (2020).
/// Bayesian Meta-Learning for the Few-Shot Setting via Deep Kernels. ICLR 2020.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Bayesian Meta-Learning for the Few-Shot Setting via Deep Kernels",
    "https://arxiv.org/abs/1910.05199",
    Year = 2020,
    Authors = "Massimiliano Patacchiola, Jack Turner, Elliot J. Crowley, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class DKTAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly DKTOptions<T, TInput, TOutput> _dktOptions;

    /// <summary>Learned kernel hyperparameters (length-scale, noise variance).</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _kernelParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.DKT;

    /// <summary>Initializes a new DKT meta-learner.</summary>
    /// <param name="options">Configuration options for DKT.</param>
    public DKTAlgorithm(DKTOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _dktOptions = options;
        InitializeKernelParams();
    }

    /// <summary>Initializes kernel hyperparameters.</summary>
    private void InitializeKernelParams()
    {
        // [log_length_scale, log_noise_variance]
        _kernelParams = new Vector<T>(2);
        double kernelLengthScale = Math.Max(_dktOptions.KernelLengthScale, 1e-10);
        double noiseVariance = Math.Max(_dktOptions.NoiseVariance, 1e-10);
        _kernelParams[0] = NumOps.FromDouble(Math.Log(kernelLengthScale));
        _kernelParams[1] = NumOps.FromDouble(Math.Log(noiseVariance));
    }

    /// <summary>
    /// Trains the embedding network and the kernel hyperparameters together (Patacchiola et al. 2020 learn the deep
    /// kernel jointly): each episode's queries are scored by the Gaussian-process predictive mean on the one-hot
    /// support labels, and the query loss is backpropagated into the network, the log length-scale and the log noise
    /// variance.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        string kernel = _dktOptions.KernelType;
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _dktOptions.OuterLearningRate, new[] { _kernelParams },
            p => (support, query) => GaussianProcessHead(support, query, p[0], kernel));
        _kernelParams = head[0];
        return loss;
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model scores queries by the Gaussian-process predictive
    /// mean with the kernel hyperparameters learned so far (a copy, so later training does not change it).
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        string kernel = _dktOptions.KernelType;
        var hyperparameters = Tensor<T>.FromVector(_kernelParams.Clone());
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => GaussianProcessHead(support, query, hyperparameters, kernel));
    }

    /// <summary>
    /// The predictive mean <c>K_qs (K_ss + sigma^2 I)^-1 Y</c> with <c>[log l, log sigma^2] = hyperparameters</c>: an
    /// RBF kernel <c>exp(-||a - b||^2 / (2 l^2))</c>, or the linear kernel <c>a . b</c> for <c>"linear"</c>.
    /// </summary>
    private static Tensor<T> GaussianProcessHead(FewShotSupport<T> support, Tensor<T> query, Tensor<T> hyperparameters, string kernelType)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var flat = engine.Reshape(hyperparameters, new[] { hyperparameters.Length });
        var logLength = engine.Reshape(engine.TensorSlice(flat, new[] { 0 }, new[] { 1 }), new[] { 1, 1 });
        var noise = engine.Reshape(engine.TensorExp(engine.TensorSlice(flat, new[] { 1 }, new[] { 1 })), new[] { 1, 1 });
        Tensor<T> supportKernel, crossKernel;
        if (string.Equals(kernelType, "linear", StringComparison.OrdinalIgnoreCase))
        {
            supportKernel = engine.TensorMatMul(support.Embeddings, engine.TensorTranspose(support.Embeddings));
            crossKernel = engine.TensorMatMul(query, engine.TensorTranspose(support.Embeddings));
        }
        else
        {
            // 1 / (2 l^2) = exp(-2 log l) / 2
            var gamma = engine.TensorMultiplyScalar(engine.TensorExp(engine.TensorMultiplyScalar(logLength, ops.FromDouble(-2.0))), ops.FromDouble(0.5));
            var ss = FewShotHeads<T>.NegativeSquaredDistance(support.Embeddings, support.Embeddings);
            var qs = FewShotHeads<T>.NegativeSquaredDistance(query, support.Embeddings);
            supportKernel = engine.TensorExp(engine.TensorMultiply(ss, engine.TensorBroadcastTo(gamma, ss._shape)));
            crossKernel = engine.TensorExp(engine.TensorMultiply(qs, engine.TensorBroadcastTo(gamma, qs._shape)));
        }

        return FewShotHeads<T>.KernelRidge(support, supportKernel, crossKernel, noise, 1.0);
    }

}
