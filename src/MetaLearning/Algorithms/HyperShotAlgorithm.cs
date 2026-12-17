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
/// Implementation of HyperShot (kernel hypernetwork for few-shot learning).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// HyperShot uses a hypernetwork to generate task-specific kernel parameters from the
/// support set, enabling adaptive similarity computation for few-shot classification.
/// </para>
/// <para><b>For Beginners:</b> HyperShot learns to create custom distance functions:
///
/// **The insight:**
/// Different tasks need different ways to measure similarity. Comparing dog breeds
/// requires looking at ear shape and size, while comparing bird species needs beak
/// and plumage analysis. HyperShot generates the right comparison function for each task.
///
/// **How it works:**
/// 1. Extract features from the support set using a shared backbone
/// 2. Feed support features into a hypernetwork (a network that generates another network)
/// 3. The hypernetwork outputs kernel parameters that define how to measure similarity
/// 4. Use the generated kernel to compare query features against support prototypes
///
/// **Why a hypernetwork?**
/// Instead of learning ONE fixed kernel that works for all tasks,
/// HyperShot generates a CUSTOM kernel for each task, tailored to
/// what makes the classes in that specific task different.
/// </para>
/// <para><b>Algorithm - HyperShot:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor       # Shared backbone
/// h_psi = hypernetwork              # Generates kernel params from support stats
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         z_s = f_theta(support_x)
///         z_q = f_theta(query_x)
///
///         # Compute support statistics
///         stats = [mean(z_s), var(z_s), ...]
///
///         # Generate task-specific kernel parameters
///         kernel_params = h_psi(stats)
///
///         # Compute prototypes and classify with generated kernel
///         p_k = mean(z_s[class == k])
///         logits = kernel(z_q, p_k; kernel_params)
///         loss = cross_entropy(logits, query_labels)
///
///     theta, psi = theta, psi - lr * grad(loss)
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("HyperShot: Few-Shot Learning by Kernel HyperNetworks",
    "https://arxiv.org/abs/2203.11378",
    Year = 2022,
    Authors = "Marcin Sendera, Marcin Przewiezlikowski, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class HyperShotAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly HyperShotOptions<T, TInput, TOutput> _hyperShotOptions;

    /// <summary>Parameters for the kernel hypernetwork.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _hypernetParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.HyperShot;

    /// <summary>Initializes a new HyperShot meta-learner.</summary>
    /// <param name="options">Configuration options for HyperShot.</param>
    public HyperShotAlgorithm(HyperShotOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _hyperShotOptions = options;
        InitializeHypernetwork();
    }

    /// <summary>Initializes the kernel hypernetwork parameters.</summary>
    private void InitializeHypernetwork()
    {
        int hiddenDim = _hyperShotOptions.HypernetHiddenDim;
        // Input stats -> hidden -> kernel parameters
        int totalParams = hiddenDim * hiddenDim + hiddenDim + hiddenDim * hiddenDim + hiddenDim;
        _hypernetParams = new Vector<T>(totalParams);
        double scale = Math.Sqrt(2.0 / hiddenDim);
        for (int i = 0; i < totalParams; i++)
        {
            _hypernetParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
        }
    }

    /// <summary>
    /// Trains the embedding network through the algorithm's head: each episode's queries are scored against its
    /// support set and the query cross-entropy is backpropagated into the network.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var metaGradients = new List<Vector<T>>();
        var losses = new List<T>();
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(initParams);
            var (loss, gradient) = FewShotHeadEpisode(task, TrainingHead);
            losses.Add(loss);
            metaGradients.Add(ClipGradients(gradient));
        }

        ApplyOuterUpdate(initParams, metaGradients, _hyperShotOptions.OuterLearningRate);
        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model applies <see cref="AdaptedHead"/> to the query
    /// embeddings, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput, AdaptedHead);
    }

    /// <summary>Kernel classifier on the support set: kernel ridge regression onto the one-hot labels.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => string.Equals(_hyperShotOptions.KernelType, "linear", StringComparison.OrdinalIgnoreCase) ? FewShotHeads<T>.Ridge(support, query, 0.1, 1.0, 0.0) : FewShotHeads<T>.GaussianProcess(support, query, 1.0, 0.1, 1.0);

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
