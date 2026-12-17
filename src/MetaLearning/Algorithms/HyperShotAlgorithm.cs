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
    }

    /// <summary>The hypernetwork's layout for the current embedding width.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _layout;

    /// <summary>
    /// The kernel hypernetwork for embedding width <c>d</c>: <c>ReLU(mean(S) W1 + b1) W2 + b2</c>, hidden width
    /// <see cref="HyperShotOptions{T, TInput, TOutput}.HypernetHiddenDim"/>, emitting <c>d</c> per-feature log scales and
    /// one log noise for the kernel.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int width = layout[0];
        var head = new HeadLayout();
        HeadOps<T>.AddMlp(head, width, Math.Max(1, _hyperShotOptions.HypernetHiddenDim), width + 1, hiddenLayers: 1);
        _layout = head;
        _hypernetParams = head.Initialize<T>(RandomGenerator);
    }

    /// <summary>
    /// Trains the embedding network and the kernel hypernetwork together (Sendera et al. 2023): the hypernetwork reads
    /// the support set and generates the kernel; kernel ridge regression of the one-hot support labels with that kernel
    /// scores the queries; the query loss is backpropagated into the network and the hypernetwork.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        EnsureEmbeddingHead(taskBatch);
        var layout = _layout ?? throw new InvalidOperationException("The hypernetwork was not allocated.");
        string kernel = _hyperShotOptions.KernelType;
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _hyperShotOptions.OuterLearningRate, new[] { _hypernetParams },
            p => (support, query) => Head(support, query, layout.Split(p[0]), kernel));
        _hypernetParams = head[0];
        return loss;
    }

    /// <summary>
    /// Adapts by generating the kernel from the support set with a copy of the trained hypernetwork; the adapted model
    /// scores queries by kernel ridge regression on the support labels, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(EmbeddingWidth(task.SupportInput));
        var layout = _layout ?? throw new InvalidOperationException("The hypernetwork was not allocated.");
        var weights = layout.Split(Tensor<T>.FromVector(_hypernetParams.Clone()));
        string kernel = _hyperShotOptions.KernelType;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, weights, kernel));
    }

    /// <summary>
    /// The generated kernel classifier: per-feature scales <c>s = exp(o[:d])</c> and noise <c>0.1 exp(o[d])</c> from the
    /// hypernetwork output <c>o</c> on the mean support embedding; an RBF kernel <c>exp(-||s.a - s.b||^2 / 2)</c> or the
    /// linear kernel <c>(s.a).(s.b)</c>; kernel ridge regression onto the one-hot support labels.
    /// </summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] weights, string kernelType)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int width = support.Embeddings.Shape[1];
        var summary = engine.ReduceMean(support.Embeddings, new[] { 0 }, keepDims: true);
        var output = HeadOps<T>.Mlp(summary, weights, 0, hiddenLayers: 1);
        var scales = engine.TensorExp(engine.TensorSlice(output, new[] { 0, 0 }, new[] { 1, width }));
        var noise = engine.TensorMultiplyScalar(engine.TensorExp(engine.TensorSlice(output, new[] { 0, width }, new[] { 1, 1 })), ops.FromDouble(0.1));
        var s = engine.TensorMultiply(support.Embeddings, engine.TensorBroadcastTo(scales, support.Embeddings._shape));
        var q = engine.TensorMultiply(query, engine.TensorBroadcastTo(scales, query._shape));
        Tensor<T> supportKernel, crossKernel;
        if (string.Equals(kernelType, "linear", StringComparison.OrdinalIgnoreCase))
        {
            supportKernel = engine.TensorMatMul(s, engine.TensorTranspose(s));
            crossKernel = engine.TensorMatMul(q, engine.TensorTranspose(s));
        }
        else
        {
            var half = ops.FromDouble(0.5);
            supportKernel = engine.TensorExp(engine.TensorMultiplyScalar(FewShotHeads<T>.NegativeSquaredDistance(s, s), half));
            crossKernel = engine.TensorExp(engine.TensorMultiplyScalar(FewShotHeads<T>.NegativeSquaredDistance(q, s), half));
        }

        return FewShotHeads<T>.KernelRidge(support, supportKernel, crossKernel, noise, 1.0);
    }
}
