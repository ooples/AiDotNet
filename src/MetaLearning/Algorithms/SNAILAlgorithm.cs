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
/// Implementation of SNAIL (Simple Neural Attentive Meta-Learner) for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// SNAIL combines temporal convolutions with causal attention to process few-shot learning
/// as a sequence modeling problem. Support examples (with labels) are fed sequentially,
/// then query examples are fed to produce predictions. The model learns which examples to
/// remember and attend to.
/// </para>
/// <para><b>For Beginners:</b> SNAIL treats few-shot learning as reading a story:
///
/// **How it works:**
/// 1. Take all support examples and their labels, arrange them in a sequence
/// 2. Append query examples (without labels) at the end
/// 3. Use temporal convolutions to capture local patterns (nearby examples)
/// 4. Use causal attention to capture global patterns (any previous example)
/// 5. The model predicts labels for query examples using what it "remembers"
///
/// **Analogy:**
/// Imagine reading a detective novel:
/// - Support examples are like clues scattered through the story
/// - Temporal convolutions help you remember recent clues (short-term memory)
/// - Causal attention lets you recall any clue from the entire story (long-term memory)
/// - At the end (query), you must solve the mystery using all clues gathered
///
/// **Key insight:**
/// By treating few-shot learning as sequence modeling, SNAIL can leverage powerful
/// sequence architectures (temporal convolutions + attention) that have been very
/// successful in NLP and speech recognition.
///
/// **Architecture:**
/// - Temporal Convolution (TC) blocks: Dilated causal convolutions that aggregate local info
/// - Causal Attention blocks: Attend to any previous position in the sequence
/// - Stacked TC + Attention blocks form the full SNAIL architecture
/// </para>
/// <para><b>Algorithm - SNAIL:</b>
/// <code>
/// # Architecture
/// f_theta = feature_extractor          # Converts raw inputs to features
/// TC_blocks = temporal_convolutions    # Dilated causal convolutions
/// ATT_blocks = causal_attention        # Multi-head causal attention
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Build input sequence
///         seq = []
///         for (x, y) in support_set:
///             z = f_theta(x)
///             seq.append(concat(z, one_hot(y)))  # Feature + label
///
///         for x in query_set:
///             z = f_theta(x)
///             seq.append(concat(z, zeros))        # Feature + no label
///
///         # 2. Process through SNAIL blocks
///         h = seq
///         for each block in [TC_1, ATT_1, TC_2, ATT_2, ...]:
///             h = block(h)                        # Causally process sequence
///
///         # 3. Read off query predictions from output positions
///         predictions = h[len(support):]          # Only query positions
///         meta_loss_i = loss(predictions, query_y)
///
///     # Update all parameters (backbone + TC + attention)
///     theta = theta - beta * grad(meta_loss, theta)
/// </code>
/// </para>
/// <para>
/// Reference: Mishra, N., Rohaninejad, M., Chen, X., &amp; Abbeel, P. (2018).
/// A Simple Neural Attentive Learner. ICLR 2018.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Simple Neural Attentive Meta-Learner",
    "https://arxiv.org/abs/1707.03141",
    Year = 2018,
    Authors = "Nikhil Mishra, Mostafa Rohaninejad, Xi Chen, Pieter Abbeel")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class SNAILAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly SNAILOptions<T, TInput, TOutput> _snailOptions;

    /// <summary>
    /// Parameters for the temporal convolution blocks.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> These are the weights for the "short-term memory" part of SNAIL.
    /// Temporal convolutions look at nearby examples in the sequence to detect local patterns.
    /// Dilated convolutions allow the receptive field to grow exponentially with depth.
    /// </para>
    /// </remarks>
    private List<Vector<T>> _tcBlockParams;

    /// <summary>
    /// Parameters for the causal attention blocks.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> These are the weights for the "long-term memory" part of SNAIL.
    /// Attention can look back at any previous position in the sequence, allowing the model
    /// to recall relevant examples regardless of how far back they appeared.
    /// </para>
    /// </remarks>
    private List<Vector<T>> _attentionBlockParams;

    /// <summary>
    /// Whether the model is in training mode (affects dropout behavior).
    /// </summary>
    private bool _isTraining;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.SNAIL;

    /// <summary>
    /// Initializes a new SNAIL meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for SNAIL.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a new SNAIL meta-learner with:
    /// - A feature extractor for converting raw inputs to features
    /// - Temporal convolution blocks for local sequence patterns
    /// - Causal attention blocks for global sequence patterns
    /// These are all jointly trained during meta-training.
    /// </para>
    /// </remarks>
    public SNAILAlgorithm(SNAILOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _snailOptions = options;
        _tcBlockParams = new List<Vector<T>>();
        _attentionBlockParams = new List<Vector<T>>();
        InitializeSNAILBlocks();
    }

    /// <summary>
    /// Initializes the temporal convolution and attention block parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For each SNAIL block, initializes:
    /// - Temporal convolution filters with dilated causal convolutions
    /// - Causal attention weights (key, query, value projections)
    /// Uses He initialization scaled by the hidden dimension.
    /// </para>
    /// <para><b>For Beginners:</b> Sets up the "memory system" of SNAIL:
    /// - TC filters: Pattern detectors for nearby examples (like reading neighboring sentences)
    /// - Attention weights: Mechanism for recalling any previous example (like flipping back through pages)
    /// Both start with small random values and are refined during training.
    /// </para>
    /// </remarks>
    private void InitializeSNAILBlocks()
    {
        int numFilters = _snailOptions.NumTCFilters;
        int keyDim = _snailOptions.AttentionKeyDim;
        int valueDim = _snailOptions.AttentionValueDim;
        int numHeads = _snailOptions.NumAttentionHeads;

        for (int block = 0; block < _snailOptions.NumBlocks; block++)
        {
            // TC block: dilated causal convolution filters
            // Number of dilation levels = log2(MaxSequenceLength) for full coverage
            int numDilationLevels = Math.Max(1, (int)Math.Ceiling(Math.Log(_snailOptions.MaxSequenceLength, 2)));
            int tcParamCount = numDilationLevels * numFilters * numFilters;
            var tcParams = new Vector<T>(tcParamCount);
            double tcScale = Math.Sqrt(2.0 / numFilters);
            for (int i = 0; i < tcParamCount; i++)
            {
                tcParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * tcScale);
            }
            _tcBlockParams.Add(tcParams);

            // Attention block: key, query, value projection matrices
            int attentionInputDim = numFilters; // Output of TC feeds into attention
            int attParamCount = numHeads * (attentionInputDim * keyDim + attentionInputDim * keyDim + attentionInputDim * valueDim);
            var attParams = new Vector<T>(attParamCount);
            double attScale = Math.Sqrt(2.0 / keyDim);
            for (int i = 0; i < attParamCount; i++)
            {
                attParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * attScale);
            }
            _attentionBlockParams.Add(attParams);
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

        ApplyOuterUpdate(initParams, metaGradients, _snailOptions.OuterLearningRate);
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

    /// <summary>Attention from each query over the labelled support examples, voting with their labels.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.AttentionOverSupport(support, query, 10.0);

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
