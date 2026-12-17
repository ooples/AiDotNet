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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.LossFunctions;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of Context Meta-RL: the RL² recipe (Duan et al. 2016) for few-shot classification. A recurrent
/// network reads the support set and its hidden state is the task context.
/// </summary>
/// <remarks>
/// <para>
/// RL² learns a learning algorithm in the weights of a recurrent network ("slow" learning). Adapting to a new task is
/// just running that network over the task's experience ("fast" learning): no gradient step happens at test time.
/// Here the experience is the support set. A GRU (<c>torch.nn.GRUCell</c> equations) reads one support example per
/// step, its embedding concatenated with its one-hot label, as RL² reads each observation with the previous action and
/// reward. The final hidden state <c>h</c> is the context, and each query is classified by a joint nonlinear decoder on
/// the query embedding concatenated with <c>h</c>, so the context changes how queries map to classes and not only a
/// class offset shared by every query.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// h_0 = 0
/// for each support example i:  h_i = GRUCell([f(x_i), onehot(y_i)], h_{i-1})
/// logits(x_q) = tanh([f(x_q), h_n] W_j + b_j) W_o + b_o
///
/// Meta-training: query cross-entropy, back-propagated through time into the GRU, the decoder and the
/// embedding network f, all from one training forward of f.
/// </code>
/// </para>
/// <para>
/// Before this rewrite the context came from encoded support gradients and was applied as one multiplicative factor on
/// the backbone parameters (#2979), with the attention query and projection trained by SPSA. The support labels now
/// reach every prediction through the recurrent state.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("RL²: Fast Reinforcement Learning via Slow Reinforcement Learning",
    "https://arxiv.org/abs/1611.02779",
    Year = 2016,
    Authors = "Yan Duan, John Schulman, Xi Chen, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class ContextMetaRLAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{
    private readonly ContextMetaRLOptions<T, TInput, TOutput> _algoOptions;
    private readonly int _hidden;

    /// <summary>GRU cell weights in <c>torch.nn.GRUCell</c> layout: W_ih [3H, I], W_hh [3H, H], b_ih [3H], b_hh [3H].</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _gruParams = new Vector<T>(0);

    /// <summary>Classifier head: W_o [d + H, C] then b_o [C].</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _headParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.ContextMetaRL;

    /// <summary>Initializes a new Context Meta-RL meta-learner.</summary>
    /// <param name="options">Configuration options.</param>
    public ContextMetaRLAlgorithm(ContextMetaRLOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        if (options.ContextDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "ContextDim must be positive.");

        _algoOptions = options;
        _hidden = options.ContextDim;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// For each task the support and query examples are embedded together in one training forward; the GRU reads the
    /// support rows and the decoder classifies the query rows, and the query cross-entropy of that one forward is
    /// differentiated with respect to the embedding network, the GRU and the decoder. One outer step on the
    /// batch-mean gradients. Every task must have the embedding width and class count of the first (and of a trained
    /// head).
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) throw new ArgumentException("The task batch is empty.", nameof(taskBatch));
        PreflightHeadLayout(taskBatch, Widths);
        EnsureHeadLayout(Widths(taskBatch.Tasks[0]));
        int hidden = _hidden;
        var (loss, head) = MetaTrainThroughHead(
            taskBatch,
            _algoOptions.OuterLearningRate,
            new[] { _gruParams, _headParams },
            p => (s, q) => RecurrentContextHead<T>.Logits(p[0], p[1], s.Embeddings, s.OneHot, q, hidden));
        _gruParams = head[0];
        _headParams = head[1];
        return loss;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Adaptation is a forward pass: the adapted model keeps the support set, runs the GRU over it and classifies
    /// queries from <c>[f(x_q), h]</c>, one column per support class in ascending label order.
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(Widths(task));
        var gru = Tensor<T>.FromVector(_gruParams.Clone());
        var head = Tensor<T>.FromVector(_headParams.Clone());
        int hidden = _hidden;
        return new FewShotHeadModel<T, TInput, TOutput>(
            MetaModel, task.SupportInput, task.SupportOutput,
            (s, q) => RecurrentContextHead<T>.Logits(gru, head, s.Embeddings, s.OneHot, q, hidden));
    }

    /// <summary>The embedding width and the number of support classes of <paramref name="task"/>.</summary>
    private int[] Widths(IMetaLearningTask<T, TInput, TOutput> task)
    {
        int rows = ClassifierOutputs<T>.RowCount(task.SupportInput);
        int classes = ClassifierOutputs<T>.ClassIds(task.SupportOutput, rows, nameof(task)).Distinct().Count();
        return new[] { EmbeddingWidth(task.SupportInput), classes };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The layout is <c>{ embeddingWidth d, classes C }</c>: the GRU reads <c>d + C</c> inputs and the decoder maps
    /// <c>d + H</c> to <c>H</c> to <c>C</c>. Initialized as PyTorch does (<c>GRUCell</c>: U(-1/sqrt(H), 1/sqrt(H));
    /// <c>Linear</c>: U(-1/sqrt(fan_in), 1/sqrt(fan_in)), biases included).
    /// </remarks>
    private protected override void AllocateHead(int[] layout)
    {
        int embeddingDim = layout[0];
        int classes = layout[1];
        _gruParams = UniformSymmetricVector(RecurrentContextHead<T>.GruParameterCount(embeddingDim + classes, _hidden), 1.0 / Math.Sqrt(_hidden));
        var joint = UniformSymmetricVector((embeddingDim + _hidden) * _hidden + _hidden, 1.0 / Math.Sqrt(embeddingDim + _hidden));
        var output = UniformSymmetricVector(_hidden * classes + classes, 1.0 / Math.Sqrt(_hidden));
        _headParams = Vector<T>.Concatenate(joint, output);
    }
}

/// <summary>
/// The recurrent context head of <see cref="ContextMetaRLAlgorithm{T, TInput, TOutput}"/>: a GRU over the support set
/// (<c>torch.nn.GRUCell</c>) and a linear classifier on <c>[query embedding, final hidden state]</c>.
/// </summary>
internal static class RecurrentContextHead<T>
{
    /// <summary>W_ih [3H, I] + W_hh [3H, H] + b_ih [3H] + b_hh [3H].</summary>
    internal static int GruParameterCount(int inputDim, int hidden) => 3 * hidden * (inputDim + hidden) + 6 * hidden;

    /// <summary>
    /// The final GRU hidden state <c>[1, H]</c> after reading the rows of <c>[supportZ, supportOneHot]</c> in order,
    /// from <c>h_0 = 0</c>: r = sigma(W_ir x + b_ir + W_hr h + b_hr), z = sigma(W_iz x + b_iz + W_hz h + b_hz),
    /// n = tanh(W_in x + b_in + r * (W_hn h + b_hn)), h' = (1 - z) * n + z * h.
    /// </summary>
    internal static Tensor<T> Context(Tensor<T> gru, Tensor<T> supportZ, Tensor<T> supportOneHot, int hidden)
    {
        var engine = AiDotNetEngine.Current;
        int inputDim = supportZ.Shape[1] + supportOneHot.Shape[1];
        int h3 = 3 * hidden;
        int offset = 0;
        Tensor<T> Block(int rows, int cols)
        {
            var block = engine.Reshape(engine.TensorSlice(gru, new[] { offset }, new[] { rows * cols }), new[] { rows, cols });
            offset += rows * cols;
            return block;
        }

        var weightIh = engine.TensorTranspose(Block(h3, inputDim));   // [I, 3H]
        var weightHh = engine.TensorTranspose(Block(h3, hidden));     // [H, 3H]
        var biasIh = Block(1, h3);
        var biasHh = Block(1, h3);

        var inputs = engine.TensorConcatenate(new[] { supportZ, supportOneHot }, 1);
        var projected = engine.TensorAdd(
            engine.TensorMatMul(inputs, weightIh), engine.TensorBroadcastTo(biasIh, new[] { inputs.Shape[0], h3 }));

        var state = new Tensor<T>(new[] { 1, hidden });
        for (int step = 0; step < inputs.Shape[0]; step++)
        {
            var gi = engine.TensorSlice(projected, new[] { step, 0 }, new[] { 1, h3 });
            var gh = engine.TensorAdd(engine.TensorMatMul(state, weightHh), biasHh);
            var reset = engine.TensorSigmoid(engine.TensorAdd(
                engine.TensorSlice(gi, new[] { 0, 0 }, new[] { 1, hidden }), engine.TensorSlice(gh, new[] { 0, 0 }, new[] { 1, hidden })));
            var update = engine.TensorSigmoid(engine.TensorAdd(
                engine.TensorSlice(gi, new[] { 0, hidden }, new[] { 1, hidden }), engine.TensorSlice(gh, new[] { 0, hidden }, new[] { 1, hidden })));
            var candidate = engine.TensorTanh(engine.TensorAdd(
                engine.TensorSlice(gi, new[] { 0, 2 * hidden }, new[] { 1, hidden }),
                engine.TensorMultiply(reset, engine.TensorSlice(gh, new[] { 0, 2 * hidden }, new[] { 1, hidden }))));
            // h' = n + z * (h - n)
            state = engine.TensorAdd(candidate, engine.TensorMultiply(update, engine.TensorSubtract(state, candidate)));
        }

        return state;
    }

    /// <summary>Logits <c>[queries, C]</c> = [queryZ, h] W_o + b_o, with W_o [d + H, C] and b_o [C] packed in <paramref name="head"/>.</summary>
    /// <summary>The decoder's length: W_j [(d + H), H] + b_j [H] + W_o [H, C] + b_o [C].</summary>
    internal static int HeadParameterCount(int embeddingDim, int hidden, int classes)
        => (embeddingDim + hidden) * hidden + hidden + hidden * classes + classes;

    /// <summary>
    /// Class logits <c>[queries, C]</c>: <c>tanh([q, h] W_j + b_j) W_o + b_o</c> with <c>h</c> the GRU context of
    /// the support set. The hidden layer mixes each query with the context, so relabelling the support set can
    /// reverse which of two queries leans to which class.
    /// </summary>
    internal static Tensor<T> Logits(Tensor<T> gru, Tensor<T> head, Tensor<T> supportZ, Tensor<T> supportOneHot, Tensor<T> queryZ, int hidden)
    {
        var engine = AiDotNetEngine.Current;
        int classes = supportOneHot.Shape[1];
        int width = queryZ.Shape[1] + hidden;
        int queries = queryZ.Shape[0];
        if (head.Length != HeadParameterCount(queryZ.Shape[1], hidden, classes))
            throw new ArgumentException("The decoder parameters do not match the embedding width, context width and class count.", nameof(head));
        var context = Context(gru, supportZ, supportOneHot, hidden);
        int offset = 0;
        Tensor<T> Block(int rows, int cols)
        {
            var block = engine.Reshape(engine.TensorSlice(head, new[] { offset }, new[] { rows * cols }), new[] { rows, cols });
            offset += rows * cols;
            return block;
        }

        var jointWeights = Block(width, hidden);
        var jointBias = Block(1, hidden);
        var outputWeights = Block(hidden, classes);
        var outputBias = Block(1, classes);
        var features = engine.TensorConcatenate(new[] { queryZ, engine.TensorBroadcastTo(context, new[] { queries, hidden }) }, 1);
        var joint = engine.TensorTanh(engine.TensorAdd(
            engine.TensorMatMul(features, jointWeights), engine.TensorBroadcastTo(jointBias, new[] { queries, hidden })));
        return engine.TensorAdd(engine.TensorMatMul(joint, outputWeights), engine.TensorBroadcastTo(outputBias, new[] { queries, classes }));
    }
}
