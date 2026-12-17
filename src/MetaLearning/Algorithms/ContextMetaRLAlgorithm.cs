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
/// reward. The final hidden state <c>h</c> is the context, and each query is classified by a linear head on the query
/// embedding concatenated with <c>h</c>.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// h_0 = 0
/// for each support example i:  h_i = GRUCell([f(x_i), onehot(y_i)], h_{i-1})
/// logits(x_q) = [f(x_q), h_n] W_o + b_o
///
/// Meta-training: query cross-entropy, back-propagated through time into the GRU, the head and the
/// embedding network f.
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

    // The embedding width and class count the GRU and head are sized for (re-derived from the parameter lengths).
    private int _embeddingDim = -1;
    private int _classes = -1;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.ContextMetaRL;

    /// <summary>Initializes a new Context Meta-RL learner.</summary>
    /// <param name="options">Configuration options; <c>ContextDim</c> is the GRU hidden size.</param>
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

    /// <inheritdoc />
    /// <remarks>A restored meta-model may embed to another width: the GRU and head are re-sized on next use.</remarks>
    protected override void RebuildForMetaModel()
    {
        base.RebuildForMetaModel();
        _embeddingDim = -1;
        _classes = -1;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// For each task: the query cross-entropy of the recurrent head, differentiated through time with respect to the
    /// GRU and the head, and through the embeddings with respect to the embedding network. One outer step on the
    /// batch-mean gradients.
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var losses = new List<T>();
        var backboneGradients = new List<Vector<T>>();
        var gruGradients = new List<Vector<T>>();
        var headGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        var crossEntropy = new CrossEntropyWithLogitsLoss<T>();

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(initParams);
            var support = SupportOf(task, out var queryZ, out var queryTarget);
            EnsureShapes(support.Embeddings.Shape[1], support.Classes);
            var gru = Tensor<T>.FromVector(_gruParams);
            var headWeights = Tensor<T>.FromVector(_headParams);

            Dictionary<Tensor<T>, Tensor<T>> gradients;
            T loss;
            using (var tape = new GradientTape<T>())
            {
                var logits = RecurrentContextHead<T>.Logits(gru, headWeights, support.Embeddings, support.OneHot, queryZ, _hidden);
                var lossTensor = crossEntropy.ComputeTapeLoss(logits, queryTarget);
                gradients = tape.ComputeGradients(lossTensor, new[] { gru, headWeights });
                loss = lossTensor.GetFlat(0);
            }

            losses.Add(loss);
            gruGradients.Add(gradients.TryGetValue(gru, out var gg) ? gg.ToVector() : new Vector<T>(_gruParams.Length));
            headGradients.Add(gradients.TryGetValue(headWeights, out var gh) ? gh.ToVector() : new Vector<T>(_headParams.Length));

            var gruFixed = Tensor<T>.FromVector(_gruParams);
            var headFixed = Tensor<T>.FromVector(_headParams);
            int hidden = _hidden;
            var (_, backbone) = FewShotHeadEpisode(task,
                (s, q) => RecurrentContextHead<T>.Logits(gruFixed, headFixed, s.Embeddings, s.OneHot, q, hidden));
            backboneGradients.Add(ClipGradients(backbone));
        }

        ParamModel.SetParameters(initParams);
        if (backboneGradients.Count > 0)
        {
            var updated = ApplyOuterGradients(
                _algoOptions.OuterLearningRate,
                (initParams, AverageVectors(backboneGradients)),
                (_gruParams, AverageVectors(gruGradients)),
                (_headParams, AverageVectors(headGradients)));
            ParamModel.SetParameters(updated[0]);
            _gruParams = updated[1];
            _headParams = updated[2];
        }

        return ComputeMean(losses);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Adaptation is a forward pass: the adapted model keeps the support set, runs the GRU over it and classifies
    /// queries from <c>[f(x_q), h]</c>, one column per support class in ascending label order.
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var support = SupportOf(task, out _, out _);
        EnsureShapes(support.Embeddings.Shape[1], support.Classes);
        var gru = Tensor<T>.FromVector(_gruParams.Clone());
        var head = Tensor<T>.FromVector(_headParams.Clone());
        int hidden = _hidden;
        return new FewShotHeadModel<T, TInput, TOutput>(
            MetaModel, task.SupportInput, task.SupportOutput,
            (s, q) => RecurrentContextHead<T>.Logits(gru, head, s.Embeddings, s.OneHot, q, hidden));
    }

    /// <summary>The embedded support set with its labels, and the embedded queries with their class columns.</summary>
    private FewShotSupport<T> SupportOf(IMetaLearningTask<T, TInput, TOutput> task, out Tensor<T> queryZ, out Tensor<T> queryTarget)
    {
        var engine = AiDotNetEngine.Current;
        int[] supportLabels = engine.TensorRound(ClassifierOutputs<T>.Labels(task.SupportOutput, int.MaxValue)).Cast<int>().ToArray();
        int[] queryLabels = task.QueryOutput is null
            ? Array.Empty<int>()
            : engine.TensorRound(ClassifierOutputs<T>.Labels(task.QueryOutput, int.MaxValue)).Cast<int>().ToArray();
        var episode = PrototypeEpisode<T>.Build(supportLabels, queryLabels);
        Tensor<T> supportZ;
        using (new NoGradScope<T>())
        {
            supportZ = ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.SupportInput));
            queryZ = task.QueryInput is null
                ? new Tensor<T>(new[] { 0, supportZ.Shape[1] })
                : ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.QueryInput));
        }

        queryTarget = episode.QueryTarget;
        return new FewShotSupport<T>(supportZ, supportLabels, episode);
    }

    /// <summary>
    /// Sizes the GRU for input width d + C and the head for C classes, initializing them as PyTorch does
    /// (<c>GRUCell</c>: U(-1/sqrt(H), 1/sqrt(H)); <c>Linear</c>: U(-1/sqrt(fan_in), 1/sqrt(fan_in))). Parameters whose
    /// lengths already match (trained or restored) are kept.
    /// </summary>
    private void EnsureShapes(int embeddingDim, int classes)
    {
        int gruSize = RecurrentContextHead<T>.GruParameterCount(embeddingDim + classes, _hidden);
        int headSize = (embeddingDim + _hidden) * classes + classes;
        if (_gruParams.Length == gruSize && _headParams.Length == headSize)
        {
            _embeddingDim = embeddingDim;
            _classes = classes;
            return;
        }

        if (_embeddingDim > 0 && (embeddingDim != _embeddingDim || classes != _classes))
        {
            throw new InvalidOperationException(
                $"ContextMetaRL was trained for {_classes}-way episodes on {_embeddingDim}-wide embeddings; this episode has " +
                $"{classes} classes and {embeddingDim}-wide embeddings.");
        }

        _embeddingDim = embeddingDim;
        _classes = classes;
        _gruParams = UniformSymmetricVector(gruSize, 1.0 / Math.Sqrt(_hidden));
        _headParams = UniformSymmetricVector(headSize, 1.0 / Math.Sqrt(embeddingDim + _hidden));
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
    internal static Tensor<T> Logits(Tensor<T> gru, Tensor<T> head, Tensor<T> supportZ, Tensor<T> supportOneHot, Tensor<T> queryZ, int hidden)
    {
        var engine = AiDotNetEngine.Current;
        int classes = supportOneHot.Shape[1];
        int width = queryZ.Shape[1] + hidden;
        int queries = queryZ.Shape[0];
        var context = Context(gru, supportZ, supportOneHot, hidden);
        var weights = engine.Reshape(engine.TensorSlice(head, new[] { 0 }, new[] { width * classes }), new[] { width, classes });
        var bias = engine.Reshape(engine.TensorSlice(head, new[] { width * classes }, new[] { classes }), new[] { 1, classes });
        var features = engine.TensorConcatenate(new[] { queryZ, engine.TensorBroadcastTo(context, new[] { queries, hidden }) }, 1);
        return engine.TensorAdd(engine.TensorMatMul(features, weights), engine.TensorBroadcastTo(bias, new[] { queries, classes }));
    }
}
