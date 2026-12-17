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
    /// Parameters for the temporal convolution blocks, every block's levels in order.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> These are the weights for the "short-term memory" part of SNAIL.
    /// Temporal convolutions look at nearby examples in the sequence to detect local patterns.
    /// Dilated convolutions allow the receptive field to grow exponentially with depth.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _tcParams = new Vector<T>(0);

    /// <summary>
    /// Parameters for the causal attention blocks and the output map, every block in order.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> These are the weights for the "long-term memory" part of SNAIL.
    /// Attention can look back at any previous position in the sequence, allowing the model
    /// to recall relevant examples regardless of how far back they appeared.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _attentionParams = new Vector<T>(0);

    /// <summary>The layouts of both parameter sets and the architecture they were built for.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _tcLayout;

    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _attentionLayout;

    [AiDotNet.Attributes.Scratch]
    private SnailShape _shape;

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
    }

    /// <summary>
    /// Builds SNAIL for embedding width <c>d</c>. Each sequence element is <c>[x, label]</c> (<c>2d</c> wide). Each of
    /// <see cref="SNAILOptions{T, TInput, TOutput}.NumBlocks"/> blocks is a TC block - <c>ceil(log2 MaxSequenceLength)</c>
    /// dense layers of gated dilated causal convolutions (dilations 1, 2, 4, ...), each adding
    /// <see cref="SNAILOptions{T, TInput, TOutput}.NumTCFilters"/> channels - followed by a causal attention block of
    /// <see cref="SNAILOptions{T, TInput, TOutput}.NumAttentionHeads"/> heads (key width <c>AttentionKeyDim</c>, adding
    /// <c>heads * AttentionValueDim</c> channels). An output map returns to width <c>d</c>.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int embedding = layout[0];
        int blocks = Math.Max(1, _snailOptions.NumBlocks);
        int levels = Math.Max(1, (int)Math.Ceiling(Math.Log(Math.Max(2, _snailOptions.MaxSequenceLength), 2)));
        int filters = Math.Max(1, _snailOptions.NumTCFilters);
        int heads = Math.Max(1, _snailOptions.NumAttentionHeads);
        int keyDim = Math.Max(1, _snailOptions.AttentionKeyDim);
        int valueDim = Math.Max(1, _snailOptions.AttentionValueDim);
        var tc = new HeadLayout();
        var attention = new HeadLayout();
        int width = 2 * embedding;
        for (int b = 0; b < blocks; b++)
        {
            for (int l = 0; l < levels; l++)
            {
                tc.Add(width, filters);
                tc.Add(width, filters);
                tc.Add(1, filters, HeadInit.Zeros);
                tc.Add(width, filters);
                tc.Add(width, filters);
                tc.Add(1, filters, HeadInit.Zeros);
                width += filters;
            }

            attention.Add(width, heads * keyDim);
            attention.Add(width, heads * keyDim);
            attention.Add(width, heads * valueDim);
            width += heads * valueDim;
        }

        attention.Linear(width, embedding);
        _tcLayout = tc;
        _attentionLayout = attention;
        _shape = new SnailShape(blocks, levels, heads);
        _tcParams = tc.Initialize<T>(RandomGenerator);
        _attentionParams = attention.Initialize<T>(RandomGenerator);
    }

    /// <summary>
    /// Meta-trains the embedding network and both block stacks together: each episode's labelled support sequence is
    /// followed by each query, the blocks read the sequence, and the query loss reaches the network and every block.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        EnsureEmbeddingHead(taskBatch);
        var tc = _tcLayout ?? throw new InvalidOperationException("The SNAIL blocks were not allocated.");
        var attention = _attentionLayout ?? throw new InvalidOperationException("The SNAIL blocks were not allocated.");
        var shape = _shape;
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _snailOptions.OuterLearningRate, new[] { _tcParams, _attentionParams },
            p => (support, query) => Head(support, query, tc.Split(p[0]), attention.Split(p[1]), shape));
        _tcParams = head[0];
        _attentionParams = head[1];
        return loss;
    }

    /// <summary>
    /// Adapts with no gradient steps, as SNAIL does: the adapted model runs each query after the labelled support
    /// sequence through copies of the trained blocks, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(EmbeddingWidth(task.SupportInput));
        var tc = (_tcLayout ?? throw new InvalidOperationException("The SNAIL blocks were not allocated."))
            .Split(Tensor<T>.FromVector(_tcParams.Clone()));
        var attention = (_attentionLayout ?? throw new InvalidOperationException("The SNAIL blocks were not allocated."))
            .Split(Tensor<T>.FromVector(_attentionParams.Clone()));
        var shape = _shape;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, tc, attention, shape));
    }

    /// <summary>
    /// SNAIL (Mishra et al. 2018) over the sequence of the <c>s</c> support elements <c>[x_i, p_{y_i}]</c> - the label
    /// encoded as its class's mean embedding, so the class order does not matter - followed by each query
    /// <c>[q, 0]</c> (unknown label). Every query sees the support sequence and itself only: its causal convolution
    /// taps and attention are those of position <c>s</c> in its own sequence. The query's final output, mapped back to
    /// width <c>d</c>, predicts its label encoding and is scored <c>-||z_q - p_c||^2</c>.
    /// </summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] tc, Tensor<T>[] attention, SnailShape shape)
    {
        var engine = AiDotNetEngine.Current;
        int s = support.Embeddings.Shape[0];
        int m = query.Shape[0];
        int n = s + m;
        var prototypes = support.Prototypes();
        var labels = engine.TensorMatMul(support.OneHot, prototypes);
        var supportElements = engine.TensorConcatenate(new[] { support.Embeddings, labels }, 1);
        var queryElements = engine.TensorConcatenate(new[] { query, new Tensor<T>(query.Shape.ToArray()) }, 1);
        var x = engine.TensorConcatenate(new[] { supportElements, queryElements }, 0);
        var mask = CausalMask(s, n);
        int t = 0, a = 0;
        for (int b = 0; b < shape.Blocks; b++)
        {
            for (int l = 0; l < shape.Levels; l++)
            {
                var previous = engine.TensorMatMul(Shift(s, n, 1 << l), x);
                var filter = engine.TensorTanh(Conv(x, previous, tc, t));
                var gate = HeadOps<T>.Sigmoid(Conv(x, previous, tc, t + 3));
                x = engine.TensorConcatenate(new[] { x, engine.TensorMultiply(filter, gate) }, 1);
                t += 6;
            }

            var q = engine.TensorMatMul(x, attention[a]);
            var k = engine.TensorMatMul(x, attention[a + 1]);
            var v = engine.TensorMatMul(x, attention[a + 2]);
            int dk = q.Shape[1] / shape.Heads, dv = v.Shape[1] / shape.Heads;
            var reads = new Tensor<T>[shape.Heads];
            for (int h = 0; h < shape.Heads; h++)
            {
                reads[h] = HeadOps<T>.Attention(
                    engine.TensorSlice(q, new[] { 0, h * dk }, new[] { n, dk }),
                    engine.TensorSlice(k, new[] { 0, h * dk }, new[] { n, dk }),
                    engine.TensorSlice(v, new[] { 0, h * dv }, new[] { n, dv }),
                    mask);
            }

            x = engine.TensorConcatenate(new[] { x, shape.Heads == 1 ? reads[0] : engine.TensorConcatenate(reads, 1) }, 1);
            a += 3;
        }

        var output = HeadOps<T>.Linear(HeadOps<T>.Rows(x, s, m), attention[a], attention[a + 1]);
        return FewShotHeads<T>.NegativeSquaredDistance(output, prototypes);
    }

    /// <summary>A kernel-2 causal convolution: <c>x_t W1 + x_(t - r) W2 + b</c>.</summary>
    private static Tensor<T> Conv(Tensor<T> x, Tensor<T> previous, Tensor<T>[] p, int first)
    {
        var engine = AiDotNetEngine.Current;
        var sum = engine.TensorAdd(engine.TensorMatMul(x, p[first]), engine.TensorMatMul(previous, p[first + 1]));
        return engine.TensorAdd(sum, engine.TensorBroadcastTo(p[first + 2], sum._shape));
    }

    /// <summary>
    /// The <c>[n, n]</c> 0/1 matrix selecting each element's tap <paramref name="dilation"/> steps back: support
    /// <c>i</c> reads support <c>i - r</c>; every query sits at position <c>s</c> of its own sequence and reads support
    /// <c>s - r</c>; a tap before the start reads nothing (zero padding).
    /// </summary>
    private static Tensor<T> Shift(int s, int n, int dilation)
    {
        var shift = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            int source = (i < s ? i : s) - dilation;
            if (source >= 0) shift[i * n + source] = 1.0;
        }

        return new Tensor<double>(shift, new[] { n, n }).Cast<T>();
    }

    /// <summary>The causal attention bias: support <c>i</c> sees supports <c>j &lt;= i</c>; a query sees every support and itself.</summary>
    private static Tensor<T> CausalMask(int s, int n)
    {
        var bias = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                bias[i * n + j] = (j < s && (i >= s || j <= i)) || j == i ? 0.0 : -1e4;
        return new Tensor<double>(bias, new[] { n, n }).Cast<T>();
    }

    /// <summary>The block structure the layouts were built with.</summary>
    private readonly struct SnailShape
    {
        internal SnailShape(int blocks, int levels, int heads)
        {
            Blocks = blocks;
            Levels = levels;
            Heads = heads;
        }

        internal int Blocks { get; }

        internal int Levels { get; }

        internal int Heads { get; }
    }
}
