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
/// Implementation of In-Context RL: meta-RL that adapts with support-gradient steps modulated by a learned
/// context of the adaptation history.
/// </summary>
/// <remarks>
/// <para>
/// In-Context RL trains a model to adapt through its forward pass by conditioning on a
/// growing context buffer. The context buffer stores compressed representations of past
/// (input, prediction, loss) triplets. A context aggregator (learned attention-like
/// mechanism) combines the buffer entries into a context vector that modulates the
/// model's parameters on top of plain support-gradient steps. The context entries are encoded support
/// gradients, so adaptation needs them at test time too; each step lowers the support loss and the learned
/// modulation shapes where those steps lead.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Context buffer: B = [(h_1, l_1), ..., (h_t, l_t)]
///   h_i = hash(input_i, prediction_i), l_i = loss_i
///
/// Context aggregation: c = Σ_i softmax(-l_i / τ) * h_i  (loss-weighted average)
/// Parameter modulation: θ_k = θ_0 - α Σ_{j&lt;k} ∇L_support(θ_j) + W_c * c_k
///
/// Meta-training: build context sequentially
///   For step k:
///     Predict on support, record (h, loss) in buffer
///     Aggregate context → modulate params
///     Compute loss with modulated params
///
/// Outer loop: update θ, W_c, context encoder
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Transformers are Sample Efficient World Models",
    "https://arxiv.org/abs/2209.00588",
    Year = 2022,
    Authors = "Vincent Micheli, Eloi Alonso, Francois Fleuret")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class InContextRLAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly InContextRLOptions<T, TInput, TOutput> _algoOptions;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;
    private readonly int _contextDim;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _compressedDim;

    /// <summary>Context encoder parameters: gradient → context entry.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _contextEncoderParams;

    /// <summary>Context-to-parameter modulation projection.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _modulationParams;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.InContextRL;

    public InContextRLAlgorithm(InContextRLOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Regression),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        if (options.ContextEmbeddingDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "ContextEmbeddingDim must be positive.");

        _algoOptions = options;
        _contextDim = options.ContextEmbeddingDim;
        SizeForMetaModel();
    }

    /// <summary>Sizes the context encoder and modulation projection from the meta-model's parameter count.</summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_contextEncoderParams), nameof(_modulationParams))]
    [AiDotNet.Attributes.ScalarKernel("Sequential random initialization: each element takes the next draw of the seeded generator, in order.")]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;
        _compressedDim = Math.Min(_paramDim, 64);

        // Context encoder: compressedDim → contextDim
        _contextEncoderParams = new Vector<T>(_compressedDim * _contextDim);
        for (int i = 0; i < _contextEncoderParams.Length; i++)
            _contextEncoderParams[i] = NumOps.FromDouble(0.01 * (RandomGenerator.NextDouble() - 0.5));

        // Modulation: contextDim → compressedDim
        _modulationParams = new Vector<T>(_contextDim * _compressedDim);
        for (int i = 0; i < _modulationParams.Length; i++)
            _modulationParams[i] = NumOps.FromDouble(0.01 * (RandomGenerator.NextDouble() - 0.5));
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
        var queryLosses = new List<T>();
        var contextVariances = new List<T>();
        var metaGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        T contextWeight = NumOps.FromDouble(_algoOptions.ContextPredictionWeight);

        foreach (var task in taskBatch.Tasks)
        {
            // Build context buffer sequentially
            var currentParams = AdaptInContext(task, initParams, out var contextLosses);

            ParamModel.SetParameters(currentParams);
            queryLosses.Add(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
            contextVariances.Add(BufferVariance(contextLosses));
            metaGradients.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
        }

        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

        UpdateAuxiliaryParamsSPSA(taskBatch, ref _contextEncoderParams, _algoOptions.OuterLearningRate * 0.1, ComputeInContextLoss);
        UpdateAuxiliaryParamsSPSA(taskBatch, ref _modulationParams, _algoOptions.OuterLearningRate * 0.1, ComputeInContextLoss);

        if (queryLosses.Count == 0)
        {
            return NumOps.Zero;
        }

        // Context prediction auxiliary loss
        var totalLosses = Engine.Add(
            new Vector<T>(queryLosses),
            Engine.Multiply(new Vector<T>(contextVariances), contextWeight));
        return Engine.Mean(totalLosses);
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var initParams = ParamModel.GetParameters();
        var currentParams = AdaptInContext(task, initParams, out _);

        ParamModel.SetParameters(initParams);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, currentParams);
    }

    /// <summary>
    /// The in-context loop: each step records (support loss, encoded gradient) in a buffer of at most
    /// ContextBufferSize entries, takes an inner gradient step on the support loss, and sets
    /// theta = descended + modulation(aggregated context), cycled over the parameters.
    /// <paramref name="contextLosses"/> receives the final buffer's losses.
    /// </summary>
    /// <remarks>
    /// The step used to be theta_0 + modulation alone: no learning step was taken, and the untrained modulation
    /// (about 1e-5) raised the support loss (#3034). The support-gradient descent is what makes the adapted model
    /// fit its task; the learned context modulation is added on top of it.
    /// </remarks>
    private Vector<T> AdaptInContext(IMetaLearningTask<T, TInput, TOutput> task, Vector<T> initParams, out List<T> contextLosses)
    {
        var contextEntries = new List<Vector<T>>();
        contextLosses = new List<T>();
        var currentParams = initParams.Clone();
        var descended = initParams.GetSubVector(0, _paramDim);

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            // Predict and record context
            ParamModel.SetParameters(currentParams);
            T stepLoss = ComputeLossFromOutput(MetaModel.Predict(task.SupportInput), task.SupportOutput);

            // Encode context entry from gradient
            var grad = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
            contextEntries.Add(EncodeContextEntry(grad));
            contextLosses.Add(stepLoss);

            // Trim buffer to max size
            while (contextEntries.Count > _algoOptions.ContextBufferSize)
            {
                contextEntries.RemoveAt(0);
                contextLosses.RemoveAt(0);
            }

            // Inner gradient step on the support loss
            descended = ApplyInnerGradients(descended, ClipGradients(grad).GetSubVector(0, _paramDim),
                _algoOptions.InnerLearningRate, step == 0);

            // Aggregate context and modulate the descended parameters
            var modulation = ComputeModulation(AggregateContext(contextEntries, contextLosses));
            currentParams = Engine.Add(descended, ParameterModulation.Cycle(Engine, modulation, _paramDim));
        }

        return currentParams;
    }

    /// <summary>Population variance of the buffered support losses; 0 for fewer than two.</summary>
    private T BufferVariance(List<T> contextLosses)
    {
        if (contextLosses.Count <= 1) return NumOps.Zero;

        var bufferLosses = new Vector<T>(contextLosses);
        T count = NumOps.FromDouble(bufferLosses.Length);
        var centered = Engine.Subtract(bufferLosses, Engine.Fill(bufferLosses.Length, NumOps.Divide(Engine.Sum(bufferLosses), count)));
        return NumOps.Divide(Engine.DotProduct(centered, centered), count);
    }

    /// <summary>tanh(W g[0..compressedDim)) with W stored [contextDim, compressedDim].</summary>
    private Vector<T> EncodeContextEntry(Vector<T> grad)
    {
        int used = Math.Min(_compressedDim, grad.Length);
        var weights = Tensor<T>.FromVector(_contextEncoderParams, new[] { _contextDim, _compressedDim });
        if (used < _compressedDim)
            weights = Engine.TensorSlice(weights, new[] { 0, 0 }, new[] { _contextDim, used });
        var input = Tensor<T>.FromVector(used == grad.Length ? grad : grad.GetSubVector(0, used), new[] { used, 1 });
        return VectorTanh(Engine.TensorMatMul(weights, input).ToVector());
    }

    /// <summary>
    /// Loss-weighted attention (lower loss, higher weight): w_i = exp(-l_i - max_j(-l_j)) / (sum + 1e-10),
    /// result = sum_i w_i e_i.
    /// </summary>
    private Vector<T> AggregateContext(List<Vector<T>> entries, List<T> entryLosses)
    {
        if (entries.Count == 0) return new Vector<T>(_contextDim);

        var negLoss = Tensor<T>.FromVector(Engine.Negate(new Vector<T>(entryLosses)));
        var exp = Engine.TensorExp(Engine.TensorSubtractScalar(negLoss, Engine.TensorMaxValue(negLoss)));
        var weights = Engine.TensorDivideScalar(exp, NumOps.Add(Engine.TensorSum(exp), NumOps.FromDouble(1e-10)));

        var rows = new Tensor<T>[entries.Count];
        for (int i = 0; i < entries.Count; i++) rows[i] = Tensor<T>.FromVector(entries[i]);
        return Engine.TensorMatMul(Engine.Reshape(weights, new[] { 1, entries.Count }), Engine.TensorStack(rows, 0)).ToVector();
    }

    /// <summary>M c with M stored [compressedDim, contextDim].</summary>
    private Vector<T> ComputeModulation(Vector<T> contextVec)
    {
        var weights = Tensor<T>.FromVector(_modulationParams, new[] { _compressedDim, _contextDim });
        return Engine.TensorMatMul(weights, Tensor<T>.FromVector(contextVec, new[] { _contextDim, 1 })).ToVector();
    }

    private double ComputeInContextLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var losses = new List<T>(taskBatch.Tasks.Length);
        var initParams = ParamModel.GetParameters();
        foreach (var task in taskBatch.Tasks)
        {
            var cp = AdaptInContext(task, initParams, out _);
            ParamModel.SetParameters(cp);
            losses.Add(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
        }
        ParamModel.SetParameters(initParams);

        // The SPSA callback contract is a double; the batch mean is reduced in T and converted once.
        return NumOps.ToDouble(ComputeMean(losses));
    }
}
