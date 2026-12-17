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
/// Implementation of ETPN: Embedding-Transformed Prototypical Networks.
/// </summary>
/// <remarks>
/// <para>
/// ETPN learns a task-specific embedding transformation applied transductively. The
/// transformation is computed from the support gradient and the model's predictions on the unlabeled query inputs, enabling
/// the adapted parameter space to be more discriminative for the specific task.
/// A learned projection maps combined gradient features to per-parameter scaling factors.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Support embedding: e_s = compress(grad_support)
/// Query embedding: e_q = compress(f(x_query))   (unlabeled query inputs only)
/// Combined: e = e_s + QueryInfluenceWeight * e_q
///
/// Transform: t_d = sigmoid(W_transform · e)  (per compressed dim)
/// Transformed gradient: grad'_d = t[d % compressedDim] * grad_d
///
/// Transductive iterations (the first TransductiveIterations of the AdaptationSteps support steps):
///   Recompute query embedding with updated params
///   Update transform
///   Adapt on the support loss using transformed gradients
///
/// L_meta = L_query + TransformRegWeight * ||W_transform||²
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation URL corrected: the correct arXiv id for this title is 2003.04151 (ECCV 2020). The recorded
// 2003.04557 is "Spin detection via parametric frequency conversion in a membrane resonator", an
// unrelated physics paper. Title, authors and year were already right.
[ResearchPaper("Embedding Propagation: Smoother Manifold for Few-Shot Classification",
    "https://arxiv.org/abs/2003.04151",
    Year = 2020,
    Authors = "Pau Rodriguez, Issam Laradji, Alexandre Drouin, Alexandre Lacoste")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class ETPNAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly ETPNOptions<T, TInput, TOutput> _algoOptions;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _compressedDim;

    /// <summary>Transform projection: compressedDim × transformDim.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _transformParams;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.ETPN;

    public ETPNAlgorithm(ETPNOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _algoOptions = options;
        RequirePlainSgdInnerSteps(options.TransductiveIterations > 0, "transductive steps scaled by its learned transform");
        if (ParamModel.GetParameters().Length == 0)
            throw new ArgumentException("MetaModel has zero parameters. ETPN requires a model with at least one parameter.");
        if (options.TransformDim <= 0)
            throw new ArgumentException("TransformDim must be positive.", nameof(options));
        if (options.TransductiveIterations < 0)
            throw new ArgumentException("TransductiveIterations must be non-negative.", nameof(options));

        SizeForMetaModel();
    }

    /// <summary>
    /// Derives the parameter and compressed dimensions from the meta-model and allocates the transform projection.
    /// </summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_transformParams))]
    [AiDotNet.Attributes.ScalarKernel("Sequential random initialization: each element takes the next draw of the seeded generator, in order.")]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;
        _compressedDim = Math.Min(_paramDim, 64);

        _transformParams = new Vector<T>(_compressedDim * _algoOptions.TransformDim);
        double scale = 1.0 / Math.Sqrt(_algoOptions.TransformDim);
        for (int i = 0; i < _transformParams.Length; i++)
            _transformParams[i] = NumOps.FromDouble(scale * (RandomGenerator.NextDouble() - 0.5));
    }

    /// <inheritdoc />
    /// <remarks>
    /// The transform projection is sized by <c>TransformDim</c> as well as by the meta-model. The saved options are
    /// installed with the generated state, after the meta-model layout step, so a checkpoint whose
    /// <c>TransformDim</c> differs from this learner's is re-sized here, before its transform values are poured in.
    /// The allocation's random draws are discarded with the generator's restored continuation put back.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareAfterRestore("ETPNAlgorithm.$transformLayout", () =>
        {
            int paramDim = ParamModel.GetParameters().Length;
            if (_transformParams.Length == Math.Min(paramDim, 64) * _algoOptions.TransformDim) return;
            var restoreContinuation = AiDotNet.Models.ModelStateRegistry<T>.PreserveRandomContinuation(RandomGenerator);
            SizeForMetaModel();
            restoreContinuation();
            InvalidateParameterComponents();
        });
    }

    /// <inheritdoc />
    /// <remarks>Re-sizes the members this learner derives from the meta-model, exactly as the constructor does.</remarks>
    protected override void RebuildForMetaModel()
    {
        base.RebuildForMetaModel();
        SizeForMetaModel();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Each task adapts exactly as <see cref="Adapt"/> does (<see cref="AdaptParameters"/>): the inner steps see the
    /// labeled support set and the unlabeled query inputs, never the query labels the outer loss is scored on.
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var losses = new List<T>();
        var metaGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            var adaptedParams = AdaptParameters(task, initParams);

            ParamModel.SetParameters(adaptedParams);
            var queryLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);

            // Transform regularization
            T transformReg = Engine.DotProduct(_transformParams, _transformParams);

            var totalLoss = NumOps.Add(queryLoss, NumOps.Multiply(
                NumOps.FromDouble(_algoOptions.TransformRegWeight / _transformParams.Length), transformReg));

            losses.Add(totalLoss);
            metaGradients.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
        }

        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

        UpdateAuxiliaryParamsSPSA(taskBatch, ref _transformParams, _algoOptions.OuterLearningRate * 0.1, ComputeETPNLoss);

        return ComputeMean(losses);
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var initParams = ParamModel.GetParameters();
        var adaptedParams = AdaptParameters(task, initParams);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, adaptedParams);
    }

    /// <summary>
    /// The task's inner loop, shared by <see cref="MetaTrain"/>, <see cref="Adapt"/> and the transform's SPSA loss:
    /// <c>AdaptationSteps</c> gradient steps on the support loss. The first <c>TransductiveIterations</c> of them are
    /// transformed steps, whose transform reads the support-gradient embedding and the embedding of the model's
    /// predictions on the unlabeled query inputs, weighted by <c>QueryInfluenceWeight</c>. The steps after that window
    /// are ordinary inner steps, through <c>InnerOptimizer</c> when one is configured, otherwise plain SGD at
    /// <c>InnerLearningRate</c>. The query labels are never read.
    /// </summary>
    /// <remarks>
    /// This used to take the transductive embedding from the gradient of the labeled query loss, and only in
    /// MetaTrain, so the inner loop saw the labels the outer loss was scored on and MetaTrain adapted differently
    /// from Adapt (#3034). The meta-model's parameters are restored to <paramref name="initParams"/> on return, and
    /// also when an inner step throws, so no caller reads partially adapted weights as its initialization.
    /// </remarks>
    internal Vector<T> AdaptParameters(IMetaLearningTask<T, TInput, TOutput> task, Vector<T> initParams)
    {
        var adaptedParams = initParams.Clone();
        try
        {
            ParamModel.SetParameters(adaptedParams);
            var supportGrad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            var supportEmb = FitToTransform(CompressVector(supportGrad, _algoOptions.TransformDim));

            int transductiveSteps = Math.Min(_algoOptions.TransductiveIterations, _algoOptions.AdaptationSteps);
            bool useQuery = _algoOptions.QueryInfluenceWeight > 0;
            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                if (step >= transductiveSteps)
                {
                    var plainGrad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
                    adaptedParams = ApplyInnerGradients(adaptedParams, plainGrad, _algoOptions.InnerLearningRate,
                        step == transductiveSteps);
                    continue;
                }

                var combined = supportEmb;
                if (useQuery)
                {
                    // Unlabeled query signal: the model's own predictions on the query inputs at the current parameters.
                    var queryPredictions = ConvertToVector(MetaModel.Predict(task.QueryInput)) ?? new Vector<T>(0);
                    var queryEmb = FitToTransform(CompressVector(queryPredictions, _algoOptions.TransformDim));
                    combined = Engine.Add(supportEmb,
                        Engine.Multiply(queryEmb, NumOps.FromDouble(_algoOptions.QueryInfluenceWeight)));
                }

                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
                adaptedParams = TransformedStep(adaptedParams, grad, ComputeTransform(combined));
            }

            return adaptedParams;
        }
        finally
        {
            ParamModel.SetParameters(initParams);
        }
    }

    /// <summary>0.5 + sigmoid(W c), shifted to [0.5, 1.5] so it doesn't kill gradients.</summary>
    private Vector<T> ComputeTransform(Vector<T> combined)
    {
        int transformDim = _algoOptions.TransformDim;
        var weights = Tensor<T>.FromVector(_transformParams, new[] { _compressedDim, transformDim });
        var logits = Engine.TensorMatMul(weights, Tensor<T>.FromVector(FitToTransform(combined), new[] { transformDim, 1 })).ToVector();
        return Engine.Add(Engine.Sigmoid(logits), Engine.Fill(_compressedDim, NumOps.FromDouble(0.5)));
    }

    /// <summary>The first TransformDim entries of an embedding, zero-padded when it is shorter.</summary>
    private Vector<T> FitToTransform(Vector<T> embedding)
    {
        int transformDim = _algoOptions.TransformDim;
        if (embedding.Length == transformDim) return embedding;
        return embedding.Length > transformDim
            ? embedding.GetSubVector(0, transformDim)
            : Vector<T>.Concatenate(embedding, new Vector<T>(transformDim - embedding.Length));
    }

    /// <summary>theta_d - lr * transform[d mod compressedDim] * g_d.</summary>
    private Vector<T> TransformedStep(Vector<T> parameters, Vector<T> gradient, Vector<T> transform)
    {
        var scaled = Engine.Multiply(ParameterModulation.Cycle(Engine, transform, _paramDim), gradient.GetSubVector(0, _paramDim));
        return Engine.Subtract(parameters, Engine.Multiply(scaled, NumOps.FromDouble(_algoOptions.InnerLearningRate)));
    }

    private double ComputeETPNLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var losses = new List<T>(taskBatch.Tasks.Length);
        var initParams = ParamModel.GetParameters();
        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(AdaptParameters(task, initParams));
            losses.Add(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
        }
        ParamModel.SetParameters(initParams);

        // The SPSA callback contract is a double; the batch mean is reduced in T and converted once.
        return NumOps.ToDouble(ComputeMean(losses));
    }
}
