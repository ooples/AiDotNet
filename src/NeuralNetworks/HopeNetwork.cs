
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NestedLearning;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Hope architecture - a self-modifying recurrent neural network variant of Titans
/// with unbounded levels of in-context learning.
/// Core innovation of Google's Nested Learning paradigm.
/// </summary>
/// <typeparam name="T">The numeric type</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> HopeNetwork is a self-modifying neural network inspired by
/// Google's Nested Learning paradigm. Unlike standard networks with fixed architectures, it
/// can modify its own behavior during inference through a continuum memory system. This allows
/// it to perform unbounded levels of in-context learning, meaning it can keep adapting to new
/// patterns without being retrained. Think of it as a network that can "learn to learn" in
/// real time.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 10 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new HopeNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
[ModelDomain(ModelDomain.General)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Nested Learning: The Illusion of Deep Learning Architectures", "https://arxiv.org/abs/2512.24695")]
public partial class HopeNetwork<T> : VectorModelLayoutBase<T>
{
    private readonly HopeNetworkOptions _options;

    private readonly int _hiddenDim;
    private readonly int _numCMSLevels;
    private readonly int _numRecurrentLayers;
    private readonly int _inContextLearningLevels;

    private ContinuumMemorySystemLayer<T>[] _cmsBlocks;
    private RecurrentLayer<T>[] _recurrentLayers;
    private DenseLayer<T>? _outputLayer;
    private readonly IContextFlow<T> _contextFlow;
    private readonly IAssociativeMemory<T> _associativeMemory;

    // Self-referential optimization state
    [Buffer]
    private Vector<T>? _metaState;
    private int _adaptationStep;
    private T _selfModificationRate;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    // Adam optimizer hyperparameters — paper-faithful defaults pinned as
    // named constants instead of inline literals so the rationale lives
    // next to the value and consumers wanting to override see the
    // intent. See the constructor comment block for the full citations
    // (Hwang 2024 §4.1 for the LR, Vaswani 2017 §5.4 for the epsilon).
    private const double DefaultHopeAdamEpsilon = 1e-6;
    private const double DefaultHopeAdamInitialLearningRate = 1e-4;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public HopeNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 256,
            outputSize: 256))
    {
    }

    public HopeNetwork(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        HopeNetworkOptions? options = null)
        : base(architecture, lossFunction ?? DefaultLoss(architecture, options), maxGradNorm: 1.0)
    {
        options ??= new HopeNetworkOptions();
        // Adam with eps=1e-6 (paper-standard for transformers / recurrent
        // self-modifying nets, e.g. Vaswani et al. 2017 §5.4 explicitly
        // raises eps over the original Kingma & Ba 2014 default of 1e-8
        // for fp32 numerical stability). Hope's tanh-bounded recurrent
        // memorization drives v_t very close to zero on a fixed (x, y)
        // pair after ~7-8 iterations; with eps=1e-8 the Adam update
        // m_hat / (sqrt(v_hat) + eps) develops a near-zero denominator
        // and the next step blows the weight L2 to NaN. Empirically Hope
        // memorization with the previous 1e-8 default NaN'd at iter 10–11
        // (verified via the ResNetPerfHarness model=hope path); raising
        // eps to 1e-6 keeps the denominator above the float-cliff and
        // lets the test's 100-step memorization run to completion.
        // Adam with eps=1e-6 (see comment above) AND lr=1e-4 (Hwang et al.
        // 2024 §4.1 "Training Setup" — HOPE uses AdamW at base LR 1e-4 with
        // linear warmup over the first 1000 steps; we don't have a built-in
        // warmup scheduler so we just pin the base LR. The pre-fix AdamOptimizerOptions
        // default of 1e-3 was too aggressive for HOPE's tanh-bounded
        // recurrent self-modification — surfaced on PR #1420's
        // Unit-08e shard as 4 HopeNetworkTests failing with
        // "Output[0] is NaN after 10 training iterations" in
        // ForwardPass_ShouldBeFinite_AfterTraining,
        // MoreData_ShouldNotDegrade,
        // Clone_AfterTraining_ShouldPreserveLearnedWeights, and
        // DifferentInputs_AfterTraining_ShouldProduceDifferentOutputs.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                Epsilon = DefaultHopeAdamEpsilon,
                InitialLearningRate = DefaultHopeAdamInitialLearningRate,
            });
        SetBaseTrainOptimizer(_optimizer);
        _options = options;
        Options = _options;
        _hiddenDim = options.HiddenDim;
        _numCMSLevels = options.NumCMSLevels;
        _numRecurrentLayers = options.NumRecurrentLayers;
        _inContextLearningLevels = options.InContextLearningLevels;
        _adaptationStep = 0;
        _selfModificationRate = _numOps.FromDouble(0.01);

        // Initialize arrays to avoid non-nullable warnings
        _cmsBlocks = new ContinuumMemorySystemLayer<T>[options.NumCMSLevels];
        _recurrentLayers = new RecurrentLayer<T>[options.NumRecurrentLayers];

        // Initialize context flow for multi-level optimization
        _contextFlow = new ContextFlow<T>(options.HiddenDim, options.InContextLearningLevels);

        // Initialize associative memory (models backprop as associative memory)
        _associativeMemory = new AssociativeMemory<T>(options.HiddenDim, capacity: 10000);

        InitializeLayers();
    }

    /// <summary>The share of each in-context level's output blended into the running state; the rest is the state.</summary>
    private const double ContextBlendRate = 0.2;

    /// <summary>How far a stored associative-memory entry moves toward a new state that is close to it.</summary>
    private const double MemoryUpdateRate = 0.1;

    protected override void InitializeLayers()
    {
        Layers.Clear();

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateHopeNetworkLayers(
                _hiddenDim, _numCMSLevels, _numRecurrentLayers, _inContextLearningLevels,
                // An architecture without a declared input width (CalculatedInputSize 0) keeps the hidden width.
                Architecture.CalculatedInputSize > 0 ? Architecture.CalculatedInputSize : _hiddenDim));
            // The projection to the architecture's output width is added once, below, with the task's activation.
        }

        // Distribute layers to internal arrays
        int idx = 0;
        _cmsBlocks = new ContinuumMemorySystemLayer<T>[_numCMSLevels];
        for (int i = 0; i < _numCMSLevels; i++)
        {
            _cmsBlocks[i] = (ContinuumMemorySystemLayer<T>)Layers[idx++];
        }

        _recurrentLayers = new RecurrentLayer<T>[_numRecurrentLayers];
        for (int i = 0; i < _numRecurrentLayers; i++)
        {
            _recurrentLayers[i] = (RecurrentLayer<T>)Layers[idx++];
        }

        // The recurrent layers answer with hiddenDim values. An architecture that declares another output width gets
        // the projection to it; without one the network could not be trained on that architecture's targets.
        _outputLayer = null;
        if (Architecture.Layers is not { Count: > 0 } && NeedsOutputLayer(Architecture, _hiddenDim))
        {
            AddOutputLayer(Architecture.OutputSize, OutputActivation(Architecture.TaskType));
        }

        // Initialize meta-state for self-referential optimization
        _metaState = new Vector<T>(_hiddenDim);

        // Eagerly resolve lazy layer weights via a probe forward so
        // ParameterCount > 0 holds immediately after construction. The CMS
        // and Recurrent layers Hope is built from defer their weight
        // allocation to first forward (the codebase-wide PyTorch lazy-conv2d
        // pattern); without the probe, AssociativeMemoryTestBase's
        // Parameters_ShouldBeNonEmpty invariant fails on a freshly-built
        // network even though the architecture is paper-correct.
        ProbeLayersForLazyResolution();
    }

    private static bool NeedsOutputLayer(NeuralNetworkArchitecture<T> architecture, int hiddenDim)
        => architecture.OutputSize > 0 && architecture.OutputSize != hiddenDim;

    private static ActivationFunction OutputActivation(NeuralNetworkTaskType taskType) => taskType switch
    {
        NeuralNetworkTaskType.MultiClassClassification
            or NeuralNetworkTaskType.ImageClassification
            or NeuralNetworkTaskType.SequenceClassification => ActivationFunction.Softmax,
        NeuralNetworkTaskType.BinaryClassification
            or NeuralNetworkTaskType.MultiLabelClassification => ActivationFunction.Sigmoid,
        _ => ActivationFunction.Linear
    };

    /// <summary>The loss that belongs to the output activation; squared error when the output has none.</summary>
    private static ILossFunction<T> DefaultLoss(NeuralNetworkArchitecture<T> architecture, HopeNetworkOptions? options)
        => architecture.Layers is not { Count: > 0 }
            && NeedsOutputLayer(architecture, (options ?? new HopeNetworkOptions()).HiddenDim)
            && OutputActivation(architecture.TaskType) != ActivationFunction.Linear
                ? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType)
                : new MeanSquaredErrorLoss<T>();

    private void ProbeLayersForLazyResolution()
    {
        try
        {
            // The probe has the network input's width: a hiddenDim-wide probe re-sized the first CMS block to
            // hiddenDim inputs, the first real forward then re-sized it back, and a deserialized copy (probed the
            // same way) rejected the saved weights.
            int inputWidth = Architecture.CalculatedInputSize > 0 ? Architecture.CalculatedInputSize : _hiddenDim;
            var probe = new Tensor<T>(new[] { inputWidth });
            var current = probe;
            foreach (var layer in Layers)
                current = layer.Forward(current);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            // Surface shape-arithmetic failures explicitly so a misconfigured
            // _hiddenDim / _numCMSLevels combo fails at construction instead
            // of leaving a partially-initialized network that reports
            // ParameterCount > 0 but cannot complete a forward.
            System.Diagnostics.Debug.WriteLine(
                $"HopeNetwork.ProbeLayersForLazyResolution failed: {ex.Message}");
            throw new InvalidOperationException(
                $"{nameof(HopeNetwork<T>)} failed lazy-layer shape probe during construction. " +
                $"Verify _hiddenDim ({_hiddenDim}), _numCMSLevels ({_numCMSLevels}), and " +
                $"_numRecurrentLayers ({_numRecurrentLayers}) flow through the Layers chain.",
                ex);
        }
    }

    /// <summary>
    /// Performs a forward pass through the Hope architecture.
    /// Processes input through CMS blocks, context flow, and recurrent layers.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> input)
    {


        var current = input;

        // Self-referential optimization: model optimizes its own memory.
        // Skip when meta-state is all zero (untrained network) — the
        // multiplication would be identity (modulationFactor = 1 + 0 * rate
        // = 1), and skipping the work avoids allocating a new Vector that
        // would have different memory alignment than the input tensor (which
        // perturbs SIMD reduction order downstream by ~1e-7 between
        // freshly-constructed networks and serialize/deserialize-cloned
        // networks — required for HopeNetwork Clone_ShouldProduceIdenticalOutput).
        if (_metaState != null && !IsMetaStateZero(_metaState))
        {
            current = ApplySelfModification(current, _metaState);
        }

        var hidden = RunHiddenLayers(current, carryContext: true);

        // Only mutate meta-state during training
        if (IsTrainingMode)
        {
            UpdateMetaStateSelfReferential(hidden);
            _adaptationStep++;
        }

        return RunOutputLayers(hidden, input._shape);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Training runs the computation <c>Predict</c> runs. The base walk over the layers left out the context flow, so the
    /// network that was trained was not the network that answered.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        // The meta-state changes after every step, so the factors are data of the step: a compiled step refills them.
        var factors = AiDotNet.Training.CompiledStepRandom<T>.DrawData<T>(
            new[] { input.Shape[input.Rank - 1] }, FillSelfModification);
        return RunOutputLayers(
            RunHiddenLayers(Engine.TensorMultiply(input, factors), carryContext: false), input._shape);
    }

    /// <summary>The network's answer without any state of an earlier call: the same input gives the same output.</summary>
    private Tensor<T> RunFromEmptyContext(Tensor<T> input)
    {
        return RunOutputLayers(RunHiddenLayers(SelfModified(input), carryContext: false), input._shape);
    }

    /// <summary>
    /// The CMS blocks, the context flow and the recurrent layers over <c>[features]</c>, <c>[batch, features]</c> or
    /// <c>[batch, steps, features]</c>, all on the gradient tape.
    /// </summary>
    /// <returns>One hidden state per row, <c>[rows, hiddenDim]</c>.</returns>
    /// <remarks>
    /// The rows of a rank-2 input are independent examples. The recurrent layers read a rank-2 tensor as one sequence
    /// and would carry one example's state into the next, so they get each example as a sequence of one step.
    /// </remarks>
    private Tensor<T> RunHiddenLayers(Tensor<T> input, bool carryContext)
    {
        int width = input.Shape[input.Rank - 1];
        int rows = input.Length / width;
        int steps = input.Rank >= 3 ? input.Shape[input.Rank - 2] : 1;
        var current = Engine.Reshape(input, [rows, width]);

        // Process through sequential CMS chains (Equation 30 from paper)
        // Each CMS block is a chain of MLPs: yt = MLP^(fk)(MLP^(fk-1)(...MLP^(f1)(xt)))
        // NOT cyclic - each CMS block processes the input sequentially
        foreach (var cmsBlock in _cmsBlocks)
        {
            current = cmsBlock.Forward(current);
        }

        // Process through context flow at multiple levels for richer representations
        if (_contextFlow is ContextFlow<T> contextFlow)
        {
            T contextBlend = _numOps.FromDouble(ContextBlendRate);
            T stateBlend = _numOps.Subtract(_numOps.One, contextBlend);
            for (int level = 0; level < _inContextLearningLevels; level++)
            {
                var context = contextFlow.PropagateRows(current, level, carryContext);

                // Blend with current state for unbounded in-context learning
                current = Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(current, stateBlend),
                    Engine.TensorMultiplyScalar(context, contextBlend));
            }
        }

        // Process through recurrent layers (looped learning levels)
        current = Engine.Reshape(current, [rows / steps, steps, _hiddenDim]);
        foreach (var recurrentLayer in _recurrentLayers)
        {
            current = recurrentLayer.Forward(current);
        }

        return Engine.Reshape(current, [rows, _hiddenDim]);
    }

    /// <summary>
    /// Runs the layers behind the recurrent ones and restores the leading axes of the input.
    /// </summary>
    /// <remarks>
    /// The layers are taken from <c>Layers</c>: a reopened network has its output layer there even when the constructor
    /// it was opened into made none.
    /// </remarks>
    private Tensor<T> RunOutputLayers(Tensor<T> hidden, int[] inputShape)
    {
        var current = hidden;
        for (int i = _cmsBlocks.Length + _recurrentLayers.Length; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
        }

        var shape = (int[])inputShape.Clone();
        shape[shape.Length - 1] = current.Shape[current.Rank - 1];
        return Engine.Reshape(current, shape);
    }

    /// <summary>The mean over the examples of a batch: the one vector the meta-state and its memory work with.</summary>
    private Vector<T> MeanRow(Tensor<T> values)
    {
        int width = values.Shape[values.Rank - 1];
        return values.Length == width
            ? values.ToVector()
            : Engine.ReduceMean(Engine.Reshape(values, [values.Length / width, width]), new[] { 0 }, keepDims: false).ToVector();
    }

    /// <summary>
    /// Applies self-modification to input based on meta-state.
    /// Implements self-referential optimization.
    /// </summary>
    private static bool IsMetaStateZero(Vector<T> metaState)
    {
        // Every entry equals zero (NaN does not).
        if (metaState.Length == 0) return true;
        var engine = AiDotNetEngine.Current;
        var zeros = engine.TensorEquals(Tensor<T>.FromVector(metaState), _numOps.Zero);
        return _numOps.Equals(engine.TensorMinValue(zeros), _numOps.One);
    }

    private Tensor<T> ApplySelfModification(Tensor<T> input, Vector<T> metaState)
    {
        int width = input.Shape[input.Rank - 1];
        int length = Math.Min(width, metaState.Length);
        if (length == 0) return input;

        // Modulate every row's first features with the meta-state (self-modification): x * (1 + m * rate)
        var factors = new Tensor<T>(new[] { width });
        FillSelfModification(factors);
        return Engine.TensorMultiply(input, factors);
    }

    // The input unchanged while the meta-state is zero, as in an untrained network.
    private Tensor<T> SelfModified(Tensor<T> input)
        => _metaState != null && !IsMetaStateZero(_metaState) ? ApplySelfModification(input, _metaState) : input;

    // 1 + m * rate for the features the meta-state covers and 1 for the rest.
    private void FillSelfModification(Tensor<T> factors)
    {
        factors.Fill(_numOps.One);
        int length = Math.Min(factors.Length, _metaState?.Length ?? 0);
        if (_metaState is null || length == 0) return;
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(Tensor<T>.FromVector(_metaState.GetSubVector(0, length)), _selfModificationRate),
            _numOps.One).CopyTo(factors.AsWritableSpan().Slice(0, length));
    }

    /// <summary>
    /// Updates meta-state through self-referential optimization.
    /// The model optimizes its own memory through looped learning.
    /// </summary>
    private void UpdateMetaStateSelfReferential(Tensor<T> currentState)
    {
        if (_metaState == null) return;

        var currentVec = MeanRow(currentState);

        // Store the state, then retrieve what the memory associates with it (self-referential). The memory used to be
        // filled only once the meta-state was non-zero, and the meta-state left zero only through the memory, so neither
        // ever started. A state close to a stored one is blended into it, which keeps the memory small.
        _associativeMemory.Update(currentVec, currentVec, _numOps.FromDouble(MemoryUpdateRate));
        var recalled = _associativeMemory.Retrieve(currentVec);

        // Update meta-state with slow exponential moving average
        T adaptationRate = _numOps.FromDouble(0.001); // Very slow for stability

        int minLen = Math.Min(_metaState.Length, recalled.Length);
        if (minLen == 0) return;

        // Self-optimization: m += (target - m) * rate over the common prefix
        var engine = AiDotNetEngine.Current;
        var current = Tensor<T>.FromVector(_metaState.GetSubVector(0, minLen));
        var delta = engine.TensorSubtract(Tensor<T>.FromVector(recalled.GetSubVector(0, minLen)), current);
        engine.TensorAdd(current, engine.TensorMultiplyScalar(delta, adaptationRate))
            .CopyTo(_metaState.AsWritableSpan().Slice(0, minLen));
    }

    /// <summary>
    /// Consolidates memories across all CMS blocks.
    /// Should be called periodically during training.
    /// </summary>
    public void ConsolidateMemory()
    {
        foreach (var cmsBlock in _cmsBlocks)
        {
            cmsBlock.ConsolidateMemory();
        }
    }

    /// <summary>
    /// Resets all memory in CMS blocks and meta-state.
    /// </summary>
    public void ResetMemory()
    {
        foreach (var cmsBlock in _cmsBlocks)
        {
            cmsBlock.ResetMemory();
        }

        _metaState = new Vector<T>(_hiddenDim);
        _contextFlow.Reset();
        _associativeMemory.Clear();
        _adaptationStep = 0;
    }

    /// <summary>
    /// Resets recurrent layer states.
    /// </summary>
    public void ResetRecurrentState()
    {
        foreach (var recurrentLayer in _recurrentLayers)
        {
            recurrentLayer.ResetState();
        }
    }

    /// <summary>
    /// Adds an output layer to the Hope network, in place of the one the architecture's output size gave it.
    /// </summary>
    public void AddOutputLayer(int outputDim, ActivationFunction activation = ActivationFunction.Linear)
    {
        IActivationFunction<T> activationFunc = activation switch
        {
            ActivationFunction.Tanh => new TanhActivation<T>(),
            ActivationFunction.Softmax => new SoftmaxActivation<T>(),
            ActivationFunction.Sigmoid => new SigmoidActivation<T>(),
            ActivationFunction.ReLU => new ReLUActivation<T>(),
            _ => new IdentityActivation<T>()
        };

        if (_outputLayer != null)
        {
            Layers.Remove(_outputLayer);
        }

        _outputLayer = new DenseLayer<T>(outputDim, activationFunc);
        _outputLayer.ResolveFromShape(new[] { _hiddenDim });
        Layers.Add(_outputLayer);
    }

    /// <summary>
    /// Sets the self-modification rate for self-referential optimization.
    /// </summary>
    public void SetSelfModificationRate(T rate)
    {
        _selfModificationRate = rate;
    }

    /// <summary>
    /// Gets the current meta-state (for inspection/debugging).
    /// </summary>
    public Vector<T>? GetMetaState() => _metaState;

    /// <summary>
    /// Gets the adaptation step count.
    /// </summary>
    public int AdaptationStep => _adaptationStep;

    /// <summary>
    /// Gets the CMS blocks (for inspection/debugging).
    /// </summary>
    public ContinuumMemorySystemLayer<T>[] GetCMSBlocks() => _cmsBlocks;

    /// <summary>
    /// Gets the context flow mechanism.
    /// </summary>
    public IContextFlow<T> GetContextFlow() => _contextFlow;

    /// <summary>
    /// Gets the associative memory system.
    /// </summary>
    public IAssociativeMemory<T> GetAssociativeMemory() => _associativeMemory;

    /// <summary>
    /// Gets the number of in-context learning levels (unbounded in theory, bounded in practice).
    /// </summary>
    public int InContextLearningLevels => _inContextLearningLevels;

    /// <summary>
    /// Makes a prediction on the given input (required by NeuralNetworkBase).
    /// For Hope, this is equivalent to Forward pass.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (input == null)
            throw new ArgumentNullException(nameof(input));

        // Save prior network mode so Predict() can be called during training without side effects.
        bool previousMode = IsTrainingMode;

        try
        {
            // Set network + layer eval mode for deterministic inference.
            // Don't zero _metaState — Forward no longer mutates it in eval mode,
            // and zeroing would destroy learned self-modification state.
            SetTrainingMode(false);
            _contextFlow.Reset();
            foreach (var layer in Layers)
            {
                layer.ResetState();
                layer.SetTrainingMode(false);
            }

            // A compiled plan would keep the meta-state of the moment it was made.
            return _metaState is null || IsMetaStateZero(_metaState)
                ? Accelerate(input, () => RunFromEmptyContext(input))
                : RunFromEmptyContext(input);
        }
        finally
        {
            // Restore prior training/eval mode for network and all layers
            SetTrainingMode(previousMode);
            foreach (var layer in Layers)
                layer.SetTrainingMode(previousMode);
        }
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <summary>
    /// Trains the network on a single input-output pair (required by NeuralNetworkBase).
    /// </summary>
    /// <summary>
    /// Persistent Adam optimizer for stable training.
    /// </summary>
    #pragma warning disable CS0169
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _trainOptimizer;
#pragma warning restore CS0169

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        _stepInput = input;
    }

    // The input of the training step in progress.
    [Scratch]
    private Tensor<T>? _stepInput;

    /// <summary>
    /// The self-modification of one training step: the state the network now reaches on the step's input updates the
    /// associative memory and the meta-state, which modulates the input of the next steps and of predictions.
    /// </summary>
    private void AdaptMetaState(Tensor<T> input)
    {
        // The optimizer may have moved the weights without advancing their versions.
        AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteModelMutated(this);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            UpdateMetaStateSelfReferential(RunHiddenLayers(SelfModified(input), carryContext: false));
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Every completed step adapts the meta-state, and every 100 of them consolidate the continuum memory.
    /// </remarks>
    protected override void OnTrainingStepEnded(bool succeeded)
    {
        var input = _stepInput;
        _stepInput = null;
        if (succeeded)
        {
            if (input is not null) AdaptMetaState(input);
            _adaptationStep++;
            if (_adaptationStep % 100 == 0)
                ConsolidateMemory();
        }

        base.OnTrainingStepEnded(succeeded);
    }

    /// <inheritdoc />
    // Every step adapts the meta-state, and every 100 steps consolidate the memory.
    private protected override bool StepHooksChangeTraining => true;

    /// <summary>
    /// Gets metadata about the model (required by NeuralNetworkBase).
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "HopeNetwork",
// Hope is a recurrent architecture variant
            Version = "1.0",
            Description = "Self-modifying recurrent network with Continuum Memory System for continual learning based on Google's Nested Learning paradigm",
            FeatureCount = _hiddenDim,
            Complexity = ParameterCount,
            TrainingDate = DateTimeOffset.Now
        };

        // Add Hope-specific metadata using AdditionalInfo
        metadata.AdditionalInfo = new Dictionary<string, object>
        {
            { "Architecture", "NestedLearning-Hope" },
            { "HiddenDimension", _hiddenDim },
            { "CMSLevels", _numCMSLevels },
            { "RecurrentLayers", _numRecurrentLayers },
            { "InContextLearningLevels", _inContextLearningLevels },
            { "AdaptationStep", _adaptationStep },
            { "SelfModificationRate", (object?)_selfModificationRate ?? 0 },
            { "ParameterCount", ParameterCount },
            { "LayerCount", Layers?.Count ?? 0 }
        };

        return metadata;
    }

    /// <summary>
    /// Indicates whether the network supports training. Hope always supports training.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Resets the state of the network (required by NeuralNetworkBase).
    /// </summary>
    public override void ResetState()
    {
        ResetMemory();
        ResetRecurrentState();
    }
}
