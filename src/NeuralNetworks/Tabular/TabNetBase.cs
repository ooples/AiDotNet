using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Interfaces;
using System.Linq;
using AiDotNet.Engines;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Base implementation of the TabNet architecture for attentive interpretable tabular learning.
/// </summary>
/// <remarks>
/// <para>
/// TabNet is a deep learning architecture specifically designed for tabular data. It uses
/// sequential attention to choose which features to reason from at each decision step,
/// enabling both high performance and interpretability.
/// </para>
/// <para>
/// <b>For Beginners:</b> TabNet is a neural network designed specifically for tables of data
/// (like spreadsheets or databases). Unlike traditional neural networks that process all
/// features at once, TabNet makes decisions in steps:
///
/// 1. **Step 1**: "Which features should I look at first?"
///    - Selects a subset of features using sparse attention
///    - Processes those features through the Feature Transformer
///
/// 2. **Step 2**: "Based on what I learned, which features next?"
///    - Uses information from Step 1 to select new features
///    - Features used before are less likely to be selected again
///
/// 3. **Steps 3, 4, ...**: Continue refining the decision
///
/// At each step, TabNet accumulates knowledge that gets combined into the final output.
///
/// This approach provides several benefits:
/// - **Interpretability**: You can see which features were selected at each step
/// - **Feature Selection**: Automatically ignores irrelevant features
/// - **Efficiency**: Doesn't need to process all features for every prediction
/// - **Performance**: Often matches or beats gradient boosting on tabular data
/// </para>
/// <para>
/// Reference: "TabNet: Attentive Interpretable Tabular Learning" (Arik &amp; Pfister, AAAI 2021)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class TabNetBase<T>
{
    /// <summary>
    /// Numeric operations provider for generic type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Hardware-accelerated engine for tensor operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Configuration options for TabNet.
    /// </summary>
    protected readonly TabNetOptions<T> Options;

    /// <summary>
    /// Number of input features.
    /// </summary>
    protected readonly int InputDim;

    /// <summary>
    /// Number of output values.
    /// </summary>
    protected readonly int OutputDim;

    // Initial embedding layer (for batch normalization of raw input)
    private readonly GhostBatchNormalization<T> _initialBN;

    // Shared layers across all decision steps
    private readonly List<FullyConnectedLayer<T>> _sharedFCLayers;

    // Feature Transformers for each decision step
    private readonly List<FeatureTransformerLayer<T>> _featureTransformers;

    // Attentive Transformers for each decision step
    private readonly List<AttentiveTransformerLayer<T>> _attentiveTransformers;

    // Final output layer
    private readonly FullyConnectedLayer<T> _outputLayer;

    // Cached attention masks for interpretability
    private readonly List<Tensor<T>> _stepAttentionMasks = [];
    private readonly List<Tensor<T>> _stepOutputs = [];

    // Training state
    private bool _isTraining = true;

    /// <summary>
    /// Initializes a new instance of the TabNetBase class.
    /// </summary>
    /// <param name="inputDim">Number of input features.</param>
    /// <param name="outputDim">Number of output values.</param>
    /// <param name="options">TabNet configuration options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When creating a TabNet model:
    /// - inputDim: The number of features in your data (columns in your table)
    /// - outputDim: What you want to predict (1 for regression, N for N-class classification)
    /// - options: Configuration settings like number of decision steps, hidden dimensions, etc.
    ///
    /// Example for house price prediction:
    /// - inputDim = 10 (bedrooms, bathrooms, sqft, year built, etc.)
    /// - outputDim = 1 (the price)
    ///
    /// Example for customer churn classification:
    /// - inputDim = 20 (usage patterns, demographics, etc.)
    /// - outputDim = 2 (churn / no churn)
    /// </para>
    /// </remarks>
    protected TabNetBase(int inputDim, int outputDim, TabNetOptions<T>? options = null)
    {
        NumOps = MathHelper.GetNumericOperations<T>();
        Options = options ?? new TabNetOptions<T>();
        // Arm the per-layer initialization seed scope before any layer is built: this model is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights. A null seed falls back to the ambient seed, else leaves
        // initialization unseeded.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Options.Seed);
        InputDim = inputDim;
        OutputDim = outputDim;

        // Initialize batch normalization for raw input
        _initialBN = new GhostBatchNormalization<T>(
            inputDim,
            Options.VirtualBatchSize,
            Options.BatchNormalizationMomentum,
            Options.Epsilon);

        // Initialize shared layers
        _sharedFCLayers = [];
        InitializeSharedLayers();

        // Initialize decision step components
        _featureTransformers = [];
        _attentiveTransformers = [];
        InitializeDecisionSteps();

        // Initialize output layer
        _outputLayer = new FullyConnectedLayer<T>(
            outputDim,
            (IActivationFunction<T>?)null);
    }

    /// <summary>
    /// Initializes the shared layers used across all decision steps.
    /// </summary>
    private void InitializeSharedLayers()
    {
        // The width of the transformers that use them, n_a + n_d; GLU doubles it, then halves it.
        int hiddenDim = (Options.FeatureDimension + Options.OutputDimension) * 2;

        for (int i = 0; i < Options.NumSharedLayers; i++)
        {
            var fc = new FullyConnectedLayer<T>(hiddenDim, (IActivationFunction<T>?)null);
            _sharedFCLayers.Add(fc);
        }
    }

    /// <summary>
    /// Initializes the Feature and Attentive Transformers for each decision step.
    /// </summary>
    private void InitializeDecisionSteps()
    {
        for (int step = 0; step < Options.NumDecisionSteps; step++)
        {
            // Feature Transformer: processes masked features
            // Uses shared layers for efficiency
            var featureTransformer = new FeatureTransformerLayer<T>(
                InputDim,
                Options.FeatureDimension + Options.OutputDimension, // Split between attention and output
                _sharedFCLayers.Count > 0 ? _sharedFCLayers : null,
                null, // the steps share the weights; each normalizes its own input
                Options.NumSharedLayers,
                Options.NumStepSpecificLayers,
                Options.VirtualBatchSize,
                Options.BatchNormalizationMomentum,
                Options.Epsilon);
            _featureTransformers.Add(featureTransformer);

            // Attentive Transformer: generates attention mask for next step
            // (not needed for the last step)
            if (step < Options.NumDecisionSteps - 1)
            {
                var attentiveTransformer = new AttentiveTransformerLayer<T>(
                    Options.FeatureDimension,
                    InputDim,
                    Options.RelaxationFactor,
                    Options.VirtualBatchSize,
                    Options.BatchNormalizationMomentum,
                    Options.Epsilon);
                _attentiveTransformers.Add(attentiveTransformer);
            }
        }
    }

    /// <summary>
    /// Performs the forward pass through the TabNet encoder.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, input_dim].</param>
    /// <returns>Output tensor before final activation.</returns>
    /// <remarks>
    /// <para>
    /// The forward pass processes data through multiple decision steps:
    /// 1. Apply initial batch normalization to the raw input
    /// 2. Initialize prior scales to ones (all features equally available)
    /// 3. For each decision step:
    ///    a. Compute attention mask using Attentive Transformer
    ///    b. Apply mask to get selected features
    ///    c. Process through Feature Transformer
    ///    d. Split output into "attention" part and "decision" part
    ///    e. Accumulate decision outputs using ReLU
    ///    f. Update prior scales to discourage feature reuse
    /// 4. Pass aggregated output through final layer
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Here's what happens step by step:
    ///
    /// **Initial Setup:**
    /// - Normalize the input data (helps training stability)
    /// - Set up "prior scales" = all 1s (all features equally available at first)
    ///
    /// **For each decision step:**
    /// 1. **Attention**: Decide which features to focus on
    ///    - Use information from previous step to select features
    ///    - Features used before are penalized (prior scales are lower)
    ///
    /// 2. **Masking**: Apply the attention to the input
    ///    - multiply input features by their attention weights
    ///    - Features with 0 attention are completely ignored
    ///
    /// 3. **Transform**: Process the selected features
    ///    - Extract useful information from the selected features
    ///    - Part of the output helps with next step's attention
    ///    - Part of the output contributes to the final answer
    ///
    /// 4. **Update**: Prepare for the next step
    ///    - Reduce prior scales for features that were heavily used
    ///    - This encourages looking at new features in the next step
    ///
    /// **Final Output:**
    /// - Combine the decision outputs from all steps
    /// - Apply the final layer to get predictions
    /// </para>
    /// </remarks>
    public virtual Tensor<T> Forward(Tensor<T> input)
    {
        if (input.Rank != 2)
        {
            throw new ArgumentException($"Expected 2D input [batch_size, features], got {input.Rank}D", nameof(input));
        }

        int batchSize = input.Shape[0];
        int features = input.Shape[1];

        if (features != InputDim)
        {
            throw new ArgumentException($"Expected {InputDim} features, got {features}", nameof(input));
        }

        _stepAttentionMasks.Clear();
        _stepOutputs.Clear();

        // Step 1: Initial batch normalization
        var normalizedInput = _initialBN.Forward(input);

        // Step 2: Initialize prior scales to ones
        var priorScales = CreateOnes(batchSize, InputDim);

        // Aggregated decision output (accumulated across steps)
        var aggregatedOutput = CreateZeros(batchSize, Options.OutputDimension);

        // Processed features from previous step (for first step, use zeros)
        var processedFeatures = CreateZeros(batchSize, Options.FeatureDimension);

        // First-step attention weight: every feature gets 1 / InputDim
        var uniformAttention = NumOps.Divide(NumOps.One, NumOps.FromDouble(InputDim));

        // Step 3: Process each decision step
        for (int step = 0; step < Options.NumDecisionSteps; step++)
        {
            Tensor<T> attentionMask;

            if (step == 0)
            {
                // First step: uniform attention (use all features equally)
                attentionMask = Tensor<T>.CreateDefault([batchSize, InputDim], uniformAttention);
            }
            else
            {
                // Subsequent steps: compute attention using Attentive Transformer
                attentionMask = _attentiveTransformers[step - 1].Forward(processedFeatures, priorScales);
            }

            _stepAttentionMasks.Add(attentionMask);

            // Apply attention mask to get selected features
            var maskedInput = ApplyMask(normalizedInput, attentionMask);

            // Process through Feature Transformer
            var transformerOutput = _featureTransformers[step].Forward(maskedInput);

            // Split output: first part for attention, second part for decision
            var (attentionPart, decisionPart) = SplitTensor(
                transformerOutput,
                Options.FeatureDimension,
                Options.OutputDimension);

            processedFeatures = attentionPart;

            // Accumulate decision output with ReLU
            var reluDecision = ApplyReLU(decisionPart);
            aggregatedOutput = AddTensors(aggregatedOutput, reluDecision);

            _stepOutputs.Add(decisionPart);

            // Update prior scales (except for last step)
            if (step < Options.NumDecisionSteps - 1)
            {
                priorScales = _attentiveTransformers[step].UpdatePriorScales(priorScales, attentionMask);
            }
        }

        // Step 4: Final output layer
        var output = _outputLayer.Forward(aggregatedOutput);

        return output;
    }

    /// <summary>
    /// Computes the sparsity regularization loss.
    /// </summary>
    /// <returns>The total sparsity loss across all decision steps.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The sparsity loss encourages TabNet to be selective about features.
    ///
    /// Without this loss, the model might spread attention across many features.
    /// With this loss, it learns to focus on fewer, more important features.
    ///
    /// This improves:
    /// - Interpretability (clearer which features matter)
    /// - Generalization (less overfitting to noisy features)
    /// - Efficiency (fewer features actively processed)
    /// </para>
    /// </remarks>
    public T ComputeSparsityLoss()
    {
        var stepLosses = new Vector<T>(_attentiveTransformers.Count);
        var stepLossValues = stepLosses.AsWritableSpan();
        for (int step = 0; step < _attentiveTransformers.Count; step++)
        {
            var mask = _stepAttentionMasks[step + 1]; // Skip first uniform mask
            stepLossValues[step] = _attentiveTransformers[step].ComputeSparsityLoss(mask);
        }

        // L_sparse = sum over steps of the batch-mean mask entropy, divided by the number of steps
        // (Arik and Pfister 2021, eq. 3), scaled by lambda_sparse
        int steps = _attentiveTransformers.Count;
        if (steps == 0)
        {
            return NumOps.Zero;
        }

        var totalLoss = NumOps.Divide(Engine.Sum(stepLosses), NumOps.FromDouble(steps));
        return NumOps.Multiply(totalLoss, NumOps.FromDouble(Options.SparsityCoefficient));
    }

    /// <summary>
    /// The sparsity regularizer of the last forward pass as a tape objective:
    /// <c>lambda_sparse * sum_steps sum_b sum_j -M log(M + eps) / (steps * B)</c> (Arik and Pfister 2021, eq. 3).
    /// </summary>
    protected Tensor<T> SparsityObjective()
    {
        int steps = _attentiveTransformers.Count;
        if (steps == 0 || _stepAttentionMasks.Count < steps + 1)
        {
            return new Tensor<T>(new[] { 1 });
        }

        var epsilon = NumOps.FromDouble(1e-15);
        int batchSize = _stepAttentionMasks[1].Shape[0];
        var scale = NumOps.FromDouble(-Options.SparsityCoefficient / (steps * (double)batchSize));

        // Masks after the uniform first one, stacked so the entropy is one reduction. Sparsemax masks hold exact
        // zeros, whose term is 0: their log argument is taken as 1, because in Half epsilon rounds to 0 and
        // 0 * log(0) (and its gradient) would be NaN.
        var masks = Engine.TensorConcatenate(_stepAttentionMasks.GetRange(1, steps).ToArray(), 0);
        var logArgument = Engine.TensorWhere(
            Engine.TensorGreaterThan(masks, NumOps.Zero),
            TensorTapeOps.TapeAddScalar(Engine, masks, epsilon),
            Engine.TensorOnesLike(masks));
        var weightedLog = Engine.TensorMultiply(masks, Engine.TensorLog(logArgument));
        var total = Engine.ReduceSum(weightedLog, new[] { 0, 1 }, false);
        return TensorTapeOps.TapeMultiplyScalar(Engine, total, scale);
    }

    /// <summary>
    /// Gets the feature importance from all decision steps.
    /// </summary>
    /// <returns>Aggregated feature importance scores.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This shows you which features TabNet considers most important.
    ///
    /// The importance is computed by averaging the attention masks across all decision steps.
    /// Features with higher importance scores were selected more often during inference.
    ///
    /// This is one of TabNet's key advantages - built-in interpretability without needing
    /// additional explanation methods like SHAP or LIME.
    /// </para>
    /// </remarks>
    public Tensor<T> GetFeatureImportance()
    {
        if (_stepAttentionMasks.Count == 0)
        {
            throw new InvalidOperationException("Forward pass must be called first to compute feature importance.");
        }

        int batchSize = _stepAttentionMasks[0].Shape[0];
        var importance = CreateZeros(batchSize, InputDim);

        foreach (var mask in _stepAttentionMasks)
        {
            importance = AddTensors(importance, mask);
        }

        // Normalize by number of steps
        var numSteps = NumOps.FromDouble(_stepAttentionMasks.Count);
        importance = Engine.TensorDivideScalar(importance, numSteps);

        return importance;
    }

    /// <summary>
    /// Gets the attention masks from each decision step.
    /// </summary>
    /// <returns>List of attention masks, one per decision step.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This provides detailed interpretability showing exactly
    /// which features were selected at each decision step.
    ///
    /// You can use this to understand the model's reasoning process:
    /// - Step 1 might focus on basic features (e.g., age, income)
    /// - Step 2 might refine using related features (e.g., employment status)
    /// - Step 3 might incorporate contextual features (e.g., location, time)
    ///
    /// This level of detail is unique to TabNet and helps build trust in the model's predictions.
    /// </para>
    /// </remarks>
    public IReadOnlyList<Tensor<T>> GetStepAttentionMasks() => _stepAttentionMasks.AsReadOnly();

    #region Helper Methods

    /// <summary>
    /// Creates a tensor filled with ones.
    /// </summary>
    protected Tensor<T> CreateOnes(int batchSize, int dim)
    {
        return Tensor<T>.CreateDefault([batchSize, dim], NumOps.One);
    }

    /// <summary>
    /// Creates a tensor filled with zeros.
    /// </summary>
    protected Tensor<T> CreateZeros(int batchSize, int dim)
    {
        return Tensor<T>.CreateDefault([batchSize, dim], NumOps.Zero);
    }

    /// <summary>
    /// Applies attention mask to input features.
    /// </summary>
    protected Tensor<T> ApplyMask(Tensor<T> input, Tensor<T> mask)
    {
        return Engine.TensorMultiply(input, mask);
    }

    /// <summary>
    /// Backward pass for mask application.
    /// </summary>
    protected Tensor<T> ApplyMaskBackward(Tensor<T> gradient, Tensor<T> mask)
    {
        return Engine.TensorMultiply(gradient, mask);
    }

    /// <summary>
    /// Splits a tensor along the feature dimension.
    /// </summary>
    protected (Tensor<T> first, Tensor<T> second) SplitTensor(Tensor<T> tensor, int firstDim, int secondDim)
    {
        int batchSize = tensor.Shape[0];
        var rows = TabularMetrics.Flat(tensor, batchSize * (firstDim + secondDim)).Reshape(batchSize, firstDim + secondDim);
        var first = Engine.TensorNarrow(rows, 1, 0, firstDim);
        var second = Engine.TensorNarrow(rows, 1, firstDim, secondDim);

        return (first, second);
    }

    /// <summary>
    /// Applies ReLU activation: x where x &gt; 0, otherwise 0 (NaN included).
    /// </summary>
    protected Tensor<T> ApplyReLU(Tensor<T> input)
    {
        var zeros = Engine.TensorZerosLike(input);
        return Engine.TensorWhere(Engine.TensorGreaterThan(input, NumOps.Zero), input, zeros);
    }

    /// <summary>
    /// Applies ReLU derivative for backward pass.
    /// </summary>
    protected Tensor<T> ApplyReLUDerivative(Tensor<T> gradient, Tensor<T> original)
    {
        var active = Engine.TensorGreaterThan(original.Reshape(gradient._shape), NumOps.Zero);
        return Engine.TensorWhere(active, gradient, Engine.TensorZerosLike(gradient));
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    protected Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b.Reshape(a._shape));
    }

    #endregion

    #region Parameter Management

    /// <summary>
    /// Gets all trainable parameters.
    /// </summary>
    public Vector<T> GetParameters()
    {
        var parts = new List<Vector<T>>();

        // Initial BN
        parts.Add(_initialBN.GetParameters());

        // Weights shared by the steps; no transformer counts them as its own
        foreach (var fc in _sharedFCLayers)
        {
            parts.Add(fc.GetParameters());
        }

        // Feature Transformers
        foreach (var ft in _featureTransformers)
        {
            parts.Add(ft.GetParameters());
        }

        // Attentive Transformers
        foreach (var at in _attentiveTransformers)
        {
            parts.Add(at.GetParameters());
        }

        // Output layer
        parts.Add(_outputLayer.GetParameters());

        return TabularMetrics.ConcatenateVectors(parts);
    }

    /// <summary>
    /// Sets the trainable parameters.
    /// </summary>
    public void SetParameters(Vector<T> parameters)
    {
        int offset = 0;

        // Initial BN
        offset = SetComponentParameters(_initialBN, parameters, offset);

        foreach (var fc in _sharedFCLayers)
        {
            offset = SetComponentParameters(fc, parameters, offset);
        }

        // Feature Transformers
        foreach (var ft in _featureTransformers)
        {
            offset = SetComponentParameters(ft, parameters, offset);
        }

        // Attentive Transformers
        foreach (var at in _attentiveTransformers)
        {
            offset = SetComponentParameters(at, parameters, offset);
        }

        // Output layer
        SetComponentParameters(_outputLayer, parameters, offset);
    }

    private int SetComponentParameters(ILayer<T> layer, Vector<T> parameters, int offset)
    {
        int count = checked((int)layer.ParameterCount);
        var componentParams = parameters.GetSubVector(offset, count);
        layer.SetParameters(componentParams);
        return offset + count;
    }

    private int SetComponentParameters(GhostBatchNormalization<T> bn, Vector<T> parameters, int offset)
    {
        int count = checked((int)bn.ParameterCount);
        var componentParams = parameters.GetSubVector(offset, count);
        bn.SetParameters(componentParams);
        return offset + count;
    }

    private int SetComponentParameters(FeatureTransformerLayer<T> ft, Vector<T> parameters, int offset)
    {
        int count = checked((int)ft.ParameterCount);
        var componentParams = parameters.GetSubVector(offset, count);
        ft.SetParameters(componentParams);
        return offset + count;
    }

    private int SetComponentParameters(AttentiveTransformerLayer<T> at, Vector<T> parameters, int offset)
    {
        int count = checked((int)at.ParameterCount);
        var componentParams = parameters.GetSubVector(offset, count);
        at.SetParameters(componentParams);
        return offset + count;
    }

    /// <summary>
    /// Gets the total number of trainable parameters.
    /// </summary>
    public long ParameterCount
    {
        get
        {
            int count = checked((int)_initialBN.ParameterCount);
            count += (int)_sharedFCLayers.Sum(fc => fc.ParameterCount);
            count += (int)_featureTransformers.Sum(ft => ft.ParameterCount);
            count += (int)_attentiveTransformers.Sum(at => at.ParameterCount);
            count += (int)_outputLayer.ParameterCount;
            return count;
        }
    }

    /// <summary>
    /// Updates parameters using the specified learning rate.
    /// </summary>
    public void UpdateParameters(T learningRate)
    {
        foreach (var fc in _sharedFCLayers)
        {
            fc.UpdateParameters(learningRate);
        }
        foreach (var ft in _featureTransformers)
        {
            ft.UpdateParameters(learningRate);
        }
        foreach (var at in _attentiveTransformers)
        {
            at.UpdateParameters(learningRate);
        }
        _outputLayer.UpdateParameters(learningRate);
    }

    /// <summary>
    /// The forward pass in inference mode, the training mode restored afterwards. Predictions use the ghost batch norms'
    /// running statistics, so a row's prediction does not depend on the rows it is batched with and predicting leaves
    /// those statistics unchanged; pytorch-tabnet's <c>TabModel.predict</c> calls <c>network.eval()</c> first for the
    /// same reason. A new model starts in training mode, and Predict used to run the batch-statistics forward and fold
    /// the predicted batch into the running statistics.
    /// </summary>
    protected Tensor<T> ForwardInference(Tensor<T> input)
    {
        if (!_isTraining) return Forward(input);
        SetTrainingMode(false);
        try
        {
            return Forward(input);
        }
        finally
        {
            SetTrainingMode(true);
        }
    }

    /// <summary>
    /// Sets training mode.
    /// </summary>
    public void SetTrainingMode(bool isTraining)
    {
        _isTraining = isTraining;
        // The initial ghost batch norm normalizes the raw input; left in training mode it would keep
        // using the current batch's statistics at inference and make a row's prediction batch-dependent.
        _initialBN.SetTrainingMode(isTraining);
        foreach (var fc in _sharedFCLayers)
        {
            fc.SetTrainingMode(isTraining);
        }
        foreach (var ft in _featureTransformers)
        {
            ft.SetTrainingMode(isTraining);
        }
        foreach (var at in _attentiveTransformers)
        {
            at.SetTrainingMode(isTraining);
        }
        _outputLayer.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// The live tensors a tape training step updates: the initial ghost batch norm, the shared fully connected layers, every feature and attentive transformer and the output layer.
    /// </summary>
    protected IEnumerable<Tensor<T>> GetTrainableTensors()
    {
        var layers = new List<ILayer<T>>();
        layers.Add(_initialBN);
        layers.AddRange(_sharedFCLayers);
        layers.AddRange(_featureTransformers);
        layers.AddRange(_attentiveTransformers);
        layers.Add(_outputLayer);
        return TabularTraining.LayerTensors(layers);
    }

    /// <summary>
    /// One tape training step: gradients of <paramref name="objective"/> over every trainable tensor, then SGD.
    /// </summary>
    /// <returns>The loss before the update.</returns>
    protected T TrainWithTape(Func<Tensor<T>> objective, T learningRate)
    {
        try
        {
            return TabularTraining.SgdStep(GetTrainableTensors, objective, learningRate);
        }
        finally
        {
            ResetState();
        }
    }

    /// <summary>
    /// Resets the internal state.
    /// </summary>
    public void ResetState()
    {
        _stepAttentionMasks.Clear();
        _stepOutputs.Clear();
        foreach (var ft in _featureTransformers)
        {
            ft.ResetState();
        }
        foreach (var at in _attentiveTransformers)
        {
            at.ResetState();
        }
        _outputLayer.ResetState();
    }

    private const int SerializationMagic = 0x5441424E; // "TABN"
    private const int SerializationVersion = 1;

    /// <summary>
    /// Serializes the model's parameters, lazy layer layouts, and Ghost Batch Normalization
    /// running statistics to a byte array.
    /// </summary>
    public virtual byte[] Serialize()
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);

        writer.Write(SerializationMagic);
        writer.Write(SerializationVersion);
        writer.Write(InputDim);
        writer.Write(OutputDim);
        writer.Write(_isTraining);

        _initialBN.Serialize(writer);

        writer.Write(_sharedFCLayers.Count);
        foreach (var fc in _sharedFCLayers)
        {
            fc.Serialize(writer);
        }

        writer.Write(_featureTransformers.Count);
        foreach (var ft in _featureTransformers)
        {
            ft.Serialize(writer);
        }

        writer.Write(_attentiveTransformers.Count);
        foreach (var at in _attentiveTransformers)
        {
            at.Serialize(writer);
        }

        _outputLayer.Serialize(writer);

        writer.Flush();
        return stream.ToArray();
    }

    /// <summary>
    /// Restores the model's parameters, lazy layer layouts, and Ghost Batch Normalization
    /// running statistics from a byte array produced by <see cref="Serialize"/>.
    /// </summary>
    public virtual void Deserialize(byte[] data)
    {
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        using var stream = new MemoryStream(data);
        using var reader = new BinaryReader(stream);

        int magic = reader.ReadInt32();
        if (magic != SerializationMagic)
        {
            throw new InvalidOperationException($"Invalid TabNet serialization header: 0x{magic:X8}.");
        }

        int version = reader.ReadInt32();
        if (version != SerializationVersion)
        {
            throw new InvalidOperationException($"Unsupported TabNet serialization version: {version}.");
        }

        int inputDim = reader.ReadInt32();
        int outputDim = reader.ReadInt32();
        if (inputDim != InputDim || outputDim != OutputDim)
        {
            throw new InvalidOperationException(
                $"Serialized TabNet dimensions ({inputDim} -> {outputDim}) do not match this instance ({InputDim} -> {OutputDim}).");
        }

        bool isTraining = reader.ReadBoolean();

        _initialBN.Deserialize(reader);

        int sharedCount = reader.ReadInt32();
        if (sharedCount != _sharedFCLayers.Count)
        {
            throw new InvalidOperationException(
                $"Serialized shared layer count ({sharedCount}) does not match this instance ({_sharedFCLayers.Count}).");
        }
        foreach (var fc in _sharedFCLayers)
        {
            fc.Deserialize(reader);
        }

        int ftCount = reader.ReadInt32();
        if (ftCount != _featureTransformers.Count)
        {
            throw new InvalidOperationException(
                $"Serialized feature transformer count ({ftCount}) does not match this instance ({_featureTransformers.Count}).");
        }
        foreach (var ft in _featureTransformers)
        {
            ft.Deserialize(reader);
        }

        int atCount = reader.ReadInt32();
        if (atCount != _attentiveTransformers.Count)
        {
            throw new InvalidOperationException(
                $"Serialized attentive transformer count ({atCount}) does not match this instance ({_attentiveTransformers.Count}).");
        }
        foreach (var at in _attentiveTransformers)
        {
            at.Deserialize(reader);
        }

        _outputLayer.Deserialize(reader);

        SetTrainingMode(isTraining);
        ResetState();
    }

    #endregion
}
