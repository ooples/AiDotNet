using AiDotNet.Models.Options;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Base implementation of FT-Transformer (Feature Tokenizer + Transformer) for tabular data.
/// </summary>
/// <remarks>
/// <para>
/// FT-Transformer is a simple but effective adaptation of the Transformer architecture for tabular data.
/// It treats each feature as a token by embedding it into a d-dimensional vector, then processes
/// the sequence with standard transformer encoder layers.
/// </para>
/// <para>
/// <b>For Beginners:</b> FT-Transformer brings the power of the Transformer architecture (used in
/// GPT, BERT, etc.) to traditional tabular data like spreadsheets and databases.
///
/// Architecture overview:
/// 1. **Feature Tokenizer**: Converts each column value into a vector embedding
/// 2. **[CLS] Token**: A special learnable token prepended to capture global information
/// 3. **Transformer Layers**: Self-attention layers to capture feature interactions
/// 4. **Prediction Head**: Uses the [CLS] token output to make predictions
///
/// How it works:
/// - Each feature (column) becomes a "token" with its own embedding
/// - Self-attention allows any feature to "look at" any other feature
/// - The [CLS] token aggregates information from all features
/// - Final prediction is made based on the [CLS] representation
///
/// Key advantages:
/// - Learns which features interact with each other automatically
/// - No manual feature engineering needed
/// - Often outperforms gradient boosting on larger datasets
/// - Attention weights provide interpretability
/// </para>
/// <para>
/// Reference: "Revisiting Deep Learning Models for Tabular Data" (Gorishniy et al., NeurIPS 2021)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class FTTransformerBase<T> : IParameterSource<T>
{
    /// <summary>
    /// Provides access to the hardware-accelerated tensor engine.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Numeric operations helper for type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// The feature tokenizer that converts features to embeddings.
    /// </summary>
    protected readonly FeatureTokenizer<T> Tokenizer;

    /// <summary>
    /// The transformer encoder layers.
    /// </summary>
    protected readonly List<TransformerEncoderLayer<T>> EncoderLayers;

    /// <summary>
    /// Final layer normalization applied after the transformer.
    /// </summary>
    protected readonly LayerNormalizationLayer<T> FinalLayerNorm;

    /// <summary>
    /// The model configuration options.
    /// </summary>
    protected readonly FTTransformerOptions<T> Options;

    /// <summary>
    /// Number of input features (numerical + categorical).
    /// </summary>
    protected readonly int NumFeatures;

    /// <summary>
    /// Number of numerical features.
    /// </summary>
    protected readonly int NumNumericalFeatures;

    /// <summary>
    /// Number of categorical features.
    /// </summary>
    protected readonly int NumCategoricalFeatures;

    /// <summary>
    /// Gets the embedding dimension.
    /// </summary>
    public int EmbeddingDimension => Options.EmbeddingDimension;

    /// <summary>
    /// Gets the number of transformer layers.
    /// </summary>
    public int NumLayers => Options.NumLayers;

    /// <summary>
    /// Gets the sequence length including [CLS] token.
    /// </summary>
    public int SequenceLength => Tokenizer.SequenceLength;

    /// <summary>
    /// Gets the total number of trainable parameters.
    /// </summary>
    /// <summary>
    /// Trainable layers a subclass adds on top of the backbone, walked after it by all three
    /// parameter surfaces.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The task head is the case this exists for. A classifier and a regressor share this entire
    /// backbone and differ only by a final projection, and each used to re-implement
    /// ParameterCount, GetParameters and SetParameters purely to append that one layer -- three
    /// members per subclass, six per architecture, saying nothing except "and then the head".
    /// </para>
    /// <para>
    /// Declaring the head here instead means the subclass states WHAT it adds and the fold below
    /// decides where it goes, so count, vector and restore cannot disagree about it. Mirrors
    /// <c>NeuralNetworkBase.GetExtraTrainableLayers</c>, which solves the same problem for the
    /// models that do derive from it.
    /// </para>
    /// </remarks>
    protected virtual IEnumerable<ILayer<T>> GetExtraTrainableLayers()
        => AiDotNet.Models.Parameters.GeneratedParameterDiscovery.EnumerateDerivedLayers<T>(this, typeof(FTTransformerBase<T>));

    /// <inheritdoc cref="GetParameters"/>
    public virtual long ParameterCount
    {
        get
        {
            MaterializeParameterComponents();
            int count = checked((int)Tokenizer.ParameterCount);
            foreach (var layer in EncoderLayers)
            {
                count += (int)layer.ParameterCount;
            }
            count += (int)FinalLayerNorm.ParameterCount;
            foreach (var extra in GetExtraTrainableLayers())
            {
                if (extra is not null) count += (int)extra.ParameterCount;
            }
            return count;
        }
    }

    /// <summary>
    /// Materializes the constructor-sized transformer stack before any public parameter surface
    /// measures it. This keeps a fresh checkpoint identical to one taken after the first forward
    /// without allocating those tensors merely for constructing the model.
    /// </summary>
    private void MaterializeParameterComponents()
    {
        foreach (var layer in EncoderLayers)
            layer.MaterializeParameters();

        FinalLayerNorm.MaterializeParameters();

        foreach (var extra in GetExtraTrainableLayers())
        {
            if (extra is LayerBase<T> layer)
                layer.MaterializeParameters();
        }
    }

    /// <summary>
    /// Initializes a new instance of the FTTransformerBase class.
    /// </summary>
    /// <param name="numNumericalFeatures">Number of numerical input features.</param>
    /// <param name="options">Model configuration options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creating an FT-Transformer:
    /// - numNumericalFeatures: Count of numerical columns in your data
    /// - options: Configuration for the model (embedding size, number of layers, etc.)
    ///
    /// Categorical features are handled through options.CategoricalCardinalities.
    /// </para>
    /// </remarks>
    protected FTTransformerBase(int numNumericalFeatures, FTTransformerOptions<T>? options = null)
    {
        NumOps = MathHelper.GetNumericOperations<T>();
        Options = options ?? new FTTransformerOptions<T>();
        // Arm the per-layer initialization seed scope before any layer is built: this model is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights. A null seed falls back to the ambient seed, else leaves
        // initialization unseeded.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Options.Seed);

        NumNumericalFeatures = numNumericalFeatures;
        NumCategoricalFeatures = Options.CategoricalCardinalities?.Length ?? 0;
        NumFeatures = NumNumericalFeatures + NumCategoricalFeatures;

        // Validate embedding dimension is divisible by number of heads
        if (Options.EmbeddingDimension % Options.NumHeads != 0)
        {
            throw new ArgumentException(
                $"EmbeddingDimension ({Options.EmbeddingDimension}) must be divisible by NumHeads ({Options.NumHeads})");
        }

        // Initialize feature tokenizer
        Tokenizer = new FeatureTokenizer<T>(
            numNumericalFeatures,
            Options.EmbeddingDimension,
            Options.CategoricalCardinalities,
            Options.UseNumericalBias,
            Options.EmbeddingInitScale);

        // Initialize transformer encoder layers
        EncoderLayers = new List<TransformerEncoderLayer<T>>();
        for (int i = 0; i < Options.NumLayers; i++)
        {
            var encoderLayer = new TransformerEncoderLayer<T>(
                Options.NumHeads,
                Options.FeedForwardDimension,
                Options.EmbeddingDimension);

            EncoderLayers.Add(encoderLayer);
        }

        // Final layer normalization
        FinalLayerNorm = new LayerNormalizationLayer<T>(
            Options.EmbeddingDimension, Options.LayerNormEpsilon);
    }

    /// <summary>
    /// Performs the forward pass through the FT-Transformer backbone.
    /// </summary>
    /// <param name="numericalFeatures">Numerical features tensor [batch_size, num_numerical].</param>
    /// <param name="categoricalIndices">Categorical feature indices matrix [batch_size, num_categorical] or null.</param>
    /// <returns>The [CLS] token representation [batch_size, embedding_dim].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass:
    /// 1. Tokenizes features into embeddings
    /// 2. Processes through transformer layers
    /// 3. Returns the [CLS] token representation for prediction
    ///
    /// The output is the learned representation that captures all feature interactions,
    /// ready for use by a prediction head (classification or regression).
    /// </para>
    /// </remarks>
    protected Tensor<T> ForwardBackbone(Tensor<T> numericalFeatures, Matrix<int>? categoricalIndices = null)
    {
        // Step 1: Tokenize features
        // Input: [batch, num_features]
        // Output: [batch, seq_len, embed_dim] where seq_len = 1 (CLS) + num_features
        var tokenized = Tokenizer.Forward(numericalFeatures, categoricalIndices);

        // Step 2: Pass through transformer encoder layers
        var hidden = tokenized;
        foreach (var layer in EncoderLayers)
        {
            hidden = layer.Forward(hidden);
        }

        // Step 3: Apply final layer normalization
        var normalized = FinalLayerNorm.Forward(hidden);

        // Step 4: Extract the [CLS] token representation (position 0) with an engine slice, so the
        // tape records it. The element-copy loop this replaces wrote into a fresh tensor the tape
        // never saw: gradients stopped at the head, and the tokenizer, encoder layers and final
        // LayerNorm never trained (2 of 20 trainable tensors received a gradient).
        int batchSize = normalized.Shape[0];
        int embedDim = normalized.Shape[2];
        var cls = Engine.TensorSlice(normalized, new[] { 0, 0, 0 }, new[] { batchSize, 1, embedDim });
        return Engine.Reshape(cls, new[] { batchSize, embedDim });
    }

    /// <summary>
    /// The input to the prediction head: ReLU of the final-LayerNorm [CLS] representation that
    /// <see cref="ForwardBackbone"/> returns.
    /// </summary>
    /// <remarks>
    /// Gorishniy et al. (2021), "Revisiting Deep Learning Models for Tabular Data", §3.3: the prediction
    /// is <c>Linear(ReLU(LayerNorm(T_L^[CLS])))</c>, so the non-linearity sits before the head's linear map
    /// and the head itself emits unbounded logits or values. Applying ReLU after the linear map instead
    /// clamps every output to be non-negative; for a classifier, an initialisation that left every logit
    /// at or below zero then produced a uniform softmax with zero gradient everywhere, and training never
    /// started.
    /// </remarks>
    /// <param name="clsRepresentation">The [CLS] representation from <see cref="ForwardBackbone"/>.</param>
    /// <returns>The activated representation the head consumes.</returns>
    protected Tensor<T> ActivateForHead(Tensor<T> clsRepresentation) => Engine.ReLU(clsRepresentation);

    /// <summary>
    /// Updates all parameters using the calculated gradients.
    /// </summary>
    /// <param name="learningRate">The learning rate.</param>
    public virtual void UpdateParameters(T learningRate)
    {
        Tokenizer.UpdateParameters(learningRate);

        foreach (var layer in EncoderLayers)
        {
            layer.UpdateParameters(learningRate);
        }

        FinalLayerNorm.UpdateParameters(learningRate);
    }

    /// <summary>
    /// Gets all trainable parameters as a single vector.
    /// </summary>
    public virtual Vector<T> GetParameters()
    {
        MaterializeParameterComponents();

        // Tokenizer, encoder layers, final layer norm, then the subclass head, in the same
        // order ParameterCount and SetParameters use.
        var parts = new List<Vector<T>> { Tokenizer.GetParameters() };
        foreach (var layer in EncoderLayers)
        {
            parts.Add(layer.GetParameters());
        }

        parts.Add(FinalLayerNorm.GetParameters());
        foreach (var extra in GetExtraTrainableLayers())
        {
            if (extra is null) continue;
            parts.Add(extra.GetParameters());
        }

        return Vector<T>.Concatenate(parts);
    }

    /// <summary>
    /// Sets all trainable parameters from a vector.
    /// </summary>
    public virtual void SetParameters(Vector<T> parameters)
    {
        MaterializeParameterComponents();
        int offset = 0;

        // Tokenizer parameters
        int tokenizerCount = checked((int)Tokenizer.ParameterCount);
        Tokenizer.SetParameters(parameters.GetSubVector(offset, tokenizerCount));
        offset += tokenizerCount;

        // Encoder layer parameters
        foreach (var layer in EncoderLayers)
        {
            int layerCount = checked((int)layer.ParameterCount);
            layer.SetParameters(parameters.GetSubVector(offset, layerCount));
            offset += layerCount;
        }

        // Final layer norm parameters
        int normCount = checked((int)FinalLayerNorm.ParameterCount);
        FinalLayerNorm.SetParameters(parameters.GetSubVector(offset, normCount));
        offset += normCount;

        // Subclass head, last, matching GetParameters and ParameterCount.
        foreach (var extra in GetExtraTrainableLayers())
        {
            if (extra is null) continue;
            int extraCount = checked((int)extra.ParameterCount);
            extra.SetParameters(parameters.GetSubVector(offset, extraCount));
            offset += extraCount;
        }
    }

    /// <summary>
    /// Gets parameter gradients as a single vector.
    /// </summary>
    public virtual Vector<T> GetParameterGradients()
    {
        // Tokenizer, encoder layers, then the final layer norm.
        var parts = new List<Vector<T>> { Tokenizer.GetParameterGradients() };
        foreach (var layer in EncoderLayers)
        {
            parts.Add(layer.GetParameterGradients());
        }

        parts.Add(FinalLayerNorm.GetParameterGradients());
        return Vector<T>.Concatenate(parts);
    }

    /// <summary>
    /// Resets internal state including caches and gradients.
    /// </summary>
    public virtual void ResetState()
    {
        Tokenizer.ResetGradients();

        foreach (var layer in EncoderLayers)
        {
            layer.ResetState();
        }

        FinalLayerNorm.ResetState();
    }

    /// <summary>
    /// Gets attention weights from all layers for interpretability.
    /// </summary>
    /// <returns>List of attention weight tensors, one per layer.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Attention weights show which features the model focuses on
    /// when making predictions.
    ///
    /// - Higher weights mean stronger attention between features
    /// - Can be used to understand feature relationships
    /// - Provides model interpretability
    /// </para>
    /// </remarks>
    public List<Tensor<T>?> GetAttentionWeights()
    {
        // Note: This would require modifying TransformerEncoderLayer to expose attention weights
        // For now, we return an empty list as a placeholder
        return new List<Tensor<T>?>();
    }

    /// <summary>
    /// Computes feature importance based on the attention patterns.
    /// </summary>
    /// <returns>Feature importance scores [num_features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Feature importance tells you which input columns matter most
    /// for the model's predictions.
    ///
    /// Higher scores = more important features
    /// The scores are derived from how much attention the [CLS] token pays to each feature.
    /// </para>
    /// </remarks>
    public virtual Vector<T> GetFeatureImportance()
    {
        // This is a simplified version - actual implementation would aggregate attention
        // weights from the [CLS] token to each feature token across all layers
        var importance = new Vector<T>(NumFeatures);
        importance.Fill(NumOps.FromDouble(1.0 / NumFeatures));
        return importance;
    }

    /// <summary>
    /// Sets the training mode for the model.
    /// </summary>
    /// <param name="isTraining">True for training mode, false for inference.</param>
    public void SetTrainingMode(bool isTraining)
    {
        foreach (var layer in EncoderLayers)
        {
            layer.SetTrainingMode(isTraining);
        }
        FinalLayerNorm.SetTrainingMode(isTraining);
    }

    private AiDotNet.Training.TapeTrainingStepper<T>? _tapeStepper;
    private AiDotNet.Optimizers.StochasticGradientDescentOptimizer<T, Tensor<T>, Tensor<T>>? _sgd;
    private double _sgdRate = double.NaN;
    private double _sgdClipNorm = double.NaN;

    /// <summary>Training steps run on the fused compiled plan.</summary>
    internal int FusedTrainingStepCount => _tapeStepper?.FusedStepCount ?? 0;

    /// <summary>Training steps run on the eager tape.</summary>
    internal int EagerTrainingStepCount => _tapeStepper?.EagerStepCount ?? 0;

    /// <summary>
    /// Collects all live trainable tensors in forward order: tokenizer, encoder layers, final LayerNorm, and subclass heads.
    /// </summary>
    private protected List<Tensor<T>> CollectAllTrainableTensors()
    {
        var trainable = new List<Tensor<T>>(Tokenizer.GetTrainableTensors());
        var layers = new List<ILayer<T>>(EncoderLayers.Count + 2);
        foreach (var encoderLayer in EncoderLayers)
        {
            layers.Add(encoderLayer);
        }

        layers.Add(FinalLayerNorm);
        foreach (var extra in GetExtraTrainableLayers())
        {
            if (extra is not null)
            {
                layers.Add(extra);
            }
        }

        trainable.AddRange(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(layers));
        return trainable;
    }

    /// <summary>
    /// Executes one shared FT-Transformer SGD step (fused compiled plan for purely numerical batches, eager tape when
    /// categorical indices are supplied), honoring <see cref="ModelHyperparameterOptions.MaxGradNorm"/> across subclasses.
    /// </summary>
    private protected T RunSharedTrainingStep(
        Tensor<T> numericalFeatures,
        Tensor<T> target,
        T learningRate,
        Matrix<int>? categoricalIndices,
        Func<Tensor<T>, Matrix<int>?, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss)
    {
        var trainable = CollectAllTrainableTensors();
        double rate = NumOps.ToDouble(learningRate);
        double clipNorm = Options.MaxGradNorm > 0.0 ? Options.MaxGradNorm : 0.0;
        var optimizer = SgdAt(rate, clipNorm);

        T lossValue;
        if (categoricalIndices is null)
        {
            var stepper = _tapeStepper ??= new AiDotNet.Training.TapeTrainingStepper<T>(this);
            lossValue = stepper.Step(new AiDotNet.Training.FusedTrainingStepRequest<T>
            {
                Layers = Array.Empty<ITrainableLayer<T>>(),
                Input = numericalFeatures,
                Target = target,
                Forward = features => forward(features, null),
                ComputeLoss = computeLoss,
                Optimizer = optimizer,
                ModelGradientClip = clipNorm,
                ExtraParameters = trainable,
            });
        }
        else
        {
            lossValue = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
                trainable,
                () => computeLoss(forward(numericalFeatures, categoricalIndices), target),
                optimizer,
                modelGradientClip: clipNorm);
        }

        ResetState();
        return lossValue;
    }

    private AiDotNet.Optimizers.StochasticGradientDescentOptimizer<T, Tensor<T>, Tensor<T>> SgdAt(double rate, double clipNorm)
    {
        if (_sgd is null || !_sgdRate.Equals(rate) || !_sgdClipNorm.Equals(clipNorm))
        {
            _sgd = new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<T, Tensor<T>, Tensor<T>>(null,
                new StochasticGradientDescentOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = rate,
                    MinLearningRate = Math.Min(1e-6, rate),
                    MaxLearningRate = Math.Max(1.0, rate),
                    UseAdaptiveLearningRate = false,
                    EnableGradientClipping = clipNorm > 0.0,
                    MaxGradientNorm = clipNorm > 0.0 ? clipNorm : 1.0,
                });
            _sgdRate = rate;
            _sgdClipNorm = clipNorm;
        }

        return _sgd;
    }
}
