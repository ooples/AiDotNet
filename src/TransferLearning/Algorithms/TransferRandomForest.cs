using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Models;
using AiDotNet.TransferLearning.FeatureMapping;

using AiDotNet.Models.Parameters;

namespace AiDotNet.TransferLearning.Algorithms;

/// <summary>
/// Implements transfer learning for Random Forest models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This class enables Random Forest models to transfer knowledge
/// from one domain to another. Random Forests are ensembles of decision trees, and this
/// class can adapt them when the source and target domains have different feature spaces.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // The model already fitted on the source domain, and the target domain's own data.
/// var sourceModel = new SimpleRegression&lt;double&gt;();
/// var sourceData = new Matrix&lt;double&gt;(new double[,] { { 0.9, 1.9 }, { 2.9, 3.9 }, { 4.9, 5.9 } });
/// var targetData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 } });
/// var targetLabels = new Vector&lt;double&gt;(new double[] { 1.0, 2.0, 3.0 });
///
/// // Transfer a Random Forest from source domain to target domain
/// var options = new RandomForestRegressionOptions { NumberOfTrees = 100, MaxDepth = 10 };
/// var transferRF = new TransferRandomForest&lt;double&gt;(options);
/// IFullModel&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt; adaptedModel =
///     transferRF.Transfer(sourceModel, sourceData, targetData, targetLabels);
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(adaptedModel)
///     .Build(targetData, targetLabels);
///
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 7.0, 8.0 } });
/// Vector&lt;double&gt; predictions = result.Predict(newData);
/// </code>
/// </example>
[ComponentType(ComponentType.TransferAlgorithm)]
[PipelineStage(PipelineStage.Training)]
public class TransferRandomForest<T> : TransferLearningBase<T, Matrix<T>, Vector<T>>
{
    private readonly RandomForestRegressionOptions _options;
    private readonly IRegularization<T, Matrix<T>, Vector<T>> _regularization;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public TransferRandomForest()
        : this(new RandomForestRegressionOptions())
    {
    }

    /// <summary>
    /// Initializes a new instance of the TransferRandomForest class.
    /// </summary>
    /// <param name="options">Configuration options for the Random Forest.</param>
    /// <param name="regularization">Regularization to apply.</param>
    public TransferRandomForest(
        RandomForestRegressionOptions options,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
    {
        _options = options;
        _regularization = regularization ?? new NoRegularization<T, Matrix<T>, Vector<T>>();
    }

    /// <summary>
    /// Transfers a Random Forest model to a target domain with the same feature space.
    /// </summary>
    protected override IFullModel<T, Matrix<T>, Vector<T>> TransferSameDomain(
        IFullModel<T, Matrix<T>, Vector<T>> sourceModel,
        Matrix<T> targetData,
        Vector<T> targetLabels)
    {
        // A domain adapter needs source-domain data, which this overload does not receive.
        RejectAdapterWithoutSourceData();

        // Fine-tune on target domain
        var targetModel = new RandomForestRegression<T>(_options, _regularization);
        targetModel.Train(targetData, targetLabels);

        return targetModel;
    }

    /// <summary>
    /// Transfers a Random Forest model to a target domain with a different feature space.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method performs cross-domain transfer when source and target domains have different
    /// feature spaces. It requires a pre-trained feature mapper to be set via SetFeatureMapper().
    /// </para>
    /// <para>
    /// <b>Limitations:</b> Without access to source domain data, this method cannot:
    /// 1. Train the feature mapper (must be pre-trained)
    /// 2. Train the domain adapter (must be pre-trained if used)
    /// 3. Perform optimal knowledge distillation (uses model predictions on mapped data)
    /// 4. Validate feature space compatibility
    /// </para>
    /// <para>
    /// <b>Recommendation:</b> For best results, use the public Transfer() method that accepts
    /// both source and target domain data, which enables proper feature mapper and domain adapter
    /// training along with effective knowledge distillation.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Thrown when FeatureMapper is null, not trained, or DomainAdapter requires training.
    /// </exception>
    protected override IFullModel<T, Matrix<T>, Vector<T>> TransferCrossDomain(
        IFullModel<T, Matrix<T>, Vector<T>> sourceModel,
        Matrix<T> targetData,
        Vector<T> targetLabels)
    {
        // Validate that feature mapper is available and trained
        if (FeatureMapper == null)
        {
            throw new InvalidOperationException(
                "Cross-domain transfer requires a feature mapper. Use SetFeatureMapper() before transfer. " +
                "Alternatively, use the public Transfer() method with source data for automatic feature mapping.");
        }

        if (!FeatureMapper.IsTrained)
        {
            throw new InvalidOperationException(
                "Feature mapper must be trained before cross-domain transfer. " +
                "Either train the mapper using FeatureMapper.Train(sourceData, targetData) or " +
                "use the public Transfer() method with source data for automatic training.");
        }

        // A domain adapter needs source-domain data, which this overload does not receive.
        RejectAdapterWithoutSourceData();

        // The width the source model was trained on (what its Predict reads), not its active-feature count.
        int sourceFeatures = SourceInputWidth(sourceModel);

        // Map target features to source feature space
        Matrix<T> mappedTargetData = FeatureMapper.MapToSource(targetData, sourceFeatures);

        // Use source model for predictions on mapped data (knowledge distillation)
        Vector<T> pseudoLabels = sourceModel.Predict(mappedTargetData);

        // Combine pseudo-labels with true labels (70% weight on true labels)
        var combinedLabels = CombineLabels(pseudoLabels, targetLabels, 0.7);

        // Train new model on target domain with combined labels
        var targetModel = new RandomForestRegression<T>(_options, _regularization);
        targetModel.Train(targetData, combinedLabels);

        // Return the trained model directly (no wrapper needed since model operates in target feature space)
        return targetModel;
    }

    /// <summary>
    /// Transfers a Random Forest model to a target domain with proper source data.
    /// </summary>
    /// <param name="sourceModel">The model trained on the source domain.</param>
    /// <param name="sourceData">Training data from the source domain (required for cross-domain transfer).</param>
    /// <param name="targetData">Training data from the target domain.</param>
    /// <param name="targetLabels">Labels for the target domain data.</param>
    /// <returns>A new model adapted to the target domain.</returns>
    public IFullModel<T, Matrix<T>, Vector<T>> Transfer(
        IFullModel<T, Matrix<T>, Vector<T>> sourceModel,
        Matrix<T> sourceData,
        Matrix<T> targetData,
        Vector<T> targetLabels)
    {
        if (targetData is null) throw new ArgumentNullException(nameof(targetData));
        if (targetLabels is null) throw new ArgumentNullException(nameof(targetLabels));
        // Checked before anything is trained: CombineLabels sizes its output from the pseudo-labels (one per target
        // row), so a surplus label would be dropped silently and the forest would never see the mismatch.
        if (targetLabels.Length != targetData.Rows)
            throw new ArgumentException(
                $"Number of target labels ({targetLabels.Length}) must match number of target samples ({targetData.Rows}).",
                nameof(targetLabels));

        // Determine if cross-domain transfer is needed
        bool needsCrossDomain = RequiresCrossDomainTransfer(sourceModel, targetData);

        if (!needsCrossDomain)
        {
            if (DomainAdapter == null)
            {
                return TransferSameDomain(sourceModel, targetData, targetLabels);
            }

            // Same feature space: the adapter aligns the two distributions, the source model
            // supplies pseudo-labels in the adapter's output space, and the target model is
            // trained on the target features with the combined labels.
            Vector<T> sameDomainPseudoLabels = PseudoLabelTarget(sourceModel, sourceData, targetData);
            var sameDomainModel = new RandomForestRegression<T>(_options, _regularization);
            sameDomainModel.Train(targetData, CombineLabels(sameDomainPseudoLabels, targetLabels, 0.7));
            return sameDomainModel;
        }

        // Cross-domain transfer with proper source data
        if (FeatureMapper == null)
        {
            throw new InvalidOperationException(
                "Cross-domain transfer requires a feature mapper. Use SetFeatureMapper() before transfer.");
        }

        // Step 1: Train feature mapper with actual source and target data
        if (!FeatureMapper.IsTrained)
        {
            FeatureMapper.Train(sourceData, targetData);
        }

        // Step 2: The width the source model was trained on: the source data's columns (the active-feature count is
        // smaller whenever a feature goes unused, and the mapper was trained to produce the full width).
        int sourceFeatures = SourceInputWidth(sourceModel, sourceData.Columns);

        // Step 3: Map target features to source feature space
        Matrix<T> mappedTargetData = FeatureMapper.MapToSource(targetData, sourceFeatures);

        // Steps 4-5: Pseudo-label the target rows with the source model (knowledge distillation),
        // aligning the domains first when a domain adapter is set. Both the source data and the
        // mapped target data are in the source feature space here.
        Vector<T> pseudoLabels = PseudoLabelTarget(sourceModel, sourceData, mappedTargetData);

        // Step 6: Combine pseudo-labels with true labels (if available)
        var combinedLabels = CombineLabels(pseudoLabels, targetLabels, 0.7); // 70% weight on true labels

        // Step 7: Train new model on target domain with combined labels
        var targetModel = new RandomForestRegression<T>(_options, _regularization);
        targetModel.Train(targetData, combinedLabels);

        // Step 8: Wrap the model to handle feature mapping at prediction time
        return new MappedRandomForestModel<T>(targetModel, FeatureMapper, sourceFeatures);
    }

    /// <summary>
    /// Produces source-model pseudo-labels for target rows that are already in the source feature space.
    /// </summary>
    /// <remarks>
    /// <para>Without an adapter the source model labels the target rows directly. With an adapter the
    /// labels are produced in the same feature space the adapter outputs:</para>
    /// <list type="bullet">
    /// <item>A feature-preserving adapter (for example CORAL) maps the target rows onto the source
    /// distribution in the original features, so the source model consumes them directly.</item>
    /// <item>An embedding adapter (for example Transfer Component Analysis, Pan et al. 2011) moves both
    /// domains into a new component space. Following that method, a forest is trained on the embedded
    /// source rows, labeled by the source model, and applied to the embedded target rows.</item>
    /// </list>
    /// </remarks>
    private Vector<T> PseudoLabelTarget(
        IFullModel<T, Matrix<T>, Vector<T>> sourceModel,
        Matrix<T> sourceData,
        Matrix<T> targetInSourceSpace)
    {
        if (DomainAdapter == null)
        {
            return sourceModel.Predict(targetInSourceSpace);
        }

        if (sourceData.Columns != targetInSourceSpace.Columns)
        {
            throw new InvalidOperationException(
                $"Domain adaptation needs source and target rows in the same feature space, but the source data has " +
                $"{sourceData.Columns} features and the (mapped) target data has {targetInSourceSpace.Columns}.");
        }

        if (DomainAdapter.RequiresTraining)
        {
            DomainAdapter.Train(sourceData, targetInSourceSpace);
        }

        Matrix<T> adaptedTarget = DomainAdapter.AdaptTarget(targetInSourceSpace, sourceData);
        if (DomainAdapter.PreservesFeatureSpace)
        {
            return sourceModel.Predict(adaptedTarget);
        }

        Matrix<T> adaptedSource = DomainAdapter.AdaptSource(sourceData, targetInSourceSpace);
        var embeddedLabeler = new RandomForestRegression<T>(_options, _regularization);
        embeddedLabeler.Train(adaptedSource, sourceModel.Predict(sourceData));
        return embeddedLabeler.Predict(adaptedTarget);
    }

    /// <summary>
    /// Throws when a domain adapter is set but the calling overload has no source-domain data to adapt with.
    /// </summary>
    private void RejectAdapterWithoutSourceData()
    {
        if (DomainAdapter != null)
        {
            throw new InvalidOperationException(
                "A domain adapter is set, and domain adaptation needs source-domain data. Use the " +
                "Transfer(sourceModel, sourceData, targetData, targetLabels) overload.");
        }
    }

    /// <summary>
    /// Combines pseudo-labels from source model with true target labels.
    /// </summary>
    private Vector<T> CombineLabels(Vector<T> pseudoLabels, Vector<T> trueLabels, double trueWeight)
    {
        var combined = new Vector<T>(pseudoLabels.Length);
        T trueW = NumOps.FromDouble(trueWeight);
        T pseudoW = NumOps.FromDouble(1.0 - trueWeight);

        for (int i = 0; i < combined.Length; i++)
        {
            combined[i] = NumOps.Add(
                NumOps.Multiply(trueW, trueLabels[i]),
                NumOps.Multiply(pseudoW, pseudoLabels[i]));
        }

        return combined;
    }
}

/// <summary>
/// Wrapper model that applies feature mapping before prediction.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This wrapper adapts a Random Forest trained on one set of
/// features to work with a different set of features. It automatically maps the input
/// features from the target domain to match what the source model expects, then runs
/// the prediction. This is how transfer learning works with tree-based models.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a mapped random forest that adapts source features to target domain.
/// // The base model is a random forest already fitted on the source domain.
/// var baseModel = new RandomForestRegression&lt;double&gt;(new RandomForestRegressionOptions());
/// var mapper = new LinearFeatureMapper&lt;double&gt;();
/// var mappedModel = new MappedRandomForestModel&lt;double&gt;(baseModel, mapper, targetFeatures: 5);
///
/// var targetFeatures = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 1.0, 2.0, 3.0, 4.0, 5.0 }, { 2.0, 3.0, 4.0, 5.0, 6.0 }, { 3.0, 4.0, 5.0, 6.0, 7.0 }
/// });
/// var targetLabels = new Vector&lt;double&gt;(new double[] { 1.0, 2.0, 3.0 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(mappedModel)
///     .Build(targetFeatures, targetLabels);
///
/// // Predict on target domain data using feature mapping
/// var prediction = result.Predict(targetFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Random Forests", "https://doi.org/10.1023/A:1010933404324")]
[ComponentType(ComponentType.TransferAlgorithm)]
[PipelineStage(PipelineStage.Training)]
public class MappedRandomForestModel<T> : ModelWrapperBase<T, Matrix<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// The wrapped forest, when it is one that exposes parameters. The hand-written surfaces made
    /// exactly this test and fell back to the base wrapper otherwise; registering nothing in the
    /// else case IS that fallback, so both branches keep their old behaviour while the count now
    /// folds the same enumeration the vector does.
    /// </para>
    /// <para>
    /// The restore is a no-op, which is what it has always been:
    /// <see cref="AsyncDecisionTreeRegressionBase{T}"/> exposes GetParameters and ParameterCount
    /// but no SetParameters, so the wrapper's forwarding found nothing to call. Registering it at
    /// least makes a WRONG-LENGTH restore an error instead of a silent nothing. A correct-length
    /// restore still discards its values, and the real fix is a SetParameters on the tree base --
    /// until that exists a transfer-learned forest cannot be round-tripped through this surface,
    /// and hiding that here would only make it harder to find.
    /// </para>
    /// </remarks>
    protected override void RegisterComponents()
    {
        if (BaseModel is AsyncDecisionTreeRegressionBase<T> treeModel)
        {
            RegisterParameterComponent(new DelegatingParameterSource<T>(
                () => treeModel.ParameterCount,
                () => treeModel.GetParameters(),
                _ => { }));
        }
    }
    private const int WrapperMagic = 0x4D52464D; // 'MRFM'
    private readonly IFeatureMapper<T> _mapper;
    private readonly int _targetFeatures;
    private static System.Reflection.MethodInfo? _inverseMapMethod;

    public MappedRandomForestModel(
        IFullModel<T, Matrix<T>, Vector<T>> baseModel,
        IFeatureMapper<T> mapper,
        int targetFeatures)
        : base(baseModel)
    {
        _mapper = mapper;
        _targetFeatures = targetFeatures;
        // Initialize inverse-map reflection method once per process if available
        _inverseMapMethod ??= _mapper.GetType().GetMethod("InverseMapFeatureName", new[] { typeof(string) });
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // Directly call the tree-based Predict to avoid any interface dispatch issues.
        // AsyncDecisionTreeRegressionBase<T>.Predict returns averaged tree predictions.
        if (BaseModel is AsyncDecisionTreeRegressionBase<T> treeModel)
            return treeModel.Predict(input);
        return BaseModel.Predict(input);
    }

    // --- IParameterizable overrides ---
    // AsyncDecisionTreeRegressionBase<T> exposes GetParameters/ParameterCount/GetActiveFeatureIndices
    // as public methods but does NOT implement IParameterizable or IFeatureAware interfaces.
    // ModelWrapperBase delegates via InterfaceGuard which uses 'as' casts that return null.
    // Override here to call the concrete methods directly on the tree-based model.

    /// <inheritdoc/>
    /// <remarks>
    /// Tree-based models like Random Forest learn their structure during training and cannot
    /// be meaningfully initialized from random parameters. Always return false so the builder
    /// uses the direct training path (model.Train) instead of parameter-based optimization.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    // --- IFeatureAware overrides ---

    /// <inheritdoc/>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        if (BaseModel is AsyncDecisionTreeRegressionBase<T> treeModel)
            return treeModel.GetActiveFeatureIndices();
        return base.GetActiveFeatureIndices();
    }

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex)
    {
        if (BaseModel is AsyncDecisionTreeRegressionBase<T> treeModel)
            return treeModel.IsFeatureUsed(featureIndex);
        return base.IsFeatureUsed(featureIndex);
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        if (BaseModel is IParameterizable<T, Matrix<T>, Vector<T>> p)
            return new MappedRandomForestModel<T>(p.WithParameters(parameters), _mapper, _targetFeatures);
        throw new NotSupportedException(
            $"The wrapped model ({BaseModel.GetType().Name}) does not support WithParameters. " +
            "Random forest models learn structure during training and cannot be re-parameterized.");
    }

    /// <inheritdoc/>
    public override void SaveModel(string filePath)
    {
        Helpers.ModelPersistenceGuard.EnforceBeforeSave();

        // Persist wrapper metadata and base model bytes together
        using var ms = new MemoryStream();
        using (var writer = new BinaryWriter(ms))
        {
            var baseBytes = BaseModel.Serialize();
            WriteWrapper(writer, baseBytes);
        }
        var data = ms.ToArray();
        var directory = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
        {
            Directory.CreateDirectory(directory);
        }
        File.WriteAllBytes(filePath, data);
    }

    /// <inheritdoc/>
    public override void LoadModel(string filePath)
    {
        Helpers.ModelPersistenceGuard.EnforceBeforeLoad();

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"The specified model file does not exist: {filePath}", filePath);
        }
        var data = File.ReadAllBytes(filePath);
        using var ms = new MemoryStream(data);
        using var reader = new BinaryReader(ms);
        if (!TryReadWrapper(reader, out var baseBytes))
        {
            throw new InvalidOperationException("Failed to deserialize MappedRandomForestModel wrapper format. The file may be corrupted or in an incompatible format.");
        }
        // Intentionally overwrites _baseModel with deserialized state.
        // The wrapper metadata (_mapper, _targetFeatures) is immutable and set at construction.
        BaseModel.Deserialize(baseBytes);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var baseImportance = BaseModel.GetFeatureImportance();
        var mappedImportance = new Dictionary<string, T>(baseImportance.Count);
        var mapMethod = _inverseMapMethod;
        foreach (var kvp in baseImportance)
        {
            var key = kvp.Key;
            if (mapMethod != null)
            {
                try
                {
                    var mappedKey = mapMethod.Invoke(_mapper, new object[] { kvp.Key });
                    if (mappedKey is string s)
                    {
                        key = s;
                    }
                }
                catch
                {
                    // Failed to inverse map feature name; using original key as fallback
                }
            }
            mappedImportance[key] = kvp.Value;
        }
        return mappedImportance;
    }

    private void WriteWrapper(BinaryWriter writer, byte[] baseBytes)
    {
        writer.Write(WrapperMagic);
        writer.Write(_targetFeatures);
        try
        {
            writer.Write(System.Convert.ToDouble(_mapper.GetMappingConfidence()));
        }
        catch
        {
            // Failed to write mapping confidence, fallback to 0.0
            writer.Write(0.0);
        }
        writer.Write(baseBytes.Length);
        writer.Write(baseBytes);
        writer.Flush();
    }

    private bool TryReadWrapper(BinaryReader reader, out byte[] baseBytes)
    {
        try
        {
            var magic = reader.ReadInt32();
            if (magic != WrapperMagic)
            {
                baseBytes = Array.Empty<byte>();
                return false;
            }
            var target = reader.ReadInt32();
            if (target != _targetFeatures)
            {
                throw new InvalidOperationException($"Deserialized target feature count ({target}) does not match current instance ({_targetFeatures}).");
            }
            var confidence = reader.ReadDouble(); // Read mapping confidence (currently unused; read to maintain stream compatibility, reserved for future validation/versioning)
            var len = reader.ReadInt32();
            baseBytes = reader.ReadBytes(len);
            return true;
        }
        catch
        {
            // Failed to read wrapper format; fallback for backward compatibility with non-wrapped models
            baseBytes = Array.Empty<byte>();
            return false;
        }
    }


    /// <summary>
    /// Saves the mapped Random Forest model's current state to a stream.
    /// </summary>
    /// <param name="stream">The stream to write the model state to.</param>
    /// <remarks>
    /// <para>
    /// This method serializes the wrapped Random Forest model along with feature mapping metadata.
    /// It uses the existing Serialize method and writes the data to the provided stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a snapshot of your transfer learning model.
    ///
    /// When you call SaveState:
    /// - The underlying Random Forest model is written to the stream
    /// - Feature mapping metadata is preserved
    /// - All model parameters and tree structures are saved
    ///
    /// This is particularly useful for:
    /// - Saving transfer learning models after adaptation
    /// - Checkpointing during cross-domain training
    /// - Knowledge distillation from transfer-learned models
    /// - Deploying adapted models to production
    ///
    /// You can later use LoadState to restore the model.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error writing to the stream.</exception>
    public override void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        try
        {
            var data = this.Serialize();
            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to save mapped Random Forest model state to stream: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Unexpected error while saving mapped Random Forest model state: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads the mapped Random Forest model's state from a stream.
    /// </summary>
    /// <param name="stream">The stream to read the model state from.</param>
    /// <remarks>
    /// <para>
    /// This method deserializes a mapped Random Forest model that was previously saved with SaveState.
    /// It uses the existing Deserialize method after reading data from the stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like loading a saved snapshot of your transfer learning model.
    ///
    /// When you call LoadState:
    /// - The underlying Random Forest model is read from the stream
    /// - Feature mapping metadata is restored
    /// - All parameters and tree structures are recovered
    ///
    /// After loading, the model can:
    /// - Make predictions on new data (with automatic feature mapping)
    /// - Continue adaptation if needed
    /// - Be deployed to production
    ///
    /// This is essential for:
    /// - Loading transfer-learned models after training
    /// - Deploying adapted models to production
    /// - Knowledge distillation workflows
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error reading from the stream.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the stream contains invalid or incompatible data.</exception>
    public override void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        try
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            var data = ms.ToArray();

            if (data.Length == 0)
                throw new InvalidOperationException("Stream contains no data.");

            this.Deserialize(data);
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to read mapped Random Forest model state from stream: {ex.Message}", ex);
        }
        catch (InvalidOperationException)
        {
            // Re-throw InvalidOperationException from Deserialize
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                $"Failed to deserialize mapped Random Forest model state. The stream may contain corrupted or incompatible data: {ex.Message}", ex);
        }
    }

}
