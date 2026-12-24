using AiDotNet.Interfaces;
using AiDotNet.Validation;
using Newtonsoft.Json;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing;

/// <summary>
/// Represents a named step in a preprocessing pipeline.
/// </summary>
/// <remarks>
/// <para>
/// This class replaces ValueTuples for pipeline steps to ensure proper JSON serialization.
/// ValueTuples do not serialize reliably with Newtonsoft.Json, so this class provides
/// explicit property names and serialization attributes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <typeparam name="TInput">The input/output data type for intermediate steps.</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PipelineStep<T, TInput>
{
    /// <summary>
    /// Gets or sets the name of this pipeline step.
    /// </summary>
    [JsonProperty]
    public string Name { get; set; }

    // Serialized under the property's name. The deserialization constructor leaves it unset until the JSON fills it.
    [JsonProperty(nameof(Transformer), TypeNameHandling = TypeNameHandling.Auto)]
    private IDataTransformer<T, TInput, TInput>? _transformer;

    /// <summary>
    /// Gets or sets the transformer for this pipeline step.
    /// </summary>
    /// <exception cref="InvalidOperationException">The step was deserialized without a transformer.</exception>
    [JsonIgnore]
    public IDataTransformer<T, TInput, TInput> Transformer
    {
        get => _transformer ?? throw new InvalidOperationException(
            $"Pipeline step '{Name}' has no transformer; it was deserialized from data that did not include one.");
        set => _transformer = value;
    }

    /// <summary>
    /// Creates a new pipeline step. Parameterless constructor for deserialization.
    /// </summary>
    public PipelineStep()
    {
        Name = string.Empty;
    }

    /// <summary>
    /// Creates a new pipeline step with the specified name and transformer.
    /// </summary>
    /// <param name="name">The step name.</param>
    /// <param name="transformer">The transformer.</param>
    public PipelineStep(string name, IDataTransformer<T, TInput, TInput> transformer)
    {
        Name = name;
        Transformer = transformer;
    }
}

/// <summary>
/// Chains multiple data transformers into a sequential pipeline.
/// </summary>
/// <remarks>
/// <para>
/// A preprocessing pipeline applies transformers in sequence, passing the output
/// of each transformer as input to the next. This enables composable preprocessing
/// workflows similar to sklearn's Pipeline.
/// </para>
/// <para><b>For Beginners:</b> Think of a pipeline as a series of steps.
/// For example:
/// 1. First, fill in missing values (SimpleImputer)
/// 2. Then, scale the data (StandardScaler)
/// 3. Finally, create polynomial features (PolynomialFeatures)
///
/// The pipeline ensures all these steps happen in the right order.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
public class PreprocessingPipeline<T, TInput, TOutput> : IDataTransformer<T, TInput, TOutput>, INestedTransformers
{
    [JsonProperty]
    private readonly List<PipelineStep<T, TInput>> _steps;

    [JsonProperty(TypeNameHandling = TypeNameHandling.Auto)]
    private IDataTransformer<T, TInput, TOutput>? _finalTransformer;

    [JsonProperty]
    private bool _isFitted;

    /// <summary>
    /// Gets whether this pipeline has been fitted to data.
    /// </summary>
    public bool IsFitted => _isFitted;

    /// <summary>
    /// Gets the column indices this transformer operates on (null for pipelines).
    /// </summary>
    public int[]? ColumnIndices => null;

    /// <summary>
    /// Gets whether this pipeline supports inverse transformation.
    /// </summary>
    /// <remarks>
    /// A pipeline supports inverse transform if ALL its transformers support it.
    /// </remarks>
    public bool SupportsInverseTransform
    {
        get
        {
            foreach (var step in _steps)
            {
                if (!step.Transformer.SupportsInverseTransform)
                {
                    return false;
                }
            }
            if (_finalTransformer is not null && !_finalTransformer.SupportsInverseTransform)
            {
                return false;
            }
            return true;
        }
    }

    /// <summary>
    /// Gets the number of steps in the pipeline.
    /// </summary>
    public int Count => _steps.Count + (_finalTransformer is not null ? 1 : 0);

    /// <summary>
    /// Gets the named steps in the pipeline.
    /// </summary>
    public IReadOnlyList<(string Name, IDataTransformer<T, TInput, TInput> Transformer)> Steps =>
        _steps.Select(s => (s.Name, s.Transformer)).ToList().AsReadOnly();

    /// <summary>
    /// Creates a new empty preprocessing pipeline.
    /// </summary>
    public PreprocessingPipeline()
    {
        _steps = new List<PipelineStep<T, TInput>>();
        _isFitted = false;
    }

    /// <summary>
    /// Adds a transformer step to the pipeline.
    /// </summary>
    /// <param name="transformer">The transformer to add.</param>
    /// <returns>This pipeline for method chaining.</returns>
    public PreprocessingPipeline<T, TInput, TOutput> Add(IDataTransformer<T, TInput, TInput> transformer)
    {
        return Add($"step_{_steps.Count}", transformer);
    }

    /// <summary>
    /// Adds a named transformer step to the pipeline.
    /// </summary>
    /// <param name="name">The name for this step.</param>
    /// <param name="transformer">The transformer to add.</param>
    /// <returns>This pipeline for method chaining.</returns>
    public PreprocessingPipeline<T, TInput, TOutput> Add(string name, IDataTransformer<T, TInput, TInput> transformer)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException("Step name cannot be null or whitespace.", nameof(name));
        }

        if (transformer is null)
        {
            throw new ArgumentNullException(nameof(transformer));
        }

        // Check for duplicate names
        foreach (var step in _steps)
        {
            if (step.Name.Equals(name, StringComparison.Ordinal))
            {
                throw new ArgumentException($"A step with name '{name}' already exists.", nameof(name));
            }
        }

        _steps.Add(new PipelineStep<T, TInput>(name, transformer));
        _isFitted = false;

        return this;
    }

    /// <summary>
    /// Adds a step whose transformer is fitted already; the pipeline stays usable when its other steps are fitted too.
    /// </summary>
    internal PreprocessingPipeline<T, TInput, TOutput> AddFitted(string name, IDataTransformer<T, TInput, TInput> transformer)
    {
        Guard.NotNull(transformer);
        if (!transformer.IsFitted) throw new ArgumentException("The transformer is not fitted.", nameof(transformer));
        bool wasReady = _isFitted || _steps.Count == 0;
        Add(name, transformer);
        _isFitted = wasReady;
        return this;
    }

    /// <summary>
    /// Sets the final transformer that may change the output type.
    /// </summary>
    /// <param name="transformer">The final transformer.</param>
    /// <returns>This pipeline for method chaining.</returns>
    public PreprocessingPipeline<T, TInput, TOutput> SetFinalTransformer(IDataTransformer<T, TInput, TOutput> transformer)
    {
        Guard.NotNull(transformer);
        _finalTransformer = transformer;
        _isFitted = false;
        return this;
    }

    /// <summary>
    /// Gets a transformer step by name.
    /// </summary>
    /// <param name="name">The step name.</param>
    /// <returns>The transformer, or null if not found.</returns>
    public IDataTransformer<T, TInput, TInput>? GetStep(string name)
    {
        foreach (var step in _steps)
        {
            if (step.Name.Equals(name, StringComparison.Ordinal))
            {
                return step.Transformer;
            }
        }
        return null;
    }

    /// <summary>
    /// Fits all transformers in the pipeline to the training data.
    /// </summary>
    /// <param name="data">The training data to fit.</param>
    public void Fit(TInput data)
    {
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        // Fit each step in sequence, transforming as we go
        TInput current = data;

        foreach (var step in _steps)
        {
            step.Transformer.Fit(current);
            current = step.Transformer.Transform(current);
        }

        // Fit final transformer if present
        if (_finalTransformer is not null)
        {
            _finalTransformer.Fit(current);
        }

        _isFitted = true;
    }

    /// <summary>
    /// Transforms data through all pipeline steps.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data.</returns>
    /// <exception cref="InvalidOperationException">Thrown if not fitted.</exception>
    public TOutput Transform(TInput data)
    {
        EnsureFitted();

        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        // Transform through each step
        TInput current = data;

        foreach (var step in _steps)
        {
            current = step.Transformer.Transform(current);
        }

        // Apply final transformer or cast
        if (_finalTransformer is not null)
        {
            return _finalTransformer.Transform(current);
        }

        // If TInput == TOutput, we can cast
        if (current is TOutput output)
        {
            return output;
        }

        throw new InvalidOperationException(
            $"Pipeline has no final transformer and cannot convert {typeof(TInput).Name} to {typeof(TOutput).Name}.");
    }

    /// <summary>
    /// Fits the pipeline and transforms the data in a single step.
    /// </summary>
    /// <param name="data">The data to fit and transform.</param>
    /// <returns>The transformed data.</returns>
    public TOutput FitTransform(TInput data)
    {
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        // FitTransform each step in sequence
        TInput current = data;

        foreach (var step in _steps)
        {
            current = step.Transformer.FitTransform(current);
        }

        // Apply final transformer or cast
        if (_finalTransformer is not null)
        {
            _isFitted = true;
            return _finalTransformer.FitTransform(current);
        }

        _isFitted = true;

        // If TInput == TOutput, we can cast
        if (current is TOutput output)
        {
            return output;
        }

        throw new InvalidOperationException(
            $"Pipeline has no final transformer and cannot convert {typeof(TInput).Name} to {typeof(TOutput).Name}.");
    }

    /// <summary>
    /// Inverse transforms data through all pipeline steps in reverse order.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>The original-scale data.</returns>
    /// <exception cref="NotSupportedException">Thrown if any step doesn't support inverse.</exception>
    /// <exception cref="InvalidOperationException">Thrown if not fitted.</exception>
    public TInput InverseTransform(TOutput data)
    {
        EnsureFitted();

        if (!SupportsInverseTransform)
        {
            throw new NotSupportedException(
                "One or more pipeline steps do not support inverse transformation.");
        }

        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        TInput current;

        // Inverse transform through final transformer first
        if (_finalTransformer is not null)
        {
            current = _finalTransformer.InverseTransform(data);
        }
        else if (data is TInput input)
        {
            current = input;
        }
        else
        {
            throw new InvalidOperationException(
                $"Cannot convert {typeof(TOutput).Name} to {typeof(TInput).Name} for inverse transform.");
        }

        // Inverse transform through steps in reverse order
        for (int i = _steps.Count - 1; i >= 0; i--)
        {
            current = _steps[i].Transformer.InverseTransform(current);
        }

        return current;
    }

    /// <summary>
    /// Gets the output feature names after all transformations.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names (optional).</param>
    /// <returns>The output feature names.</returns>
    public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        string[] names = inputFeatureNames ?? Array.Empty<string>();

        foreach (var step in _steps)
        {
            names = step.Transformer.GetFeatureNamesOut(names);
        }

        if (_finalTransformer is not null)
        {
            names = _finalTransformer.GetFeatureNamesOut(names);
        }

        return names;
    }

    /// <summary>
    /// The pipeline as JSON, fitted state included, with the same type-safe settings model persistence uses.
    /// </summary>
    internal string ToJson() => JsonConvert.SerializeObject(this, PersistenceSettings());

    /// <summary>Restores a pipeline written by <see cref="ToJson"/>.</summary>
    internal static PreprocessingPipeline<T, TInput, TOutput> FromJson(string json)
        => JsonConvert.DeserializeObject<PreprocessingPipeline<T, TInput, TOutput>>(json, PersistenceSettings())
           ?? throw new InvalidOperationException("The preprocessing pipeline payload is empty.");

    /// <summary>
    /// An independent copy of this pipeline and its transformers that keeps their fitted state (unlike
    /// <see cref="Clone"/>, whose copy has to be fitted again).
    /// </summary>
    internal PreprocessingPipeline<T, TInput, TOutput> DeepCopy() => TransformerCopy.Of(this);

    /// <summary>
    /// A pipeline with transformers of its own, to be fitted on other rows without changing this one.
    /// </summary>
    internal PreprocessingPipeline<T, TInput, TOutput> CopyToFit()
    {
        var copy = new PreprocessingPipeline<T, TInput, TOutput>();
        foreach (var step in _steps) copy.Add(step.Name, CopyTransformer(step.Transformer));
        if (_finalTransformer is not null) copy.SetFinalTransformer(CopyTransformer(_finalTransformer));
        return copy;
    }

    // Not through a file: a file cannot hold a function or an audio enhancer. A user's transformer is constructed again,
    // since its fields may hold objects that a copy would share with this one.
    private static IDataTransformer<T, TInput, TTo> CopyTransformer<TTo>(IDataTransformer<T, TInput, TTo> transformer)
    {
        if (transformer is PreprocessingPipeline<T, TInput, TTo> nested)
        {
            return nested.CopyToFit();
        }

        if (transformer.GetType().Assembly != typeof(PreprocessingPipeline<T, TInput, TOutput>).Assembly)
        {
            return (IDataTransformer<T, TInput, TTo>)AiDotNet.Models.CloneEngine.CopyConfiguration(transformer);
        }

        return TransformerCopy.Of(transformer);
    }

    // The final transformer is a field, so it is copied already; the steps are held in a class of their own.
    void INestedTransformers.CopyNestedTransformers()
    {
        for (int i = 0; i < _steps.Count; i++)
        {
            _steps[i] = new PipelineStep<T, TInput>(_steps[i].Name, TransformerCopy.Of(_steps[i].Transformer));
        }
    }

    internal static JsonSerializerSettings PersistenceSettings() => new JsonSerializerSettings
    {
        TypeNameHandling = TypeNameHandling.Auto,
        SerializationBinder = new AiDotNet.Serialization.SafeSerializationBinder(),
        Converters = AiDotNet.Serialization.JsonConverterRegistry.GetAllConverters(),
        ContractResolver = AiDotNet.Serialization.AiModelResultContractResolver.Instance
    };

    /// <summary>
    /// Creates an independent copy of this pipeline that has to be fitted before use.
    /// </summary>
    /// <returns>A new unfitted pipeline with copies of the transformers, so fitting it leaves this one unchanged.</returns>
    public PreprocessingPipeline<T, TInput, TOutput> Clone()
    {
        var clone = DeepCopy();
        clone._isFitted = false;
        return clone;
    }

    private void EnsureFitted()
    {
        if (!_isFitted)
        {
            throw new InvalidOperationException(
                "Pipeline has not been fitted. Call Fit() or FitTransform() first.");
        }
    }
}
