using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.LoRA;
using AiDotNet.Serialization;
using AiDotNet.Validation;
using Newtonsoft.Json;

namespace AiDotNet.Models.Results;

/// <content>
/// What a saved file records about the parts it cannot contain, and how to attach them again after loading.
/// </content>
public partial class AiModelResult<T, TInput, TOutput>
{
    private static readonly ResultComponent[] AllComponents = (ResultComponent[])Enum.GetValues(typeof(ResultComponent));

    // Replaced as a whole, never changed in place, so a reader on another thread sees a complete list.
    [JsonIgnore]
    private IReadOnlyList<ResultComponent> _missingComponents = Array.Empty<ResultComponent>();

    // Parts a newer version may have recorded. They are listed on loading and recorded again.
    [JsonIgnore]
    private IReadOnlyList<string> _unknownComponents = Array.Empty<string>();

    [JsonIgnore]
    private IReadOnlyList<string> _settingsLeftOut = Array.Empty<string>();

    [JsonIgnore]
    private bool _componentsWereRecorded = true;

    // Null until a file with this record is loaded; the getter describes this result.
    [JsonIgnore]
    private SavedResultComponents? _readComponents;

    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    private SavedResultComponents? SavedComponents
    {
        get => DescribeComponents();
        set => _readComponents = value;
    }

    /// <summary>
    /// Gets the parts this result had when it was saved and that the file could not contain. Attach them again with the
    /// <c>Attach</c> methods; each part leaves the list when it is attached.
    /// </summary>
    /// <value>The missing parts; empty for a result that was not loaded from a file.</value>
    /// <remarks>
    /// <para>
    /// A file written before these parts were recorded cannot say what is missing. Loading such a file writes a warning to
    /// <see cref="Trace"/>, so an empty list there does not mean that nothing is missing.
    /// </para>
    /// <para><b>For Beginners:</b> A retriever or a bias detector is a live object of your program and does not fit into a
    /// model file. The file remembers that it was there, and this list tells you what to add before you use it.</para>
    /// </remarks>
    [JsonIgnore]
    public IReadOnlyList<ResultComponent> MissingComponents => _missingComponents;

    /// <summary>
    /// Attaches retrieval-augmented generation parts, for example after loading. A part that is <c>null</c> stays as it is.
    /// </summary>
    /// <param name="retriever">Finds the documents for a question.</param>
    /// <param name="reranker">Orders the retrieved documents.</param>
    /// <param name="generator">Writes the answer.</param>
    /// <param name="queryProcessors">Rewrite a question before retrieval. Pass an empty list to go on without them.</param>
    /// <param name="chunkingStrategy">Splits documents into passages.</param>
    /// <param name="contextCompressor">Shortens the retrieved context.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> After loading a model that answers questions about your documents, give it the same
    /// search and answer parts again with this method.</para>
    /// </remarks>
    public void AttachRetrievalAugmentedGeneration(
        IRetriever<T>? retriever = null,
        IReranker<T>? reranker = null,
        IGenerator<T>? generator = null,
        IEnumerable<IQueryProcessor>? queryProcessors = null,
        IChunkingStrategy? chunkingStrategy = null,
        IContextCompressor<T>? contextCompressor = null)
    {
        RagRetriever = retriever ?? RagRetriever;
        RagReranker = reranker ?? RagReranker;
        RagGenerator = generator ?? RagGenerator;
        QueryProcessors = queryProcessors?.ToList() ?? QueryProcessors;
        ChunkingStrategy = chunkingStrategy ?? ChunkingStrategy;
        ContextCompressor = contextCompressor ?? ContextCompressor;
        RemoveAttachedFromMissing();
    }

    /// <summary>Attaches a bias detector, for example after loading.</summary>
    /// <param name="detector">Looks for bias in predictions.</param>
    /// <exception cref="ArgumentNullException"><paramref name="detector"/> is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Adds the check for unfair predictions that a file cannot contain.</para>
    /// </remarks>
    public void AttachBiasDetector(IBiasDetector<T> detector)
    {
        Guard.NotNull(detector);
        BiasDetector = detector;
        RemoveAttachedFromMissing();
    }

    /// <summary>Attaches a fairness evaluator, for example after loading.</summary>
    /// <param name="evaluator">Computes fairness metrics.</param>
    /// <exception cref="ArgumentNullException"><paramref name="evaluator"/> is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Adds the fairness measurements that a file cannot contain.</para>
    /// </remarks>
    public void AttachFairnessEvaluator(IFairnessEvaluator<T> evaluator)
    {
        Guard.NotNull(evaluator);
        FairnessEvaluator = evaluator;
        RemoveAttachedFromMissing();
    }

    /// <summary>
    /// Attaches a LoRA configuration. Needed after loading only for a custom configuration or adapter; the library's own
    /// ones are restored from the file.
    /// </summary>
    /// <param name="configuration">Decides how the model's layers are adapted.</param>
    /// <exception cref="ArgumentNullException"><paramref name="configuration"/> is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> LoRA trains small add-on layers instead of the whole model. Use this when you wrote the
    /// add-on yourself, because a file cannot contain your code.</para>
    /// </remarks>
    public void AttachLoRAConfiguration(ILoRAConfiguration<T> configuration)
    {
        Guard.NotNull(configuration);
        LoRAConfiguration = configuration;
        RemoveAttachedFromMissing();
    }

    /// <summary>
    /// Attaches the fitted text vectorizer that <see cref="PredictText"/> uses. Needed after loading only for a vectorizer
    /// of your own or one with a custom tokenizer; the library's other ones are restored from the file.
    /// </summary>
    /// <param name="vectorizer">The vectorizer the model was trained with, already fitted.</param>
    /// <exception cref="ArgumentNullException"><paramref name="vectorizer"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="vectorizer"/> is not fitted.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> A vectorizer turns words into the numbers the model learned from. It has to be the same
    /// one as in training: another one gives the words other numbers, and the predictions would be wrong.</para>
    /// </remarks>
    public void AttachTextVectorizer(ITextVectorizer<T> vectorizer)
    {
        Guard.NotNull(vectorizer);
        if (!vectorizer.IsFitted)
            throw new ArgumentException("The vectorizer is not fitted. Attach the one the model was trained with.", nameof(vectorizer));
        TextVectorizer = vectorizer;
        RemoveAttachedFromMissing();
    }

    /// <summary>Attaches the model that turns text into vectors, for example after loading.</summary>
    /// <param name="embeddingModel">The model the features were prepared with.</param>
    /// <exception cref="ArgumentNullException"><paramref name="embeddingModel"/> is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use the same embedding model as before the save, so that new text gets vectors the
    /// trained model understands.</para>
    /// </remarks>
    public void AttachEmbeddingModel(IEmbeddingModel<T> embeddingModel)
    {
        Guard.NotNull(embeddingModel);
        EmbeddingModel = embeddingModel;
        RemoveAttachedFromMissing();
    }

    private bool HasComponent(ResultComponent component) => component switch
    {
        ResultComponent.RagRetriever => RagRetriever is not null,
        ResultComponent.RagReranker => RagReranker is not null,
        ResultComponent.RagGenerator => RagGenerator is not null,
        ResultComponent.QueryProcessors => QueryProcessors is not null,
        ResultComponent.ChunkingStrategy => ChunkingStrategy is not null,
        ResultComponent.ContextCompressor => ContextCompressor is not null,
        ResultComponent.BiasDetector => BiasDetector is not null,
        ResultComponent.FairnessEvaluator => FairnessEvaluator is not null,
        ResultComponent.LoRAConfiguration => LoRAConfiguration is not null,
        ResultComponent.TextVectorizer => TextVectorizer is not null,
        ResultComponent.EmbeddingModel => EmbeddingModel is not null,
        _ => false
    };

    private void RemoveAttachedFromMissing() =>
        _missingComponents = _missingComponents.Where(component => !HasComponent(component)).ToArray();

    private SavedResultComponents DescribeComponents()
    {
        var lora = DescribeLoRA();
        var textVectorizer = TextVectorizerFormat<T>.Write(TextVectorizer);
        var leftOut = new SortedSet<string>(_settingsLeftOut, StringComparer.Ordinal);
        return new SavedResultComponents
        {
            Recorded = _componentsWereRecorded,
            // A part that is still missing stays recorded, or saving a loaded result would forget it.
            Components = AllComponents
                .Where(c => _missingComponents.Contains(c) || HasComponent(c)
                    && !(c == ResultComponent.LoRAConfiguration && lora is not null)
                    && !(c == ResultComponent.TextVectorizer && textVectorizer is not null))
                .Select(c => c.ToString())
                .Concat(_unknownComponents)
                .ToList(),
            LoRA = lora,
            TextVectorizer = textVectorizer,
            DeploymentSettings = DeploymentConfiguration is { } deployment
                ? DeploymentSettingsSerializer.Write(deployment, leftOut)
                : null,
            SettingsLeftOut = leftOut.ToList()
        };
    }

    // Null for a user's own configuration or adapter, which is then listed as missing.
    private SavedLoRAConfiguration? DescribeLoRA() =>
        LoRAConfiguration is DefaultLoRAConfiguration<T> lora
        && lora.GetType() == typeof(DefaultLoRAConfiguration<T>)
        && LoRAAdapterNames.NameOf(lora.AdapterType) is { } adapter
            ? new SavedLoRAConfiguration
            {
                Rank = lora.Rank,
                Alpha = lora.Alpha,
                FreezeBaseLayer = lora.FreezeBaseLayer,
                Adapter = adapter
            }
            : null;

    /// <summary>Takes over what the file recorded, and warns about everything it does not contain.</summary>
    private void RestoreComponentsFrom(AiModelResult<T, TInput, TOutput> loaded)
    {
        var saved = loaded._readComponents;
        var missing = new List<ResultComponent>();
        var unknown = new List<string>();
        var warnings = new List<string>();

        // Live parts are not in the file.
        RagRetriever = null;
        RagReranker = null;
        RagGenerator = null;
        QueryProcessors = null;
        ChunkingStrategy = null;
        ContextCompressor = null;
        BiasDetector = null;
        FairnessEvaluator = null;
        LoRAConfiguration = null;
        TextVectorizer = null;
        EmbeddingModel = null;
        DeploymentConfiguration = null;

        _componentsWereRecorded = saved?.Recorded == true;
        if (!_componentsWereRecorded)
        {
            warnings.Add("The file was written by a version that did not record retrieval, text, bias, fairness and LoRA parts or "
                + "deployment settings. If the result had any, configure them again; an empty MissingComponents does not mean "
                + "that nothing is missing.");
        }

        foreach (string? name in saved?.Components ?? [])
        {
            if (name is null) continue;
            int known = Array.FindIndex(AllComponents, c => string.Equals(c.ToString(), name, StringComparison.Ordinal));
            if (known >= 0)
            {
                if (!missing.Contains(AllComponents[known])) missing.Add(AllComponents[known]);
            }
            else
            {
                unknown.Add(ReadableName(name));
            }
        }

        if (saved?.LoRA is { } lora)
        {
            if (LoRAAdapterNames.TypeOf<T>(lora.Adapter) is { } adapter && lora.Rank > 0)
                LoRAConfiguration = new DefaultLoRAConfiguration<T>(adapter, lora.Rank, lora.Alpha, lora.FreezeBaseLayer);
            else if (!missing.Contains(ResultComponent.LoRAConfiguration))
                missing.Add(ResultComponent.LoRAConfiguration);
        }

        if (saved?.TextVectorizer is { } vectorizer)
        {
            try
            {
                TextVectorizer = TextVectorizerFormat<T>.Read(vectorizer);
            }
            catch (Exception ex) when (ex is ArgumentException or JsonException)
            {
                warnings.Add($"The text vectorizer could not be read ({ex.GetType().Name}).");
                if (!missing.Contains(ResultComponent.TextVectorizer)) missing.Add(ResultComponent.TextVectorizer);
            }
        }

        if (saved?.DeploymentSettings is { } settings)
        {
            try
            {
                DeploymentConfiguration = DeploymentSettingsSerializer.Read(settings);
            }
            catch (JsonException ex)
            {
                warnings.Add($"The deployment settings could not be read and are not set ({ex.GetType().Name}).");
            }
        }

        _missingComponents = missing.ToArray();
        _unknownComponents = unknown.Distinct(StringComparer.Ordinal).ToArray();
        _settingsLeftOut = (saved?.SettingsLeftOut ?? []).Where(name => name is not null).Select(ReadableName).ToArray();

        if (_missingComponents.Count > 0)
            warnings.Add($"These parts are not in the file; attach them again before use: {string.Join(", ", _missingComponents)}.");
        if (_unknownComponents.Count > 0)
            warnings.Add($"The file names parts this version does not know, which are missing: {string.Join(", ", _unknownComponents)}.");
        if (_settingsLeftOut.Count > 0)
            warnings.Add($"These deployment settings were left out of the file and have to be set again: {string.Join(", ", _settingsLeftOut)}.");
        if (warnings.Count > 0) Trace.TraceWarning("Loaded AiModelResult: " + string.Join(" ", warnings));
    }

    // Keeps the names in a warning short and on one line.
    private static string ReadableName(string name) =>
        new(name.Take(120).Select(c => char.IsControl(c) ? '?' : c).ToArray());

    private void CopyMissingComponentsTo(AiModelResult<T, TInput, TOutput> copy)
    {
        copy._missingComponents = _missingComponents;
        copy._unknownComponents = _unknownComponents;
        copy._settingsLeftOut = _settingsLeftOut;
        copy._componentsWereRecorded = _componentsWereRecorded;
    }

    /// <summary>Text for the exception of a method that needs parts: what the loaded file said about them.</summary>
    private string DescribeMissing(params ResultComponent[] needed)
    {
        var missing = needed.Where(c => _missingComponents.Contains(c)).ToArray();
        if (missing.Length > 0)
        {
            return $" This result was loaded from a file that cannot contain: {string.Join(", ", missing)}. "
                + $"Attach them with {nameof(AttachRetrievalAugmentedGeneration)}.";
        }

        return _componentsWereRecorded
            ? string.Empty
            : " This result was loaded from a file that does not say which parts it had. "
                + $"Attach them with {nameof(AttachRetrievalAugmentedGeneration)}.";
    }
}
