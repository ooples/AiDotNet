using System.IO;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using System.Collections.Generic;
using System;
using AiDotNet.Engines;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Base class for TabPFN (Prior-Fitted Networks) for tabular data.
/// </summary>
/// <remarks>
/// <para>
/// TabPFN is a meta-learning approach using transformers pre-trained on synthetic
/// data. It performs in-context learning by conditioning on training examples
/// to make predictions on test samples.
/// </para>
/// <para>
/// <b>For Beginners:</b> TabPFN works differently from traditional models:
///
/// - **Pre-training**: Model is trained on millions of synthetic datasets
/// - **In-context learning**: Training data becomes part of the input
/// - **No gradient updates**: Inference only, no fine-tuning needed
/// - **Transformer backbone**: Uses attention to learn patterns from context
///
/// The key insight is that TabPFN learns to be a "learning algorithm" itself,
/// similar to how GPT learns to complete text.
/// </para>
/// <para>
/// Reference: "TabPFN: A Transformer That Solves Small Tabular Classification
/// Problems in a Second" (2022)
/// </para>
/// <para>
/// As in Hollmann et al. (2023), section 4, each context (training) token is the feature encoding plus the
/// encoding of its label, each query token is the feature encoding alone, and attention is masked so every
/// token attends only to the context tokens: the context learns from itself, and each query reads the
/// labelled context without seeing the other queries. Without a context the blocks fall back to full
/// self-attention over the queries.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class TabPFNBase<T> : IParameterSource<T>, IModelSerializer
{
    /// <summary>
    /// Provides access to the hardware-accelerated tensor engine.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    protected readonly TabPFNOptions<T> Options;
    protected readonly Random _random;

    // Input encoding
    private readonly FullyConnectedLayer<T> _featureEncoder;
    private readonly FullyConnectedLayer<T>[] _categoricalEncoders;

    // Label encoder of the context tokens (null when the model has no label width)
    private readonly FullyConnectedLayer<T>? _labelEncoder;
    private readonly int _labelDimension;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _positionalEncoding;

    // Transformer backbone
    private readonly TabPFNTransformerBlock<T>[] _transformerBlocks;

    // Output projection
    private readonly FullyConnectedLayer<T>[] _outputMLP;
    private readonly LayerNormalizationLayer<T> _finalNorm;

    // Context storage for in-context learning
    private Tensor<T>? _contextFeatures;
    private Tensor<T>? _contextLabels;

    /// <summary>
    /// Gets the number of numerical features.
    /// </summary>
    public int NumNumericalFeatures { get; }

    /// <summary>
    /// Gets the width of what <see cref="ForwardBackbone"/> returns -- the input size of any head.
    /// </summary>
    /// <remarks>
    /// An empty output-MLP is a legal configuration: the backbone loop simply does not run and the
    /// final norm sees the embedding directly. Indexing <c>[^1]</c> unguarded threw on exactly that
    /// case, so the one place naming this width could not be used by the heads that need it.
    /// </remarks>
    protected int MLPOutputDimension => Options.OutputHeadDimensions.Length > 0
        ? Options.OutputHeadDimensions[^1]
        : Options.EmbeddingDimension;

    /// <summary>
    /// Gets the total number of trainable parameters.
    /// </summary>
    /// <summary>
    /// Extra trainable layers a subclass contributes, folded after the shared backbone.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The regression and classification variants share this whole backbone and differ only by a
    /// final projection. Each used to override <see cref="ParameterCount"/> purely to append that one
    /// layer -- and because this base had no GetParameters or SetParameters at all, the head was
    /// COUNTED and never read, never restored and never checkpointed. The count grew; the model that
    /// could be saved did not.
    /// </para>
    /// <para>
    /// Declaring the head here means the subclass states WHAT it adds and the traversal below decides
    /// where it goes, so count, vector and restore cannot disagree about it. Mirrors
    /// <c>NeuralNetworkBase</c>'s hook of the
    /// same name.
    /// </para>
    /// </remarks>
    protected virtual IEnumerable<ILayer<T>> GetExtraTrainableLayers()
        => AiDotNet.Models.Parameters.GeneratedParameterDiscovery.EnumerateDerivedLayers<T>(this, typeof(TabPFNBase<T>));

    /// <summary>
    /// The single ordered traversal of this model's parameter-bearing components.
    /// </summary>
    /// <remarks>
    /// Count, read and restore all derive from THIS, rather than each restating the component list.
    /// Three parallel walks are how a count and a vector come to describe different models: they
    /// agree until someone adds a component to two of them, and nothing reports the disagreement
    /// because the lengths still look plausible. One enumeration makes that failure unrepresentable.
    /// The positional encoding is handled separately below because it is a raw vector, not a layer.
    /// </remarks>
    private IEnumerable<IParameterSource<T>> EnumerateParameterComponents()
    {
        // Materialize FIRST, so every surface measures the same model.
        //
        // A lazily sized component contributes nothing until its shape is known, and SetParameters is
        // itself an event that can resolve it, so measuring before materializing lets the count move
        // under a caller. Mirrors NeuralNetworkBase's restore walk; idempotent, so the common path
        // where everything is already up costs a branch per component.
        //
        // This is hygiene, NOT the fix for the growth this model actually had. That was deferred
        // input sizes on the sub-layers, corrected at their construction sites -- attempting to fix
        // it here first did not move the numbers at all, which is what identified the real cause.
        foreach (var component in RawComponents())
        {
            if (component is Layers.LayerBase<T> layer) layer.MaterializeParameters();
        }

        foreach (var component in RawComponents()) yield return component;
    }

    /// <summary>The component order itself, before materialization is applied.</summary>
    private IEnumerable<IParameterSource<T>> RawComponents()
    {
        yield return _featureEncoder;

        foreach (var enc in _categoricalEncoders) yield return enc;
        if (_labelEncoder != null) yield return _labelEncoder;
        foreach (var block in _transformerBlocks) yield return block;
        foreach (var layer in _outputMLP) yield return layer;

        yield return _finalNorm;

        foreach (var extra in GetExtraTrainableLayers())
        {
            if (extra is not null) yield return extra;
        }
    }

    /// <inheritdoc cref="GetParameters"/>
    public virtual long ParameterCount
    {
        get
        {
            long count = 0;
            foreach (var component in EnumerateParameterComponents())
                count += component.ParameterCount;

            if (_positionalEncoding != null)
                count += _positionalEncoding.Length;

            return count;
        }
    }

    /// <summary>
    /// Reads every parameter in traversal order. <see cref="SetParameters"/> reads it back in the
    /// same order, and <see cref="ParameterCount"/> is the length of what this returns.
    /// </summary>
    public virtual Vector<T> GetParameters()
    {
        var result = new Vector<T>(checked((int)ParameterCount));
        int offset = 0;

        foreach (var component in EnumerateParameterComponents())
        {
            var part = component.GetParameters();
            part.AsSpan().CopyTo(result.AsWritableSpan().Slice(offset, part.Length));
            offset += part.Length;
        }

        if (_positionalEncoding != null)
        {
            _positionalEncoding.AsSpan().CopyTo(result.AsWritableSpan().Slice(offset, _positionalEncoding.Length));
        }

        return result;
    }

    /// <summary>
    /// Restores every parameter, in the order <see cref="GetParameters"/> emitted them.
    /// </summary>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));

        long expected = ParameterCount;
        if (parameters.Length != expected)
        {
            throw new ArgumentException(
                $"Expected {expected} parameters, got {parameters.Length}.", nameof(parameters));
        }

        int offset = 0;
        foreach (var component in EnumerateParameterComponents())
        {
            int count = checked((int)component.ParameterCount);
            if (count == 0) continue;

            var slice = parameters.GetSubVector(offset, count);
            offset += count;
            component.SetParameters(slice);
        }

        if (_positionalEncoding != null)
        {
            parameters.AsSpan().Slice(offset, _positionalEncoding.Length).CopyTo(_positionalEncoding.AsWritableSpan());
        }
    }

    /// <summary>
    /// Initializes a new instance of the TabPFNBase class.
    /// </summary>
    /// <param name="numNumericalFeatures">Number of numerical features.</param>
    /// <param name="options">Model configuration options.</param>
    /// <param name="labelDimension">
    /// Width of one encoded context label: the class count (one-hot) for a classifier, the output dimension for
    /// a regressor. Zero builds no label encoder, so the context is conditioned on its features only.
    /// </param>
    protected TabPFNBase(int numNumericalFeatures, TabPFNOptions<T>? options = null, int labelDimension = 0)
    {
        if (numNumericalFeatures < 0)
        {
            throw new ArgumentException("Number of features cannot be negative", nameof(numNumericalFeatures));
        }

        if (labelDimension < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(labelDimension), "Label dimension cannot be negative.");
        }

        Options = options is null ? new TabPFNOptions<T>() : new TabPFNOptions<T>(options);
        // Arm the per-layer initialization seed scope before any layer is built: this model is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights. A null seed falls back to the ambient seed, else leaves
        // initialization unseeded.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Options.Seed);
        NumNumericalFeatures = numNumericalFeatures;
        _random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();

        int embDim = Options.EmbeddingDimension;

        // Feature encoder
        // ForwardBackbone feeds this [samples, NumNumericalFeatures], so the input width is known
        // here. Zero features is the one genuinely deferred case, and only then is it deferred.
        _featureEncoder = NumNumericalFeatures > 0
            ? (Options.HiddenVectorActivation is null
                ? new FullyConnectedLayer<T>(
                    NumNumericalFeatures,
                    embDim,
                    Options.HiddenActivation ?? new GELUActivation<T>())
                : FullyConnectedLayer<T>.WithVectorActivation(
                    NumNumericalFeatures,
                    embDim,
                    Options.HiddenVectorActivation))
            : (Options.HiddenVectorActivation is null
                ? new FullyConnectedLayer<T>(
                    embDim,
                    Options.HiddenActivation ?? new GELUActivation<T>())
                : new FullyConnectedLayer<T>(
                    embDim,
                    Options.HiddenVectorActivation));

        // Categorical encoders
        var cardinalities = Options.CategoricalCardinalities ?? [];
        _categoricalEncoders = new FullyConnectedLayer<T>[cardinalities.Length];

        for (int i = 0; i < cardinalities.Length; i++)
        {
            // Fed a one-hot of width cardinalities[i], so that IS the input size.
            _categoricalEncoders[i] = cardinalities[i] > 0
                ? new FullyConnectedLayer<T>(
                    cardinalities[i],
                    embDim,
                    (IActivationFunction<T>?)null)
                : new FullyConnectedLayer<T>(
                    embDim,
                    (IActivationFunction<T>?)null);
        }

        // Label encoder: a linear map of the encoded label, added to each context token
        _labelDimension = labelDimension;
        if (labelDimension > 0)
        {
            _labelEncoder = new FullyConnectedLayer<T>(labelDimension, embDim, (IActivationFunction<T>?)null);
        }

        // Initialize positional encoding if enabled
        if (Options.UsePositionalEncoding)
        {
            _positionalEncoding = CreatePositionalEncoding(Options.MaxContextSamples, embDim);
        }

        // Transformer blocks
        _transformerBlocks = new TabPFNTransformerBlock<T>[Options.NumLayers];
        for (int i = 0; i < Options.NumLayers; i++)
        {
            _transformerBlocks[i] = new TabPFNTransformerBlock<T>(
                embDim,
                Options.NumHeads,
                Options.FeedForwardDimension,
                Options.DropoutRate,
                Options.UsePreNorm,
                Options.InitScale,
                _random);
        }

        // Output MLP
        var mlpDims = Options.OutputHeadDimensions;
        _outputMLP = new FullyConnectedLayer<T>[mlpDims.Length];

        int inputDim = embDim;
        for (int i = 0; i < mlpDims.Length; i++)
        {
            bool isLast = i == mlpDims.Length - 1;
            _outputMLP[i] = (isLast || Options.HiddenVectorActivation is null)
                ? new FullyConnectedLayer<T>(
                    inputDim,
                    mlpDims[i],
                    isLast ? null : Options.HiddenActivation ?? new GELUActivation<T>())
                : FullyConnectedLayer<T>.WithVectorActivation(
                    inputDim,
                    mlpDims[i],
                    Options.HiddenVectorActivation);
            inputDim = mlpDims[i];
        }

        // Applied AFTER the output MLP, so it normalizes the last MLP width -- which is embDim
        // only when the MLP is empty. inputDim already holds that value.
        _finalNorm = new LayerNormalizationLayer<T>(inputDim);
    }

    /// <summary>
    /// Creates sinusoidal positional encoding.
    /// </summary>
    private Tensor<T> CreatePositionalEncoding(int maxLen, int embDim)
    {
        var pe = new Tensor<T>([maxLen, embDim]);

        for (int pos = 0; pos < maxLen; pos++)
        {
            for (int i = 0; i < embDim; i++)
            {
                double angle = pos / Math.Pow(10000, (2.0 * (i / 2)) / embDim);
                double value = i % 2 == 0 ? Math.Sin(angle) : Math.Cos(angle);
                pe[pos * embDim + i] = NumOps.FromDouble(value);
            }
        }

        return pe;
    }

    /// <summary>
    /// Sets the context (training) data for in-context learning.
    /// </summary>
    /// <param name="features">Training features.</param>
    /// <param name="labels">Training labels (encoded).</param>
    public void SetContext(Tensor<T> features, Tensor<T> labels)
    {
        int numSamples = features.Shape[0];
        if (numSamples > Options.MaxContextSamples)
        {
            throw new ArgumentException(
                $"Number of context samples ({numSamples}) exceeds maximum ({Options.MaxContextSamples})");
        }

        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (_labelDimension > 0 && labels.Length != numSamples * _labelDimension)
        {
            throw new ArgumentException(
                $"Context labels must hold {_labelDimension} values for each of the {numSamples} samples.",
                nameof(labels));
        }

        // The features and labels are read on every later prediction, so the context holds its own copies: a caller
        // can write to its own tensors afterwards, and its labels can be an engine result (the classifier's one-hot) living in a tensor arena that a later call recycles
        _contextFeatures = TabularMetrics.KeptCopy(features);
        var keptLabels = TabularMetrics.KeptCopy(labels);
        _contextLabels = _labelDimension > 0 ? keptLabels.Reshape(numSamples, _labelDimension) : keptLabels;
    }

    /// <summary>
    /// Gets whether in-context training data is currently loaded.
    /// </summary>
    public bool HasContext => _contextFeatures != null && _contextLabels != null;

    /// <summary>
    /// Returns a defensive copy of this model's configuration options.
    /// </summary>
    public TabPFNOptions<T> GetOptions() => new TabPFNOptions<T>(Options);

    /// <summary>
    /// Clears the context data.
    /// </summary>
    public void ClearContext()
    {
        _contextFeatures = null;
        _contextLabels = null;
    }

    /// <summary>
    /// Performs the forward pass through the backbone network.
    /// </summary>
    protected Tensor<T> ForwardBackbone(Tensor<T> queryFeatures, Matrix<int>? categoricalIndices = null)
    {
        int querySize = queryFeatures.Shape[0];
        int embDim = Options.EmbeddingDimension;

        // Encode query features
        var queryEncoded = _featureEncoder.Forward(queryFeatures);

        // Add categorical embeddings if present
        if (categoricalIndices != null && _categoricalEncoders.Length > 0)
        {
            var cardinalities = Options.CategoricalCardinalities
                ?? throw new InvalidOperationException("TabPFNBase: CategoricalCardinalities not configured.");

            for (int catIdx = 0; catIdx < _categoricalEncoders.Length; catIdx++)
            {
                var oneHot = CreateOneHotEncoding(
                    categoricalIndices,
                    catIdx,
                    cardinalities[catIdx]);
                var catEmb = _categoricalEncoders[catIdx].Forward(oneHot);

                queryEncoded = Engine.TensorAdd(queryEncoded, catEmb);
            }
        }

        // Combine context and query if context is set
        Tensor<T> combinedInput;
        int contextSize = 0;

        if (_contextFeatures != null)
        {
            contextSize = _contextFeatures.Shape[0];
            var contextEncoded = _featureEncoder.Forward(_contextFeatures);

            // Context tokens carry their labels: enc(x_i) + enc_y(y_i)
            if (_labelEncoder != null && _contextLabels != null)
            {
                contextEncoded = Engine.TensorAdd(
                    TabularMetrics.Flat(contextEncoded, contextSize * embDim).Reshape(contextSize, embDim),
                    _labelEncoder.Forward(_contextLabels));
            }

            // Combine context and query
            combinedInput = Engine.TensorConcatenate(
                new[]
                {
                    TabularMetrics.Flat(contextEncoded, contextSize * embDim).Reshape(contextSize, embDim),
                    TabularMetrics.Flat(queryEncoded, querySize * embDim).Reshape(querySize, embDim),
                },
                0);
        }
        else
        {
            combinedInput = queryEncoded;
        }

        // Add positional encoding if enabled
        if (_positionalEncoding != null)
        {
            // Position p reads encoding row p mod maxLen (the flat index wrapped over the whole table)
            int totalSize = combinedInput.Shape[0];
            int maxLen = _positionalEncoding.Length / embDim;
            int repeats = (totalSize + maxLen - 1) / maxLen;
            var table = _positionalEncoding.Reshape(maxLen, embDim);
            var encoding = Engine.TensorNarrow(
                repeats > 1 ? Engine.TensorTile(table, new[] { repeats, 1 }) : table, 0, 0, totalSize);
            combinedInput = Engine.TensorAdd(
                TabularMetrics.Flat(combinedInput, totalSize * embDim).Reshape(totalSize, embDim), encoding);
        }

        // Apply transformer blocks
        var transformerOutput = combinedInput;
        foreach (var block in _transformerBlocks)
        {
            transformerOutput = block.Forward(transformerOutput, contextSize);
        }

        // Extract only query outputs (last querySize elements)
        var queryOutput = Engine.TensorNarrow(
            TabularMetrics.Flat(transformerOutput, (contextSize + querySize) * embDim).Reshape(contextSize + querySize, embDim),
            0, contextSize, querySize);

        // Apply output MLP
        var mlpOutput = queryOutput;
        foreach (var layer in _outputMLP)
        {
            mlpOutput = layer.Forward(mlpOutput);
        }

        // Final normalization
        mlpOutput = _finalNorm.Forward(mlpOutput);

        return mlpOutput;
    }

    /// <summary>
    /// Creates one-hot encoding for categorical features.
    /// </summary>
    private Tensor<T> CreateOneHotEncoding(Matrix<int> categoricalIndices, int featureIndex, int cardinality)
    {
        int batchSize = categoricalIndices.Rows;

        // Indices outside [0, cardinality) leave an all-zero row
        var indices = Tensor<int>.FromVector(categoricalIndices.GetColumn(featureIndex));
        var oneHot = Engine.TensorOneHot<T>(indices, cardinality).Reshape(batchSize, cardinality);

        return oneHot;
    }

    /// <summary>
    /// Updates all trainable parameters.
    /// </summary>
    public virtual void UpdateParameters(T learningRate)
    {
        _featureEncoder.UpdateParameters(learningRate);

        foreach (var enc in _categoricalEncoders)
        {
            enc.UpdateParameters(learningRate);
        }

        _labelEncoder?.UpdateParameters(learningRate);

        foreach (var block in _transformerBlocks)
        {
            block.UpdateParameters(learningRate);
        }

        foreach (var layer in _outputMLP)
        {
            layer.UpdateParameters(learningRate);
        }

        _finalNorm.UpdateParameters(learningRate);
    }

    /// <summary>
    /// The live tensors a tape training step updates: the feature and categorical encoders, every transformer block, the output MLP, the final norm and the task head.
    /// </summary>
    protected IEnumerable<Tensor<T>> GetTrainableTensors()
    {
        var tensors = new List<Tensor<T>>();
        foreach (var block in _transformerBlocks) tensors.AddRange(block.TrainableTensors());
        var layers = new List<ILayer<T>> { _featureEncoder };
        layers.AddRange(_categoricalEncoders);
        if (_labelEncoder != null) layers.Add(_labelEncoder);
        layers.AddRange(_outputMLP);
        layers.Add(_finalNorm);
        layers.AddRange(GetExtraTrainableLayers());
        tensors.AddRange(TabularTraining.LayerTensors(layers));
        return tensors;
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
    /// Resets internal state and caches.
    /// </summary>
    public virtual void ResetState()
    {
        _featureEncoder.ResetState();

        foreach (var enc in _categoricalEncoders)
        {
            enc.ResetState();
        }

        _labelEncoder?.ResetState();

        foreach (var block in _transformerBlocks)
        {
            block.ResetState();
        }

        foreach (var layer in _outputMLP)
        {
            layer.ResetState();
        }

        _finalNorm.ResetState();
    }

    private const uint SerializationMagic = 0x4E465054; // "TPFN"
    private const int SerializationVersion = 1;

    /// <summary>
    /// Returns a stable discriminator identifying the concrete TabPFN model type.
    /// </summary>
    protected abstract string GetModelKind();

    /// <summary>
    /// Writes subclass-specific structural metadata (such as class count or output dimension).
    /// </summary>
    protected abstract void WriteSubclassMetadata(BinaryWriter writer);

    /// <summary>
    /// Reads and validates subclass-specific structural metadata against this instance.
    /// </summary>
    protected abstract void ReadAndValidateSubclassMetadata(BinaryReader reader);

    /// <summary>
    /// Creates a fresh instance of the concrete subclass with a defensive copy of <see cref="Options"/>.
    /// </summary>
    protected abstract TabPFNBase<T> CreateCloneInstance();

    /// <summary>
    /// Serializes the model weights and configuration to a binary payload.
    /// Raw in-context training rows are omitted by default to protect training data privacy;
    /// call <see cref="Serialize(bool)"/> with <c>includeContext: true</c> to opt in.
    /// </summary>
    public virtual byte[] Serialize() => Serialize(includeContext: false);

    /// <summary>
    /// Serializes the model weights, configuration, and optionally the in-context training data.
    /// </summary>
    /// <param name="includeContext">
    /// When <c>true</c>, includes the raw context features and labels set via <see cref="SetContext"/>.
    /// When <c>false</c>, omits raw training rows for data privacy.
    /// </param>
    public byte[] Serialize(bool includeContext)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(SerializationMagic);
            writer.Write(SerializationVersion);
            writer.Write(GetModelKind());
            writer.Write(NumNumericalFeatures);
            writer.Write(_labelDimension);
            WriteSubclassMetadata(writer);
            WriteOptions(writer, Options);

            var parameters = GetParameters();
            WriteSpan(writer, parameters.AsSpan());

            bool writeContext = includeContext && _contextFeatures != null && _contextLabels != null;
            writer.Write(writeContext);
            if (writeContext)
            {
                WriteTensor(writer, _contextFeatures!);
                WriteTensor(writer, _contextLabels!);
            }
        }

        return stream.ToArray();
    }

    /// <summary>
    /// Restores model weights, configuration, and any serialized context from a binary payload.
    /// </summary>
    public virtual void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));

        using var stream = new MemoryStream(data, writable: false);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);

        uint magic = reader.ReadUInt32();
        if (magic != SerializationMagic)
        {
            throw new InvalidDataException("Invalid TabPFN serialization header.");
        }

        int version = reader.ReadInt32();
        if (version != SerializationVersion)
        {
            throw new InvalidDataException($"Unsupported TabPFN serialization version: {version}.");
        }

        string kind = reader.ReadString();
        string expectedKind = GetModelKind();
        if (!string.Equals(kind, expectedKind, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"Cannot deserialize '{kind}' payload into '{expectedKind}'.");
        }

        int numFeatures = reader.ReadInt32();
        if (numFeatures != NumNumericalFeatures)
        {
            throw new InvalidOperationException(
                $"Serialized NumNumericalFeatures ({numFeatures}) does not match target ({NumNumericalFeatures}).");
        }

        int labelDim = reader.ReadInt32();
        if (labelDim != _labelDimension)
        {
            throw new InvalidOperationException(
                $"Serialized label dimension ({labelDim}) does not match target ({_labelDimension}).");
        }

        ReadAndValidateSubclassMetadata(reader);
        ReadAndApplyOptions(reader, Options);

        if (Options.UsePositionalEncoding &&
            (_positionalEncoding is null || _positionalEncoding._shape[0] != Options.MaxContextSamples))
        {
            _positionalEncoding = new Tensor<T>([Options.MaxContextSamples, Options.EmbeddingDimension]);
        }

        int paramCount = reader.ReadInt32();
        if (paramCount != ParameterCount)
        {
            throw new InvalidOperationException(
                $"Serialized parameter count ({paramCount}) does not match target ({ParameterCount}).");
        }

        var parameters = new Vector<T>(paramCount);
        ReadSpan(reader, parameters.AsWritableSpan());

        SetParameters(parameters);

        bool hasContext = reader.ReadBoolean();
        if (hasContext)
        {
            var contextFeatures = ReadTensor(reader);
            var contextLabels = ReadTensor(reader);
            SetContext(contextFeatures, contextLabels);
        }
        else
        {
            ClearContext();
        }

        ResetState();
    }

    /// <inheritdoc />
    public void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or whitespace.", nameof(filePath));
        }

        File.WriteAllBytes(filePath, Serialize());
    }

    /// <inheritdoc />
    public void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or whitespace.", nameof(filePath));
        }

        Deserialize(File.ReadAllBytes(filePath));
    }

    /// <summary>
    /// Creates an independent deep copy of this model, preserving all options, weights, and optionally context.
    /// </summary>
    /// <param name="includeContext">
    /// When <c>true</c> (default), deep-copies any loaded in-context training data into the clone.
    /// When <c>false</c>, leaves the clone with no context loaded.
    /// </param>
    public TabPFNBase<T> Clone(bool includeContext = true)
    {
        var clone = CreateCloneInstance();
        clone.SetParameters(GetParameters());

        if (includeContext && _contextFeatures != null && _contextLabels != null)
        {
            clone.SetContext(_contextFeatures, _contextLabels);
        }

        clone.ResetState();
        return clone;
    }

    private static void WriteOptions(BinaryWriter writer, TabPFNOptions<T> opts)
    {
        writer.Write(opts.Seed.HasValue);
        if (opts.Seed.HasValue) writer.Write(opts.Seed.Value);

        writer.Write(opts.NumFeatures);
        writer.Write(opts.ConfidenceLevel);
        writer.Write(opts.TimeHorizon);
        writer.Write(opts.LearningRate);
        writer.Write(opts.EmbeddingDimension);
        writer.Write(opts.NumLayers);
        writer.Write(opts.NumHeads);
        writer.Write(opts.FeedForwardMultiplier);
        writer.Write(opts.DropoutRate);
        writer.Write(opts.MaxContextSamples);
        writer.Write(opts.MaxClasses);
        writer.Write(opts.UsePositionalEncoding);
        writer.Write(opts.UsePreNorm);
        writer.Write(opts.InitScale);
        writer.Write(opts.UseEnsemble);

        var headDims = opts.OutputHeadDimensions ?? [];
        writer.Write(headDims.Length);
        for (int i = 0; i < headDims.Length; i++) writer.Write(headDims[i]);

        bool hasCats = opts.CategoricalCardinalities != null;
        writer.Write(hasCats);
        if (hasCats)
        {
            var cats = opts.CategoricalCardinalities!;
            writer.Write(cats.Length);
            for (int i = 0; i < cats.Length; i++) writer.Write(cats[i]);
        }
    }

    private static void ReadAndApplyOptions(BinaryReader reader, TabPFNOptions<T> target)
    {
        int? seed = reader.ReadBoolean() ? reader.ReadInt32() : null;
        int numFeatures = reader.ReadInt32();
        double confidenceLevel = reader.ReadDouble();
        int timeHorizon = reader.ReadInt32();
        double learningRate = reader.ReadDouble();
        int embeddingDimension = reader.ReadInt32();
        int numLayers = reader.ReadInt32();
        int numHeads = reader.ReadInt32();
        int ffMultiplier = reader.ReadInt32();
        double dropoutRate = reader.ReadDouble();
        int maxContextSamples = reader.ReadInt32();
        int maxClasses = reader.ReadInt32();
        bool usePositionalEncoding = reader.ReadBoolean();
        bool usePreNorm = reader.ReadBoolean();
        double initScale = reader.ReadDouble();
        bool useEnsemble = reader.ReadBoolean();

        int headLen = reader.ReadInt32();
        var headDims = new int[headLen];
        for (int i = 0; i < headLen; i++) headDims[i] = reader.ReadInt32();

        int[]? cats = null;
        if (reader.ReadBoolean())
        {
            int catLen = reader.ReadInt32();
            cats = new int[catLen];
            for (int i = 0; i < catLen; i++) cats[i] = reader.ReadInt32();
        }

        // Validate structural options that determine layer shapes
        if (embeddingDimension != target.EmbeddingDimension ||
            numLayers != target.NumLayers ||
            numHeads != target.NumHeads ||
            ffMultiplier != target.FeedForwardMultiplier ||
            usePositionalEncoding != target.UsePositionalEncoding ||
            usePreNorm != target.UsePreNorm ||
            !headDims.SequenceEqual(target.OutputHeadDimensions ?? []) ||
            !NullableIntArrayEquals(cats, target.CategoricalCardinalities))
        {
            throw new InvalidOperationException(
                "Serialized TabPFN structural options do not match the target model architecture.");
        }

        target.Seed = seed;
        target.NumFeatures = numFeatures;
        target.ConfidenceLevel = confidenceLevel;
        target.TimeHorizon = timeHorizon;
        target.LearningRate = learningRate;
        target.DropoutRate = dropoutRate;
        target.MaxContextSamples = maxContextSamples;
        target.MaxClasses = maxClasses;
        target.InitScale = initScale;
        target.UseEnsemble = useEnsemble;
    }

    private static bool NullableIntArrayEquals(int[]? a, int[]? b)
    {
        if (a is null && b is null) return true;
        if (a is null || b is null) return false;
        return a.SequenceEqual(b);
    }

    [AiDotNet.Attributes.ScalarKernel("Binary serialization writes each element as IEEE-754 double.")]
    private static void WriteSpan(BinaryWriter writer, ReadOnlySpan<T> span)
    {
        writer.Write(span.Length);
        for (int i = 0; i < span.Length; i++)
        {
            writer.Write(NumOps.ToDouble(span[i]));
        }
    }

    [AiDotNet.Attributes.ScalarKernel("Binary deserialization reads each element from IEEE-754 double.")]
    private static void ReadSpan(BinaryReader reader, Span<T> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = NumOps.FromDouble(reader.ReadDouble());
        }
    }

    private static void WriteTensor(BinaryWriter writer, Tensor<T> tensor)
    {
        int[] shape = tensor._shape;
        writer.Write(shape.Length);
        for (int i = 0; i < shape.Length; i++) writer.Write(shape[i]);

        WriteSpan(writer, tensor.AsSpan());
    }

    private static Tensor<T> ReadTensor(BinaryReader reader)
    {
        int rank = reader.ReadInt32();
        var shape = new int[rank];
        for (int i = 0; i < rank; i++) shape[i] = reader.ReadInt32();

        int length = reader.ReadInt32();
        var data = new Vector<T>(length);
        ReadSpan(reader, data.AsWritableSpan());

        return new Tensor<T>(shape, data);
    }

    /// <summary>
    /// TabPFN-specific transformer block with causal masking for in-context learning.
    /// </summary>
    private sealed partial class TabPFNTransformerBlock<TBlock> : IParameterSource<TBlock>
    {
        private static readonly INumericOperations<TBlock> NumOps = MathHelper.GetNumericOperations<TBlock>();

        private readonly int _embeddingDim;
        private readonly int _numHeads;
        private readonly int _headDim;
        private readonly bool _usePreNorm;
        private readonly double _dropoutRate;

        // Attention weights
        [AiDotNet.Attributes.TrainableParameter]
        private Tensor<TBlock> _queryWeights;
        [AiDotNet.Attributes.TrainableParameter]
        private Tensor<TBlock> _keyWeights;
        [AiDotNet.Attributes.TrainableParameter]
        private Tensor<TBlock> _valueWeights;
        [AiDotNet.Attributes.TrainableParameter]
        private Tensor<TBlock> _outputWeights;

        // Attention gradients
        private Tensor<TBlock> _queryGrad;
        private Tensor<TBlock> _keyGrad;
        private Tensor<TBlock> _valueGrad;
        private Tensor<TBlock> _outputGrad;

        // Feed-forward layers
        private readonly FullyConnectedLayer<TBlock> _ff1;
        private readonly FullyConnectedLayer<TBlock> _ff2;

        // Layer norms
        private readonly LayerNormalizationLayer<TBlock> _norm1;
        private readonly LayerNormalizationLayer<TBlock> _norm2;

        /// <summary>
        /// Summed from the SAME traversal the vector uses, so the two cannot disagree.
        /// </summary>
        /// <remarks>
        /// This was the formula <c>_embeddingDim * _embeddingDim * 4</c> plus the sub-layers. Adding
        /// a real read path proved the formula wrong: it reported 925,377 for a model whose weights
        /// are 933,250 values, understating the attention projections by 7,873. A formula restates
        /// what the tensors already know and drifts from them silently -- there was no vector to
        /// contradict it, so the error was unobservable rather than absent.
        /// </remarks>
        public long ParameterCount
        {
            get
            {
                long count = 0;
                foreach (var tensor in AttentionTensors()) count += tensor.Length;
                foreach (var layer in SubLayers()) count += layer.ParameterCount;
                return count;
            }
        }

        /// <summary>
        /// The block's attention projections in the order the count above sums them, so the
        /// enclosing model's read and restore agree with its count by construction.
        /// </summary>
        /// <remarks>
        /// This block reported a ParameterCount and had NO way to read or write those values. Every
        /// TabPFN model therefore advertised weights that no checkpoint could contain: the count grew
        /// with each block, and saving the model saved none of them.
        /// </remarks>
        private IEnumerable<Tensor<TBlock>> AttentionTensors()
        {
            yield return _queryWeights;
            yield return _keyWeights;
            yield return _valueWeights;
            yield return _outputWeights;
        }

        /// <summary>The live tensors a tape training step updates: the projections, then the sub-layers.</summary>
        public IEnumerable<Tensor<TBlock>> TrainableTensors()
            => AttentionTensors().Concat(TabularTraining.LayerTensors(SubLayers().OfType<ILayer<TBlock>>()));

        private IEnumerable<IParameterSource<TBlock>> SubLayers()
        {
            yield return _ff1;
            yield return _ff2;
            yield return _norm1;
            yield return _norm2;
        }

        public Vector<TBlock> GetParameters()
        {
            var result = new Vector<TBlock>(checked((int)ParameterCount));
            int offset = 0;

            foreach (var tensor in AttentionTensors())
            {
                tensor.AsSpan().CopyTo(result.AsWritableSpan().Slice(offset, tensor.Length));
                offset += tensor.Length;
            }

            foreach (var layer in SubLayers())
            {
                var part = layer.GetParameters();
                part.AsSpan().CopyTo(result.AsWritableSpan().Slice(offset, part.Length));
                offset += part.Length;
            }

            return result;
        }

        public void SetParameters(Vector<TBlock> parameters)
        {
            if (parameters is null) throw new ArgumentNullException(nameof(parameters));

            long expected = ParameterCount;
            if (parameters.Length != expected)
            {
                throw new ArgumentException(
                    $"Expected {expected} parameters, got {parameters.Length}.", nameof(parameters));
            }

            int offset = 0;

            // Write THROUGH the tensors rather than replacing them: the forward pass and any engine
            // cache key on the tensor identity, so rebinding here would restore values into objects
            // nothing else is looking at.
            foreach (var tensor in AttentionTensors())
            {
                parameters.AsSpan().Slice(offset, tensor.Length).CopyTo(tensor.AsWritableSpan());
                offset += tensor.Length;
            }

            foreach (var layer in SubLayers())
            {
                int count = checked((int)layer.ParameterCount);
                if (count == 0) continue;

                var slice = parameters.GetSubVector(offset, count);
                offset += count;
                layer.SetParameters(slice);
            }
        }

        public TabPFNTransformerBlock(
            int embeddingDim,
            int numHeads,
            int ffDim,
            double dropoutRate,
            bool usePreNorm,
            double initScale,
            Random random)
        {
            if (numHeads < 1 || embeddingDim % numHeads != 0)
            {
                throw new ArgumentException(
                    $"EmbeddingDimension ({embeddingDim}) must be a positive multiple of NumHeads ({numHeads}).",
                    nameof(numHeads));
            }

            _embeddingDim = embeddingDim;
            _numHeads = numHeads;
            _headDim = embeddingDim / numHeads;
            _usePreNorm = usePreNorm;
            _dropoutRate = dropoutRate;

            // Initialize attention weights
            _queryWeights = InitializeWeights([embeddingDim, embeddingDim], initScale, random);
            _keyWeights = InitializeWeights([embeddingDim, embeddingDim], initScale, random);
            _valueWeights = InitializeWeights([embeddingDim, embeddingDim], initScale, random);
            _outputWeights = InitializeWeights([embeddingDim, embeddingDim], initScale, random);

            // Initialize gradients
            _queryGrad = new Tensor<TBlock>([embeddingDim, embeddingDim]);
            _keyGrad = new Tensor<TBlock>([embeddingDim, embeddingDim]);
            _valueGrad = new Tensor<TBlock>([embeddingDim, embeddingDim]);
            _outputGrad = new Tensor<TBlock>([embeddingDim, embeddingDim]);

            // Feed-forward network
            // Both projections and both norms are fixed by the block's own dimensions, so none of
            // them needs the deferred constructor.
            _ff1 = new FullyConnectedLayer<TBlock>(
                embeddingDim,
                ffDim,
                new GELUActivation<TBlock>() as IActivationFunction<TBlock>);

            _ff2 = new FullyConnectedLayer<TBlock>(
                ffDim,
                embeddingDim,
                (IActivationFunction<TBlock>?)null);

            // Layer normalizations
            _norm1 = new LayerNormalizationLayer<TBlock>(embeddingDim);
            _norm2 = new LayerNormalizationLayer<TBlock>(embeddingDim);
        }

        private static Tensor<TBlock> InitializeWeights(int[] shape, double scale, Random random)
        {
            var weights = new Tensor<TBlock>(shape);
            for (int i = 0; i < weights.Length; i++)
            {
                weights[i] = NumOps.FromDouble(random.NextGaussian() * scale);
            }
            return weights;
        }

        /// <summary>
        /// One block over [contextSize + querySize, embedding] tokens. With a context, every token attends
        /// only to the first <paramref name="contextSize"/> tokens; with none, attention is full.
        /// </summary>
        public Tensor<TBlock> Forward(Tensor<TBlock> input, int contextSize)
        {
            int seqLen = input.Shape[0];

            Tensor<TBlock> x;
            if (_usePreNorm)
            {
                x = _norm1.Forward(input);
            }
            else
            {
                x = input;
            }

            // Multi-head self-attention
            var query = MatMul(x, _queryWeights);
            var key = MatMul(x, _keyWeights);
            var value = MatMul(x, _valueWeights);

            var attentionOutput = ComputeCausalAttention(query, key, value, seqLen, contextSize);
            attentionOutput = MatMul(attentionOutput, _outputWeights);

            // Residual connection
            var eng = AiDotNetEngine.Current;
            var residual1 = eng.TensorAdd(input, attentionOutput);

            if (!_usePreNorm)
            {
                residual1 = _norm1.Forward(residual1);
            }

            // Feed-forward with pre-norm
            Tensor<TBlock> ffInput;
            if (_usePreNorm)
            {
                ffInput = _norm2.Forward(residual1);
            }
            else
            {
                ffInput = residual1;
            }

            var ffOutput = _ff1.Forward(ffInput);
            ffOutput = _ff2.Forward(ffOutput);

            // Residual connection
            var output = eng.TensorAdd(residual1, ffOutput);

            if (!_usePreNorm)
            {
                output = _norm2.Forward(output);
            }

            return output;
        }

        /// <summary>
        /// Multi-head attention under the TabPFN mask (Hollmann et al. 2023): every token, context or query,
        /// attends only to the context tokens, so queries neither see each other nor themselves. Each of the
        /// <c>NumHeads</c> heads attends over its own <c>EmbeddingDimension / NumHeads</c> slice.
        /// </summary>
        private Tensor<TBlock> ComputeCausalAttention(
            Tensor<TBlock> query, Tensor<TBlock> key, Tensor<TBlock> value, int seqLen, int contextSize)
        {
            var scale = NumOps.FromDouble(1.0 / Math.Sqrt(_headDim));

            var eng = AiDotNetEngine.Current;
            int count = seqLen * _embeddingDim;
            var q = TabularMetrics.Flat(query, count).Reshape(seqLen, _embeddingDim);
            var k = TabularMetrics.Flat(key, count).Reshape(seqLen, _embeddingDim);
            var v = TabularMetrics.Flat(value, count).Reshape(seqLen, _embeddingDim);

            // Split into heads: [seq, embedding] -> [heads, seq, headDim]
            Tensor<TBlock> Split(Tensor<TBlock> x) => eng.TensorPermute(
                eng.Reshape(x, new[] { seqLen, _numHeads, _headDim }), new[] { 1, 0, 2 });
            var qh = Split(q);
            var kh = Split(k);
            var vh = Split(v);

            // Per-head scores Q_h K_h^T / sqrt(d_head): [heads, seq, seq]
            var scores = TensorTapeOps.TapeMultiplyScalar(
                eng, eng.TensorBatchMatMul(qh, eng.TensorPermute(kh, new[] { 0, 2, 1 })), scale);

            // Mask every key column past the context by selecting the lowest finite score there (broadcast over heads
            // and rows). The column test is done on int positions, and a select rather than an additive -1e9: in Half
            // 1e9 is infinity, and 0 * infinity on the context columns would make every score NaN.
            if (contextSize > 0 && contextSize < seqLen)
            {
                var isContextKey = eng.TensorBroadcastTo(
                    eng.TensorLessThan(eng.TensorArange<int>(0, seqLen), contextSize).Cast<TBlock>().Reshape(1, 1, seqLen),
                    scores._shape);
                scores = eng.TensorWhere(isContextKey, scores, eng.TensorFullLike(scores, NumOps.MinValue));
            }

            var weights = eng.Softmax(scores, -1);

            // softmax(scores) V per head, then the heads concatenated back to [seq, embedding]
            var attended = eng.TensorBatchMatMul(weights, vh);
            return eng.Reshape(eng.TensorPermute(attended, new[] { 1, 0, 2 }), new[] { seqLen, _embeddingDim });
        }

        private static Tensor<TBlock> MatMul(Tensor<TBlock> input, Tensor<TBlock> weights)
        {
            return AiDotNetEngine.Current.TensorMatMul(input, weights);
        }

        public void UpdateParameters(TBlock learningRate)
        {
            // Update attention weights
            var eng = AiDotNetEngine.Current;
            _queryWeights = eng.TensorSubtract(_queryWeights, eng.TensorMultiplyScalar(_queryGrad, learningRate));
            _keyWeights = eng.TensorSubtract(_keyWeights, eng.TensorMultiplyScalar(_keyGrad, learningRate));
            _valueWeights = eng.TensorSubtract(_valueWeights, eng.TensorMultiplyScalar(_valueGrad, learningRate));
            _outputWeights = eng.TensorSubtract(_outputWeights, eng.TensorMultiplyScalar(_outputGrad, learningRate));

            _ff1.UpdateParameters(learningRate);
            _ff2.UpdateParameters(learningRate);
            _norm1.UpdateParameters(learningRate);
            _norm2.UpdateParameters(learningRate);
        }

        public void ResetState()
        {
            // Zero gradients
            var eng = AiDotNetEngine.Current;
            eng.TensorFill(_queryGrad, NumOps.Zero);
            eng.TensorFill(_keyGrad, NumOps.Zero);
            eng.TensorFill(_valueGrad, NumOps.Zero);
            eng.TensorFill(_outputGrad, NumOps.Zero);

            _ff1.ResetState();
            _ff2.ResetState();
            _norm1.ResetState();
            _norm2.ResetState();
        }
    }
}
