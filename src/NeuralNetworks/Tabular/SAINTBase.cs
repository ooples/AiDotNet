using System;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using System.Collections.Generic;
using AiDotNet.Models.Parameters;
using AiDotNet.LinearAlgebra;
using AiDotNet.Interfaces;
using AiDotNet.Engines;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Base class for SAINT (Self-Attention and Intersample Attention Transformer).
/// </summary>
/// <remarks>
/// <para>
/// The layers are those of <see cref="SAINTNetwork{T}"/>. SAINT applies two types of attention in alternating layers:
/// 1. Column attention: Self-attention over features (like FT-Transformer)
/// 2. Row attention: Inter-sample attention comparing samples in a batch
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of SAINT as looking at your data from two perspectives:
///
/// - **Column attention**: "Which features are related to each other?"
///   (e.g., income and education level might be correlated)
/// - **Row attention**: "Which samples in my batch are similar?"
///   (e.g., customers with similar profiles might have similar behavior)
///
/// By combining both views, SAINT can learn patterns that other models miss.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class SAINTBase<T> : IParameterSource<T>
{
    protected readonly SAINTOptions<T> Options;
    protected readonly int NumNumericalFeatures;
    protected readonly int NumCategoricalFeatures;
    protected readonly int TotalEmbeddedFeatures;
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    protected IEngine Engine => AiDotNetEngine.Current;

    // The embedding, then per stage the attention between columns and the one between rows, as in SAINTNetwork.
    private readonly List<LayerBase<T>> _backbone;
    private readonly List<DenseLayer<T>> _mlpLayers;

    /// <summary>The width of what the task's own layer reads.</summary>
    protected int MLPOutputDimension { get; }

    /// <summary>Built once on first parameter access, then reused.</summary>
    private ParameterComponentRegistry<T>? _parameterRegistry;

    /// <summary>
    /// Extra trainable layers a subclass contributes, folded after the shared backbone.
    /// </summary>
    protected virtual IEnumerable<IParameterSource<T>> GetExtraTrainableLayers()
        => GeneratedParameterDiscovery.EnumerateDerivedSources<T>(this, typeof(SAINTBase<T>));

    /// <summary>The single ordered traversal of this model's parameter-bearing components.</summary>
    private ParameterComponentRegistry<T> ParameterRegistry
    {
        get
        {
            if (_parameterRegistry is not null) return _parameterRegistry;

            var registry = new ParameterComponentRegistry<T>();
            for (int i = 0; i < _backbone.Count; i++)
                registry.Register($"00000000/{i:D8}", _backbone[i]);
            for (int i = 0; i < _mlpLayers.Count; i++)
                registry.Register($"00000007/{i:D8}", _mlpLayers[i]);

            int extraIndex = 0;
            foreach (var extra in GetExtraTrainableLayers())
                if (extra is not null) registry.Register($"00009000/{extraIndex++:D8}", extra);

            _parameterRegistry = registry;
            return registry;
        }
    }

    /// <inheritdoc />
    public virtual long ParameterCount => ParameterRegistry.ParameterCount;

    /// <inheritdoc />
    public virtual Vector<T> GetParameters() => ParameterRegistry.GetParameters();

    /// <inheritdoc />
    public virtual void SetParameters(Vector<T> parameters) => ParameterRegistry.SetParameters(parameters);

    /// <summary>
    /// Serializes the model's trainable parameters to a binary payload.
    /// </summary>
    public virtual byte[] Serialize()
        => TabularSerializationHelper.Serialize(GetType().Name, GetParameters(), NumOps);

    /// <summary>
    /// Restores the model's trainable parameters from a binary payload produced by <see cref="Serialize"/>.
    /// </summary>
    public virtual void Deserialize(byte[] data)
        => TabularSerializationHelper.Deserialize(data, GetType().Name, NumOps, SetParameters);

    /// <summary>
    /// Initializes a new instance of the SAINTBase class.
    /// </summary>
    /// <param name="numNumericalFeatures">Number of numerical input features.</param>
    /// <param name="options">Model configuration options.</param>
    protected SAINTBase(int numNumericalFeatures, SAINTOptions<T>? options = null)
    {
        Options = options ?? new SAINTOptions<T>();
        // Arm the per-layer initialization seed scope before any layer is built: this model is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights. A null seed falls back to the ambient seed, else leaves
        // initialization unseeded.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Options.Seed);
        Options.Validate();
        NumNumericalFeatures = numNumericalFeatures;
        NumCategoricalFeatures = Options.CategoricalCardinalities?.Length ?? 0;
        TotalEmbeddedFeatures = NumNumericalFeatures + NumCategoricalFeatures;

        if (TotalEmbeddedFeatures == 0)
        {
            throw new ArgumentException("Model must have at least one feature (numerical or categorical)");
        }

        _backbone = SaintArchitecture.Backbone(TotalEmbeddedFeatures, Options);
        // The dropout works only while training.
        foreach (var layer in _backbone) layer.SetTrainingMode(false);
        _mlpLayers = SaintArchitecture.Head(1, Options, new IdentityActivation<T>());
        _mlpLayers.RemoveAt(_mlpLayers.Count - 1);
        MLPOutputDimension = _mlpLayers.Count > 0 ? _mlpLayers[^1].GetOutputShape()[^1] : Options.EmbeddingDimension;
    }

    /// <summary>Creates the task's own layer, which reads the head's hidden layers.</summary>
    private protected DenseLayer<T> CreateOutputLayer(int outputs)
    {
        var layer = new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>(), new AiDotNet.Initialization.TorchDefaultInitializationStrategy<T>());
        layer.ResolveShapesOnly([1, MLPOutputDimension]);
        layer.MaterializeParameters();
        return layer;
    }

    /// <summary>
    /// Embeds the features, [rows, features + 1, embedding]: the [CLS] token first, then the categorical features, then the
    /// numerical ones. A missing value (NaN), or every category when no indices are given, gets its feature's "missing" token.
    /// </summary>
    protected Tensor<T> EmbedFeatures(Tensor<T> numericalFeatures, Matrix<int>? categoricalIndices = null)
    {
        int rows = numericalFeatures.Shape[0];
        var table = new List<Tensor<T>>();
        if (NumNumericalFeatures > 0)
            table.Add(TabularMetrics.Flat(numericalFeatures, rows * NumNumericalFeatures).Reshape(rows, NumNumericalFeatures));
        for (int f = 0; f < NumCategoricalFeatures; f++)
        {
            table.Add(categoricalIndices is null
                ? Tensor<T>.CreateDefault([rows, 1], NumOps.FromDouble(double.NaN))
                : Tensor<int>.FromVector(categoricalIndices.GetColumn(f).GetSubVector(0, rows)).Cast<T>().Reshape(rows, 1));
        }
        return _backbone[0].Forward(table.Count == 1 ? table[0] : Engine.TensorConcatenate(table.ToArray(), 1));
    }

    /// <summary>
    /// Performs the forward pass through the SAINT backbone and the hidden layers of the head, which reads the [CLS] token.
    /// </summary>
    protected Tensor<T> ForwardBackbone(Tensor<T> numericalFeatures, Matrix<int>? categoricalIndices = null)
    {
        var tokens = EmbedFeatures(numericalFeatures, categoricalIndices);
        foreach (var layer in _backbone.Skip(1)) tokens = layer.Forward(tokens);
        int rows = tokens.Shape[0], width = tokens.Shape[2];
        var output = Engine.Reshape(Engine.TensorSlice(tokens, [0, 0, 0], [rows, 1, width]), [rows, width]);
        foreach (var layer in _mlpLayers) output = layer.Forward(output);
        return output;
    }

    private IEnumerable<LayerBase<T>> SharedLayers => _backbone.Concat(_mlpLayers);

    /// <summary>
    /// Updates all parameters.
    /// </summary>
    public virtual void UpdateParameters(T learningRate)
    {
        foreach (var layer in SharedLayers) layer.UpdateParameters(learningRate);
    }

    /// <summary>
    /// The live tensors a tape training step updates: the shared layers and the task head.
    /// </summary>
    protected IEnumerable<Tensor<T>> GetTrainableTensors()
    {
        return TabularTraining.LayerTensors(SharedLayers.Concat(GetExtraTrainableLayers().OfType<ILayer<T>>()));
    }

    /// <summary>
    /// One tape training step: gradients of <paramref name="objective"/> over every trainable tensor, then SGD.
    /// </summary>
    /// <returns>The loss before the update.</returns>
    protected T TrainWithTape(Func<Tensor<T>> objective, T learningRate)
    {
        // The dropout works only while training.
        foreach (var layer in SharedLayers) layer.SetTrainingMode(true);
        try
        {
            return TabularTraining.SgdStep(GetTrainableTensors, objective, learningRate);
        }
        finally
        {
            // No ResetState here: it would also start the dropout's draws over, giving every step the same mask.
            foreach (var layer in SharedLayers) layer.SetTrainingMode(false);
        }
    }

    /// <summary>
    /// Resets internal state.
    /// </summary>
    public virtual void ResetState()
    {
        foreach (var layer in SharedLayers) layer.ResetState();
    }
}
