using AiDotNet.Engines;
using AiDotNet.Attributes;
using System.Collections.Generic;
using AiDotNet.Models.Parameters;
using AiDotNet.LinearAlgebra;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Base implementation of GANDALF (Gated Adaptive Network for Deep Automated Learning of Features).
/// </summary>
/// <remarks>
/// <para>
/// GANDALF (Joseph and Raj 2022) is a stack of Gated Feature Learning Units (GFLUs). Each stage selects features
/// with a learnable softmax mask, transforms them with a GLU, and updates the running representation through a
/// GRU-like gate, so later stages build on earlier feature selections. A linear head (the subclass's) maps the final
/// representation to the prediction, its bias playing the role of the paper's T0. The backbone is the same
/// <see cref="GandalfGFLULayer{T}"/> stack <see cref="GANDALFNetwork{T}"/> uses. (This class used to be a sigmoid
/// gating MLP feeding soft decision trees, a NODE-style ensemble rather than GANDALF.)
/// </para>
/// <para>
/// <b>For Beginners:</b> each stage picks which input features to look at, transforms them, and decides how much of
/// the result to blend into what it has learned so far. The averaged feature masks tell you which features the model
/// relies on (<see cref="GetFeatureImportance"/>).
/// </para>
/// <para>
/// The stage count is <c>max(2, TreeDepth)</c>, the convention <see cref="GANDALFNetwork{T}"/> already uses (its
/// default of 6 is GANDALF's default number of stages). The tree-ensemble options (<c>NumTrees</c>,
/// <c>LeafDimension</c>, <c>Temperature</c>, the gating-MLP sizes) do not apply to the GFLU backbone.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class GANDALFBase<T> : IParameterSource<T>
{
    /// <summary>
    /// Numeric operations helper for type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Hardware-accelerated engine for tensor operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// The model configuration options.
    /// </summary>
    protected readonly GANDALFOptions<T> Options;

    /// <summary>
    /// Number of input features.
    /// </summary>
    protected readonly int NumFeatures;

    // The GFLU stack: per stage a softmax feature mask, a GLU transform and a gated residual update.
    private readonly GandalfGFLULayer<T> _gflu;

    /// <summary>
    /// Gets the number of GFLU stages, <c>max(2, TreeDepth)</c> as in <see cref="GANDALFNetwork{T}"/>.
    /// </summary>
    public int NumStages { get; }

    /// <summary>Built once on first parameter access, then reused.</summary>
    private ParameterComponentRegistry<T>? _parameterRegistry;

    /// <summary>
    /// Extra trainable layers a subclass contributes, folded after the shared backbone.
    /// </summary>
    /// <remarks>
    /// The regression and classification variants share this whole backbone and differ only by a
    /// final projection. Each used to override <see cref="ParameterCount"/> purely to append that
    /// one layer -- and because this base had no GetParameters or SetParameters at all, the head was
    /// COUNTED and never read, never restored and never checkpointed. The count grew; the model that
    /// could be saved did not. Declaring the head here means the subclass states WHAT it adds and
    /// the registry decides where it goes, so count, vector and restore cannot disagree about it.
    /// </remarks>
    protected virtual IEnumerable<IParameterSource<T>> GetExtraTrainableLayers()
        => GeneratedParameterDiscovery.EnumerateDerivedSources<T>(this, typeof(GANDALFBase<T>));

    /// <summary>
    /// The single ordered traversal of this model's parameter-bearing components.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Count, read and restore all derive from THIS, rather than each restating the component list.
    /// Three parallel walks are how a count and a vector come to describe different models: they
    /// agree until someone adds a component to two of them, and nothing reports the disagreement
    /// because the lengths still look plausible. One enumeration makes that unrepresentable.
    /// </para>
    /// <para>
    /// The stable IDs carry a numeric prefix because the registry orders by identity rather than by
    /// the order Register happened to be called -- so the prefix, not the call order, is what pins
    /// serialization order, and it survives a component being added in the middle later.
    /// </para>
    /// </remarks>
    private ParameterComponentRegistry<T> ParameterRegistry
    {
        get
        {
            if (_parameterRegistry is not null) return _parameterRegistry;

            var registry = new ParameterComponentRegistry<T>();
            registry.Register("00000000/gflu", _gflu);
            int extraIndex = 0;
            foreach (var extra in GetExtraTrainableLayers())
            {
                if (extra is not null) registry.Register($"00009000/{extraIndex++:D8}", extra);
            }

            _parameterRegistry = registry;
            return registry;
        }
    }

    /// <inheritdoc cref="GetParameters"/>
    public virtual long ParameterCount => ParameterRegistry.ParameterCount;

    /// <summary>
    /// Reads every parameter in traversal order. <see cref="SetParameters"/> reads it back in the
    /// same order, and <see cref="ParameterCount"/> is the length of what this returns.
    /// </summary>
    public virtual Vector<T> GetParameters() => ParameterRegistry.GetParameters();

    /// <summary>Restores every parameter, in the order <see cref="GetParameters"/> emitted them.</summary>
    public virtual void SetParameters(Vector<T> parameters) => ParameterRegistry.SetParameters(parameters);

    /// <summary>
    /// Initializes a new instance of the GANDALFBase class.
    /// </summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="options">Model configuration options.</param>
    protected GANDALFBase(int numFeatures, GANDALFOptions<T>? options = null)
    {
        NumOps = MathHelper.GetNumericOperations<T>();
        Options = options ?? new GANDALFOptions<T>();
        // Arm the per-layer initialization seed scope before any layer is built: this model is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights. A null seed falls back to the ambient seed, else leaves
        // initialization unseeded.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Options.Seed);
        NumFeatures = numFeatures;

        // GANDALFNetwork's stage-count convention (LayerHelper.CreateDefaultGANDALFLayers), so every GANDALF entry
        // point builds the same backbone for the same options.
        NumStages = Math.Max(2, Options.TreeDepth);
        _gflu = new GandalfGFLULayer<T>(numFeatures, NumStages);
    }

    /// <summary>
    /// The GFLU backbone: the final <c>[batch, numFeatures]</c> representation the subclass head reads.
    /// </summary>
    /// <param name="features">Input features [batch_size, num_features].</param>
    /// <returns>The GFLU representation [batch_size, num_features].</returns>
    protected Tensor<T> ForwardBackbone(Tensor<T> features)
    {
        int batchSize = features.Shape[0];
        return _gflu.Forward(Engine.Reshape(features, new[] { batchSize, NumFeatures }));
    }

    /// <summary>
    /// Computes the scalar objective's gradients on the tape and applies one SGD step to every
    /// trainable tensor: the GFLU stack (mask logits and its linear sub-layers) and the subclass head.
    /// </summary>
    /// <param name="objective">Computes the batch-averaged scalar loss through differentiable engine operations.</param>
    /// <param name="learningRate">Step size applied to the computed gradients.</param>
    /// <returns>The loss before updating the model.</returns>
    private protected T TrainWithTape(Func<Tensor<T>> objective, T learningRate)
    {
        List<Tensor<T>> CollectParameters()
        {
            var parameters = new List<Tensor<T>>();
            // The GFLU's mask logits and its nested linear sub-layers.
            parameters.AddRange(TabularTraining.LayerTensors(new ILayer<T>[] { _gflu }));
            foreach (var layer in GetExtraTrainableLayers().OfType<ITrainableLayer<T>>())
                parameters.AddRange(layer.GetTrainableParameters());
            return parameters;
        }

        List<Tensor<T>>? collected = null;
        try
        {
            // The objective already averages over the batch; do not divide its gradients again.
            return AiDotNet.Training.TapeTrainingStepper<T>.EagerSgdObjectiveStep(
                () => collected = CollectParameters(), objective, learningRate);
        }
        finally
        {
            foreach (var parameter in (collected ?? CollectParameters()).Distinct())
                Engine.InvalidatePersistentTensor(parameter);
            ResetState();
        }
    }

    /// <summary>
    /// Updates the backbone's parameters with their stored gradients.
    /// </summary>
    public virtual void UpdateParameters(T learningRate) => _gflu.UpdateParameters(learningRate);

    /// <summary>
    /// Resets the backbone's internal state.
    /// </summary>
    public virtual void ResetState() => _gflu.ResetState();

    /// <summary>
    /// GANDALF's feature importance: the GFLU feature masks averaged over the stages (Joseph and Raj 2022, sec. 3.3),
    /// one weight per input feature, summing to 1.
    /// </summary>
    /// <param name="features">Unused: the masks are learned per feature, not per sample. Kept so callers that pass
    /// their data keep working.</param>
    /// <returns>Feature importance [num_features].</returns>
    public Vector<T> GetFeatureImportance(Tensor<T> features) => _gflu.FeatureImportance().ToVector();
}
