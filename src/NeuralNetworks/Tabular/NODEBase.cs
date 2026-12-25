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
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Base class for NODE (Neural Oblivious Decision Ensembles).
/// </summary>
/// <remarks>
/// <para>
/// NODE uses differentiable oblivious decision trees that can be trained end-to-end:
/// - Each tree uses the same feature at each depth level (oblivious)
/// - Split decisions are soft (differentiable); each has a learned threshold and a learned temperature
/// - The answer is the average of the trees, without a trained layer behind them
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of NODE as making decision trees trainable like neural networks:
///
/// - **Oblivious trees**: At each depth, all nodes split on the same feature.
///   This makes trees faster and more regularized.
/// - **Soft splits**: Instead of "if feature &gt; threshold then go right",
///   we use a smooth function that gradually transitions.
/// - **Ensemble**: Multiple trees vote together for the final answer.
///
/// The result is a model that combines tree interpretability with deep learning power.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class NODEBase<T> : IParameterSource<T>
{
    protected readonly NODEOptions<T> Options;
    protected readonly int NumFeatures;
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    protected IEngine Engine => AiDotNetEngine.Current;

    // Before the trees: when the options ask for it, or when weights of an earlier release that has it were set.
    private FullyConnectedLayer<T>? _featurePreprocessing;

    // The same layer NODENetwork uses.
    private readonly ObliviousTreesLayer<T> _trees;
    private readonly int _outputCount;
    private readonly int _treeOutputCount;

    // The weights of a trained layer that earlier releases had behind the trees; 0 for a subclass that brings its own.
    private readonly int _earlierHeadLength;

    // One value that is always 0, only when the weights would otherwise be as many as those of an earlier release.
    private readonly Tensor<T>? _padding;

    /// <summary>
    /// Gets the tree output dimension.
    /// </summary>
    public int TreeOutputDimension => Options.TreeOutputDimension;

    /// <summary>Built once on first parameter access, then reused.</summary>
    private ParameterComponentRegistry<T>? _parameterRegistry;

    /// <summary>
    /// Extra trainable layers a subclass contributes, folded after the shared backbone.
    /// </summary>
    /// <remarks>
    /// The regression and classification variants add none: their answer is the average of the trees. A subclass
    /// states WHAT it adds and the registry decides where it goes, so count, vector and restore cannot disagree about it.
    /// </remarks>
    protected virtual IEnumerable<IParameterSource<T>> GetExtraTrainableLayers()
        => GeneratedParameterDiscovery.EnumerateDerivedSources<T>(this, typeof(NODEBase<T>));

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
            registry.Register("00000000/preprocessing", _featurePreprocessing);

            registry.Register("00000001/trees", _trees);
            int extraIndex = 0;
            foreach (var extra in GetExtraTrainableLayers())
            {
                if (extra is not null) registry.Register($"00009000/{extraIndex++:D8}", extra);
            }

            if (_padding is { } padding)
                registry.Register("00009999/padding", new TensorCollectionParameterSource<T>(() => new[] { padding }));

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
    /// <remarks>
    /// Weights read from a model of an earlier release are accepted too and give the answers they gave there. Their number
    /// tells them apart. From then on <see cref="GetParameters"/> returns them in the present order.
    /// </remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        long extra = GetExtraTrainableLayers().Where(source => source is not null).Sum(source => source.ParameterCount);
        long present = PresentTreeLength + (_padding?.Length ?? 0) + extra;
        long earlier = EarlierTreeLength + _earlierHeadLength + extra;
        if (!Options.UseFeaturePreprocessing)
        {
            // Preprocessing was on by default in earlier releases, so the weights decide.
            bool preprocessed = parameters.Length == present + PreprocessingLength || parameters.Length == earlier + PreprocessingLength;
            bool plain = parameters.Length == present || parameters.Length == earlier;
            if ((preprocessed || plain) && preprocessed != (_featurePreprocessing is not null))
            {
                _featurePreprocessing = preprocessed ? NewPreprocessing() : null;
                _parameterRegistry = null;
            }
        }

        int before = _featurePreprocessing is null ? 0 : PreprocessingLength;
        ParameterRegistry.SetParameters(parameters.Length == before + earlier ? FromEarlierRelease(parameters, before) : parameters);
    }

    private int PreprocessingLength => checked(NumFeatures * (NumFeatures + 1));

    private int Splits => checked(Options.NumTrees * Options.TreeDepth);

    private int Leaves => checked(Options.NumTrees * Options.NumLeaves);

    private int PresentTreeLength => checked(Splits * (NumFeatures + 2) + Leaves * _treeOutputCount);

    private int EarlierTreeLength => checked(Splits * (NumFeatures + 1) + Leaves * Options.TreeOutputDimension);

    /// <summary>
    /// The weights of an earlier release in the present order, with the same answers. There, one fixed temperature was used
    /// for all splits, and a linear layer followed the average of the trees. The leaf shares of a tree add up to 1, so applying
    /// that layer to the values of every leaf gives the same result.
    /// </summary>
    private Vector<T> FromEarlierRelease(Vector<T> parameters, int before)
    {
        int columns = Options.TreeOutputDimension;
        int at = before + Splits * (NumFeatures + 1);
        var start = parameters.GetSubVector(0, at);
        var answers = Engine.Reshape(Tensor<T>.FromVector(parameters.GetSubVector(at, Leaves * columns)), new[] { Leaves, columns });
        at += Leaves * columns;
        if (_earlierHeadLength > 0)
        {
            var weights = Engine.Reshape(
                Tensor<T>.FromVector(parameters.GetSubVector(at, _outputCount * columns)), new[] { _outputCount, columns });
            var biases = Engine.Reshape(
                Tensor<T>.FromVector(parameters.GetSubVector(at + _outputCount * columns, _outputCount)), new[] { 1, _outputCount });
            answers = Engine.TensorAdd(Engine.TensorMatMul(answers, Engine.TensorTranspose(weights)), biases);
            at += _earlierHeadLength;
            columns = _outputCount;
        }

        if (columns < _treeOutputCount)
            answers = Engine.TensorConcatenate(new[] { answers, new Tensor<T>(new[] { Leaves, _treeOutputCount - columns }) }, axis: 1);
        var logTemperatures = Enumerable.Repeat(NumOps.FromDouble(Math.Log(Options.Temperature)), Splits);
        return new Vector<T>(start.ToArray().Concat(logTemperatures).Concat(answers.ToArray())
            .Concat(parameters.ToArray().Skip(at)).Concat(new T[_padding?.Length ?? 0]).ToArray());
    }

    /// <summary>
    /// Initializes a new instance of the NODEBase class.
    /// </summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="options">Model configuration options.</param>
    protected NODEBase(int numFeatures, NODEOptions<T>? options = null)
        : this(numFeatures, null, options ?? new NODEOptions<T>())
    {
    }

    /// <summary>Initializes a model whose answer is the average of the trees.</summary>
    private protected NODEBase(int numFeatures, int? outputCount, NODEOptions<T> options)
    {
        Options = options;
        // Arm the per-layer initialization seed scope before any layer is built: this model is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights. A null seed falls back to the ambient seed, else leaves
        // initialization unseeded.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Options.Seed);
        NumFeatures = numFeatures;

        if (numFeatures < 1)
        {
            throw new ArgumentException("Number of features must be at least 1", nameof(numFeatures));
        }

        if (outputCount < 1) throw new ArgumentException("The number of outputs must be at least 1", nameof(outputCount));

        // The choice and split functions are the closed-form alpha-entmax cases; other alphas would need the
        // general bisection solver, which has no engine op
        if (Options.EntmaxAlpha != 1.0 && Options.EntmaxAlpha != 1.5 && Options.EntmaxAlpha != 2.0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options), "NODE supports EntmaxAlpha 1.0 (softmax), 1.5 (entmax) or 2.0 (sparsemax).");
        }

        if (Options.UseFeaturePreprocessing) _featurePreprocessing = NewPreprocessing();

        _outputCount = outputCount ?? Options.TreeOutputDimension;
        _treeOutputCount = Math.Max(Options.TreeOutputDimension, _outputCount);
        _earlierHeadLength = outputCount is null ? 0 : checked(_outputCount * (Options.TreeOutputDimension + 1));
        _trees = new ObliviousTreesLayer<T>(numFeatures, Options.NumTrees, Options.TreeDepth, _outputCount, _treeOutputCount,
            Options.EntmaxAlpha, Options.Temperature, Options.InitScale);

        int difference = Math.Abs(PresentTreeLength - EarlierTreeLength - _earlierHeadLength);
        if (difference == 0 || difference == PreprocessingLength) _padding = new Tensor<T>(new[] { 1 });
    }

    private FullyConnectedLayer<T> NewPreprocessing()
        => Options.HiddenVectorActivation is null
            ? new FullyConnectedLayer<T>(NumFeatures, NumFeatures, Options.HiddenActivation ?? new ReLUActivation<T>())
            : FullyConnectedLayer<T>.WithVectorActivation(NumFeatures, NumFeatures, Options.HiddenVectorActivation);

    /// <summary>
    /// Performs the forward pass through the NODE backbone.
    /// </summary>
    /// <param name="features">Input features [batch_size, num_features].</param>
    /// <returns>The average of the trees [batch_size, outputs]; a subclass with its own layers gets all
    /// <see cref="TreeOutputDimension"/> values.</returns>
    protected Tensor<T> ForwardBackbone(Tensor<T> features) => _trees.Forward(Preprocessed(features));

    private Tensor<T> Preprocessed(Tensor<T> features)
    {
        var table = TabularMetrics.Flat(features, features.Shape[0] * NumFeatures).Reshape(features.Shape[0], NumFeatures);
        return _featurePreprocessing is null ? table : _featurePreprocessing.Forward(table);
    }

    /// <summary>
    /// Gets the feature importance scores.
    /// </summary>
    /// <returns>Feature importance scores [num_features].</returns>
    public Vector<T> GetFeatureImportance() => _trees.ColumnWeights().ToVector();

    /// <summary>
    /// Updates all parameters.
    /// </summary>
    public virtual void UpdateParameters(T learningRate)
    {
        _featurePreprocessing?.UpdateParameters(learningRate);
    }

    /// <summary>
    /// The live tensors a tape training step updates: the feature-selection logits, split thresholds, temperatures and leaf responses of every tree, the optional preprocessing layer and a subclass's own layers.
    /// </summary>
    protected IEnumerable<Tensor<T>> GetTrainableTensors()
    {
        var layers = new List<ILayer<T>> { _trees };
        if (_featurePreprocessing is not null) layers.Add(_featurePreprocessing);
        layers.AddRange(GetExtraTrainableLayers().OfType<ILayer<T>>());
        return TabularTraining.LayerTensors(layers);
    }

    /// <summary>
    /// Before the first training step: the thresholds and temperatures of the trees start from the batch. Trees that were
    /// trained or given weights keep theirs.
    /// </summary>
    private protected void StartTreesFrom(Tensor<T> features)
    {
        if (_trees.HasStarted) return;
        using var noGrad = new NoGradScope<T>();
        _trees.StartFromRows(Preprocessed(features));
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
    /// Resets internal state.
    /// </summary>
    public virtual void ResetState()
    {
        _featurePreprocessing?.ResetState();
    }
}
