using System;
using System.Collections.Generic;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;

using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// TabM ensemble MLP (Gorishniy et al. 2024, "TabM: Advancing Tabular Deep Learning with
/// Parameter-Efficient Ensembling"): an MLP whose linear layers are <see cref="BatchEnsembleLayer{T}"/>
/// (k members sharing one weight matrix via per-member rank-1 r/s adapters) and whose output layer has separate
/// weights for each member. The input is tiled once across the k members, each member runs through the full MLP, and
/// the per-member predictions are averaged into a single output.
/// </summary>
/// <remarks>
/// <para>
/// Implemented as one composite layer (held in a model's <c>Layers</c> list like any other layer).
/// The batch is expanded to <c>[batch * k, .]</c> once by the first BatchEnsemble layer; subsequent
/// layers use <see cref="BatchEnsembleLayer{T}.ForwardExpanded"/> so the member axis persists without
/// re-tiling, and the final layer's <see cref="BatchEnsembleLayer{T}.AverageMembers"/> collapses it.
/// All sub-layers are registered via <see cref="LayerBase{T}.RegisterSubLayer"/> and the forward is
/// all tape-recorded Engine ops, so gradients flow to every member's adapters and the shared weights.
/// Feature count adapts to the fed input width via a rebuild. Output: <c>[batch, outputDim]</c>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// Tabular MLP: a flat [Batch, Features] table in, one prediction row per sample out. Roles taken from
// ForwardTraced, which reads the feature width off the LAST axis and reshapes to [batch, _numFeatures].
//
// Rank 2 only, and batch is NOT optional even though a rank-1 input runs. The rank-1 path sets
// batch = 1 and still returns a rank-2 [1, outputDim] - so it is a rank-CHANGING case, not the
// batch-elided form BatchOptional describes, and folding it in would have the contract promise a
// rank-1 output this layer never produces.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabMEnsembleLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int[] _hiddenDimensions;
    private readonly int _outputDim;
    private readonly int _numMembers;
    private readonly double _dropoutRate;
    private readonly bool _useBias;
    private readonly double _rankInitScale;
    private readonly int _featureEmbeddingDimension;
    private readonly bool _earlierLayout;

    private int _numFeatures = -1;
    private bool _built;
    private BatchEnsembleLayer<T>[]? _ensembleLayers;
    private DropoutLayer<T>[] _dropoutLayers = Array.Empty<DropoutLayer<T>>();

    // [features, embedding]: each feature times its own learned row; null when the features are used directly.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T>? _featureEmbeddings;

    /// <summary>
    /// Initializes a new <see cref="TabMEnsembleLayer{T}"/>.
    /// </summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="hiddenDimensions">Hidden layer widths of the MLP.</param>
    /// <param name="outputDim">Output dimension (per-member prediction width, averaged at the end).</param>
    /// <param name="numMembers">Number of ensemble members (k); 32 in the paper.</param>
    /// <param name="dropoutRate">The part of each hidden layer's outputs that is dropped while training.</param>
    /// <param name="useBias">Whether each member adds a bias in every layer.</param>
    /// <param name="rankInitScale">Half width of the noise around the paper's starting scalings; 0 starts as in the paper.</param>
    /// <param name="featureEmbeddingDimension">Width of a learned linear embedding per feature; 0 uses the features directly.</param>
    public TabMEnsembleLayer(
        int numFeatures,
        int[] hiddenDimensions,
        int outputDim,
        int numMembers = 32,
        double dropoutRate = 0,
        bool useBias = true,
        double rankInitScale = 0,
        int featureEmbeddingDimension = 0)
        : this(numFeatures, hiddenDimensions, outputDim, numMembers, dropoutRate, useBias, rankInitScale,
            featureEmbeddingDimension, earlierLayout: false)
    {
    }

    /// <summary>Creates the layer with everything that a copy or a saved file needs to rebuild it.</summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="hiddenDimensions">Hidden layer widths of the MLP.</param>
    /// <param name="outputDim">Output dimension.</param>
    /// <param name="numMembers">Number of ensemble members (k).</param>
    /// <param name="dropoutRate">The part of each hidden layer's outputs that is dropped while training.</param>
    /// <param name="useBias">Whether each member adds a bias in every layer.</param>
    /// <param name="rankInitScale">Half width of the noise around the paper's starting scalings.</param>
    /// <param name="featureEmbeddingDimension">Width of a learned linear embedding per feature; 0 for none.</param>
    /// <param name="earlierLayout">
    /// Whether to build the layer as earlier versions did, with one output layer and one bias shared by all members, so that
    /// weights saved by them fit and give the same answers.
    /// </param>
    internal TabMEnsembleLayer(
        [LayerState] int numFeatures, [LayerState] int[] hiddenDimensions, [LayerState] int outputDim, [LayerState] int numMembers,
        [LayerState] double dropoutRate, [LayerState] bool useBias, [LayerState] double rankInitScale,
        [LayerState] int featureEmbeddingDimension, [LayerState] bool earlierLayout)
        : base(new[] { numFeatures }, new[] { outputDim })
    {
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (outputDim <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim));
        if (numMembers <= 0) throw new ArgumentOutOfRangeException(nameof(numMembers));
        if (!(dropoutRate >= 0 && dropoutRate < 1)) throw new ArgumentOutOfRangeException(nameof(dropoutRate));
        if (!(rankInitScale >= 0)) throw new ArgumentOutOfRangeException(nameof(rankInitScale));
        if (featureEmbeddingDimension < 0) throw new ArgumentOutOfRangeException(nameof(featureEmbeddingDimension));

        _hiddenDimensions = hiddenDimensions ?? Array.Empty<int>();
        _outputDim = outputDim;
        _numMembers = numMembers;
        _dropoutRate = dropoutRate;
        _useBias = useBias;
        _rankInitScale = rankInitScale;
        _featureEmbeddingDimension = featureEmbeddingDimension;
        _earlierLayout = earlierLayout;

        BuildComponents(numFeatures);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Hand-written because the feature width is replaced rather than carried. From
    /// <c>BuildComponents</c>: the MLP widths are <c>[numFeatures, hidden..., _outputDim]</c> and it
    /// resolves <c>ResolveShapes(new[] { numFeatures }, new[] { _outputDim })</c>; <c>ForwardTraced</c>
    /// then returns <c>AverageMembers(current)</c>, the per-member predictions collapsed to a single
    /// <c>[batch, outputDim]</c> row block, as the type's own summary states.
    /// </para>
    /// <para>
    /// The ensemble's member axis never appears in the contract, and that is correct rather than an
    /// omission: the k members are tiled INTO the batch axis by the first
    /// <c>BatchEnsembleLayer&lt;T&gt;</c> and averaged back out by the last, so the expansion to
    /// <c>[batch * k, .]</c> lives entirely inside this layer's forward and is invisible at its edges.
    /// </para>
    /// <para>
    /// <c>Fixed(_outputDim)</c> is read off the constructor argument, and it survives the rebuild path:
    /// <c>BuildComponents</c> re-derives every width when the first input has another width, but
    /// <c>_outputDim</c> is readonly and is re-used unchanged. The input width is the only thing that
    /// adapts.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2 || _outputDim <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputDim)),
        };
    }

    private void BuildComponents(int numFeatures)
    {
        // On a rebuild (the fed input width differs from the eager ctor build), unregister the
        // previous BatchEnsemble sub-layers before creating new ones. RegisterSubLayer only
        // appends, so without this a width change would leave stale children in the registry —
        // inflating ParameterCount / GetParameters ordering and the optimizer's update walk.
        if (_built && _ensembleLayers is not null)
        {
            foreach (var l in _ensembleLayers) UnregisterSubLayer(l);
            foreach (var l in _dropoutLayers) UnregisterSubLayer(l);
        }

        _numFeatures = numFeatures;

        // Layer widths: [numFeatures, hidden..., outputDim].
        int embedding = _featureEmbeddingDimension;
        var dims = new List<int> { embedding > 0 ? numFeatures * embedding : numFeatures };
        dims.AddRange(_hiddenDimensions);
        dims.Add(_outputDim);

        _ensembleLayers = new BatchEnsembleLayer<T>[dims.Count - 1];
        for (int l = 0; l < _ensembleLayers.Length; l++)
        {
            // As in the paper: random signs in the first layer make the members different, and only the last layer has
            // separate weights for each member.
            _ensembleLayers[l] = _earlierLayout
                ? new BatchEnsembleLayer<T>(dims[l], dims[l + 1], _numMembers)
                : new BatchEnsembleLayer<T>(dims[l], dims[l + 1], _numMembers, _useBias, _rankInitScale,
                    signColumns: l == 0 ? Math.Max(1, embedding) : 0, ownWeights: l == _ensembleLayers.Length - 1, sharedBias: false);
            RegisterSubLayer(_ensembleLayers[l]);
        }

        _dropoutLayers = _dropoutRate > 0
            ? _hiddenDimensions.Select(_ => new DropoutLayer<T>(_dropoutRate)).ToArray()
            : Array.Empty<DropoutLayer<T>>();
        foreach (var dropout in _dropoutLayers) RegisterSubLayer(dropout);

        if (embedding > 0)
        {
            var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
            _featureEmbeddings = new Tensor<T>(new[] { numFeatures, embedding });
            new Initialization.TorchDefaultInitializationStrategy<T>(random).InitializeWeights(_featureEmbeddings, embedding, embedding);
        }

        ResolveShapes(new[] { numFeatures }, new[] { _outputDim });
        _built = true;
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => AverageMembers(ForwardMembers(input));

    /// <summary>Whether this layer came from a file saved before each member had its own output weights.</summary>
    internal bool HasEarlierLayout => _earlierLayout;

    /// <summary>The mean over the members of <c>[batch * members, columns]</c>.</summary>
    internal Tensor<T> AverageMembers(Tensor<T> answers)
        => Engine.ReduceMean(
            Engine.Reshape(answers, new[] { answers.Shape[0] / _numMembers, _numMembers, answers.Shape[1] }), new[] { 1 }, keepDims: false);

    /// <summary>Repeats each row of a target for every member, in the order of <see cref="ForwardMembers"/>.</summary>
    internal Tensor<T> RepeatForMembers(Tensor<T> target, int batch)
    {
        int columns = target.Length / batch;
        var tiled = Engine.TensorTile(Engine.Reshape(target, new[] { batch, 1, columns }), new[] { 1, _numMembers, 1 });
        return Engine.Reshape(tiled, target.Rank == 1 ? new[] { batch * _numMembers } : new[] { batch * _numMembers, columns });
    }

    /// <summary>The answer of every member, <c>[batch * members, outputDim]</c>; member m of row b is row b * members + m.</summary>
    internal Tensor<T> ForwardMembers(Tensor<T> input)
    {
        int features = input.Shape[input.Rank - 1];
        if (MustBuildForWidth(_built, _numFeatures, features))
        {
            BuildComponents(features);
        }

        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        var x = Engine.Reshape(input, new[] { batch, _numFeatures });
        if (_featureEmbeddings is not null)
        {
            int embedding = _featureEmbeddingDimension;
            var values = Engine.TensorTile(Engine.Reshape(x, new[] { batch, _numFeatures, 1 }), new[] { 1, 1, embedding });
            var rows = Engine.TensorTile(Engine.Reshape(_featureEmbeddings, new[] { 1, _numFeatures, embedding }), new[] { batch, 1, 1 });
            x = Engine.Reshape(Engine.TensorMultiply(values, rows), new[] { batch, _numFeatures * embedding });
        }

        // First layer tiles the batch across members ([batch, F] -> [batch*k, h0]); subsequent
        // layers run member-aware on the already-expanded batch with a ReLU between layers.
        var current = (_ensembleLayers ?? throw new InvalidOperationException("_ensembleLayers is null where it is required."))[0].Forward(x);
        for (int l = 1; l < _ensembleLayers.Length; l++)
        {
            current = Engine.ReLU(current);
            if (_dropoutLayers.Length > 0) current = _dropoutLayers[l - 1].Forward(current);
            current = _ensembleLayers[l].ForwardExpanded(current);
        }

        // TabMNetwork calls this directly, past Forward, which would note it.
        if (!IsInferringShapes) WeightsInUse = true;
        return current;
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        foreach (var sub in GetSubLayers()) sub.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var sub in GetSubLayers()) sub.ResetState();
    }

    /// <inheritdoc/>
    internal override Dictionary<string, string> GetMetadata()
    {
        var m = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        m["OutputDim"] = _outputDim.ToString(inv);
        m["NumMembers"] = _numMembers.ToString(inv);
        m["HiddenDimensions"] = string.Join(",", _hiddenDimensions);
        m["DropoutRate"] = _dropoutRate.ToString("R", inv);
        m["UseBias"] = _useBias.ToString(inv);
        m["RankInitScale"] = _rankInitScale.ToString("R", inv);
        m["FeatureEmbeddingDimension"] = _featureEmbeddingDimension.ToString(inv);
        m["MemberOutputs"] = _earlierLayout ? "Shared" : "Separate";
        return m;
    }
}
