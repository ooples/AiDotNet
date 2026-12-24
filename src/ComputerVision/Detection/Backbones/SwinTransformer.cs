using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

using System.Linq;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// Swin Transformer backbone for hierarchical vision transformer feature extraction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Reference: Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Swin Transformer: Hierarchical Vision Transformer using Shifted Windows",
    "https://arxiv.org/abs/2103.14030",
    Year = 2021,
    Authors = "Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class SwinTransformer<T> : NeuralNetworkBase<T>, IDetectionBackbone<T>
{

    private readonly PatchEmbeddingBlock<T> _patchEmbed;
    private readonly List<SwinStage<T>> _stages;
    private readonly int _firstNormalizedStage;
    private readonly List<SwinLayerNorm<T>> _outputNorms = new List<SwinLayerNorm<T>>();
    private readonly SwinVariant _variant;
    private readonly int _embedDim;
    private readonly int _windowSize;
    private readonly int _inChannels;

    public bool IsFrozen { get; private set; }
    public string Name => $"Swin-{_variant}";
    /// <inheritdoc />
    public IReadOnlyList<int> OutputChannels { get; }
    /// <inheritdoc />
    public IReadOnlyList<int> Strides => new[] { 4, 8, 16, 32 };

    /// <summary>
    /// Creates a new Swin Transformer backbone.
    /// </summary>
    public SwinTransformer(SwinTransformerOptions? options = null)
        : base(DetectionBackboneArchitecture<T>.Create((options ??= new SwinTransformerOptions()).InChannels, options.Seed),
              new MeanSquaredErrorLoss<T>())
    {
        options.Validate();
        _variant = options.Variant;
        _windowSize = options.WindowSize;
        _inChannels = options.InChannels;
        _stages = new List<SwinStage<T>>();

        var (embedDim, depths, numHeads) = GetVariantConfig(options.Variant);
        _embedDim = embedDim;

        var outputChannels = new int[4];
        for (int i = 0; i < 4; i++) outputChannels[i] = embedDim * (1 << i);
        OutputChannels = outputChannels;

        _firstNormalizedStage = options.FirstNormalizedStage ?? 4;
        bool detection = options.FirstNormalizedStage is not null;
        _patchEmbed = new PatchEmbeddingBlock<T>(patchSize: 4, embedDim: embedDim, detection);

        // Stage i runs its blocks at embedDim * 2^i; stages 2-4 open with the patch merge that doubles the width
        // (Liu et al. 2021, Fig. 3; transformers SwinStage merges at the end of the previous stage, which is the same
        // computation). Building each stage at the pre-merge width and merging after its blocks ran Swin-T's blocks at
        // 96, 96, 192, 384 and never ran a block on the 1/32, 768-channel map.
        int firstBlock = 0, lastBlock = depths.Sum() - 1;
        for (int i = 0; i < 4; i++)
        {
            int first = firstBlock;
            _stages.Add(new SwinStage<T>(outputChannels[i], depths[i], numHeads[i], options.WindowSize, mergeFirst: i > 0,
                block => options.StochasticDepthRate * (first + block) / lastBlock, detection));
            firstBlock += depths[i];
            if (i >= _firstNormalizedStage) _outputNorms.Add(new SwinLayerNorm<T>(outputChannels[i]));
        }
    }

    private static (int embedDim, int[] depths, int[] numHeads) GetVariantConfig(SwinVariant variant) => variant switch
    {
        SwinVariant.SwinTiny => (96, new[] { 2, 2, 6, 2 }, new[] { 3, 6, 12, 24 }),
        SwinVariant.SwinSmall => (96, new[] { 2, 2, 18, 2 }, new[] { 3, 6, 12, 24 }),
        SwinVariant.SwinBase => (128, new[] { 2, 2, 18, 2 }, new[] { 4, 8, 16, 32 }),
        SwinVariant.SwinLarge => (192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }),
        _ => (96, new[] { 2, 2, 6, 2 }, new[] { 3, 6, 12, 24 })
    };

    /// <inheritdoc />
    public List<Tensor<T>> ExtractFeatures(Tensor<T> input)
    {
        // Accept both batched [N, C, H, W] and unbatched [C, H, W] image input. The patch
        // embedding (a Conv2D) and the input.Shape[2]/[3] reads below require 4D NCHW; an
        // unbatched [C, H, W] tensor (e.g. a single image, which is what the model-family test
        // harness feeds) otherwise indexes past the end of the shape inside
        // PatchEmbeddingBlock.Forward. Promote rank-3 to a batch of 1 so both ranks work.
        input = EnsureBatchedNchw(input);

        // CodeRabbit-1491.thread1: do NOT recover (H, W) from seqLen — for rectangular grids
        // seqLen is ambiguous (e.g. 160×88 and 128×110 both have seqLen=14080, but choosing
        // the wrong one shuffles the token order and corrupts both PatchMerging and the
        // ReshapeToFeatureMap output). Compute the true (H, W) once from the input shape and
        // the patch-embed stride, then thread it through every stage explicitly. After each
        // stage's optional patch-merge step the dimensions halve (with odd-side pad-up to
        // even, matching PyTorch SwinTransformer's F.pad), and we forward the updated dims
        // to the next stage's blocks + merge.
        if (input.Shape[2] % PatchEmbeddingStride != 0 || input.Shape[3] % PatchEmbeddingStride != 0)
        {
            throw new ArgumentException(
                $"Input H={input.Shape[2]} W={input.Shape[3]} must be divisible by the patch-embed " +
                $"stride ({PatchEmbeddingStride}). Pad or resize the input before passing it to SwinTransformer.",
                nameof(input));
        }
        int height = input.Shape[2] / PatchEmbeddingStride;
        int width = input.Shape[3] / PatchEmbeddingStride;

        var features = new List<Tensor<T>>();
        var x = _patchEmbed.Forward(input);
        for (int i = 0; i < _stages.Count; i++)
        {
            x = _stages[i].Forward(x, height, width, out height, out width);
            var normalized = i >= _firstNormalizedStage ? _outputNorms[i - _firstNormalizedStage].Forward(x) : x;
            var featureMap = ReshapeToFeatureMap(normalized, height, width, i);
            features.Add(featureMap);
        }
        return features;
    }

    /// <summary>
    /// Patch-embedding stride. Mirrors the <c>patchSize: 4</c> argument passed to
    /// <see cref="PatchEmbeddingBlock{T}"/> below. Kept as a named constant so the
    /// <see cref="ExtractFeatures"/> dim-threading path stays in sync if the patch
    /// size ever moves to a config field.
    /// </summary>
    private const int PatchEmbeddingStride = 4;

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> GetFeatureMaps(Tensor<T> input) => ExtractFeatures(input);

    /// <summary>
    /// Normalizes an image tensor to batched NCHW. A rank-4 <c>[N, C, H, W]</c> tensor is
    /// returned unchanged; a rank-3 <c>[C, H, W]</c> tensor is promoted to <c>[1, C, H, W]</c>
    /// so single-image callers (and the model-family test harness) work without a batch axis.
    /// Any other rank is rejected with a clear message rather than failing deep in the conv.
    /// </summary>
    private static Tensor<T> EnsureBatchedNchw(Tensor<T> input)
    {
        if (input.Shape.Length == 4) return input;
        if (input.Shape.Length == 3)
            return input.Reshape(new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] });
        throw new ArgumentException(
            $"SwinTransformer expects a [C, H, W] or [N, C, H, W] image tensor, but got a rank-" +
            $"{input.Shape.Length} tensor with shape [{string.Join(", ", input.Shape.ToArray())}].",
            nameof(input));
    }

    private Tensor<T> ReshapeToFeatureMap(Tensor<T> x, int height, int width, int stageIdx)
    {
        int batch = x.Shape[0];
        int seqLen = x.Shape[1];
        int dim = x.Shape[2];

        // (height, width) is threaded explicitly from ExtractFeatures so we avoid the
        // ambiguous seqLen → (H, W) factorization that would silently mis-tile rectangular
        // grids (see ExtractFeatures comment). Validate the contract here so a future caller
        // can't pass mismatched dims unnoticed.
        if (height * width != seqLen)
        {
            throw new ArgumentException(
                $"Stage {stageIdx} feature map: (height={height} × width={width}) = {height * width} " +
                $"does not match the stage output's sequence length {seqLen}.",
                nameof(height));
        }

        return CvTensorOps<T>.UnflattenSpatial(x, height, width);
    }

    // Most-square factor pair (H >= W) of seqLen, or (0, 0) if seqLen <= 0.
    private static (int H, int W) SwinFactorizeMostSquare(int seqLen)
    {
        for (int candidate = (int)Math.Sqrt(seqLen); candidate >= 1; candidate--)
            if (seqLen % candidate == 0) return (seqLen / candidate, candidate);
        return (0, 0);
    }

    // ParameterCount is NOT overridden. It folds the same enumeration GetParameters
    // does -- Layers, then GetExtraTrainableLayers() -- so the two cannot disagree. The
    // override that was here summed the stem and blocks through GetParameterCount(),
    // a SEPARATE source, and once the vector started folding the base enumeration the
    // two drifted apart immediately.

    /// <inheritdoc />
    public void WriteParameters(BinaryWriter writer)
    {
        writer.Write((int)_variant);
        writer.Write(_embedDim);
        writer.Write(_windowSize);
        writer.Write(_stages.Count);
        _patchEmbed.WriteParameters(writer);
        foreach (var stage in _stages) stage.WriteParameters(writer);
        foreach (var norm in _outputNorms) norm.WriteParameters(writer);
    }

    /// <inheritdoc />
    public void ReadParameters(BinaryReader reader)
    {
        var variant = (SwinVariant)reader.ReadInt32();
        int embedDim = reader.ReadInt32();
        int windowSize = reader.ReadInt32();
        int stageCount = reader.ReadInt32();

        if (variant != _variant)
            throw new InvalidOperationException($"SwinTransformer variant mismatch: expected {_variant}, got {variant}.");
        if (embedDim != _embedDim)
            throw new InvalidOperationException($"SwinTransformer embed dim mismatch: expected {_embedDim}, got {embedDim}.");
        if (windowSize != _windowSize)
            throw new InvalidOperationException($"SwinTransformer window size mismatch: expected {_windowSize}, got {windowSize}.");
        if (stageCount != _stages.Count)
            throw new InvalidOperationException($"SwinTransformer stage count mismatch: expected {_stages.Count}, got {stageCount}.");

        _patchEmbed.ReadParameters(reader);
        foreach (var stage in _stages) stage.ReadParameters(reader);
        foreach (var norm in _outputNorms) norm.ReadParameters(reader);
    }

    /// <summary>Loads the weights of the authors' network, under its names.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        _patchEmbed.LoadTorchWeights(source, "patch_embed");
        for (int i = 0; i < _stages.Count; i++)
            _stages[i].LoadTorchWeights(source, $"layers.{i}", mergePrefix: $"layers.{i - 1}.downsample");
        for (int i = 0; i < _outputNorms.Count; i++)
            _outputNorms[i].LoadTorchWeights(source, $"norm{_firstNormalizedStage + i}");
    }

    /// <summary>
    /// The weights of the first <paramref name="count"/> of five parts: the patch embedding, then the stages, each with the merge
    /// that opens it and the norm of its feature map.
    /// </summary>
    internal IEnumerable<Tensor<T>> FirstLayers(int count)
    {
        if (count < 1) return Array.Empty<Tensor<T>>();
        var layers = _patchEmbed.EnumerateLayers().Concat(_stages.Take(count - 1).SelectMany(stage => stage.EnumerateLayers()));
        return layers.SelectMany(layer => TensorModelTrainer<T>.TrainableTensors((AiDotNet.Models.Parameters.IParameterChunkSource<T>)layer))
            .Concat(_patchEmbed.ExtraParameterTensors())
            .Concat(_stages.Take(count - 1).SelectMany(stage => stage.ExtraParameterTensors()))
            .Concat(_outputNorms.Take(Math.Max(0, count - 1 - _firstNormalizedStage)).SelectMany(norm => norm.ParameterTensors()));
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var stage in _stages) stage.SetTrainingMode(isTraining);
    }

    public virtual void Freeze() => IsFrozen = true;
    public virtual void Unfreeze() => IsFrozen = false;
    public (int Height, int Width) GetExpectedInputSize() => (640, 640);

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var features = ExtractFeatures(input);
        if (features.Count == 0)
            throw new InvalidOperationException(
                $"{GetType().Name}.ExtractFeatures returned no feature maps.");
        return features[features.Count - 1];
    }

    /// <summary>
    /// Exposes the per-stage hierarchical feature maps as named activations.
    /// </summary>
    /// <remarks>
    /// Swin composes its patch-embed / stage blocks internally rather than through the
    /// base <see cref="NeuralNetworkBase{T}.Layers"/> list (<see cref="InitializeLayers"/>
    /// is intentionally empty for a detection backbone), so the base implementation — which
    /// walks <c>Layers</c> — would return an empty map. Override it to surface the stage
    /// feature pyramid (one entry per stage, coarsest-to-finest strides), which is exactly
    /// what a backbone contributes to a detector's FPN and what interpretability/inference
    /// tooling expects from <see cref="GetNamedLayerActivations"/>.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var activations = new Dictionary<string, Tensor<T>>();
        var features = ExtractFeatures(input);
        for (int i = 0; i < features.Count; i++)
        {
            activations[$"Stage_{i}"] = features[i];
        }
        return activations;
    }

    protected override void InitializeLayers() { }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T>
    {
        Name = Name,
        AdditionalInfo = new Dictionary<string, object>
        {
            ["BackboneName"] = Name,
            ["OutputChannels"] = OutputChannels,
            ["Strides"] = Strides
        }
    };




    /// <inheritdoc />
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters) =>
        throw new NotSupportedException(
            $"{GetType().Name}: WithParameters(Vector<T>) is unsupported on backbones.");

    /// <summary>
    /// Registers the Swin weights that are not layers: every block's two layer norms and its
    /// relative-position bias table.
    /// </summary>
    /// <remarks>
    /// The generated registration follows the <c>EnumerateLayers()</c> convention, which yields only
    /// <c>LayerBase</c> instances, so these tensors were outside the parameter registry - never saved,
    /// cloned, or trained. They are exposed as live tensors so a tape-based step updates the real ones.
    /// </remarks>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        // A method group, not a lambda over _stages: the registration scan links every member named in
        // this call to the registered source, and _stages would then be classified as trainable state
        // the state registry must persist -- which it cannot for List<SwinStage<T>> (ADN0062), and must
        // not, since this source and the generated layer registration already own every tensor in it.
        RegisterParameterComponent(new AiDotNet.Models.Parameters.TensorListParameterSource<T>(StageParameterTensors));
    }

    private List<Tensor<T>> StageParameterTensors()
        => _patchEmbed.ExtraParameterTensors().Concat(_stages.SelectMany(stage => stage.ExtraParameterTensors()))
            .Concat(_outputNorms.SelectMany(norm => norm.ParameterTensors())).ToList();
}

/// <summary>
/// Swin Transformer variant enumeration.
/// </summary>
public enum SwinVariant
{
    /// <summary>Swin-Tiny: ~28M parameters.</summary>
    SwinTiny,
    /// <summary>Swin-Small: ~50M parameters.</summary>
    SwinSmall,
    /// <summary>Swin-Base: ~88M parameters.</summary>
    SwinBase,
    /// <summary>Swin-Large: ~197M parameters.</summary>
    SwinLarge
}

/// <summary>How the layers of a Swin block start and load.</summary>
internal static class SwinInitialization<T>
{
    /// <summary>PyTorch's default weights, which the authors' detection code starts from, or null for the layer's own.</summary>
    internal static IInitializationStrategy<T>? Create(bool torchDefaults)
        => torchDefaults ? new TorchDefaultInitializationStrategy<T>(LayerInitializationSeedScope.NextRandom()) : null;

    /// <summary>Loads an <c>nn.Linear</c>.</summary>
    internal static void Load(TorchTensorSource source, DenseLayer<T> layer, string prefix, int inputs, int outputs, bool bias = true)
        => AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(AiDotNetEngine.Current, layer, inputs, outputs,
            source.Read(prefix + ".weight", new[] { outputs, inputs }), bias ? source.Read(prefix + ".bias", new[] { outputs }) : null);
}

/// <summary>
/// Patch embedding layer that converts image to sequence of patches.
/// </summary>
internal class PatchEmbeddingBlock<T>
{


    /// <summary>The trainable layers this type owns, in forward order.</summary>
    internal IEnumerable<LayerBase<T>> EnumerateLayers()
    {
        yield return _proj;
    }

    private readonly ConvolutionalLayer<T> _proj;
    private readonly SwinLayerNorm<T> _norm;
    private readonly int _patchSize;

    /// <param name="torchDefaults">Whether the projection starts from PyTorch's default weights.</param>
    public PatchEmbeddingBlock(int patchSize, int embedDim, bool torchDefaults = false)
    {
        _patchSize = patchSize;
        _proj = new ConvolutionalLayer<T>(outputDepth: embedDim, kernelSize: patchSize, stride: patchSize, padding: 0,
            initializationStrategy: SwinInitialization<T>.Create(torchDefaults));
        _norm = new SwinLayerNorm<T>(embedDim);
    }

    /// <summary>The 4x4 projection, flattened to tokens and layer-normalized (Swin's patch embedding norm).</summary>
    public Tensor<T> Forward(Tensor<T> input) => _norm.Forward(CvTensorOps<T>.FlattenSpatial(_proj.Forward(input)));

    public long GetParameterCount() => _proj.ParameterCount + _norm.GetParameterCount();

    public void WriteParameters(BinaryWriter writer)
    {
        BackboneSerialization.WriteLayerParameters(writer, _proj);
        _norm.WriteParameters(writer);
    }

    public void ReadParameters(BinaryReader reader)
    {
        BackboneSerialization.ReadLayerParameters(reader, _proj);
        _norm.ReadParameters(reader);
    }

    /// <summary>Loads the authors' embedding.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        YoloTorchWeights.Conv2d(source, _proj, prefix + ".proj");
        _norm.LoadTorchWeights(source, prefix + ".norm");
    }

    /// <summary>The embedding LayerNorm's gamma and beta.</summary>
    internal IEnumerable<Tensor<T>> ExtraParameterTensors() => _norm.ParameterTensors();
}

/// <summary>
/// A stage in Swin Transformer containing multiple transformer blocks.
/// </summary>
internal class SwinStage<T>
{


    /// <summary>The trainable layers this type owns, in forward order.</summary>
    internal IEnumerable<LayerBase<T>> EnumerateLayers()
    {
        if (_patchMerge is not null)
        {
            foreach (var l in _patchMerge.EnumerateLayers()) yield return l;
        }
        foreach (var b in _blocks)
        {
            foreach (var l in b.EnumerateLayers()) yield return l;
        }
    }

    private readonly List<SwinTransformerBlock<T>> _blocks;
    private readonly PatchMergingBlock<T>? _patchMerge;
    private readonly int _dim;
    private readonly int _depth;

    /// <param name="dim">The width the stage's blocks run at.</param>
    /// <param name="depth">Number of blocks.</param>
    /// <param name="numHeads">Attention heads per block.</param>
    /// <param name="windowSize">Window edge.</param>
    /// <param name="mergeFirst">Whether the stage opens with a patch merge from <c>dim / 2</c> to <paramref name="dim"/>.</param>
    /// <param name="skipRate">Each block's stochastic depth rate; null for none.</param>
    /// <param name="detection">Whether to build the network of the authors' detection code.</param>
    public SwinStage(int dim, int depth, int numHeads, int windowSize, bool mergeFirst, Func<int, double>? skipRate = null, bool detection = false)
    {
        _dim = dim;
        _depth = depth;
        _blocks = new List<SwinTransformerBlock<T>>();
        for (int i = 0; i < depth; i++)
        {
            bool shiftWindows = i % 2 == 1;
            _blocks.Add(new SwinTransformerBlock<T>(dim, numHeads, windowSize,
                shiftSize: shiftWindows ? windowSize / 2 : 0, skipRate?.Invoke(i) ?? 0.0, detection));
        }
        if (mergeFirst) _patchMerge = new PatchMergingBlock<T>(dim / 2, detection);
    }

    /// <summary>Loads the authors' stage, which keeps its merge at the end of the stage before.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix, string mergePrefix)
    {
        _patchMerge?.LoadTorchWeights(source, mergePrefix);
        for (int i = 0; i < _blocks.Count; i++) _blocks[i].LoadTorchWeights(source, $"{prefix}.blocks.{i}");
    }

    internal void SetTrainingMode(bool training)
    {
        foreach (var block in _blocks) block.SetTrainingMode(training);
    }

    /// <summary>
    /// Dim-threaded forward: callers pass the current grid (height, width) and receive the
    /// post-stage dims, so block-internal window-attention and patch-merging both see the
    /// true rectangular grid instead of factorizing seqLen (which is ambiguous for non-square
    /// inputs — see SwinTransformer.ExtractFeatures comment).
    /// </summary>
    public Tensor<T> Forward(Tensor<T> input, int height, int width, out int outHeight, out int outWidth)
    {
        var x = input;
        outHeight = height;
        outWidth = width;
        if (_patchMerge is not null)
        {
            x = _patchMerge.Forward(x, height, width);
            // PatchMergingBlock pads odd dims up to even (mirroring PyTorch's F.pad), then halves.
            outHeight = (height + (height & 1)) / 2;
            outWidth = (width + (width & 1)) / 2;
        }

        foreach (var block in _blocks) x = block.Forward(x, outHeight, outWidth);
        return x;
    }

    public long GetParameterCount()
    {
        long count = 0;
        foreach (var block in _blocks) count += block.GetParameterCount();
        if (_patchMerge is not null) count += _patchMerge.GetParameterCount();
        return count;
    }

    public void WriteParameters(BinaryWriter writer)
    {
        writer.Write(_blocks.Count);
        writer.Write(_patchMerge is not null);
        if (_patchMerge is not null) _patchMerge.WriteParameters(writer);
        foreach (var block in _blocks) block.WriteParameters(writer);
    }

    public void ReadParameters(BinaryReader reader)
    {
        int blockCount = reader.ReadInt32();
        bool hasPatchMerge = reader.ReadBoolean();
        if (blockCount != _blocks.Count)
            throw new InvalidOperationException($"SwinStage block count mismatch: expected {_blocks.Count}, got {blockCount}.");
        if (hasPatchMerge != (_patchMerge is not null))
            throw new InvalidOperationException("SwinStage patch merge configuration mismatch.");
        if (_patchMerge is not null) _patchMerge.ReadParameters(reader);
        foreach (var block in _blocks) block.ReadParameters(reader);
    }

    /// <summary>Every block's <see cref="SwinTransformerBlock{T}.ExtraParameterTensors"/>, in order.</summary>
    internal IEnumerable<Tensor<T>> ExtraParameterTensors()
    {
        if (_patchMerge is not null)
            foreach (var tensor in _patchMerge.ExtraParameterTensors())
                yield return tensor;
        foreach (var block in _blocks)
            foreach (var tensor in block.ExtraParameterTensors())
                yield return tensor;
    }
}

/// <summary>
/// Single Swin Transformer block with windowed multi-head self-attention.
/// </summary>
internal class SwinTransformerBlock<T>
{


    /// <summary>The trainable layers this type owns, in forward order.</summary>
    internal IEnumerable<LayerBase<T>> EnumerateLayers()
    {
        yield return _qkvProj;
        yield return _outProj;
        yield return _mlpFc1;
        yield return _mlpFc2;
    }

    private readonly INumericOperations<T> _numOps;
    private readonly int _dim;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly int _windowSize;
    private readonly int _shiftSize;
    // The shifted-window mask for the most recent padded map size only: a model fed many image sizes would
    // otherwise keep one mask per size alive for its whole lifetime.
    private (int H, int W) _shiftMaskSize;
    private Tensor<T>? _shiftMask;
    private readonly double _scale;

    private readonly SwinLayerNorm<T> _norm1;
    private readonly SwinLayerNorm<T> _norm2;

    private readonly DenseLayer<T> _qkvProj;
    private readonly DenseLayer<T> _outProj;

    private readonly Tensor<T> _relativePositionBiasTable;
    private readonly int[,] _relativePositionIndex;

    private readonly DenseLayer<T> _mlpFc1;
    private readonly DenseLayer<T> _mlpFc2;

    // Stochastic depth: the probability of leaving out each of the two residual branches for an image.
    private readonly double _skipRate;
    private readonly Random? _skipRandom;
    private bool _training;

    // The authors' detection code pads a map to whole windows and always shifts; their classifier never shifts a single window.
    private readonly bool _alwaysShifts;

    /// <param name="skipRate">The stochastic depth rate.</param>
    /// <param name="detection">Whether to build the block of the authors' detection code.</param>
    public SwinTransformerBlock(int dim, int numHeads, int windowSize, int shiftSize, double skipRate = 0.0, bool detection = false)
    {
        _skipRate = skipRate;
        if (skipRate > 0) _skipRandom = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        _alwaysShifts = detection;
        _numOps = MathHelper.GetNumericOperations<T>();
        _dim = dim;
        _numHeads = numHeads;
        _headDim = dim / numHeads;
        _windowSize = windowSize;
        _shiftSize = shiftSize;
        _scale = 1.0 / Math.Sqrt(_headDim);

        _norm1 = new SwinLayerNorm<T>(dim);
        _norm2 = new SwinLayerNorm<T>(dim);

        _qkvProj = new DenseLayer<T>(dim * 3, (Interfaces.IActivationFunction<T>?)null, SwinInitialization<T>.Create(detection));
        _outProj = new DenseLayer<T>(dim, (Interfaces.IActivationFunction<T>?)null, SwinInitialization<T>.Create(detection));

        int biasTableSize = (2 * windowSize - 1) * (2 * windowSize - 1);
        _relativePositionBiasTable = new Tensor<T>(new[] { biasTableSize, numHeads });
        InitializeRelativePositionBias();

        _relativePositionIndex = ComputeRelativePositionIndex(windowSize);

        int mlpHiddenDim = dim * 4;
        _mlpFc1 = new DenseLayer<T>(mlpHiddenDim, (Interfaces.IActivationFunction<T>?)null, SwinInitialization<T>.Create(detection));
        _mlpFc2 = new DenseLayer<T>(dim, (Interfaces.IActivationFunction<T>?)null, SwinInitialization<T>.Create(detection));
    }

    internal void SetTrainingMode(bool training) => _training = training;

    /// <summary>Loads the authors' block.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _norm1.LoadTorchWeights(source, prefix + ".norm1");
        SwinInitialization<T>.Load(source, _qkvProj, prefix + ".attn.qkv", _dim, 3 * _dim);
        SwinInitialization<T>.Load(source, _outProj, prefix + ".attn.proj", _dim, _dim);
        source.CopyTo(prefix + ".attn.relative_position_bias_table", _relativePositionBiasTable.Shape.ToArray(), _relativePositionBiasTable);
        _norm2.LoadTorchWeights(source, prefix + ".norm2");
        SwinInitialization<T>.Load(source, _mlpFc1, prefix + ".mlp.fc1", _dim, 4 * _dim);
        SwinInitialization<T>.Load(source, _mlpFc2, prefix + ".mlp.fc2", 4 * _dim, _dim);
    }

    /// <summary>In training, zeroes the branch for each image with the skip rate and scales the others to keep its mean.</summary>
    private Tensor<T> Skip(Tensor<T> branch)
    {
        if (!_training || _skipRandom is not { } random) return branch;
        var kept = new double[branch.Shape[0]];
        for (int i = 0; i < kept.Length; i++) kept[i] = random.NextDouble() < _skipRate ? 0.0 : 1.0 / (1.0 - _skipRate);
        var engine = AiDotNetEngine.Current;
        return engine.TensorMultiply(branch, engine.TensorBroadcastTo(
            new Tensor<double>(kept, new[] { kept.Length, 1, 1 }).Cast<T>(), branch.Shape.ToArray()));
    }

    private void InitializeRelativePositionBias()
    {
        // Drawn from the model's initialization scope (#2201). A fixed seed of 42 here ignored the configured seed and gave every same-shape tensor identical values.
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        for (int i = 0; i < _relativePositionBiasTable.Length; i++)
        {
            double value = random.NextGaussian(0, 0.02);
            value = Math.Max(-0.04, Math.Min(0.04, value));
            _relativePositionBiasTable[i] = _numOps.FromDouble(value);
        }
    }

    private int[,] ComputeRelativePositionIndex(int windowSize)
    {
        int windowArea = windowSize * windowSize;
        var idx = new int[windowArea, windowArea];
        for (int i = 0; i < windowArea; i++)
        {
            int h1 = i / windowSize;
            int w1 = i % windowSize;
            for (int j = 0; j < windowArea; j++)
            {
                int h2 = j / windowSize;
                int w2 = j % windowSize;
                int relH = h1 - h2 + windowSize - 1;
                int relW = w1 - w2 + windowSize - 1;
                idx[i, j] = relH * (2 * windowSize - 1) + relW;
            }
        }
        return idx;
    }

    public Tensor<T> Forward(Tensor<T> input, int h, int w)
    {
        if (h * w != input.Shape[1])
        {
            throw new ArgumentException(
                $"SwinTransformerBlock: (h={h} × w={w}) = {h * w} does not match input sequence length {input.Shape[1]}.",
                nameof(h));
        }

        var normed1 = _norm1.Forward(input);
        var attnOut = WindowAttention(normed1, h, w);
        var x = AddTensors(input, Skip(attnOut));

        var normed2 = _norm2.Forward(x);
        var mlpOut = ApplyMLP(normed2);
        x = AddTensors(x, Skip(mlpOut));

        return x;
    }

    private Tensor<T> WindowAttention(Tensor<T> x, int h, int w)
    {
        int batch = x.Shape[0];
        var spatial = ReshapeToSpatial(x, batch, h, w, _dim);

        // Pad to a window multiple BEFORE the cyclic shift, as the reference block does (F.pad, then torch.roll on
        // the Hp x Wp map, with attn_mask built for Hp x Wp): the roll, the windows and the mask then share one
        // geometry. Rolling the unpadded map instead put true neighbours on different sides of the mask's slice
        // boundaries whenever H or W was not a multiple of the window.
        int hp = (h + _windowSize - 1) / _windowSize * _windowSize;
        int wp = (w + _windowSize - 1) / _windowSize * _windowSize;
        bool padded = hp != h || wp != w;
        if (padded) spatial = CvTensorOps<T>.ZeroPadBottomRight(spatial, hp - h, wp - w);

        // A grid that fits in one window is not shifted (the reference block sets shift_size = 0 when
        // min(input_resolution) <= window_size): shifting a single window would only mask tokens from each other.
        // The detection code has no such rule.
        int shift = !_alwaysShifts && Math.Min(h, w) <= _windowSize ? 0 : _shiftSize;
        if (shift > 0) spatial = CyclicShift(spatial, -shift);

        var (windows, numWindowsH, numWindowsW) = WindowPartition(spatial);
        var shiftMask = shift > 0 ? ShiftedWindowMask(hp, wp, numWindowsH, numWindowsW, batch) : null;
        var attnOut = WindowedSelfAttention(windows, shiftMask);
        var merged = WindowReverse(attnOut, numWindowsH, numWindowsW, batch, hp, wp);

        if (shift > 0) merged = CyclicShift(merged, shift);
        if (padded)
            merged = AiDotNetEngine.Current.TensorSlice(merged, new[] { 0, 0, 0, 0 }, new[] { batch, h, w, _dim });
        return ReshapeToSequence(merged);
    }

    private Tensor<T> ReshapeToSpatial(Tensor<T> x, int batch, int h, int w, int c)
        => AiDotNetEngine.Current.Reshape(x, new[] { batch, h, w, c });

    private Tensor<T> ReshapeToSequence(Tensor<T> spatial)
        => AiDotNetEngine.Current.Reshape(
            spatial, new[] { spatial.Shape[0], spatial.Shape[1] * spatial.Shape[2], spatial.Shape[3] });

    private Tensor<T> CyclicShift(Tensor<T> x, int shift) => CvTensorOps<T>.CyclicShift(x, shift);

    private (Tensor<T> Windows, int NumWindowsH, int NumWindowsW) WindowPartition(Tensor<T> x)
        => CvTensorOps<T>.WindowPartition(x, _windowSize);

    private Tensor<T> WindowReverse(Tensor<T> windows, int numWindowsH, int numWindowsW, int batch, int h, int w)
        => CvTensorOps<T>.WindowReverse(windows, numWindowsH, numWindowsW, batch, h, w, _windowSize);

    /// <summary>
    /// Swin's shifted-window attention mask (Liu et al. 2021, Sec. 3.2, "efficient batch computation for shifted
    /// configuration"; <c>SwinTransformerBlock.attn_mask</c> in microsoft/Swin-Transformer): after the cyclic shift a
    /// window can hold tokens from up to four sub-regions that were not adjacent in the image. Tokens of different
    /// sub-regions get -100 added to their score, so the wrapped-around bottom/right tokens never attend to the
    /// top/left ones. <paramref name="hp"/> x <paramref name="wp"/> is the window-aligned (padded) map the shift was
    /// applied to. Returned as <c>[batch * nW, 1, N, N]</c> (rebuilt only when the map size changes).
    /// </summary>
    private Tensor<T> ShiftedWindowMask(int hp, int wp, int numWindowsH, int numWindowsW, int batch)
    {
        var perImage = _shiftMask;
        if (perImage is null || _shiftMaskSize != (hp, wp))
        {
            int ws = _windowSize, n = ws * ws, nW = numWindowsH * numWindowsW;

            // Region ids on the shifted padded map: slices [0, Hp - ws), [Hp - ws, Hp - shift), [Hp - shift, Hp)
            // per axis, exactly the reference's h_slices / w_slices over Hp x Wp.
            int Region(int i, int size) => i < size - ws ? 0 : i < size - _shiftSize ? 1 : 2;
            var region = new int[hp * wp];
            for (int y = 0; y < hp; y++)
                for (int x = 0; x < wp; x++)
                    region[y * wp + x] = Region(y, hp) * 3 + Region(x, wp);

            var values = new double[nW * n * n];
            for (int wy = 0; wy < numWindowsH; wy++)
                for (int wx = 0; wx < numWindowsW; wx++)
                {
                    int win = wy * numWindowsW + wx;
                    for (int a = 0; a < n; a++)
                    {
                        int ra = region[(wy * ws + a / ws) * wp + wx * ws + a % ws];
                        for (int b = 0; b < n; b++)
                        {
                            int rb = region[(wy * ws + b / ws) * wp + wx * ws + b % ws];
                            values[(win * n + a) * n + b] = ra == rb ? 0.0 : -100.0;
                        }
                    }
                }

            perImage = new Tensor<double>(new[] { 1, nW, 1, n, n }, new Vector<double>(values)).Cast<T>();
            _shiftMask = perImage;
            _shiftMaskSize = (hp, wp);
        }

        var engine = AiDotNetEngine.Current;
        int windowsPerImage = perImage.Shape[1], tokens = perImage.Shape[3];
        var tiled = engine.TensorBroadcastTo(perImage, new[] { batch, windowsPerImage, 1, tokens, tokens });
        return engine.Reshape(tiled, new[] { batch * windowsPerImage, 1, tokens, tokens });
    }

    private Tensor<T> WindowedSelfAttention(Tensor<T> windows, Tensor<T>? shiftMask = null)
    {
        var engine = AiDotNetEngine.Current;
        int c = windows.Shape[2];

        // One fused projection, then split into Q, K and V along the feature axis.
        var qkv = CvTensorOps<T>.Tokenwise(windows, _qkvProj.Forward);
        var q = engine.TensorNarrow(qkv, 2, 0, c);
        var k = engine.TensorNarrow(qkv, 2, c, c);
        var v = engine.TensorNarrow(qkv, 2, 2 * c, c);

        // The learnable relative-position bias table is gathered by the fixed index map, so it now
        // receives a gradient; the scalar loop read it out as doubles and it never trained.
        var bias = CvTensorOps<T>.RelativePositionBias(_relativePositionBiasTable, _relativePositionIndex);
        if (shiftMask is not null)
        {
            // [1, heads, N, N] position bias + [nWindows, 1, N, N] region mask -> [nWindows, heads, N, N].
            int heads = bias.Shape[1], tokens = bias.Shape[2], count = shiftMask.Shape[0];
            var target = new[] { count, heads, tokens, tokens };
            bias = engine.TensorAdd(engine.TensorBroadcastTo(bias, target), engine.TensorBroadcastTo(shiftMask, target));
        }

        var attended = CvTensorOps<T>.MultiHeadAttention(q, k, v, _numHeads, _scale, scoreBias: bias);
        return CvTensorOps<T>.Tokenwise(attended, _outProj.Forward);
    }

    private Tensor<T> ApplyMLP(Tensor<T> x)
        => CvTensorOps<T>.Tokenwise(x, rows => _mlpFc2.Forward(AiDotNetEngine.Current.GELU(_mlpFc1.Forward(rows))));

    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b) =>
        AiDotNetEngine.Current.TensorAdd(a, b);

    public long GetParameterCount()
    {
        long normParams = 2 * 2 * _dim;
        long qkvParams = _qkvProj.ParameterCount;
        long outProjParams = _outProj.ParameterCount;
        int biasTableSize = (2 * _windowSize - 1) * (2 * _windowSize - 1);
        long biasParams = biasTableSize * _numHeads;
        long mlpParams = _mlpFc1.ParameterCount + _mlpFc2.ParameterCount;
        return normParams + qkvParams + outProjParams + biasParams + mlpParams;
    }

    public void WriteParameters(BinaryWriter writer)
    {
        _norm1.WriteParameters(writer);
        _norm2.WriteParameters(writer);
        BackboneSerialization.WriteLayerParameters(writer, _qkvProj);
        BackboneSerialization.WriteLayerParameters(writer, _outProj);

        writer.Write(_relativePositionBiasTable.Shape[0]);
        writer.Write(_relativePositionBiasTable.Shape[1]);
        for (int i = 0; i < _relativePositionBiasTable.Length; i++)
            writer.Write(_numOps.ToDouble(_relativePositionBiasTable[i]));

        BackboneSerialization.WriteLayerParameters(writer, _mlpFc1);
        BackboneSerialization.WriteLayerParameters(writer, _mlpFc2);
    }

    public void ReadParameters(BinaryReader reader)
    {
        _norm1.ReadParameters(reader);
        _norm2.ReadParameters(reader);
        BackboneSerialization.ReadLayerParameters(reader, _qkvProj);
        BackboneSerialization.ReadLayerParameters(reader, _outProj);

        int biasTableDim0 = reader.ReadInt32();
        int biasTableDim1 = reader.ReadInt32();
        if (biasTableDim0 != _relativePositionBiasTable.Shape[0] || biasTableDim1 != _relativePositionBiasTable.Shape[1])
            throw new InvalidOperationException("SwinTransformerBlock relative position bias table shape mismatch.");
        for (int i = 0; i < _relativePositionBiasTable.Length; i++)
            _relativePositionBiasTable[i] = _numOps.FromDouble(reader.ReadDouble());

        BackboneSerialization.ReadLayerParameters(reader, _mlpFc1);
        BackboneSerialization.ReadLayerParameters(reader, _mlpFc2);
    }

    /// <summary>
    /// Weights this block owns outside its <see cref="EnumerateLayers"/> layers: both norms' scale
    /// and shift, and the relative-position bias table. Live tensors, in a fixed order.
    /// </summary>
    internal IEnumerable<Tensor<T>> ExtraParameterTensors()
    {
        foreach (var tensor in _norm1.ParameterTensors()) yield return tensor;
        foreach (var tensor in _norm2.ParameterTensors()) yield return tensor;
        yield return _relativePositionBiasTable;
    }
}

/// <summary>
/// Layer normalization with learnable affine parameters for Swin Transformer.
/// </summary>
internal class SwinLayerNorm<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly int _dim;
    private readonly Tensor<T> _gamma;
    private readonly Tensor<T> _beta;
    private readonly double _eps;

    public SwinLayerNorm(int dim, double eps = 1e-5)
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        _dim = dim;
        _eps = eps;
        _gamma = CvTensorOps<T>.Fill(new[] { dim }, 1.0);
        _beta = CvTensorOps<T>.Fill(new[] { dim }, 0.0);
    }

    public Tensor<T> Forward(Tensor<T> x) => CvTensorOps<T>.LayerNormLastAxis(x, _gamma, _beta, _eps);

    public long GetParameterCount() => 2 * _dim;

    public void WriteParameters(BinaryWriter writer)
    {
        writer.Write(_dim);
        for (int i = 0; i < _dim; i++) writer.Write(_numOps.ToDouble(_gamma[i]));
        for (int i = 0; i < _dim; i++) writer.Write(_numOps.ToDouble(_beta[i]));
    }

    public void ReadParameters(BinaryReader reader)
    {
        int dim = reader.ReadInt32();
        if (dim != _dim)
            throw new InvalidOperationException($"SwinLayerNorm dim mismatch: expected {_dim}, got {dim}.");
        for (int i = 0; i < _dim; i++) _gamma[i] = _numOps.FromDouble(reader.ReadDouble());
        for (int i = 0; i < _dim; i++) _beta[i] = _numOps.FromDouble(reader.ReadDouble());
    }

    /// <summary>Loads an <c>nn.LayerNorm</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        source.CopyTo(prefix + ".weight", new[] { _dim }, _gamma);
        source.CopyTo(prefix + ".bias", new[] { _dim }, _beta);
    }

    /// <summary>The learnable scale and shift, as live tensors.</summary>
    internal IEnumerable<Tensor<T>> ParameterTensors()
    {
        yield return _gamma;
        yield return _beta;
    }
}

/// <summary>
/// Patch merging layer for downsampling in Swin Transformer.
/// </summary>
internal class PatchMergingBlock<T>
{


    /// <summary>The trainable layers this type owns, in forward order.</summary>
    internal IEnumerable<LayerBase<T>> EnumerateLayers()
    {
        yield return _reduction;
    }

    private readonly DenseLayer<T> _reduction;
    private readonly SwinLayerNorm<T> _norm;
    private readonly int _dim;

    /// <param name="torchDefaults">Whether the reduction starts from PyTorch's default weights.</param>
    public PatchMergingBlock(int dim, bool torchDefaults = false)
    {
        _dim = dim;
        // Swin's merge: LayerNorm over the 4C concatenation, then a bias-free 4C -> 2C reduction.
        _norm = new SwinLayerNorm<T>(4 * dim);
        _reduction = new DenseLayer<T>(dim * 2, (Interfaces.IActivationFunction<T>?)null, SwinInitialization<T>.Create(torchDefaults), BiasMode.Never);
    }

    /// <summary>Loads the authors' merge.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _norm.LoadTorchWeights(source, prefix + ".norm");
        SwinInitialization<T>.Load(source, _reduction, prefix + ".reduction", 4 * _dim, 2 * _dim, bias: false);
    }

    /// <summary>The merge LayerNorm's gamma and beta.</summary>
    internal IEnumerable<Tensor<T>> ExtraParameterTensors() => _norm.ParameterTensors();

    /// <summary>Merges the <paramref name="height"/> x <paramref name="width"/> token map (row-major) 2x2.</summary>
    public Tensor<T> Forward(Tensor<T> input, int height, int width)
    {
        int batch = input.Shape[0];
        int seqLen = input.Shape[1];
        int dim = input.Shape[2];

        int h = height, w = width;
        if (h * w != seqLen)
            throw new ArgumentException($"Provided dimensions ({h} x {w} = {h * w}) do not match sequence length {seqLen}.");

        // Zero-pad odd H/W to even and gather each 2x2 quad into one token (engine ops, so the tape
        // survives the merge and the stages before it keep receiving gradient).
        var spatial = AiDotNetEngine.Current.Reshape(input, new[] { batch, h, w, dim });
        var merged = CvTensorOps<T>.PatchMerge2x2(spatial);
        return _reduction.Forward(_norm.Forward(merged));
    }

    public long GetParameterCount() => _reduction.ParameterCount + _norm.GetParameterCount();

    public void WriteParameters(BinaryWriter writer)
    {
        writer.Write(_dim);
        _norm.WriteParameters(writer);
        BackboneSerialization.WriteLayerParameters(writer, _reduction);
    }

    public void ReadParameters(BinaryReader reader)
    {
        int dim = reader.ReadInt32();
        if (dim != _dim)
            throw new InvalidOperationException($"PatchMergingBlock dim mismatch: expected {_dim}, got {dim}.");
        _norm.ReadParameters(reader);
        BackboneSerialization.ReadLayerParameters(reader, _reduction);
    }
}
