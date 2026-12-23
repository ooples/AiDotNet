using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// Kimi-VL as Moonshot AI's <c>KimiVLForConditionalGeneration</c> computes it: MoonViT, a vision transformer that reads an image
/// at its own size with learned and rotary positions, a projector that joins neighbouring patches into one token, and a
/// DeepSeek-V3 decoder with latent attention and routed experts.
/// </summary>
internal sealed class KimiVLNetwork<T> : ILayerAliasOwner<T>
{
    // The rotary table of the official code ends here.
    private const int MostPatchesPerSide = 511;

    private readonly IEngine _engine;
    private readonly KimiVLOptions _options;

    private sealed record Block(LayerNormalizationLayer<T> Norm0, DenseLayer<T> QueryKeyValue, DenseLayer<T> Output,
        LayerNormalizationLayer<T> Norm1, DenseLayer<T> Fc0, DenseLayer<T> Fc1);

    private readonly DenseLayer<T> _patches;
    private readonly BiasFreeLinearLayer<T> _positions;
    private readonly List<Block> _blocks = new();
    private readonly LayerNormalizationLayer<T> _finalNorm;
    private readonly LayerNormalizationLayer<T> _projectorNorm;
    private readonly DenseLayer<T> _projector1;
    private readonly DenseLayer<T> _projector2;

    public KimiVLNetwork(IEngine engine, List<LayerBase<T>> layers, KimiVLOptions options)
    {
        _engine = engine;
        _options = options;
        int width = options.VisionDim;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Dense(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(width, 1e-5));
        _patches = Dense(width);
        _positions = Add(new BiasFreeLinearLayer<T>(1, options.PositionTableSize * options.PositionTableSize * width));
        for (int i = 0; i < options.NumVisionLayers; i++)
            _blocks.Add(new Block(Norm(), Dense(3 * width), Dense(width), Norm(), Dense(options.VisionFfnDim), Dense(width)));
        _finalNorm = Norm();
        _projectorNorm = Norm();
        _projector1 = Dense(Merged);
        _projector2 = Dense(options.DecoderDim);
        Llm = new LlamaNetwork<T>(engine, layers, new LlamaConfiguration
        {
            VocabSize = options.VocabSize, Hidden = options.DecoderDim, Layers = options.NumDecoderLayers, Heads = options.DecoderNumHeads,
            KeyValueHeads = options.DecoderNumHeads, Intermediate = options.DecoderFfnDim, RopeTheta = options.RoPETheta, RmsEpsilon = 1e-5,
            AttentionDropout = options.DropoutRate,
            LatentAttention = new LlamaLatentAttention
            {
                KeyValueRank = options.KeyValueRank, PositionFreeHeadDim = options.PositionFreeHeadDim, RotaryHeadDim = options.RotaryHeadDim,
                ValueHeadDim = options.ValueHeadDim,
            },
            Experts = new LlamaExperts
            {
                Routed = options.NumExperts, Shared = options.NumSharedExperts, Width = options.ExpertFfnDim, PerToken = options.NumExpertsPerToken,
                Scale = options.ExpertOutputScale, DenseLayers = options.NumDenseLayers,
            },
        });
    }

    public LlamaNetwork<T> Llm { get; }

    private int PatchValues => 3 * _options.PatchSize * _options.PatchSize;

    private int Merged => _options.VisionDim * _options.SpatialMergeSize * _options.SpatialMergeSize;

    /// <inheritdoc/>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "Kimi-VL");

    /// <summary>The tokens <c>[tokens, hidden]</c> of an RGB image <c>[3, height, width]</c> with values from 0 to 1.</summary>
    public Tensor<T> Encode(Tensor<T> image)
    {
        var (patches, rows, columns) = Patches(image);
        return Tokens(patches, rows, columns);
    }

    /// <summary>The normalized patches <c>[rows · columns, values]</c>, row by row. An image with more patches than the limit is
    /// shrunk, and black borders on the right and below fill up the last merged patches.</summary>
    public (Tensor<T> Patches, int Rows, int Columns) Patches(Tensor<T> image)
    {
        int p = _options.PatchSize, side = p * _options.SpatialMergeSize, height = image.Shape[1], width = image.Shape[2];
        double patches = (double)(width / p) * (height / p), most = (double)_options.MaxVisualTokens * _options.SpatialMergeSize * _options.SpatialMergeSize;
        var bytes = VisualPixels<T>.Bytes(_engine, _engine.Reshape(image, new[] { 1, 3, height, width }));
        if (patches > most)
        {
            double scale = Math.Sqrt(most / patches);
            (height, width) = ((int)(height * scale), (int)(width * scale));
            if (height == 0 || width == 0) throw new ArgumentException($"An image of {image.Shape[1]} x {image.Shape[2]} is too narrow to shrink.", nameof(image));
            bytes = VisualPixels<T>.Resize(bytes, height, width);
        }
        int rows = (height + side - 1) / side * _options.SpatialMergeSize, columns = (width + side - 1) / side * _options.SpatialMergeSize;
        if (rows > MostPatchesPerSide || columns > MostPatchesPerSide)
            throw new ArgumentException($"An image may have at most {MostPatchesPerSide} patches of {p} pixels a side; this one has {rows} x {columns}.", nameof(image));
        if (rows * p > height) bytes = _engine.TensorConcatenate(new[] { bytes, new Tensor<T>(new[] { 1, 3, rows * p - height, width }) }, 2);
        if (columns * p > width) bytes = _engine.TensorConcatenate(new[] { bytes, new Tensor<T>(new[] { 1, 3, rows * p, columns * p - width }) }, 3);
        var pixels = VisualPixels<T>.Normalize(_engine, bytes, _options.ImageMean, _options.ImageStd);
        var split = _engine.TensorPermute(_engine.Reshape(pixels, new[] { 3, rows, p, columns, p }), new[] { 1, 3, 0, 2, 4 });
        return (_engine.Reshape(split, new[] { rows * columns, PatchValues }), rows, columns);
    }

    /// <summary>The vision transformer and the projector on one image's patches.</summary>
    public Tensor<T> Tokens(Tensor<T> patches, int rows, int columns)
    {
        int width = _options.VisionDim, m = _options.SpatialMergeSize;
        var (cos, sin) = Rotary(rows, columns);
        var x = _engine.TensorAdd(_patches.Forward(patches), Positions(rows, columns));
        foreach (var block in _blocks)
        {
            x = _engine.TensorAdd(x, block.Output.Forward(
                RotaryVisionAttention<T>.Run(_engine, block.QueryKeyValue.Forward(block.Norm0.Forward(x)), _options.VisionNumHeads, cos, sin, neighbours: true)));
            x = _engine.TensorAdd(x, block.Fc1.Forward(TanhGelu(block.Fc0.Forward(block.Norm1.Forward(x)))));
        }
        // The projector's norm works on each patch, so the patches of a token can be joined before it or after it.
        x = _projectorNorm.Forward(_finalNorm.Forward(x));
        var grid = _engine.TensorPermute(_engine.Reshape(x, new[] { rows / m, m, columns / m, m, width }), new[] { 0, 2, 1, 3, 4 });
        return _projector2.Forward(ActivationHelper.ExactGelu(_projector1.Forward(_engine.Reshape(grid, new[] { rows / m * (columns / m), Merged })), _engine));
    }

    // gelu_pytorch_tanh: 0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³))).
    private Tensor<T> TanhGelu(Tensor<T> x)
    {
        var cube = _engine.TensorMultiply(_engine.TensorMultiply(x, x), x);
        var inner = _engine.TensorMultiplyScalar(_engine.TensorAdd(x, _engine.TensorMultiplyScalar(cube, Number(0.044715))), Number(Math.Sqrt(2 / Math.PI)));
        return _engine.TensorMultiply(_engine.TensorMultiplyScalar(x, Number(0.5)), _engine.TensorAddScalar(_engine.Tanh(inner), Number(1)));
    }

    // The learned positions [patches, width], resized to the image's patches.
    private Tensor<T> Positions(int rows, int columns)
    {
        int side = _options.PositionTableSize, width = _options.VisionDim;
        var table = LlamaNetwork<T>.Paged(_positions.Weights);
        if (rows == side && columns == side) return _engine.Reshape(table, new[] { side * side, width });
        var map = _engine.TensorPermute(_engine.Reshape(table, new[] { 1, side, side, width }), new[] { 0, 3, 1, 2 });
        var resized = SpatialResampling.Apply(_engine, map, SpatialResampling.Bicubic(side, rows), SpatialResampling.Bicubic(side, columns));
        return _engine.Reshape(_engine.TensorPermute(resized, new[] { 0, 2, 3, 1 }), new[] { rows * columns, width });
    }

    // Cosines and sines [1, patches, head width / 2]: the angles of a patch's column and row by turns, for each frequency.
    private (Tensor<T> Cos, Tensor<T> Sin) Rotary(int rows, int columns)
    {
        int size = _options.VisionDim / _options.VisionNumHeads, half = size / 2;
        var cos = new double[rows * columns * half];
        var sin = new double[rows * columns * half];
        for (int row = 0, at = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
                for (int i = 0; i < half; i++, at++)
                {
                    double angle = (i % 2 == 0 ? column : row) * Math.Pow(10000, -4.0 * (i / 2) / size);
                    cos[at] = Math.Cos(angle);
                    sin[at] = Math.Sin(angle);
                }
        var shape = new[] { 1, rows * columns, half };
        return (new Tensor<double>(cos, shape).Cast<T>(), new Tensor<double>(sin, shape).Cast<T>());
    }

    /// <summary>Loads a published state dict.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        LoadVision(source);
        Llm.LoadTorchWeights(source, "language_model.model.", "language_model.lm_head.weight");
    }

    private void LoadVision(TorchTensorSource source)
    {
        int width = _options.VisionDim, side = _options.PositionTableSize;
        const string Tower = "vision_tower.", Projector = "multi_modal_projector.";
        void Dense(DenseLayer<T> layer, string name, int inputs, int outputs, int[]? shape = null) =>
            TorchParameters.Linear(_engine, layer, inputs, outputs, source, name + ".weight", name + ".bias", shape);
        void Norm(LayerNormalizationLayer<T> layer, string name) =>
            TorchParameters.LayerNorm(_engine, layer, source, name + ".weight", name + ".bias");
        Dense(_patches, Tower + "patch_embed.proj", PatchValues, width, new[] { width, 3, _options.PatchSize, _options.PatchSize });
        TorchParameters.Linear(_positions, 1, side * side * width, source, Tower + "patch_embed.pos_emb.weight", new[] { side, side, width });
        for (int i = 0; i < _blocks.Count; i++)
        {
            var block = _blocks[i];
            string name = $"{Tower}encoder.blocks.{i}.";
            Norm(block.Norm0, name + "norm0");
            Dense(block.QueryKeyValue, name + "wqkv", width, 3 * width);
            Dense(block.Output, name + "wo", width, width);
            Norm(block.Norm1, name + "norm1");
            Dense(block.Fc0, name + "mlp.fc0", width, _options.VisionFfnDim);
            Dense(block.Fc1, name + "mlp.fc1", _options.VisionFfnDim, width);
        }
        Norm(_finalNorm, Tower + "encoder.final_layernorm");
        Norm(_projectorNorm, Projector + "pre_norm");
        Dense(_projector1, Projector + "linear_1", Merged, Merged);
        Dense(_projector2, Projector + "linear_2", Merged, _options.DecoderDim);
    }

    /// <summary>Draws the weights as the official classes do: normal with deviation 0.02, zero biases, unit norms, and learned
    /// positions of deviation 1.</summary>
    public void Initialize(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        LoadVision(TorchTensorSource.Generated((name, _, _, values) =>
        {
            bool norm = name.Contains("norm"), bias = name.EndsWith("bias", StringComparison.Ordinal);
            double deviation = name.Contains("pos_emb") ? 1 : 0.02;
            for (int i = 0; i < values.Length; i++) values[i] = bias ? 0 : norm ? 1 : deviation * Normal();
        }));
        Llm.InitializeLikeReference(random);
    }

    private static T Number(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);
}
