using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.VisionLanguage.Grounding;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// PointLLM's three parts (Xu et al. 2024, section 3.2): the Point-BERT encoder, a projector of linear layers with GELU
/// between them, and a LLaMA decoder that reads the projected point tokens between the text's.
/// </summary>
internal sealed class PointLlmNetwork<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly IReadOnlyList<int> _projectorWidths;

    public PointLlmNetwork(IEngine engine, List<LayerBase<T>> layers, PointBertConfiguration points, IReadOnlyList<int> projectorWidths,
        LlamaConfiguration language)
    {
        if (projectorWidths.Any(w => w <= 0)) throw new ArgumentException("The projector's widths must be positive.", nameof(projectorWidths));
        _constructionEngine = engine;
        _projectorWidths = projectorWidths.ToArray();
        Encoder = new PointBertEncoder<T>(engine, layers, points);
        foreach (int width in projectorWidths.Append(language.Hidden))
            Projector.Add(new DenseLayer<T>(width, (IActivationFunction<T>)new IdentityActivation<T>()));
        layers.AddRange(Projector);
        Llm = new LlamaNetwork<T>(engine, LanguageLayers, language);
        layers.AddRange(LanguageLayers);
    }

    public PointBertEncoder<T> Encoder { get; }

    public List<DenseLayer<T>> Projector { get; } = new();

    public LlamaNetwork<T> Llm { get; }

    public List<LayerBase<T>> LanguageLayers { get; } = new();

    /// <summary>The frozen encoder's features <c>[B, 1 + Groups, encoder width]</c> of clouds <c>[B, N, Channels]</c>.</summary>
    public Tensor<T> Features(Tensor<T> points)
    {
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        return Encoder.Forward(points);
    }

    /// <summary>The point tokens <c>[B, 1 + Groups, LLM width]</c> of clouds <c>[B, N, Channels]</c>.</summary>
    public Tensor<T> EncodePoints(Tensor<T> points) => Project(Features(points));

    /// <summary>The projector on the encoder's features.</summary>
    public Tensor<T> Project(Tensor<T> features)
    {
        int b = features.Shape[0], n = features.Shape[1];
        var x = _engine.Reshape(features, new[] { b * n, features.Shape[2] });
        for (int i = 0; i < Projector.Count; i++)
        {
            x = Projector[i].Forward(x);
            if (i < Projector.Count - 1) x = ActivationHelper.ExactGelu(x, _engine);
        }
        return _engine.Reshape(x, new[] { b, n, x.Shape[1] });
    }

    /// <summary>
    /// The input embeddings <c>[1, L', width]</c> of ids holding one visual placeholder, which the point tokens
    /// <c>[n, width]</c> replace, and the labels stretched to match (the point tokens are not scored).
    /// </summary>
    public (Tensor<T> Embeddings, int[,]? Labels) Sequence(IReadOnlyList<int> ids, IReadOnlyList<int>? labels, Tensor<T> pointTokens,
        Tensor<T>? alignmentMarkers = null)
    {
        int at = -1;
        for (int i = 0; i < ids.Count; i++)
            if (ids[i] == GlammTokenizer.ImageTokenIndex)
                at = at < 0 ? i : throw new ArgumentException("A conversation is about one point cloud.", nameof(ids));
        if (at < 0) throw new ArgumentException("The sequence has no place for the point cloud.", nameof(ids));
        int width = Llm.Configuration.Hidden, count = pointTokens.Shape[0];
        var parts = new List<Tensor<T>>();
        void Embed(int start, int length)
        {
            if (alignmentMarkers is null)
            {
                var row = new int[1, length];
                for (int i = 0; i < length; i++) row[0, i] = ids[start + i];
                parts.Add(_engine.Reshape(Llm.Embed(row), new[] { length, width }));
                return;
            }

            // Gather only the frozen words in this prompt on the host. Keeping the full
            // vocabulary off the tape avoids a vocabulary-sized gradient and GPU upload.
            var holder = Llm.Embeddings ?? throw new InvalidOperationException("PointLLM needs token embeddings.");
            var table = LlamaNetwork<T>.Paged(holder.Weights).AsSpan();
            int firstMarker = Llm.Configuration.VocabSize - 2;
            int end = start + length;
            while (start < end)
            {
                int id = ids[start];
                if ((uint)id >= (uint)Llm.Configuration.VocabSize) throw new ArgumentOutOfRangeException(nameof(ids));
                if (id >= firstMarker)
                {
                    parts.Add(_engine.TensorSlice(alignmentMarkers, new[] { id - firstMarker, 0 }, new[] { 1, width }));
                    start++;
                    continue;
                }
                int begin = start++;
                while (start < end && (uint)ids[start] < (uint)firstMarker) start++;
                var words = new Tensor<T>(new[] { start - begin, width });
                var destination = words.AsWritableSpan();
                for (int i = begin; i < start; i++)
                    table.Slice(ids[i] * width, width).CopyTo(destination.Slice((i - begin) * width, width));
                parts.Add(words);
            }
        }
        if (at > 0) Embed(0, at);
        parts.Add(pointTokens);
        if (at + 1 < ids.Count) Embed(at + 1, ids.Count - at - 1);
        int total = ids.Count - 1 + count;
        var embeddings = _engine.Reshape(_engine.TensorConcatenate(parts.ToArray(), 0), new[] { 1, total, width });
        if (labels is null) return (embeddings, null);
        if (labels.Count != ids.Count) throw new ArgumentException("One label per id.", nameof(labels));
        var stretched = new int[1, total];
        for (int i = 0; i < total; i++)
            stretched[0, i] = i < at ? labels[i] : i < at + count ? GlammTokenizer.IgnoreIndex : labels[i - count + 1];
        return (embeddings, stretched);
    }

    /// <summary>Loads weights by this library's names: Point-BERT's own after <c>point_encoder.</c>, the projector as
    /// <c>projector.{0, 2, …}</c>, and Hugging Face's LLaMA names.</summary>
    public void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        Encoder.LoadTorchWeights(source.WithPrefix("point_encoder."));
        LoadProjector(source);
        Llm.LoadTorchWeights(source);
    }

    private void LoadProjector(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        int inputs = Encoder.Configuration.Hidden;
        for (int i = 0; i < Projector.Count; i++)
        {
            int outputs = i < Projector.Count - 1 ? _projectorWidths[i] : Llm.Configuration.Hidden;
            TorchParameters.Linear(_engine, Projector[i], inputs, outputs, source, $"projector.{2 * i}.weight", $"projector.{2 * i}.bias");
            inputs = outputs;
        }
    }

    /// <summary>
    /// PyTorch's defaults for Point-BERT and the projector (uniform in ±1/√fan-in for weights and biases, unit norms, a zero
    /// class token and a standard normal class position), and Hugging Face's initialization for the language model.
    /// </summary>
    public void InitializeLikeReference(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double bound = 0;
        var source = AiDotNet.ModelLoading.TorchTensorSource.From((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            var values = new double[count];
            if (name.EndsWith("cls_token", StringComparison.Ordinal) || name.EndsWith("running_mean", StringComparison.Ordinal)) return values;
            bool classPosition = name.EndsWith("cls_pos", StringComparison.Ordinal), bias = name.EndsWith(".bias", StringComparison.Ordinal);
            if (!classPosition && (name.Contains("norm") || name.Contains("_conv.1.")))
                return bias ? values : Enumerable.Repeat(1.0, count).ToArray();
            // A bias is read right after its weight, whose fan-in it shares.
            if (!bias && !classPosition) bound = 1.0 / Math.Sqrt(shape[1]);
            for (int i = 0; i < count; i++) values[i] = classPosition ? Normal() : (2 * random.NextDouble() - 1) * bound;
            return values;
        });
        Encoder.LoadTorchWeights(source.WithPrefix("point_encoder."));
        LoadProjector(source);
        Llm.InitializeLikeReference(random);
    }
}
