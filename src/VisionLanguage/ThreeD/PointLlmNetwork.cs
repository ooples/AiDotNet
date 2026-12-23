using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// PointLLM's three parts (Xu et al. 2024, section 3.2): the Point-BERT encoder, a projector of linear layers with GELU
/// between them, and a LLaMA decoder that reads the projected point tokens between the text's.
/// </summary>
internal sealed class PointLlmNetwork<T>
{
    private readonly IEngine _engine;
    private readonly IReadOnlyList<int> _projectorWidths;

    public PointLlmNetwork(IEngine engine, List<LayerBase<T>> layers, PointBertConfiguration points, IReadOnlyList<int> projectorWidths,
        LlamaConfiguration language)
    {
        if (projectorWidths.Any(w => w <= 0)) throw new ArgumentException("The projector's widths must be positive.", nameof(projectorWidths));
        _engine = engine;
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

    /// <summary>Loads Point-BERT by its official names, the projector as <c>projector.{0, 2, …}</c>, and LLaMA by Hugging Face's
    /// names.</summary>
    public void Load(AiDotNet.ModelLoading.TorchTensorSource encoder, AiDotNet.ModelLoading.TorchTensorSource projector, AiDotNet.ModelLoading.TorchTensorSource language)
    {
        Encoder.LoadTorchWeights(encoder);
        LoadProjector(projector);
        Llm.LoadTorchWeights(language);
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
}
