using AiDotNet.Models;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.VisionLanguage.Encoders;

public sealed partial class BertTextEncoder<T> : ISavedWithOwner
{
    /// <summary>Rebuilds an encoder from what <see cref="ISavedWithOwner.Save"/> wrote, without its original files.</summary>
    private BertTextEncoder(BinaryReader reader)
    {
        _constructionEngine = AiDotNetEngine.Current;
        (_maxLength, _tokenizer, var configuration) = ReadSettings(reader);
        _hidden = configuration.Hidden;
        _network = BuildNetwork(_constructionEngine, configuration, weightsPath: null);
        ReadWeights(reader);
    }

    void ISavedWithOwner.Load(BinaryReader reader)
    {
        var (maxLength, tokenizer, configuration) = ReadSettings(reader);
        if (configuration != _network.Configuration)
            throw new InvalidOperationException($"The file has a BERT encoder of {configuration}, and this one is {_network.Configuration}.");
        ReadWeights(reader);
        _maxLength = maxLength;
        _tokenizer = tokenizer;
    }

    private static (int MaxLength, Tokenization.Interfaces.ITokenizer Tokenizer, BertConfiguration Configuration) ReadSettings(BinaryReader reader)
    {
        int maxLength = reader.ReadInt32();
        if (maxLength is < 2 or > 512) throw new InvalidDataException($"The saved BERT reads {maxLength} tokens; it must be 2 to 512.");
        var tokenizer = Tokenization.TokenizerState.FromBytes(reader.ReadBytes(reader.ReadInt32())).ToTokenizer();
        var configuration = new BertConfiguration
        {
            VocabSize = reader.ReadInt32(),
            Hidden = reader.ReadInt32(),
            Layers = reader.ReadInt32(),
            Heads = reader.ReadInt32(),
            Intermediate = reader.ReadInt32(),
        };
        // Checked before a network of these sizes is built.
        if (configuration.VocabSize < 1 || configuration.Hidden < 1 || configuration.Layers < 1 || configuration.Heads < 1
            || configuration.Intermediate < 1 || configuration.Hidden % configuration.Heads != 0
            || (long)configuration.VocabSize * configuration.Hidden > int.MaxValue
            || (long)configuration.Intermediate * configuration.Hidden > int.MaxValue)
            throw new InvalidDataException($"The saved BERT has sizes that no BERT can have: {configuration}.");
        return (maxLength, tokenizer, configuration);
    }

    private void ReadWeights(BinaryReader reader)
    {
        int marker = reader.ReadInt32();
        if (!ChunkedParameterPayload<T>.IsMarker(marker)) throw new InvalidDataException("The saved BERT has no weights.");
        var weights = ChunkedParameterPayload<T>.ReadAfterMarker(reader, marker).ToList();
        var layers = _network.OwnedLayers;
        if (weights.Count != layers.Count)
            throw new InvalidDataException($"The saved BERT has {weights.Count} layers where its configuration has {layers.Count}.");
        for (int i = 0; i < weights.Count; i++)
        {
            if (weights[i].Length != layers[i].ParameterCount)
                throw new InvalidDataException($"The saved BERT has {weights[i].Length} weights where its configuration has {layers[i].ParameterCount}.");
        }

        // Nothing changes unless all of it could be read.
        for (int i = 0; i < weights.Count; i++) layers[i].SetParameters(weights[i].ToVector());
    }

    void ISavedWithOwner.Save(BinaryWriter writer)
    {
        writer.Write(_maxLength);
        var tokenizer = Tokenization.TokenizerState.From(_tokenizer).ToBytes();
        writer.Write(tokenizer.Length);
        writer.Write(tokenizer);
        var configuration = _network.Configuration;
        writer.Write(configuration.VocabSize);
        writer.Write(configuration.Hidden);
        writer.Write(configuration.Layers);
        writer.Write(configuration.Heads);
        writer.Write(configuration.Intermediate);
        ChunkedParameterPayload<T>.Write(writer, _network.OwnedLayers.Select(layer =>
        {
            var values = layer.GetParameters();
            return new Tensor<T>(new[] { values.Length }, values);
        }));
    }

    // The layers draw from a sequence of their own, so building an encoder does not shift another model's seeds.
    private static BertNetwork<T> BuildNetwork(IEngine engine, BertConfiguration configuration, string? weightsPath)
    {
        var enclosing = LayerInitializationSeedScope.CaptureScope();
        LayerInitializationSeedScope.ResetForModelConstruction(0);
        try
        {
            var network = new BertNetwork<T>(engine, new List<LayerBase<T>>(), configuration) { Training = false };
            Initialize(network, weightsPath);
            return network;
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(enclosing);
        }
    }
}
