using AiDotNet.Models;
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
        var tokenizer = Tokenization.TokenizerState.FromBytes(reader.ReadBytes(reader.ReadInt32())).ToTokenizer();
        return (maxLength, tokenizer, new BertConfiguration
        {
            VocabSize = reader.ReadInt32(),
            Hidden = reader.ReadInt32(),
            Layers = reader.ReadInt32(),
            Heads = reader.ReadInt32(),
            Intermediate = reader.ReadInt32(),
        });
    }

    private void ReadWeights(BinaryReader reader)
    {
        var weights = new List<Vector<T>>();
        foreach (var layer in _network.OwnedLayers)
        {
            int count = reader.ReadInt32();
            if (count != layer.ParameterCount)
                throw new InvalidDataException($"The saved BERT has {count} weights where its configuration has {layer.ParameterCount}.");
            var values = new Vector<T>(count);
            for (int i = 0; i < count; i++)
                values[i] = NumOps.FromDouble(typeof(T) == typeof(float) ? reader.ReadSingle() : reader.ReadDouble());
            weights.Add(values);
        }

        // Nothing changes unless all of it could be read.
        for (int i = 0; i < weights.Count; i++) _network.OwnedLayers[i].SetParameters(weights[i]);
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
        foreach (var layer in _network.OwnedLayers)
        {
            var values = layer.GetParameters();
            writer.Write(values.Length);
            foreach (var value in values)
            {
                if (typeof(T) == typeof(float)) writer.Write((float)NumOps.ToDouble(value));
                else writer.Write(NumOps.ToDouble(value));
            }
        }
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
