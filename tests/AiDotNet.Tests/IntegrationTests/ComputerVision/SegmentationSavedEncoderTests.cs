using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using AiDotNet.Tests.Helpers;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Interfaces;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// A segmentation model that was given a trained encoder answers the same after it was saved and loaded by a program that
/// has only the file. The encoder's weights are not among the model's own, so its construction alone gives another encoder.
/// </summary>
public class SegmentationSavedEncoderTests
{
    private const int Size = 32;
    private const int Classes = 4;
    private const int Width = 16;

    public static IEnumerable<object[]> Models => new[] { "CATSeg", "SAN", "SED", "MaskAdapter", "LISA", "ODISE" }.Select(name => new object[] { name });

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Models))]
    public async Task LoadedFromItsFile_AnswersWithTheTrainedEncoder(string name)
    {
        await Task.Yield();
        using var model = Create(name, TrainedClip());
        using var loaded = Load(model.GetType(), model.Serialize());
        AssertSameAnswers(model, loaded);
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Models))]
    public async Task LoadedIntoAModelWithAnotherEncoder_AnswersWithTheTrainedEncoder(string name)
    {
        await Task.Yield();
        using var model = Create(name, TrainedClip());
        using var other = Create(name, Clip());
        // Fills what the model keeps of the other encoder's embeddings.
        Predict(other);
        other.Deserialize(model.Serialize());
        AssertSameAnswers(model, other);
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Models))]
    public async Task FileWithoutTheEncodersWeights_NamesTheEncoder_AndLoadsWithIt(string name)
    {
        await Task.Yield();
        var clip = TrainedClip();
        using var model = Create(name, clip);
        byte[] file = WithoutNestedWeights(model);

        var refusal = Assert.Throws<InvalidOperationException>(() => Load(model.GetType(), file));
        Assert.Contains($"{name}'s ", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("ncoder was a ", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("ConfigureModel", refusal.Message, StringComparison.Ordinal);

        using var supplied = Create(name, clip);
        supplied.Deserialize(file);
        AssertSameAnswers(model, supplied);
    }

    [Fact(Timeout = 300000)]
    public async Task OneClipForTextAndImages_IsSavedOnceAndLoadedAsOne()
    {
        await Task.Yield();
        var clip = TrainedClip();
        using var shared = Create("ODISE", clip);
        using var separate = new ODISE<double>(Architecture(), clip, TrainedClip(), options: ODISEAndOMGLLaVAArchitectureTests.TinyPanopticODISE(Classes));
        int clipBytes = clip.Serialize().Length;
        int difference = separate.Serialize().Length - shared.Serialize().Length;
        Assert.InRange(difference, clipBytes / 2, 2 * clipBytes);

        using var loaded = Load(shared.GetType(), shared.Serialize());
        Assert.Same(Encoder(loaded, "_textEncoder"), Encoder(loaded, "_clipImageEncoder"));
    }

    [Fact(Timeout = 300000)]
    public async Task BertEncoder_IsLoadedFromTheFile()
    {
        await Task.Yield();
        var options = new BertTextEncoderOptions { Hidden = Width, Layers = 1, Heads = 2, MaxLength = 12 };
        using var model = new CATSeg<double>(Architecture(), new BertTextEncoder<double>(options), options: OpenVocabularyTinyOptions.CatSeg(Classes));
        using var loaded = Load(model.GetType(), model.Serialize());
        AssertSameAnswers(model, loaded);
    }

    [Fact(Timeout = 300000)]
    public async Task BertEncoder_IsLoadedIntoAModelWithAnotherOne()
    {
        await Task.Yield();
        var bert = Bert(12);
        var network = (BertNetwork<double>)Encoder(bert, "_network")!;
        foreach (var layer in network.OwnedLayers)
        {
            var weights = layer.GetParameters();
            for (int i = 0; i < weights.Length; i++) weights[i] = (0.7 * weights[i]) + (0.05 * Math.Sin(0.37 * i));
            layer.SetParameters(weights);
        }

        using var model = new CATSeg<double>(Architecture(), bert, options: OpenVocabularyTinyOptions.CatSeg(Classes));
        using var other = new CATSeg<double>(Architecture(), Bert(10), options: OpenVocabularyTinyOptions.CatSeg(Classes));
        Assert.NotEqual(bert.EncodeText("a small red car").ToArray(), Bert(10).EncodeText("a small red car").ToArray());
        Predict(other);
        other.Deserialize(model.Serialize());
        AssertSameAnswers(model, other);
        Assert.Equal(12, ((BertTextEncoder<double>)Encoder(other, "_textEncoder")!).MaxSequenceLength);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(513)]
    public void BertEncoder_WithALengthItCannotRead_IsRefused(int length)
    {
        var bert = Bert(12);
        using var saved = new MemoryStream();
        using var writer = new BinaryWriter(saved);
        ((ISavedWithOwner)bert).Save(writer);
        saved.Position = 0;
        writer.Write(length);
        writer.Flush();
        saved.Position = 0;
        using var reader = new BinaryReader(saved);
        Assert.Throws<InvalidDataException>(() => ((ISavedWithOwner)bert).Load(reader));
        Assert.Equal(12, bert.MaxSequenceLength);
    }

    /// <summary>The sizes follow the length and the tokenizer: vocabulary, width, layers, heads, feed-forward width.</summary>
    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, int.MaxValue)]
    [InlineData(1, -8)]
    [InlineData(2, 0)]
    [InlineData(3, -2)]
    [InlineData(3, 0)]
    [InlineData(3, 7)]
    [InlineData(4, 0)]
    public void BertEncoder_WithASizeNoBertHas_IsRefused(int position, int value)
    {
        var bert = Bert(12);
        using var saved = new MemoryStream();
        using var writer = new BinaryWriter(saved);
        ((ISavedWithOwner)bert).Save(writer);
        int tokenizer = BitConverter.ToInt32(saved.ToArray(), sizeof(int));
        saved.Position = 2 * sizeof(int) + tokenizer + position * sizeof(int);
        writer.Write(value);
        writer.Flush();
        saved.Position = 0;
        using var reader = new BinaryReader(saved);
        Assert.Throws<InvalidDataException>(() => ((ISavedWithOwner)bert).Load(reader));
    }

    private static BertTextEncoder<double> Bert(int maxLength) => new(new BertTextEncoderOptions { Hidden = Width, Layers = 1, Heads = 2, MaxLength = maxLength });

    [Fact(Timeout = 300000)]
    public async Task CopyInMemory_SharesTheEncoderInsteadOfItsBytes()
    {
        await Task.Yield();
        using var model = Create("CATSeg", TrainedClip());
        using var copy = (NeuralNetworkBase<double>)model.DeepCopy();
        AssertSameAnswers(model, copy);
    }

    private static NeuralNetworkArchitecture<double> Architecture(int size = Size) => new(
        inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: Classes);

    // MedCLIP embeds its tokens and pools them, so its own text encoder gives the one vector per name these models need.
    private static MedCLIP<double> Clip() => new(
        new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.ImageClassification,
            inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: Width),
        new MedCLIPOptions
        {
            ImageSize = Size, TextEmbeddingDim = Width, ProjectionDim = Width, VocabSize = 200,
            NumTextLayers = 2, NumTextHeads = 2, MaxSequenceLength = 32, DropoutRate = 0,
        });

    /// <summary>A CLIP whose weights no new one has.</summary>
    private static MedCLIP<double> TrainedClip()
    {
        var clip = Clip();
        clip.EncodeText("a photo of a cat");
        clip.EncodeImage(Image());
        var weights = clip.GetParameters();
        for (int i = 0; i < weights.Length; i++) weights[i] = (0.7 * weights[i]) + (0.05 * Math.Sin(0.37 * i));
        clip.SetParameters(weights);
        return clip;
    }

    private static NeuralNetworkBase<double> Create(string name, MedCLIP<double> clip) => name switch
    {
        "CATSeg" => new CATSeg<double>(Architecture(64), clip, options: OpenVocabularyTinyOptions.CatSeg(Classes)),
        "SAN" => new SAN<double>(Architecture(64), clip, options: OpenVocabularyTinyOptions.San(Classes)),
        "SED" => new SED<double>(Architecture(64), clip, options: OpenVocabularyTinyOptions.Sed(Classes)),
        "MaskAdapter" => new MaskAdapter<double>(Architecture(64), clip, options: OpenVocabularyTinyOptions.MaskAdapter(Classes)),
        "LISA" => new LISA<double>(Architecture(64), clip, options: LisaFamilyArchitectureTests.TinyLisa(Classes)),
        "ODISE" => new ODISE<double>(Architecture(), clip, clip, options: ODISEAndOMGLLaVAArchitectureTests.TinyPanopticODISE(Classes)),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // What a new process does with the file: it has the type and the bytes.
    private static NeuralNetworkBase<double> Load(Type type, byte[] file)
    {
        using var payload = new MemoryStream(file, writable: false);
        var loaded = (NeuralNetworkBase<double>)ModelTypeRegistry.CreateInstance<double>(type, payload);
        using (SerializedArchitectureAdoption.Begin()) loaded.Deserialize(file);
        return loaded;
    }

    /// <summary>The file as it was written before nested weights were added: its record has only their construction.</summary>
    private static byte[] WithoutNestedWeights(NeuralNetworkBase<double> model)
    {
        byte[] file = model.Serialize();
        int blockLength = BitConverter.ToInt32(file, file.Length - 8);
        int start = file.Length - 8 - blockLength;
        using var output = new MemoryStream();
        output.Write(file, 0, start);
        using var block = new MemoryStream();
        using (var writer = new BinaryWriter(block, Encoding.UTF8, leaveOpen: true))
        using (var reader = new BinaryReader(new MemoryStream(file, start, blockLength)))
        {
            int count = reader.ReadInt32();
            writer.Write(count);
            for (int i = 0; i < count; i++)
            {
                string entry = reader.ReadString();
                byte[] value = reader.ReadBytes(reader.ReadInt32());
                if (entry == ModelStateEnvelope.ConstructionEntry)
                {
                    using var record = new MemoryStream();
                    using (var construction = new BinaryWriter(record, Encoding.UTF8, leaveOpen: true))
                        CloneEngine.WriteConstruction(construction, model);
                    value = record.ToArray();
                }

                writer.Write(entry);
                writer.Write(value.Length);
                writer.Write(value);
            }
        }

        output.Write(block.ToArray(), 0, (int)block.Length);
        output.Write(BitConverter.GetBytes((int)block.Length), 0, 4);
        output.Write(file, file.Length - 4, 4);
        return output.ToArray();
    }

    private static Tensor<double> Image(int size = Size)
    {
        var values = new double[3 * size * size];
        for (int i = 0; i < values.Length; i++) values[i] = 0.5 + (0.5 * Math.Sin(0.29 * i));
        return new Tensor<double>(values, new[] { 3, size, size });
    }

    private static double[] Predict(NeuralNetworkBase<double> model)
        => model.Predict(Image(model.Architecture.InputHeight)).ToArray();

    private static object? Encoder(object model, string field)
    {
        for (var type = model.GetType(); type is not null; type = type.BaseType)
        {
            if (type.GetField(field, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic
                    | System.Reflection.BindingFlags.DeclaredOnly) is { } found)
                return found.GetValue(model);
        }

        throw new InvalidOperationException($"{model.GetType().Name} has no {field}.");
    }

    private static void AssertSameAnswers(NeuralNetworkBase<double> expected, NeuralNetworkBase<double> actual)
    {
        foreach (var model in new[] { expected, actual })
            foreach (string field in model is ODISE<double> ? new[] { "_textEncoder", "_clipImageEncoder" } : new[] { "_textEncoder" })
                (Encoder(model, field) as NeuralNetworkBase<double>)?.SetTrainingMode(false);
        // Without this, an encoder that answers at random would look like one that was loaded wrongly.
        double[] answers = Predict(expected);
        AssertClose(answers, Predict(expected), "prediction of the same model asked twice");
        AssertClose(Embedding(expected), Embedding(expected), "text embedding of the same model asked twice");
        AssertClose(answers, Predict(actual), "prediction");
        // LISA reads its prompt with its own language model; the encoder answers other class names.
        AssertClose(Embedding(expected), Embedding(actual), "text embedding");
        if (expected is ODISE<double>)
        {
            AssertClose(
                ((IVisualEncoder<double>)Encoder(expected, "_clipImageEncoder")!).EncodeImage(Image()).ToArray(),
                ((IVisualEncoder<double>)Encoder(actual, "_clipImageEncoder")!).EncodeImage(Image()).ToArray(), "image embedding");
        }

        static double[] Embedding(object model) => ((ITextEncoder<double>)Encoder(model, "_textEncoder")!).EncodeText("a small red car").ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        Assert.Contains(expected, value => value != 0);
        double largest = expected.Max(Math.Abs);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-10 * largest, $"The {what} changed at {i}: {expected[i]} -> {actual[i]}");
    }
}
