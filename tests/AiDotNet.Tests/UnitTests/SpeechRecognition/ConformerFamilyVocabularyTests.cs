using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Audio.Foundations;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SpeechRecognition.ConformerFamily;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SpeechRecognition;

/// <summary>
/// Native transcripts are rendered through each options class's Vocabulary (#2393). These models cast token ids to
/// characters instead, so with the vocabulary { blank, "x", "y", "z" } token 1 came out as U+0001, not "x", and the
/// Vocabulary option did nothing. ContextNet and RWKVTransducer were fixed the same way earlier.
/// </summary>
public class ConformerFamilyVocabularyTests
{
    private static readonly string[] Vocabulary = { "<blank>", "x", "y", "z" };

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 4);

    private static ISpeechRecognizer<double> Create(string model) => model switch
    {
        nameof(CIFEncoder<double>) => new CIFEncoder<double>(Architecture(), new CIFEncoderOptions
        { EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, FeedForwardDim = 32, NumMels = 16, Vocabulary = Vocabulary, Seed = 3 }),
        nameof(ConformerCTC<double>) => new ConformerCTC<double>(Architecture(), new ConformerCTCOptions
        { EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, NumMels = 16, Vocabulary = Vocabulary, Seed = 3 }),
        nameof(ConformerTransducer<double>) => new ConformerTransducer<double>(Architecture(), new ConformerTransducerOptions
        { EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, PredictionDim = 16, JointDim = 16, NumMels = 16, Vocabulary = Vocabulary, Seed = 3 }),
        nameof(ConvTransformer<double>) => new ConvTransformer<double>(Architecture(), new ConvTransformerOptions
        { EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, FeedForwardMultiplier = 2, NumDecoderLayers = 1, DecoderEmbeddingDim = 16, MaxTextLength = 4, NumMels = 16, Vocabulary = Vocabulary, Seed = 3 }),
        nameof(EBranchformer<double>) => new EBranchformer<double>(Architecture(), new EBranchformerOptions
        { EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, CgmlpDim = 32, AttentionDecoderLayers = 1, AttentionDecoderFeedForward = 32, MaxTextLength = 4, NumMels = 16, Vocabulary = Vocabulary, Seed = 3 }),
        nameof(EfficientConformer<double>) => new EfficientConformer<double>(Architecture(), new EfficientConformerOptions
        { NumEncoderLayers = 3, NumMels = 16, Vocabulary = Vocabulary, Seed = 3 }),
        nameof(Squeezeformer<double>) => new Squeezeformer<double>(Architecture(), new SqueezeformerOptions
        { EncoderDim = 16, NumEncoderLayers = 2, NumAttentionHeads = 2, NumMels = 16, Vocabulary = Vocabulary, Seed = 3 }),
        _ => throw new ArgumentOutOfRangeException(nameof(model)),
    };

    private static Tensor<double> Audio()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var audio = new Tensor<double>([16000]);
        for (int i = 0; i < audio.Length; i++) audio[i] = rng.NextDouble() - 0.5;
        return audio;
    }

    [Theory]
    [InlineData("CIFEncoder")]
    [InlineData("ConformerCTC")]
    [InlineData("ConformerTransducer")]
    [InlineData("ConvTransformer")]
    [InlineData("EBranchformer")]
    [InlineData("EfficientConformer")]
    [InlineData("Squeezeformer")]
    public void Transcript_IsSpelledWithTheConfiguredVocabulary(string model)
    {
        var recognizer = Create(model);
        // White-noise frames are alike, so an untrained CTC head can pick the blank at every one and the check below
        // would hold vacuously. Pushing the blank's bias down makes the greedy decoder emit a real token per frame.
        // The head builds its weights on the first forward, so transcribe once before reading them.
        _ = recognizer.Transcribe(Audio());
        if (recognizer is NeuralNetworkBase<double> network
            && network.Layers.LastOrDefault() is DenseLayer<double> head
            && head.GetBiases() is { } biases && biases.Length == Vocabulary.Length)
            biases[0] -= 10.0;
        string text = recognizer.Transcribe(Audio()).Text;

        Assert.False(string.IsNullOrWhiteSpace(text), $"{model} produced no tokens, so the vocabulary check proves nothing.");
        Assert.All(text, c => Assert.Contains(c, "xyz "));
    }

    /// <summary>A sentence must not end with a token that a transcript can hold, such as the list's last letter.</summary>
    [Theory]
    [MemberData(nameof(OptionsWithVocabulary))]
    public void SentenceTokens_AreNoTextOfTheVocabulary(Type type)
    {
        const BindingFlags any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        if (type.GetMethod("ToConfiguration", any, null, Type.EmptyTypes, null) is not { } convert) return;
        object options = New(type);
        if (convert.Invoke(options, null) is not ConformerAsrConfiguration { AttentionDecoderLayers: > 0 } network) return;
        var tokens = Read<string[]>(Property(type, "Vocabulary"), options);
        Assert.StartsWith("<", tokens[network.DecoderStartToken ?? network.VocabSize - 1]);
        Assert.StartsWith("<", tokens[network.DecoderEndToken ?? network.VocabSize - 1]);
        if (options is not AiDotNet.Models.ISavedOptionsUpgrade upgrade) return; // Moonshine names its tokens itself.
        Assert.Equal("<s>", tokens[network.DecoderStartToken ?? -1]);
        Assert.Equal("</s>", tokens[network.DecoderEndToken ?? -1]);
        ConformerAsrConfiguration Convert() => convert.Invoke(options, null) as ConformerAsrConfiguration
            ?? throw new InvalidOperationException($"{type.Name} gave no configuration.");

        Property(type, "Vocabulary").SetValue(options, Vocabulary);
        network = Convert();
        Assert.Equal((0, 0), (network.DecoderStartToken, network.DecoderEndToken));
        // An output of another size belongs to another tokenizer, whose last token bounds the sentence.
        Property(type, "VocabSize").SetValue(options, 9);
        network = Convert();
        Assert.Equal((8, 8), (network.DecoderStartToken, network.DecoderEndToken));

        // A file from before these options existed was trained with the last token, also at the size of its list.
        Property(type, "VocabSize").SetValue(options, 4);
        upgrade.UpgradeSaved(new[] { "VocabSize", "Vocabulary" });
        network = Convert();
        Assert.Equal((3, 3), (network.DecoderStartToken, network.DecoderEndToken));
    }

    [Theory]
    [InlineData(4)]
    [InlineData(-1)]
    public void ASentenceTokenWithoutAnOutput_IsRefused(int token)
    {
        var error = Assert.Throws<ArgumentException>(() => new EBranchformer<double>(Architecture(), new EBranchformerOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, CgmlpDim = 32, AttentionDecoderLayers = 1,
            AttentionDecoderFeedForward = 32, NumMels = 16, Vocabulary = Vocabulary, EndToken = token,
        }));
        Assert.Contains("end token", error.Message);
    }

    /// <summary>A model has the outputs it was built with, also when its list of tokens is replaced later.</summary>
    [Fact]
    public void AVocabularyReplacedLater_DoesNotChangeTheOutputs()
    {
        var options = new AiDotNet.SpeechRecognition.Streaming.StreamingConformerOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, PredictionDim = 16, JointDim = 16, NumMels = 16, Seed = 3,
        };
        using var model = new AiDotNet.SpeechRecognition.Streaming.StreamingConformer<double>(Architecture(), options);
        var before = model.Predict(Audio());
        options.Vocabulary = options.Vocabulary.Concat(new[] { "1", "2" }).ToArray();
        Assert.Equal(before.ToArray(), model.Predict(Audio()).ToArray());
    }

    public static IEnumerable<object[]> ReplacedVocabularies() =>
        from options in OptionsWithVocabulary() from size in new int?[] { 34, null } select new[] { options[0], size };

    /// <summary>A model saved after its list of tokens was replaced has the outputs of its layers when it is loaded.</summary>
    [Theory]
    [MemberData(nameof(ReplacedVocabularies))]
    public void SavedModel_KeepsItsOutputs_AfterItsVocabularyIsReplaced(Type type, int? size)
    {
        using var saved = Small(type, size);
        _ = ((ISpeechRecognizer<double>)saved).Transcribe(Audio());
        const BindingFlags any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        var network = saved.GetType().GetProperty("Network", any)?.GetValue(saved) as ConformerAsrNetwork<double>;
        var built = (network?.StartToken, network?.EndToken, network?.VocabSize);

        // The new list is longer and has no sentence tokens, so nothing about the outputs can be read from it.
        var tokens = Property(type, "Vocabulary");
        object options = saved.GetOptions();
        tokens.SetValue(options, Read<string[]>(tokens, options).Select(token => token is "<s>" or "</s>" ? "#" : token).Concat(new[] { "1", "2" }).ToArray());
        string expected = ((ISpeechRecognizer<double>)saved).Transcribe(Audio()).Text;
        using var loaded = Small(type, null);
        loaded.Deserialize(saved.Serialize());
        using var copy = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(saved.Clone());
        foreach (var other in new[] { loaded, copy })
        {
            Assert.Equal(expected, ((ISpeechRecognizer<double>)other).Transcribe(Audio()).Text);
            if (network is null) continue; // The other recognizers read features, not a waveform, in Predict.
            var same = Read<ConformerAsrNetwork<double>>(Property(other.GetType(), "Network", any), other);
            Assert.Equal(built, ((int?)same.StartToken, (int?)same.EndToken, (int?)same.VocabSize));
            Tensor<double> logits = saved.Predict(Audio()), again = other.Predict(Audio());
            Assert.Equal(logits.Shape.ToArray(), again.Shape.ToArray());
            for (int i = 0; i < logits.Length; i++) Assert.Equal(logits[i], again[i], 9);
        }
    }

    /// <summary>A copy and a reopened file have the outputs and sentence tokens of the model, not those of a list that became too
    /// short for them.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(33)]
    public void ACopy_KeepsSentenceTokensOutsideAReplacedVocabulary(int? token)
    {
        var options = new EBranchformerOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, CgmlpDim = 32, AttentionDecoderLayers = 1,
            AttentionDecoderFeedForward = 32, NumMels = 16, Seed = 3, MaxTextLength = 6,
        };
        if (token is { } explicitToken) options.StartToken = options.EndToken = explicitToken;
        using var model = new EBranchformer<double>(Architecture(), options);
        var expected = model.Predict(Audio());
        ((EBranchformerOptions)model.GetOptions()).Vocabulary = new[] { "", "a" };

        using var copy = Assert.IsType<EBranchformer<double>>(model.Clone());
        byte[] file = model.Serialize();
        using var stream = new System.IO.MemoryStream(file);
        using var opened = Assert.IsType<EBranchformer<double>>(AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<double>(typeof(EBranchformer<>), stream));
        opened.Deserialize(file);
        foreach (var other in new[] { copy, opened })
        {
            var actual = other.Predict(Audio());
            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
        }
    }

    private static object New(Type type) => Activator.CreateInstance(type) ?? throw new InvalidOperationException($"{type.Name} was not created.");

    private static PropertyInfo Property(Type type, string name, BindingFlags binding = BindingFlags.Instance | BindingFlags.Public)
        => type.GetProperty(name, binding) ?? throw new InvalidOperationException($"{type.Name} has no {name}.");

    private static TValue Read<TValue>(PropertyInfo property, object owner)
        => property.GetValue(owner) is TValue value ? value : throw new InvalidOperationException($"{property.Name} has no value.");

    // A recognizer of the given options, small enough for a test.
    private static NeuralNetworkBase<double> Small(Type type, int? size)
    {
        object options = New(type);
        void Set(string name, object value)
        {
            if (type.GetProperty(name) is { } property && property.PropertyType == value.GetType() && property.SetMethod is { IsPublic: true }) property.SetValue(options, value);
        }

        foreach (string name in new[] { "EncoderDim", "NumMels", "PredictionDim", "JointDim", "EmbeddingDim", "DecoderEmbeddingDim", "SubsamplingChannels", "TimeReductionInputDim", "EncodingDim", "SymbolEmbeddingDim", "DecoderDim", "JoinerDim" })
            Set(name, 16);
        foreach (string name in new[] { "NumAttentionHeads", "NumHeads", "NumEncoderHeads", "FeedForwardMultiplier" }) Set(name, 2);
        foreach (string name in new[] { "FeedForwardDim", "CgmlpDim", "AttentionDecoderFeedForward", "DecoderFeedForwardDim" }) Set(name, 32);
        foreach (string name in new[] { "NumDecoderLayers", "AttentionDecoderLayers", "NumLayers", "NumBlocks", "NumSubBlocks", "NumPredictionLayers", "NumLstmLayers" }) Set(name, 1);
        Set("NumEncoderLayers", type.Name.StartsWith("EfficientConformer", StringComparison.Ordinal) ? 3 : 2);
        Set("IntermediateCtcLayers", new[] { 1 });
        Set("MaxTextLength", 6);
        if (type.Name.StartsWith("EfficientConformer", StringComparison.Ordinal))
        {
            Set("EncoderDim", 120);
            Set("NumAttentionHeads", 4);
        }

        foreach (string name in new[] { "NumLayersPerStack" }) Set(name, new[] { 1, 1, 1, 1, 1, 1 });
        ((AiDotNet.Models.Options.ModelOptions)options).Seed = 3;
        if (size is { } set) Property(type, "VocabSize").SetValue(options, set);

        string name0 = type.Name.Substring(0, type.Name.Length - "Options".Length);
        var model = type.Assembly.GetExportedTypes().Single(t => t.Name == name0 + "`1" && t.GetConstructors().Any(c => c.GetParameters().Any(p => p.ParameterType == type)))
            .MakeGenericType(typeof(double));
        var constructor = model.GetConstructors().First(c => c.GetParameters() is { } p && p.Any(x => x.ParameterType == type)
            && p.All(x => x.ParameterType != typeof(string)));
        return (NeuralNetworkBase<double>)constructor.Invoke(constructor.GetParameters().Select(p =>
            p.ParameterType == type ? options : p.ParameterType == typeof(NeuralNetworkArchitecture<double>) ? Architecture() : null).ToArray());
    }

    public static IEnumerable<object[]> SavedSizes() =>
        from options in OptionsWithVocabulary() from size in new int?[] { 60, 34, null } select new[] { options[0], size };

    /// <summary>
    /// A file saved with another output size, such as an earlier default, writes the same text in a model with the default
    /// sizes, and a new file does so in a model whose size was set by hand.
    /// </summary>
    [Theory]
    [MemberData(nameof(SavedSizes))]
    public void SavedModel_WritesTheSameText_InAModelOfAnotherSize(Type type, int? size)
    {
        using var saved = Small(type, size);
        _ = ((ISpeechRecognizer<double>)saved).Transcribe(Audio());
        string expected = ((ISpeechRecognizer<double>)saved).Transcribe(Audio()).Text;

        using var loaded = Small(type, size is null ? 50 : null);
        loaded.Deserialize(saved.Serialize());
        Assert.Equal(expected, ((ISpeechRecognizer<double>)loaded).Transcribe(Audio()).Text);
        Assert.Equal(size ?? 34, Property(type, "VocabSize").GetValue(loaded.GetOptions()));

        const BindingFlags any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        var network = saved.GetType().GetProperty("Network", any);
        if (network?.GetValue(saved) is ConformerAsrNetwork<double> from)
        {
            var to = Read<ConformerAsrNetwork<double>>(network, loaded);
            Assert.Equal((from.StartToken, from.EndToken, from.SentenceBoundary), (to.StartToken, to.EndToken, to.SentenceBoundary));
            // The networks that read the waveform directly: also the scores behind the text.
            Tensor<double> logits = saved.Predict(Audio()), again = loaded.Predict(Audio());
            Assert.Equal(logits.Shape.ToArray(), again.Shape.ToArray());
            for (int i = 0; i < logits.Length; i++) Assert.Equal(logits[i], again[i], 9);
        }
    }

    /// <summary>The options of every recognizer with a built-in token list.</summary>
    public static IEnumerable<object[]> OptionsWithVocabulary() => typeof(ConformerCTCOptions).Assembly.GetExportedTypes()
        .Where(type => type.Name.EndsWith("Options", StringComparison.Ordinal) && !type.ContainsGenericParameters
            && type.GetField("_vocabSize", BindingFlags.Instance | BindingFlags.NonPublic) is not null)
        .Select(type => new object[] { type });

    [Theory]
    [MemberData(nameof(OptionsWithVocabulary))]
    public void OutputSize_FollowsTheVocabulary_UnlessSet(Type type)
    {
        var tokens = Property(type, "Vocabulary");
        var size = Property(type, "VocabSize");
        object options = New(type);
        Assert.Equal(Read<string[]>(tokens, options).Length, size.GetValue(options));

        tokens.SetValue(options, Vocabulary);
        Assert.Equal(4, size.GetValue(options));
        if (type.GetConstructor(new[] { type }) is { } copy)
        {
            object copied = copy.Invoke(new[] { options });
            tokens.SetValue(copied, new[] { "<blank>", "x" });
            Assert.Equal(2, size.GetValue(copied));
        }

        size.SetValue(options, 9);
        tokens.SetValue(options, new[] { "<blank>", "x" });
        Assert.Equal(9, size.GetValue(options));
    }

    [Fact]
    public void OutputSize_IsCheckedForEveryRecognizer() => Assert.Equal(34, OptionsWithVocabulary().Count());
}
