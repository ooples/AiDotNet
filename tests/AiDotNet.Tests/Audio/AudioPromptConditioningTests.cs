using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Audio;
using AiDotNet.Audio.Generation;
using AiDotNet.Audio.Multimodal;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Models;
using Xunit;

namespace AiDotNet.Tests.Audio
{
    /// <summary>
    /// The seven audio models that take a text prompt (ACE-Step, YuE, Audio Flamingo 2, Music Flamingo, Pengi,
    /// Qwen2-Audio, SALMONN) encode it with a real text conditioner passed to their constructors (#3057), in place of
    /// the hash-seeded sine vector they used before, which carried none of the prompt's meaning.
    /// </summary>
    public class AudioPromptConditioningTests
    {
        private const int Width = 16;

        private static readonly Lazy<QwenTextTokenizer> Qwen = new(() => new QwenTextTokenizer(QwenTokenizer.Qwen2(Array.Empty<string>())));

        private static JsonElement Load(string name)
        {
            string relative = Path.Combine("Audio", "ReferenceData", name);
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
            return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
        }

        private static Qwen2TextConditioner<float> TinyQwenConditioner() =>
            new(Qwen.Value, options: new Qwen2TextConditionerOptions { HiddenSize = Width, NumLayers = 1, NumHeads = 2, NumKvHeads = 1 });

        private static NeuralNetworkArchitecture<float> Architecture() =>
            new(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: Width, outputSize: Width);

        private static Qwen2Audio<float> TinyQwen2Audio(IConditioningModule<float>? conditioner) =>
            new(Architecture(), new Qwen2AudioOptions
            {
                AudioEncoderDim = Width,
                NumAudioEncoderLayers = 1,
                NumAudioEncoderHeads = 2,
                LMHiddenDim = Width,
                NumLMLayers = 1,
                NumLMHeads = 2,
                VocabSize = 64,
                AdapterDim = Width,
                NumLatentTokens = 4,
            }, optimizer: null, textConditioner: conditioner);

        [Fact(Timeout = 120000)]
        public async Task QwenTokenizer_MatchesHuggingFaceIdsForTheQwenBackedModels()
        {
            await Task.Yield();
            // Qwen2-Audio (Qwen-7B), Audio Flamingo 2 (Qwen2.5-3B) and Music Flamingo (Qwen2.5-7B) share this vocabulary;
            // the ids are transformers' AutoTokenizer output for each released tokenizer.
            var root = Load("qwen_audio_prompt_tokenizer_reference.json");
            var noPadding = new EncodingOptions { AddSpecialTokens = true };
            int checkedCases = 0;
            foreach (var model in root.GetProperty("tokenizers").EnumerateObject())
            {
                foreach (var entry in model.Value.EnumerateArray())
                {
                    string text = entry.GetProperty("text").GetString() ?? string.Empty;
                    var expected = entry.GetProperty("input_ids").EnumerateArray().Select(v => v.GetInt32()).ToArray();
                    var actual = Qwen.Value.Encode(text, noPadding).TokenIds.ToArray();
                    Assert.True(expected.SequenceEqual(actual),
                        $"{model.Name} '{text}': expected [{string.Join(", ", expected)}], got [{string.Join(", ", actual)}].");
                    checkedCases++;
                }
            }

            Assert.Equal(9, checkedCases);
        }

        [Fact(Timeout = 300000)]
        public async Task Qwen2Audio_PromptsWithDifferentMeaningsGetDifferentConditioning()
        {
            await Task.Yield();
            var model = TinyQwen2Audio(TinyQwenConditioner());

            var dog = model.EncodePrompt("Is there a dog barking in this clip?").ToArray();
            var jazz = model.EncodePrompt("Describe the mood of this jazz recording.").ToArray();
            var dogAgain = model.EncodePrompt("Is there a dog barking in this clip?").ToArray();

            Assert.Equal(Width, dog.Length);
            Assert.All(dog, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
            Assert.True(dog.Zip(jazz, (a, b) => Math.Abs(a - b)).Max() > 1e-6f, "Different prompts gave the same conditioning.");
            Assert.Equal(dog, dogAgain);
        }

        [Fact(Timeout = 300000)]
        public async Task Conditioning_FollowsTheTokensNotAHashOfTheString()
        {
            await Task.Yield();
            // The old placeholder seeded a sine with a hash of the string, so any edit moved every element. Through a
            // tokenizer, prompts that differ only in a word differ in that token, and a conditioner reads the tokens.
            var conditioner = TinyQwenConditioner();
            var engine = AiDotNetEngine.Current;
            var a = AudioPromptConditioning.Encode(engine, conditioner, "a calm piano melody", Width, "test", "reference").ToArray();
            var b = AudioPromptConditioning.Encode(engine, conditioner, "an angry metal riff", Width, "test", "reference").ToArray();
            Assert.NotEqual(a, b);

            // The vector is the conditioner's own pooled output for the prompt's tokens (a hash of the string would
            // differ between prompts too, but would not equal this).
            var content = conditioner.TokenizeContent("a calm piano melody") ?? throw new InvalidOperationException("No tokens.");
            var hidden = conditioner.EncodeText(content);
            if (hidden.Shape.Length == 2) hidden = engine.Reshape(hidden, new[] { 1, hidden.Shape[0], hidden.Shape[1] });
            var pooled = conditioner.GetPooledEmbedding(hidden).ToArray();
            Assert.Equal(Width, pooled.Length);
            Assert.Equal(pooled, a);

            // The conditioner's ids are the tokenizer's, padded after the prompt.
            var expected = Qwen.Value.Encode("a calm piano melody", new EncodingOptions()).TokenIds.Select(i => (float)i).ToArray();
            var ids = conditioner.Tokenize("a calm piano melody").ToArray();
            Assert.Equal(expected, ids.Take(expected.Length).ToArray());
        }

        [Fact(Timeout = 120000)]
        public async Task PromptWithoutConditioner_ThrowsAndNamesTheReferenceEncoder()
        {
            await Task.Yield();
            var model = TinyQwen2Audio(null);
            var error = Assert.Throws<InvalidOperationException>(() => model.EncodePrompt("Describe this audio."));
            Assert.Contains("Qwen", error.Message);
            Assert.Contains("textConditioner", error.Message);
        }

        public static TheoryData<string> Models => new()
        {
            "ACEStep", "YuE", "AudioFlamingo2", "MusicFlamingo", "Pengi", "Qwen2Audio", "SALMONN",
        };

        [Theory(Timeout = 120000)]
        [MemberData(nameof(Models))]
        public async Task ConditionerOfTheWrongWidth_IsRejectedAtConstruction(string name)
        {
            await Task.Yield();
            // Every model keeps its documented prompt width by default, so a 16-wide conditioner cannot fit any of them.
            var conditioner = TinyQwenConditioner();
            var arch = Architecture();
            Action build = name switch
            {
                "ACEStep" => () => _ = new ACEStep<float>(arch, new ACEStepOptions(), optimizer: null, textConditioner: conditioner),
                "YuE" => () => _ = new YuE<float>(arch, new YuEOptions(), optimizer: null, textConditioner: conditioner),
                "AudioFlamingo2" => () => _ = new AudioFlamingo2<float>(arch, new AudioFlamingo2Options(), optimizer: null, textConditioner: conditioner),
                "MusicFlamingo" => () => _ = new MusicFlamingo<float>(arch, new MusicFlamingoOptions(), optimizer: null, textConditioner: conditioner),
                "Pengi" => () => _ = new Pengi<float>(arch, new PengiOptions(), optimizer: null, textConditioner: conditioner),
                "Qwen2Audio" => () => _ = new Qwen2Audio<float>(arch, new Qwen2AudioOptions(), optimizer: null, textConditioner: conditioner),
                "SALMONN" => () => _ = new SALMONN<float>(arch, new SALMONNOptions(), optimizer: null, textConditioner: conditioner),
                _ => throw new ArgumentOutOfRangeException(nameof(name)),
            };

            var error = Assert.Throws<ArgumentException>(build);
            Assert.Contains($"{name}Options.", error.Message);
            Assert.Contains($"{Width}-wide", error.Message);
        }

        [Fact(Timeout = 120000)]
        public async Task DualConditioner_IsRejectedEvenWhenItsWidthsAgree()
        {
            await Task.Yield();
            // CLIP ViT-L/14 and T5-Base are both 768 wide, so a width check alone would accept the pair and pool CLIP's
            // projection of a T5 state.
            var dual = new DualTextConditioner<double>(
                new CLIPTextConditioner<double>(ClipTokenizerFactory.CreateSimple(),
                    options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTL14 }),
                new T5TextConditioner<double>(LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.FlanT5, new[] { "a photo of a cat" }),
                    options: new T5TextConditionerOptions { Variant = T5Variant.Base }));
            Assert.Equal(dual.CLIPEmbeddingDimension, dual.EmbeddingDimension);

            var error = Assert.Throws<ArgumentException>(
                () => AudioPromptConditioning.Validate(dual, dual.EmbeddingDimension, "TestOptions.Width", "TestModel"));
            Assert.Contains("DualTextConditioner", error.Message);
        }

        [Fact(Timeout = 120000)]
        public async Task TripleConditioner_IsRejectedEvenWhenItsWidthsAgree()
        {
            await Task.Yield();
            // The triple conditioner encodes with T5 and pools through CLIP-L: with T5-Base both are 768 wide.
            var triple = new TripleTextConditioner<double>(
                new CLIPTextConditioner<double>(ClipTokenizerFactory.CreateSimple(),
                    options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTL14 }),
                new CLIPTextConditioner<double>(ClipTokenizerFactory.CreateSimple(),
                    options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTBigG14 }),
                new T5TextConditioner<double>(LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.FlanT5, new[] { "a photo of a cat" }),
                    options: new T5TextConditionerOptions { Variant = T5Variant.Base }));

            var error = Assert.Throws<ArgumentException>(
                () => AudioPromptConditioning.Validate(triple, 768, "TestOptions.Width", "TestModel"));
            Assert.Contains("TripleTextConditioner", error.Message);
        }

        [Fact(Timeout = 120000)]
        public async Task ConditionerWithoutUnpaddedTokenization_IsRejected()
        {
            await Task.Yield();
            // IConditioningModule.Tokenize pads to the maximum length and EncodeText gets no attention mask, so pooling
            // would read padding; only TextConditioningBase can tokenize the prompt's real tokens.
            var plain = new AiDotNet.AutoML.SimpleConditioner<double>(Width);
            Assert.Equal(ConditioningType.Text, plain.ConditioningType);
            var error = Assert.Throws<ArgumentException>(
                () => AudioPromptConditioning.Validate(plain, Width, "TestOptions.Width", "TestModel"));
            Assert.Contains("SimpleConditioner", error.Message);
            Assert.Throws<InvalidOperationException>(
                () => AudioPromptConditioning.Encode(AiDotNetEngine.Current, plain, "a calm piano melody", Width, "TestModel", "T5"));
        }

        [Fact(Timeout = 120000)]
        public async Task QwenTextTokenizer_DecodeKeepsAddedTokensWhenAskedTo()
        {
            await Task.Yield();
            var tokenizer = Qwen.Value;
            var ids = tokenizer.Encode("hello").TokenIds;
            ids.Add(tokenizer.Vocabulary.GetTokenId("<|endoftext|>"));
            Assert.EndsWith("<|endoftext|>", tokenizer.Decode(ids, skipSpecialTokens: false));
            Assert.DoesNotContain("<|endoftext|>", tokenizer.Decode(ids, skipSpecialTokens: true));
        }
    }
}
