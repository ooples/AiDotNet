using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.LinearAlgebra;
using AiDotNet.ModelLoading.Pretrained;
using Xunit;

namespace AiDotNetTests.UnitTests.Agentic.Local
{
    /// <summary>
    /// Hugging Face configs may list several end-of-sequence ids (Llama 3: <c>&lt;|end_of_text|&gt;</c> = 128001 and
    /// <c>&lt;|eot_id|&gt;</c> = 128009). Generation must stop on any of them, as <c>generate(eos_token_id=[...])</c>
    /// does, and a caller's own stop list must replace the default (#2950 follow-up).
    /// </summary>
    public class MultiEosStopTokenTests
    {
        private const int EndOfText = 128001;
        private const int EndOfTurn = 128009;
        private const int Vocabulary = 128256;
        private const int Hello = 10;
        private const int World = 11;

        private const string Llama3StyleConfig = @"{
            ""architectures"": [""LlamaForCausalLM""],
            ""model_type"": ""llama"",
            ""hidden_size"": 64,
            ""intermediate_size"": 128,
            ""num_hidden_layers"": 2,
            ""num_attention_heads"": 4,
            ""num_key_value_heads"": 2,
            ""vocab_size"": 128256,
            ""max_position_embeddings"": 256,
            ""rms_norm_eps"": 1e-5,
            ""rope_theta"": 500000.0,
            ""bos_token_id"": 128000,
            ""eos_token_id"": [128001, 128009]
        }";

        [Fact(Timeout = 60000)]
        public async Task Config_ExposesEveryEosId_AndKeepsTheFirstAsEosTokenId()
        {
            await Task.Yield();

            var config = HuggingFaceConfig.Parse(Llama3StyleConfig);

            Assert.Equal(new[] { EndOfText, EndOfTurn }, config.EosTokenIds);
            Assert.Equal(EndOfText, config.EosTokenId);
        }

        [Theory(Timeout = 60000)]
        [InlineData(EndOfText)]
        [InlineData(EndOfTurn)]
        public async Task Engine_WithConfigEosIds_StopsOnEitherId(int endToken)
        {
            var config = HuggingFaceConfig.Parse(Llama3StyleConfig);
            var tokenizer = new IdTokenizer(eosTokenId: EndOfText, stopTokenIds: config.EosTokenIds);
            var model = new ScriptedCausalModel(new[] { Hello, World, endToken, Hello, Hello });
            var engine = new LocalEngineChatClient<double>(model, tokenizer);

            var response = await engine.GetResponseAsync(new[] { ChatMessage.User("hi") },
                new ChatOptions { Temperature = 0.0, MaxOutputTokens = 5 });

            Assert.Equal("hello world", response.Text);
            Assert.Equal(ChatFinishReason.Stop, response.FinishReason);
            Assert.Equal(2, (response.Usage ?? throw new InvalidOperationException("Usage is required.")).OutputTokens);
        }

        [Fact(Timeout = 60000)]
        public async Task Engine_Streaming_WithConfigEosIds_StopsOnTheSecondId()
        {
            var config = HuggingFaceConfig.Parse(Llama3StyleConfig);
            var tokenizer = new IdTokenizer(eosTokenId: EndOfText, stopTokenIds: config.EosTokenIds);
            var model = new ScriptedCausalModel(new[] { Hello, EndOfTurn, World, World });
            var engine = new LocalEngineChatClient<double>(model, tokenizer);

            var text = string.Empty;
            ChatFinishReason? finish = null;
            await foreach (var update in engine.GetStreamingResponseAsync(new[] { ChatMessage.User("hi") },
                new ChatOptions { Temperature = 0.0, MaxOutputTokens = 4 }))
            {
                text += update.TextDelta ?? string.Empty;
                finish = update.FinishReason ?? finish;
            }

            Assert.Equal("hello", text);
            Assert.Equal(ChatFinishReason.Stop, finish);
        }

        [Fact(Timeout = 60000)]
        public async Task Engine_UserStopList_OverridesTheConfigIds()
        {
            var config = HuggingFaceConfig.Parse(Llama3StyleConfig);
            var tokenizer = new IdTokenizer(eosTokenId: EndOfText, stopTokenIds: config.EosTokenIds);
            // <|eot_id|> is no longer a stop token once the caller supplies its own list; "world" is.
            var model = new ScriptedCausalModel(new[] { Hello, EndOfTurn, World, Hello });
            var engine = new LocalEngineChatClient<double>(model, tokenizer,
                options: new LocalEngineOptions { StopTokenIds = new[] { World } });

            var response = await engine.GetResponseAsync(new[] { ChatMessage.User("hi") },
                new ChatOptions { Temperature = 0.0, MaxOutputTokens = 4 });

            Assert.Equal(ChatFinishReason.Stop, response.FinishReason);
            Assert.Equal(2, (response.Usage ?? throw new InvalidOperationException("Usage is required.")).OutputTokens);
            Assert.Equal("hello <eot>", response.Text);
        }

        [Fact(Timeout = 60000)]
        public async Task Engine_BeamSearch_WithConfigEosIds_FinishesOnTheSecondId()
        {
            var config = HuggingFaceConfig.Parse(Llama3StyleConfig);
            var tokenizer = new IdTokenizer(eosTokenId: EndOfText, stopTokenIds: config.EosTokenIds);
            var model = new ScriptedCausalModel(new[] { Hello, EndOfTurn, World, World });
            var engine = new LocalEngineChatClient<double>(model, tokenizer,
                options: new LocalEngineOptions { BeamWidth = 2 });

            var response = await engine.GetResponseAsync(new[] { ChatMessage.User("hi") },
                new ChatOptions { MaxOutputTokens = 4 });

            Assert.Equal(ChatFinishReason.Stop, response.FinishReason);
            Assert.Equal("hello", response.Text);
        }

        [Fact(Timeout = 60000)]
        public async Task Options_Validate_RejectsNegativeStopIds()
        {
            await Task.Yield();

            var options = new LocalEngineOptions { StopTokenIds = new[] { 3, -1 } };

            Assert.Throws<ArgumentOutOfRangeException>(() => options.Validate());
            Assert.Throws<ArgumentOutOfRangeException>(() => new LocalEngineChatClient<double>(
                new ScriptedCausalModel(new[] { Hello }), new IdTokenizer(EndOfText, new[] { EndOfText }), options: options));
        }

        // Emits the scripted token at each step (all other logits zero), so greedy decoding follows the script.
        private sealed class ScriptedCausalModel : ICausalLanguageModel<double>
        {
            private readonly int[] _sequence;

            public ScriptedCausalModel(int[] sequence) => _sequence = sequence;

            public int VocabularySize => Vocabulary;

            public Vector<double> NextTokenLogits(IReadOnlyList<int> tokenIds)
            {
                // The step is how many tokens follow the one-token prompt, so beam hypotheses see the same script.
                int step = Math.Max(0, tokenIds.Count - 1);
                int id = _sequence[Math.Min(step, _sequence.Length - 1)];
                var logits = new double[VocabularySize];
                logits[id] = 100.0;
                return new Vector<double>(logits);
            }
        }

        // Ids map to fixed words; both end tokens decode to visible markers so a leak would show in the text.
        private sealed class IdTokenizer : IGenerationTokenizer
        {
            public IdTokenizer(int eosTokenId, IReadOnlyList<int> stopTokenIds)
            {
                EosTokenId = eosTokenId;
                StopTokenIds = stopTokenIds;
            }

            public int EosTokenId { get; }

            public IReadOnlyList<int> StopTokenIds { get; }

            public IReadOnlyList<int> Encode(string text) => new[] { Hello };

            public string Decode(IReadOnlyList<int> tokenIds) => string.Join(" ", tokenIds.Select(id => id switch
            {
                Hello => "hello",
                World => "world",
                EndOfText => "<eos>",
                EndOfTurn => "<eot>",
                _ => "?"
            }));
        }
    }
}
