using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Controllers;
using AiDotNet.Serving.Models;
using AiDotNet.Serving.Models.Anthropic;
using AiDotNet.Serving.Models.OpenAi;
using AiDotNet.Serving.Services;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Serving.Tests;

public sealed class OpenAiChatTemplateAndToolsTests
{
    [Theory]
    [InlineData("chatml", "<|im_start|>")]
    [InlineData("llama3", "<|start_header_id|>")]
    [InlineData("legacy", "User: Hi")]
    public async Task StartupTemplateOverridesTokenizerDetectionForBothChatApis(string name, string marker)
    {
        const string model = "test-model";
        var templates = new ChatTemplateRegistry();
        var tokenizers = new TokenizerRegistry(templates);
        var tokenizer = new CharTestTokenizer();
        tokenizers.Register(model, tokenizer);
        templates.Register(model, name == "chatml" ? Llama3ChatTemplate.Instance : ChatMlChatTemplate.Instance);
        var repo = new StubModelRepository(model);
        var startup = new ModelStartupService(repo, NullLogger<ModelStartupService>.Instance,
            Microsoft.Extensions.Options.Options.Create(new ServingOptions()), tokenizers, templates);
        startup.TryRegisterStartupTokenizer(new StartupModel { Name = model, ChatTemplate = name });
        var generation = new StubTextGenerationService(tokenizer, "ok");
        var openAi = new OpenAiController(repo, tokenizers, generation, NullLogger<OpenAiController>.Instance,
            chatTemplates: templates);
        var anthropic = new AnthropicController(repo, tokenizers, generation, NullLogger<AnthropicController>.Instance,
            chatTemplates: templates);

        Assert.IsType<OkObjectResult>(await openAi.ChatCompletions(new ChatCompletionRequest
        {
            Model = model, Messages = { new ChatMessage { Role = "user", Content = "Hi" } }
        }, CancellationToken.None));
        string expected = generation.LastPrompt;
        Assert.Contains(marker, expected);
        var request = new AnthropicMessageRequest
        {
            Model = model, Messages = { new AnthropicMessage { Role = "user", Content = "Hi" } }
        };
        Assert.IsType<OkObjectResult>(await anthropic.Messages(request, CancellationToken.None));
        Assert.Equal(expected, generation.LastPrompt);
        var count = Assert.IsType<OkObjectResult>(anthropic.CountTokens(request));
        Assert.Equal(expected.Length, Assert.IsType<AnthropicCountTokensResponse>(count.Value).InputTokens);
    }

    [Fact]
    public async Task UnsupportedChatTemplateFailsBeforeStartupModelLoading()
    {
        var options = new ServingOptions();
        options.StartupModels.Add(new StartupModel { Name = "lm", Path = "missing.bin", ChatTemplate = "unknown" });
        var service = new ModelStartupService(new StubModelRepository("lm"), NullLogger<ModelStartupService>.Instance,
            Microsoft.Extensions.Options.Options.Create(options), chatTemplates: new ChatTemplateRegistry());
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => service.StartAsync(CancellationToken.None));
        Assert.Contains("ChatTemplate", error.Message);
    }

    [Fact]
    public void TokenizerSourceAllowsRootAndHubIdsButRejectsTraversal()
    {
        var root = Directory.CreateTempSubdirectory();
        try
        {
            string Resolve(string source) => ModelStartupService.ResolveTokenizerSource(root.FullName, source)
                ?? throw new InvalidOperationException("Valid tokenizer source was rejected.");
            Assert.Equal(root.FullName, Path.TrimEndingDirectorySeparator(Resolve(".")));
            Assert.Equal(root.FullName, Resolve(root.FullName));
            Assert.Equal("gpt2", Resolve("gpt2"));
            Assert.Equal("org/repo-name", Resolve("org/repo-name"));
            var local = root.CreateSubdirectory("gpt2");
            Assert.Equal(local.FullName, Resolve("gpt2"));
            foreach (string invalid in new[] { "../outside", root.FullName + "-other", "org/../missing.json", "org/sub/repo", "a..b" })
                Assert.Null(ModelStartupService.ResolveTokenizerSource(root.FullName, invalid));
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task NonStreamingPlainRequestStopsAtFirstDecodedMatch(bool chat)
    {
        var (controller, generation, _) = CreateTestController("abcSTOPdiscarded");
        if (chat)
        {
            var response = await controller.ChatCompletions(new ChatCompletionRequest
            {
                Model = "test-model", Messages = { new ChatMessage { Role = "user", Content = "Hi" } }, Stop = "STOP"
            }, CancellationToken.None);
            var result = Assert.IsType<ChatCompletionResponse>(Assert.IsType<OkObjectResult>(response).Value);
            Assert.Equal("abc", Assert.Single(result.Choices).Message?.Content);
            Assert.NotNull(result.Usage);
            Assert.Equal(3, result.Usage.CompletionTokens);
        }
        else
        {
            var response = await controller.Completions(new CompletionRequest
            {
                Model = "test-model", Prompt = "Hi", Stop = "STOP"
            }, CancellationToken.None);
            var result = Assert.IsType<CompletionResponse>(Assert.IsType<OkObjectResult>(response).Value);
            Assert.Equal("abc", Assert.Single(result.Choices).Text);
            Assert.NotNull(result.Usage);
            Assert.Equal(3, result.Usage.CompletionTokens);
        }
        Assert.Equal(7, generation.StreamTokensRead);
    }

    [Fact]
    public async Task NonStreamingStopRequestReportsProducerErrors()
    {
        var (controller, generation, _) = CreateTestController("abcdef");
        generation.FailStream = true;
        var response = await controller.Completions(new CompletionRequest
        {
            Model = "test-model", Prompt = "Hi", Stop = "STOP"
        }, CancellationToken.None);
        Assert.Equal(StatusCodes.Status500InternalServerError, Assert.IsType<ObjectResult>(response).StatusCode);
    }

    private static List<ToolDefinition> SampleTools() => new()
    {
        new ToolDefinition
        {
            Type = "function",
            Function = new FunctionDefinition
            {
                Name = "get_weather",
                Description = "Get weather for a city",
                Parameters = JObject.Parse("""
                {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string", "minLength": 1 },
                        "unit": { "type": ["string", "null"], "enum": ["c", "f"] }
                    },
                    "required": ["city"]
                }
                """)
            }
        },
        new ToolDefinition
        {
            Type = "function",
            Function = new FunctionDefinition
            {
                Name = "get_time",
                Description = "Get current time in timezone",
                Parameters = JObject.Parse("""
                {
                    "type": "object",
                    "properties": {
                        "tz": { "type": "string" }
                    },
                    "required": ["tz"]
                }
                """)
            }
        }
    };

    private static List<ChatMessage> MultiTurnToolConversation() => new()
    {
        new ChatMessage { Role = "system", Content = "You are a helpful assistant." },
        new ChatMessage { Role = "user", Content = "What is the weather in Paris?" },
        new ChatMessage
        {
            Role = "assistant",
            Content = null,
            ToolCalls = new List<ToolCall>
            {
                new ToolCall
                {
                    Index = 0,
                    Id = "call_1",
                    Type = "function",
                    Function = new FunctionCallOut { Name = "get_weather", Arguments = "{\"city\":\"Paris\"}" }
                }
            }
        },
        new ChatMessage
        {
            Role = "tool",
            ToolCallId = "call_1",
            Name = "get_weather",
            Content = "{\"temp_c\":18}"
        }
    };

    [Fact]
    public void ChatMlTemplate_RendersMultiTurnToolConversationAndToolsBlock()
    {
        string rendered = ChatMlChatTemplate.Instance.Render(MultiTurnToolConversation(), SampleTools());

        Assert.Contains("<|im_start|>system\n", rendered);
        Assert.Contains("<tools>", rendered);
        Assert.Contains("get_weather", rendered);
        Assert.Contains("<|im_start|>user\nWhat is the weather in Paris?<|im_end|>", rendered);
        Assert.Contains("<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>", rendered);
        Assert.Contains("<|im_start|>tool\n<tool_response>", rendered);
        Assert.Contains("\"tool_call_id\":\"call_1\"", rendered);
        Assert.EndsWith("<|im_start|>assistant\n", rendered);
    }

    [Fact]
    public void Llama3Template_RendersMultiTurnToolConversationAndToolsBlock()
    {
        string rendered = Llama3ChatTemplate.Instance.Render(MultiTurnToolConversation(), SampleTools());

        Assert.StartsWith("<|begin_of_text|>", rendered);
        Assert.Contains("<|start_header_id|>system<|end_header_id|>\n\n", rendered);
        Assert.Contains("<tools>", rendered);
        Assert.Contains("<|start_header_id|>user<|end_header_id|>\n\nWhat is the weather in Paris?<|eot_id|>", rendered);
        Assert.Contains("<|start_header_id|>ipython<|end_header_id|>\n\n", rendered);
        Assert.Contains("\"tool_call_id\":\"call_1\"", rendered);
        Assert.EndsWith("<|start_header_id|>assistant<|end_header_id|>\n\n", rendered);
    }

    [Fact]
    public void ChatTemplateRegistry_DetectsChatMlAndLlama3FromTokenizerConfigJson()
    {
        var registry = new ChatTemplateRegistry();
        string tempDir = Path.Combine(Path.GetTempPath(), "aidn-chat-tmpl-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            File.WriteAllText(
                Path.Combine(tempDir, "tokenizer_config.json"),
                "{\"chat_template\": \"{% for m in messages %}<|im_start|>{{ m.role }}\\n{{ m.content }}<|im_end|>\\n{% endfor %}\"}");
            var detectedChatMl = registry.DetectFromTokenizerDirectory(tempDir);
            Assert.NotNull(detectedChatMl);
            Assert.Equal("chatml", detectedChatMl.Name);

            File.WriteAllText(
                Path.Combine(tempDir, "tokenizer_config.json"),
                "{\"chat_template\": \"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\\n\\n<|eot_id|>\"}");
            var detectedLlama3 = registry.DetectFromTokenizerDirectory(tempDir);
            Assert.NotNull(detectedLlama3);
            Assert.Equal("llama3", detectedLlama3.Name);
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void ToolConstraintFactory_CachesCompiledDfaAcrossRepeatedBuilds()
    {
        ToolConstraintFactory.ClearCache();
        var tokenizer = new CharTestTokenizer();
        var tools = SampleTools();

        var swCold = Stopwatch.StartNew();
        var (first, mode1) = ToolConstraintFactory.Build(tools, new JValue("required"), tokenizer, tokenizer.EosId);
        swCold.Stop();

        Assert.True(mode1);
        Assert.NotNull(first);
        Assert.Equal(1, ToolConstraintFactory.CachedPrototypeCount);

        var swWarm = Stopwatch.StartNew();
        var (second, mode2) = ToolConstraintFactory.Build(tools, new JValue("required"), tokenizer, tokenizer.EosId);
        swWarm.Stop();

        Assert.True(mode2);
        Assert.NotNull(second);
        Assert.NotSame(first, second); // forked independent cursor
        Assert.Equal(1, ToolConstraintFactory.CachedPrototypeCount);
    }

    [Fact]
    public async Task OpenAiController_AutoToolMode_HandlesPlainTextAndParallelToolCalls()
    {
        var (controller, textGen, _) = CreateTestController(
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>\n" +
            "<tool_call>\n{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}\n</tool_call>");

        var req = new ChatCompletionRequest
        {
            Model = "test-model",
            Messages = new List<ChatMessage> { new() { Role = "user", Content = "Weather in Paris and time in UTC" } },
            Tools = SampleTools(),
            ToolChoice = new JValue("auto")
        };

        var result = await controller.ChatCompletions(req, CancellationToken.None);
        var ok = Assert.IsType<OkObjectResult>(result);
        var resp = Assert.IsType<ChatCompletionResponse>(ok.Value);
        Assert.Single(resp.Choices);
        Assert.Equal("tool_calls", resp.Choices[0].FinishReason);
        Assert.Null(resp.Choices[0].Message?.Content);
        Assert.NotNull(resp.Choices[0].Message?.ToolCalls);
        Assert.Equal(2, resp.Choices[0].Message?.ToolCalls?.Count);
        Assert.Equal("get_weather", resp.Choices[0].Message?.ToolCalls?[0].Function?.Name);
        Assert.Equal("get_time", resp.Choices[0].Message?.ToolCalls?[1].Function?.Name);
        Assert.Contains("<tools>", textGen.LastPrompt);

        // Plain-text reply under tool_choice: "auto"
        textGen.OutputText = "It is sunny today.";
        var plainResult = await controller.ChatCompletions(req, CancellationToken.None);
        var plainOk = Assert.IsType<OkObjectResult>(plainResult);
        var plainResp = Assert.IsType<ChatCompletionResponse>(plainOk.Value);
        Assert.Equal("stop", plainResp.Choices[0].FinishReason);
        Assert.Equal("It is sunny today.", plainResp.Choices[0].Message?.Content);
        Assert.Null(plainResp.Choices[0].Message?.ToolCalls);
    }

    [Fact]
    public async Task OpenAiController_StreamingTools_EmitsOpenAiDeltaToolCallsSseChunks()
    {
        var (controller, _, httpContext) = CreateTestController(
            "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}");

        var req = new ChatCompletionRequest
        {
            Model = "test-model",
            Messages = new List<ChatMessage> { new() { Role = "user", Content = "Weather in Paris" } },
            Tools = SampleTools(),
            ToolChoice = new JValue("required"),
            Stream = true
        };

        var result = await controller.ChatCompletions(req, CancellationToken.None);
        Assert.IsType<EmptyResult>(result);

        httpContext.Response.Body.Position = 0;
        string sse = await new StreamReader(httpContext.Response.Body, Encoding.UTF8).ReadToEndAsync();
        Assert.Contains("\"tool_calls\"", sse);
        Assert.Contains("\"get_weather\"", sse);
        Assert.Contains("\\\"city\\\":\\\"Paris\\\"", sse);
        Assert.Contains("\"finish_reason\":\"tool_calls\"", sse);
        Assert.Contains("data: [DONE]", sse);
    }

    [Fact]
    public async Task OpenAiController_NullToolCallsEntry_Returns400InsteadOf500()
    {
        var (controller, _, _) = CreateTestController("ok");
        var req = Newtonsoft.Json.JsonConvert.DeserializeObject<ChatCompletionRequest>(
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[null]}]}");
        Assert.NotNull(req);

        var result = await controller.ChatCompletions(req, CancellationToken.None);
        var obj = Assert.IsType<ObjectResult>(result);
        Assert.Equal(StatusCodes.Status400BadRequest, obj.StatusCode);
    }

    private static (OpenAiController Controller, StubTextGenerationService TextGen, DefaultHttpContext HttpContext)
        CreateTestController(string modelOutput)
    {
        var tokenizer = new CharTestTokenizer();
        var repo = new StubModelRepository("test-model");
        var chatTemplates = new ChatTemplateRegistry();
        chatTemplates.Register("test-model", ChatMlChatTemplate.Instance);
        var tokRegistry = new TokenizerRegistry(chatTemplates);
        tokRegistry.Register("test-model", tokenizer);
        var textGen = new StubTextGenerationService(tokenizer, modelOutput);

        var controller = new OpenAiController(
            repo,
            tokRegistry,
            textGen,
            NullLogger<OpenAiController>.Instance,
            new ServingLimitsOptions(),
            chatTemplates);

        var httpContext = new DefaultHttpContext();
        httpContext.Response.Body = new MemoryStream();
        controller.ControllerContext = new ControllerContext { HttpContext = httpContext };
        return (controller, textGen, httpContext);
    }

    private sealed class CharTestTokenizer : ITokenizer
    {
        private readonly Vocabulary _vocab;
        private readonly Dictionary<char, int> _charToId = new();
        private readonly string[] _idToText;

        public int EosId { get; }

        public CharTestTokenizer()
        {
            const string chars = " \n\t{}[]\":,-.0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_/<>|";
            _vocab = new Vocabulary();
            _idToText = new string[chars.Length + 1];
            for (int i = 0; i < chars.Length; i++)
            {
                string s = chars[i].ToString();
                _vocab.AddToken(s);
                _charToId[chars[i]] = i;
                _idToText[i] = s;
            }
            _vocab.AddToken("<|im_end|>");
            EosId = chars.Length;
            _idToText[EosId] = string.Empty;
        }

        public IVocabulary Vocabulary => _vocab;
        public SpecialTokens SpecialTokens => new() { EosToken = "<|im_end|>" };
        public int VocabularySize => _idToText.Length;

        public List<string> Tokenize(string text) => text.Select(c => c.ToString()).ToList();

        public TokenizationResult Encode(string text, EncodingOptions? options = null)
        {
            var ids = new List<int>(text.Length);
            foreach (char c in text)
            {
                if (_charToId.TryGetValue(c, out int id)) ids.Add(id);
            }
            return new TokenizationResult { TokenIds = ids };
        }

        public List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null)
            => texts.Select(t => Encode(t, options)).ToList();

        public string Decode(List<int> tokenIds, bool skipSpecialTokens = true)
        {
            var sb = new StringBuilder(tokenIds.Count);
            foreach (int id in tokenIds)
            {
                if (id >= 0 && id < _idToText.Length) sb.Append(_idToText[id]);
            }
            return sb.ToString();
        }

        public List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true)
            => tokenIdsBatch.Select(ids => Decode(ids, skipSpecialTokens)).ToList();

        public List<int> ConvertTokensToIds(List<string> tokens) => tokens.Select(t => _vocab.GetTokenId(t)).ToList();
        public List<string> ConvertIdsToTokens(List<int> ids) => ids.Select(id => id >= 0 && id < _idToText.Length ? _idToText[id] : string.Empty).ToList();
        public void Cleanup() { }
    }

    private sealed class StubModelRepository : IModelRepository
    {
        private readonly ModelInfo _info;

        public StubModelRepository(string name)
        {
            _info = new ModelInfo { Name = name, NumericType = NumericType.Float, LoadedAt = DateTime.UtcNow };
        }

        public bool LoadModel<T>(string name, IServableModel<T> model, string? sourcePath = null) => true;
        public bool LoadModelFromRegistry<T>(string name, IServableModel<T> model, int registryVersion, string registryStage, string? sourcePath = null) => true;
        public bool LoadMultimodalModel<T>(string name, IServableMultimodalModel<T> model, string? sourcePath = null) => true;
        public IServableModel<T>? GetModel<T>(string name) => null;
        public IServableMultimodalModel<T>? GetMultimodalModel<T>(string name) => null;
        public bool UnloadModel(string name) => false;
        public ModelInfo? GetModelInfo(string name) => string.Equals(name, _info.Name, StringComparison.OrdinalIgnoreCase) ? _info : null;
        public List<ModelInfo> GetAllModelInfo() => new() { _info };
        public bool ModelExists(string name) => string.Equals(name, _info.Name, StringComparison.OrdinalIgnoreCase);
    }

    private sealed class StubTextGenerationService : ITextGenerationService
    {
        private readonly CharTestTokenizer _tokenizer;
        public string OutputText { get; set; }
        public string LastPrompt { get; private set; } = string.Empty;
        public int StreamTokensRead { get; private set; }
        public bool FailStream { get; set; }

        public StubTextGenerationService(CharTestTokenizer tokenizer, string outputText)
        {
            _tokenizer = tokenizer;
            OutputText = outputText;
        }

        public bool SupportsGeneration(string modelName, NumericType numericType) => true;

        public SpeculativeDecodingResponse Generate(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            CancellationToken cancellationToken = default)
        {
            LastPrompt = _tokenizer.Decode((request.InputTokens ?? Array.Empty<int>()).ToList(), skipSpecialTokens: false);
            var outIds = _tokenizer.Encode(OutputText).TokenIds;
            return new SpeculativeDecodingResponse
            {
                GeneratedTokens = outIds.ToArray(),
                NumGenerated = outIds.Count
            };
        }

        public Task<SpeculativeDecodingResponse> GenerateAsync(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            CancellationToken cancellationToken = default)
            => Task.FromResult(Generate(modelName, numericType, request, cancellationToken));

        public IEnumerable<int> GenerateStream(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            CancellationToken cancellationToken = default)
        {
            LastPrompt = _tokenizer.Decode((request.InputTokens ?? Array.Empty<int>()).ToList(), skipSpecialTokens: false);
            return _tokenizer.Encode(OutputText).TokenIds;
        }

        public async IAsyncEnumerable<int> GenerateStreamAsync(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            foreach (int tok in GenerateStream(modelName, numericType, request, cancellationToken))
            {
                cancellationToken.ThrowIfCancellationRequested();
                await Task.Yield();
                if (FailStream) throw new InvalidOperationException("test producer failure");
                StreamTokensRead++;
                yield return tok;
            }
        }
    }
}
