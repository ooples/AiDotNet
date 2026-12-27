using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Serving.Controllers;
using AiDotNet.Serving.Models;
using AiDotNet.Serving.Models.OpenAi;
using AiDotNet.Serving.Security;
using AiDotNet.Serving.Security.ApiKeys;
using AiDotNet.Serving.Services;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.HttpOverrides;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Serving.Tests;

/// <summary>
/// Unit and integration tests covering reverse-tunnel configuration, process argument construction,
/// secret redaction, SSE unbuffering headers, forwarded-header wiring, and OpenAI Bearer auth
/// with pluggable generative models and tool calling.
/// </summary>
public sealed class ReverseTunnelAndServingCompatibilityTests
{
    [Fact]
    public void ServingReverseTunnelOptions_Defaults_AreDisabledAndValid()
    {
        var options = new ServingReverseTunnelOptions();
        options.Validate();

        Assert.False(options.Enabled);
        Assert.Equal(ReverseTunnelProvider.None, options.Provider);
        Assert.True(options.RestartOnExit);
        Assert.Equal(5, options.RestartDelaySeconds);
        Assert.True(options.TrustForwardedHeaders);
    }

    [Fact]
    public void ServingReverseTunnelOptions_Validate_RejectsInvalidSettings()
    {
        Assert.Throws<InvalidOperationException>(() =>
            new ServingReverseTunnelOptions { Enabled = true, Provider = ReverseTunnelProvider.None }.Validate());

        Assert.Throws<InvalidOperationException>(() =>
            new ServingReverseTunnelOptions { Enabled = true, Provider = (ReverseTunnelProvider)99 }.Validate());

        Assert.Throws<InvalidOperationException>(() =>
            new ServingReverseTunnelOptions { Enabled = true, Provider = ReverseTunnelProvider.Custom, BinaryPath = " " }.Validate());

        Assert.Throws<InvalidOperationException>(() =>
            new ServingReverseTunnelOptions { LocalUrl = "ftp://127.0.0.1:52432" }.Validate());

        Assert.Throws<InvalidOperationException>(() =>
            new ServingReverseTunnelOptions { RestartDelaySeconds = 0 }.Validate());

        Assert.Throws<InvalidOperationException>(() =>
            new ServingReverseTunnelOptions { RestartDelaySeconds = 301 }.Validate());

        Assert.Throws<InvalidOperationException>(() =>
            new ServingReverseTunnelOptions { ExtraArguments = new List<string> { "  " } }.Validate());
    }

    [Fact]
    public void BuildProcessArguments_CloudflaredQuickTunnel_UsesFallbackPortAndNoAutoupdate()
    {
        var options = new ServingReverseTunnelOptions
        {
            Enabled = true,
            Provider = ReverseTunnelProvider.Cloudflared,
            ExtraArguments = new List<string> { "--protocol", "http2" }
        };

        var (fileName, args, env) = ReverseTunnelHostedService.BuildProcessArguments(options, fallbackPort: 52432);

        Assert.Equal("cloudflared", fileName);
        Assert.Equal(
            new[] { "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:52432", "--protocol", "http2" },
            args);
        Assert.Empty(env);
    }

    [Fact]
    public void BuildProcessArguments_CloudflaredNamedTunnel_PassesTokenViaEnvironmentAndRedactsCliSecrets()
    {
        var options = new ServingReverseTunnelOptions
        {
            Enabled = true,
            Provider = ReverseTunnelProvider.Cloudflared,
            BinaryPath = "/usr/local/bin/cloudflared",
            TunnelToken = "eyJ_test_secret_token_value"
        };

        var (fileName, args, env) = ReverseTunnelHostedService.BuildProcessArguments(options, fallbackPort: 52432);

        Assert.Equal("/usr/local/bin/cloudflared", fileName);
        Assert.Equal(new[] { "tunnel", "--no-autoupdate", "run" }, args);
        Assert.DoesNotContain("eyJ_test_secret_token_value", args);
        Assert.Equal("eyJ_test_secret_token_value", env["TUNNEL_TOKEN"]);

        string safeLog = ReverseTunnelHostedService.RedactSensitiveArguments(new[]
        {
            "run", "--token", "tok1", "-t", "tok2", "--api-key", "k1", "--secret", "s1", "--access-token", "a1", "--password=pw1"
        });
        Assert.DoesNotContain("tok1", safeLog, StringComparison.Ordinal);
        Assert.DoesNotContain("tok2", safeLog, StringComparison.Ordinal);
        Assert.DoesNotContain("k1", safeLog, StringComparison.Ordinal);
        Assert.DoesNotContain("s1", safeLog, StringComparison.Ordinal);
        Assert.DoesNotContain("a1", safeLog, StringComparison.Ordinal);
        Assert.DoesNotContain("pw1", safeLog, StringComparison.Ordinal);
        Assert.Contains("--token ***", safeLog, StringComparison.Ordinal);
        Assert.Contains("-t ***", safeLog, StringComparison.Ordinal);
        Assert.Contains("--api-key ***", safeLog, StringComparison.Ordinal);
        Assert.Contains("--secret ***", safeLog, StringComparison.Ordinal);
        Assert.Contains("--access-token ***", safeLog, StringComparison.Ordinal);
        Assert.Contains("--password=***", safeLog, StringComparison.Ordinal);
    }

    [Fact]
    public void ReverseTunnelStatus_MarkStarted_ClearsStalePublicUrlAndTracksRestartsAccurately()
    {
        var status = new ReverseTunnelStatus();
        status.MarkConfigured(true, ReverseTunnelProvider.Cloudflared);
        status.MarkStarted(DateTimeOffset.UtcNow, incrementRestart: false);
        status.SetPublicUrl("https://first-run.trycloudflare.com");
        Assert.Equal("https://first-run.trycloudflare.com", status.PublicUrl);
        Assert.Equal(0, status.RestartCount);

        status.MarkStopped("exited");
        Assert.False(status.IsRunning);
        Assert.Equal(0, status.RestartCount);

        status.MarkStarted(DateTimeOffset.UtcNow, incrementRestart: true);
        Assert.True(status.IsRunning);
        Assert.Null(status.PublicUrl);
        Assert.Equal(1, status.RestartCount);
    }

    [Fact]
    public void BuildProcessArguments_CustomProvider_SubstitutesLocalUrlPlaceholder()
    {
        var options = new ServingReverseTunnelOptions
        {
            Enabled = true,
            Provider = ReverseTunnelProvider.Custom,
            BinaryPath = "ngrok",
            LocalUrl = "http://127.0.0.1:8080",
            ExtraArguments = new List<string> { "http", "{local_url}", "--log=stdout" }
        };

        var (fileName, args, env) = ReverseTunnelHostedService.BuildProcessArguments(options, fallbackPort: 52432);

        Assert.Equal("ngrok", fileName);
        Assert.Equal(new[] { "http", "http://127.0.0.1:8080", "--log=stdout" }, args);
        Assert.Empty(env);
    }

    [Theory]
    [InlineData("INF |  https://bright-forest-42.trycloudflare.com  |", "https://bright-forest-42.trycloudflare.com")]
    [InlineData("started tunnel url=https://demo-1234.ngrok-free.app", "https://demo-1234.ngrok-free.app")]
    [InlineData("See https://developers.cloudflare.com/cloudflare-one/ for docs", null)]
    [InlineData("No url on this line", null)]
    public void TryExtractPublicUrl_ExtractsTunnelUrlAndIgnoresVendorDocs(string line, string? expected)
    {
        Assert.Equal(expected, ReverseTunnelHostedService.TryExtractPublicUrl(line));
    }

    [Fact]
    public async Task OpenAiStreaming_SetsReverseTunnelUnbufferingSseHeaders()
    {
        const string modelName = "stream-model";
        var tokenizer = new AsciiTestTokenizer();
        var tokenizers = new TokenizerRegistry();
        tokenizers.Register(modelName, tokenizer);

        var repo = new InMemorySingleModelRepository(modelName);
        var gen = new FixedOutputTextGenerationService(tokenizer, "hello");
        var controller = new OpenAiController(repo, tokenizers, gen, NullLogger<OpenAiController>.Instance);

        var httpContext = new DefaultHttpContext();
        httpContext.Response.Body = new MemoryStream();
        controller.ControllerContext = new ControllerContext { HttpContext = httpContext };

        var result = await controller.ChatCompletions(new ChatCompletionRequest
        {
            Model = modelName,
            Stream = true,
            Messages = { new ChatMessage { Role = "user", Content = "hi" } }
        }, CancellationToken.None);

        Assert.IsType<EmptyResult>(result);
        Assert.Equal("text/event-stream", httpContext.Response.ContentType);
        Assert.Equal("no-cache, no-transform", httpContext.Response.Headers["Cache-Control"].ToString());
        Assert.Equal("no", httpContext.Response.Headers["X-Accel-Buffering"].ToString());

        httpContext.Response.Body.Position = 0;
        using var reader = new StreamReader(httpContext.Response.Body, Encoding.UTF8);
        string sseBody = await reader.ReadToEndAsync();
        Assert.Contains("data: {", sseBody, StringComparison.Ordinal);
        Assert.Contains("\"finish_reason\":", sseBody, StringComparison.Ordinal);
        Assert.EndsWith("data: [DONE]\n\n", sseBody, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task OpenAiStreaming_EndToEndHttp_EmitsDoneSentinelAndUnbufferingHeaders()
    {
        var (apiKey, entry) = StaticApiKeys.Generate(ServingTier.Enterprise, pbkdf2Iterations: 1_000);
        const string modelName = "sse-http-model";
        var tokenizer = new AsciiTestTokenizer();

        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Prefix", entry.Prefix);
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Pbkdf2SaltBase64", entry.Pbkdf2SaltBase64);
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Pbkdf2HashBase64", entry.Pbkdf2HashBase64);
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Pbkdf2Iterations", entry.Pbkdf2Iterations.ToString());
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Tier", entry.Tier.ToString());
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Scopes", "Inference");

            builder.ConfigureServices(services =>
            {
                var repo = new ModelRepository();
                repo.LoadModel<float>(modelName, new StubPluggableGenerativeModel(modelName, tokenizer, "streamed reply"));
                services.AddSingleton<IModelRepository>(repo);

                var templates = new ChatTemplateRegistry();
                templates.Register(modelName, ChatMlChatTemplate.Instance);
                services.AddSingleton<IChatTemplateRegistry>(templates);

                var tokenizers = new TokenizerRegistry(templates);
                tokenizers.Register(modelName, tokenizer);
                services.AddSingleton<ITokenizerRegistry>(tokenizers);
            });
        });

        using var client = factory.CreateClient();
        client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);

        var payload = new
        {
            model = modelName,
            stream = true,
            max_tokens = 32,
            messages = new[] { new { role = "user", content = "Say hello" } }
        };

        using var content = new StringContent(JsonConvert.SerializeObject(payload), Encoding.UTF8, "application/json");
        using var response = await client.PostAsync("/v1/chat/completions", content);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
        Assert.True(response.Headers.CacheControl?.NoCache);
        Assert.True(response.Headers.CacheControl?.NoTransform);
        Assert.True(response.Headers.TryGetValues("X-Accel-Buffering", out var accelValues));
        Assert.Equal("no", Assert.Single(accelValues));

        string body = await response.Content.ReadAsStringAsync();
        Assert.EndsWith("data: [DONE]\n\n", body, StringComparison.Ordinal);

        var reassembled = new StringBuilder();
        foreach (string line in body.Split('\n'))
        {
            if (!line.StartsWith("data: ", StringComparison.Ordinal)) continue;
            string payloadLine = line.Substring("data: ".Length).Trim();
            if (payloadLine == "[DONE]") continue;
            var chunk = JObject.Parse(payloadLine);
            reassembled.Append(chunk["choices"]?[0]?["delta"]?["content"]?.ToString());
        }
        Assert.Equal("streamed reply", reassembled.ToString());
    }

    [Fact]
    public void ReverseTunnel_EnablesForwardedHeadersForProtoHostAndFor()
    {
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseSetting("ServingOptions:ReverseTunnel:Enabled", "true");
            builder.UseSetting("ServingOptions:ReverseTunnel:Provider", "Cloudflared");
            builder.UseSetting("ServingOptions:ReverseTunnel:BinaryPath", "nonexistent-cloudflared-test-binary");
            builder.UseSetting("ServingOptions:ReverseTunnel:RestartOnExit", "false");
            builder.UseSetting("ServingOptions:ReverseTunnel:TrustForwardedHeaders", "true");
        });

        var forwarded = factory.Services.GetRequiredService<IOptions<ForwardedHeadersOptions>>().Value;
        Assert.True(forwarded.ForwardedHeaders.HasFlag(ForwardedHeaders.XForwardedFor));
        Assert.True(forwarded.ForwardedHeaders.HasFlag(ForwardedHeaders.XForwardedProto));
        Assert.True(forwarded.ForwardedHeaders.HasFlag(ForwardedHeaders.XForwardedHost));
        Assert.Contains(IPAddress.Loopback, forwarded.KnownProxies);
        Assert.Contains(IPAddress.IPv6Loopback, forwarded.KnownProxies);

        var status = factory.Services.GetRequiredService<IReverseTunnelStatus>();
        Assert.NotNull(status);
    }

    [Fact(Timeout = 120000)]
    public async Task BearerAuth_WorksOnV1ModelsAndV1ChatCompletions_WithPluggableGenerativeModelAndToolCalls()
    {
        var (apiKey, entry) = StaticApiKeys.Generate(ServingTier.Enterprise, pbkdf2Iterations: 1_000);
        const string modelName = "pluggable-gen-model";
        var tokenizer = new AsciiTestTokenizer();
        const string toolOutput = "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seattle\"}}\n</tool_call>";

        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Prefix", entry.Prefix);
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Pbkdf2SaltBase64", entry.Pbkdf2SaltBase64);
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Pbkdf2HashBase64", entry.Pbkdf2HashBase64);
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Pbkdf2Iterations", entry.Pbkdf2Iterations.ToString());
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Tier", entry.Tier.ToString());
            builder.UseSetting("ServingSecurity:ApiKeys:StaticApiKeys:0:Scopes", "Inference");

            builder.ConfigureServices(services =>
            {
                var repo = new ModelRepository();
                repo.LoadModel<float>(modelName, new StubPluggableGenerativeModel(modelName, tokenizer, toolOutput));
                services.AddSingleton<IModelRepository>(repo);

                var templates = new ChatTemplateRegistry();
                templates.Register(modelName, ChatMlChatTemplate.Instance);
                services.AddSingleton<IChatTemplateRegistry>(templates);

                var tokenizers = new TokenizerRegistry(templates);
                tokenizers.Register(modelName, tokenizer);
                services.AddSingleton<ITokenizerRegistry>(tokenizers);
            });
        });

        using var client = factory.CreateClient();

        // /health must remain anonymous even when Bearer auth is active
        var healthResp = await client.GetAsync("/health");
        Assert.Equal(HttpStatusCode.OK, healthResp.StatusCode);

        // /v1/models without Bearer header must be rejected
        var unauthModels = await client.GetAsync("/v1/models");
        Assert.Equal(HttpStatusCode.Unauthorized, unauthModels.StatusCode);

        // /v1/models with standard OpenAI Authorization: Bearer <key>
        client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        var modelsResp = await client.GetAsync("/v1/models");
        Assert.Equal(HttpStatusCode.OK, modelsResp.StatusCode);
        var modelsJson = JObject.Parse(await modelsResp.Content.ReadAsStringAsync());
        Assert.Contains(
            modelsJson["data"]?.Select(d => d["id"]?.ToString()) ?? Enumerable.Empty<string?>(),
            id => id == modelName);

        // /v1/chat/completions with Bearer auth + tools -> parsed tool_calls + finish_reason = "tool_calls"
        var chatPayload = new
        {
            model = modelName,
            messages = new[] { new { role = "user", content = "What is the weather in Seattle?" } },
            tools = new[]
            {
                new
                {
                    type = "function",
                    function = new
                    {
                        name = "get_weather",
                        description = "Get weather by city",
                        parameters = new
                        {
                            type = "object",
                            properties = new { city = new { type = "string" } },
                            required = new[] { "city" }
                        }
                    }
                }
            },
            tool_choice = "auto"
        };

        using var content = new StringContent(JsonConvert.SerializeObject(chatPayload), Encoding.UTF8, "application/json");
        var chatResp = await client.PostAsync("/v1/chat/completions", content);
        Assert.Equal(HttpStatusCode.OK, chatResp.StatusCode);

        var chatJson = JObject.Parse(await chatResp.Content.ReadAsStringAsync());
        var choice = chatJson["choices"]?[0];
        Assert.NotNull(choice);
        Assert.Equal("tool_calls", choice["finish_reason"]?.ToString());
        var toolCall = choice["message"]?["tool_calls"]?[0];
        Assert.NotNull(toolCall);
        Assert.Equal("get_weather", toolCall["function"]?["name"]?.ToString());
        Assert.Contains("Seattle", toolCall["function"]?["arguments"]?.ToString() ?? string.Empty, StringComparison.Ordinal);
    }

    private sealed class StubPluggableGenerativeModel : IServableModel<float>, IServableIncrementalGenerativeModel<float>
    {
        private readonly ITokenizer _tokenizer;
        private readonly string _outputText;

        public StubPluggableGenerativeModel(string modelName, ITokenizer tokenizer, string outputText)
        {
            ModelName = modelName;
            _tokenizer = tokenizer;
            _outputText = outputText;
        }

        public string ModelName { get; }
        public int InputDimension => 1;
        public int OutputDimension => 1;
        public bool EnableBatching => false;
        public bool EnableSpeculativeDecoding => false;
        public bool SupportsGeneration => true;
        public bool SupportsIncrementalGeneration => true;
        public bool SupportsBatchedPrefill => true;
        public double? SpeculationAcceptanceRate => null;

        public Vector<float> Predict(Vector<float> input) => new Vector<float>(1);
        public Matrix<float> PredictBatch(Matrix<float> inputs) => new Matrix<float>(inputs.Rows, 1);
        public Tensor<float> Forward(Tensor<float> inputTokenIds) => new Tensor<float>(new[] { 1, 1, 128 });

        public Task<GenerationResult<float>> GenerateIncrementalAsync(
            GenerationRequest<float> request,
            CancellationToken cancellationToken = default)
        {
            var tokenIds = _tokenizer.Encode(_outputText).TokenIds;
            return Task.FromResult(new GenerationResult<float>
            {
                GeneratedTokens = new List<int>(tokenIds),
                FinishReason = StopReason.EndOfSequence
            });
        }

        public async IAsyncEnumerable<int> StreamGenerationAsync(
            GenerationRequest<float> request,
            int eosTokenId,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            var tokenIds = _tokenizer.Encode(_outputText).TokenIds;
            foreach (int id in tokenIds)
            {
                cancellationToken.ThrowIfCancellationRequested();
                yield return id;
            }
            await Task.CompletedTask;
        }
    }

    private sealed class InMemorySingleModelRepository : IModelRepository
    {
        private readonly ModelInfo _info;

        public InMemorySingleModelRepository(string modelName)
        {
            _info = new ModelInfo { Name = modelName, NumericType = NumericType.Float };
        }

        public bool LoadModel<T>(string name, IServableModel<T> model, string? sourcePath = null) => true;
        public IServableModel<T>? GetModel<T>(string name) => null;
        public bool UnloadModel(string name) => true;
        public List<ModelInfo> GetAllModelInfo() => new() { _info };
        public ModelInfo? GetModelInfo(string name) => name == _info.Name ? _info : null;
        public bool ModelExists(string name) => name == _info.Name;
        public bool LoadModelFromRegistry<T>(string name, IServableModel<T> model, int registryVersion, string registryStage, string? sourcePath = null) => true;
        public bool LoadMultimodalModel<T>(string name, IServableMultimodalModel<T> model, string? sourcePath = null) => false;
        public IServableMultimodalModel<T>? GetMultimodalModel<T>(string name) => null;
    }

    private sealed class FixedOutputTextGenerationService : ITextGenerationService
    {
        private readonly ITokenizer _tokenizer;
        private readonly string _text;

        public FixedOutputTextGenerationService(ITokenizer tokenizer, string text)
        {
            _tokenizer = tokenizer;
            _text = text;
        }

        public bool SupportsGeneration(string modelName, NumericType numericType) => true;

        public SpeculativeDecodingResponse Generate(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            CancellationToken cancellationToken = default)
        {
            var ids = _tokenizer.Encode(_text).TokenIds;
            return new SpeculativeDecodingResponse { GeneratedTokens = ids.ToArray(), NumGenerated = ids.Count };
        }

        public IEnumerable<int> GenerateStream(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            CancellationToken cancellationToken = default)
        {
            foreach (int id in _tokenizer.Encode(_text).TokenIds)
            {
                cancellationToken.ThrowIfCancellationRequested();
                yield return id;
            }
        }

        public Task<SpeculativeDecodingResponse> GenerateAsync(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            CancellationToken ct = default)
        {
            var ids = _tokenizer.Encode(_text).TokenIds;
            return Task.FromResult(new SpeculativeDecodingResponse { GeneratedTokens = ids.ToArray(), NumGenerated = ids.Count });
        }

        public async IAsyncEnumerable<int> GenerateStreamAsync(
            string modelName,
            NumericType numericType,
            SpeculativeDecodingRequest request,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            foreach (int id in _tokenizer.Encode(_text).TokenIds)
            {
                ct.ThrowIfCancellationRequested();
                yield return id;
            }
            await Task.CompletedTask;
        }
    }

    private sealed class AsciiTestTokenizer : ITokenizer
    {
        private readonly Vocabulary _vocab;
        private readonly SpecialTokens _special = new() { EosToken = "<eos>", UnkToken = "<unk>" };

        public AsciiTestTokenizer()
        {
            _vocab = new Vocabulary();
            _vocab.AddToken("<unk>");
            _vocab.AddToken("<eos>");
            for (int c = 1; c < 128; c++)
            {
                _vocab.AddToken(((char)c).ToString());
            }
        }

        public IVocabulary Vocabulary => _vocab;
        public SpecialTokens SpecialTokens => _special;
        public int VocabularySize => _vocab.Size;

        public TokenizationResult Encode(string text, EncodingOptions? options = null)
        {
            var tokens = new List<string>(text.Length);
            var ids = new List<int>(text.Length);
            foreach (char c in text)
            {
                string s = c.ToString();
                tokens.Add(s);
                ids.Add(_vocab.ContainsToken(s) ? _vocab.GetTokenId(s) : 0);
            }
            return new TokenizationResult(tokens, ids);
        }

        public List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null)
            => texts.Select(t => Encode(t, options)).ToList();

        public string Decode(List<int> tokenIds, bool skipSpecialTokens = true)
        {
            var sb = new StringBuilder(tokenIds.Count);
            foreach (int id in tokenIds)
            {
                string? tok = _vocab.GetToken(id);
                if (tok is null) continue;
                if (skipSpecialTokens && (tok == "<eos>" || tok == "<unk>")) continue;
                sb.Append(tok);
            }
            return sb.ToString();
        }

        public List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true)
            => tokenIdsBatch.Select(b => Decode(b, skipSpecialTokens)).ToList();

        public List<string> Tokenize(string text) => text.Select(c => c.ToString()).ToList();
        public List<int> ConvertTokensToIds(List<string> tokens) => tokens.Select(t => _vocab.GetTokenId(t)).ToList();
        public List<string> ConvertIdsToTokens(List<int> ids) => ids.Select(id => _vocab.GetToken(id) ?? "<unk>").ToList();
        public int CountTokens(string text) => text.Length;
        public string CleanupTokens(string text) => text;
    }
}
