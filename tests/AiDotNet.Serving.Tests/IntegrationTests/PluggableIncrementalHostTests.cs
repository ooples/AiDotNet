using System.Net;
using System.Text;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Serving.Models;
using AiDotNet.Serving.Models.OpenAi;
using AiDotNet.Serving.Security.ApiKeys;
using AiDotNet.Serving.Services;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using Microsoft.AspNetCore.Authentication;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Serving.Tests.IntegrationTests;

/// <summary>
/// End-to-end integration and unit tests for composable <c>AddAiDotNetServing</c> /
/// <c>MapAiDotNetServing</c> hosting, <see cref="CausalLanguageModelServableAdapter{T}"/>
/// KV-cached incremental decoding, <see cref="ITextGenerationService.GenerateStreamAsync"/>
/// cancellation, startup/REST generative configuration, and O(1) <see cref="IncrementalTokenDecoder"/>.
/// </summary>
public sealed class PluggableIncrementalHostTests
{
    [Fact(Timeout = 120000)]
    public async Task ComposableHost_ServesCustomIncrementalModel_WithTrueKvCachedDecoding()
    {
        var tokenizer = CharacterTokenizer.CreateAscii();
        var script = tokenizer.Encode("hello!", new EncodingOptions { AddSpecialTokens = false }).TokenIds.ToArray();
        var fakeLm = new CountingIncrementalCausalLm(tokenizer.VocabularySize, script);
        using var adapter = new CausalLanguageModelServableAdapter<double>("custom-kv-lm", fakeLm);

        var dbPath = Path.Combine(Path.GetTempPath(), $"aidn-serving-test-{Guid.NewGuid():N}.db");
        try
        {
            var builder = WebApplication.CreateBuilder(new WebApplicationOptions
            {
                EnvironmentName = "Development"
            });
            builder.WebHost.UseTestServer();
            builder.Configuration.AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["ServingPersistenceOptions:Provider"] = "Sqlite",
                ["ServingPersistenceOptions:ConnectionString"] = $"Data Source={dbPath};"
            });

            builder.AddAiDotNetServing();

            // Bypass API-key auth in this in-memory TestServer test.
            builder.Services.AddAuthentication(TestAuthenticationHandler.Scheme)
                .AddScheme<ApiKeyAuthenticationOptions, TestAuthenticationHandler>(
                    TestAuthenticationHandler.Scheme, _ => { });
            builder.Services.Configure<AuthenticationOptions>(options =>
            {
                options.DefaultScheme = TestAuthenticationHandler.Scheme;
                options.DefaultAuthenticateScheme = TestAuthenticationHandler.Scheme;
                options.DefaultChallengeScheme = TestAuthenticationHandler.Scheme;
            });

            await using var app = builder.Build();
            app.MapAiDotNetServing();

            var repo = app.Services.GetRequiredService<IModelRepository>();
            var tokenizers = app.Services.GetRequiredService<ITokenizerRegistry>();
            Assert.True(repo.LoadModel("custom-kv-lm", adapter));
            tokenizers.Register("custom-kv-lm", tokenizer);

            await app.StartAsync();
            try
            {
                using var client = app.GetTestClient();

                // 1. GET /v1/models lists the custom incremental model.
                var modelsResp = await client.GetAsync("/v1/models");
                Assert.Equal(HttpStatusCode.OK, modelsResp.StatusCode);
                var modelsJson = JObject.Parse(await modelsResp.Content.ReadAsStringAsync());
                var modelIds = modelsJson["data"]?.Select(d => d["id"]?.ToString()).ToList() ?? new List<string?>();
                Assert.Contains("custom-kv-lm", modelIds);

                // 2. POST /v1/chat/completions (stream: false) -> O(1) incremental KV path.
                fakeLm.ResetCounters();
                var nonStreamPayload = JsonConvert.SerializeObject(new
                {
                    model = "custom-kv-lm",
                    messages = new[] { new { role = "user", content = "Hi" } },
                    max_tokens = script.Length,
                    temperature = 0.0,
                    stream = false
                });
                var nonStreamResp = await client.PostAsync(
                    "/v1/chat/completions",
                    new StringContent(nonStreamPayload, Encoding.UTF8, "application/json"));
                Assert.Equal(HttpStatusCode.OK, nonStreamResp.StatusCode);
                var nonStreamBody = await nonStreamResp.Content.ReadAsStringAsync();
                var chatResp = JsonConvert.DeserializeObject<ChatCompletionResponse>(nonStreamBody);
                Assert.NotNull(chatResp);
                Assert.Single(chatResp.Choices);
                Assert.Equal("hello!", chatResp.Choices[0].Message?.Content);
                Assert.Equal(1, fakeLm.StartSequenceCalls);
                Assert.Equal(script.Length - 1, fakeLm.AppendTokenCalls);
                Assert.Equal(0, fakeLm.NextTokenLogitsCalls);
                Assert.True(fakeLm.ResetCacheCalls >= 2);

                // 3. POST /v1/chat/completions (stream: true) -> SSE + O(1) incremental KV path.
                fakeLm.ResetCounters();
                var streamPayload = JsonConvert.SerializeObject(new
                {
                    model = "custom-kv-lm",
                    messages = new[] { new { role = "user", content = "Hi" } },
                    max_tokens = script.Length,
                    temperature = 0.0,
                    stream = true
                });
                var streamResp = await client.PostAsync(
                    "/v1/chat/completions",
                    new StringContent(streamPayload, Encoding.UTF8, "application/json"));
                Assert.Equal(HttpStatusCode.OK, streamResp.StatusCode);
                Assert.Equal("text/event-stream", streamResp.Content.Headers.ContentType?.MediaType);

                var sseBody = await streamResp.Content.ReadAsStringAsync();
                Assert.Contains("data: [DONE]", sseBody);

                var streamedText = new StringBuilder();
                foreach (var rawLine in sseBody.Split('\n'))
                {
                    var line = rawLine.Trim();
                    if (!line.StartsWith("data: ", StringComparison.Ordinal)) continue;
                    var data = line.Substring(6);
                    if (data == "[DONE]") break;
                    var chunk = JObject.Parse(data);
                    var delta = chunk["choices"]?[0]?["delta"]?["content"]?.ToString();
                    if (!string.IsNullOrEmpty(delta))
                    {
                        streamedText.Append(delta);
                    }
                }

                Assert.Equal("hello!", streamedText.ToString());
                Assert.Equal(1, fakeLm.StartSequenceCalls);
                Assert.Equal(script.Length - 1, fakeLm.AppendTokenCalls);
                Assert.Equal(0, fakeLm.NextTokenLogitsCalls);
                Assert.True(fakeLm.ResetCacheCalls >= 2);
            }
            finally
            {
                await app.StopAsync();
            }
        }
        finally
        {
            TryDeleteFile(dbPath);
            TryDeleteFile(dbPath + "-wal");
            TryDeleteFile(dbPath + "-shm");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task GenerateStreamAsync_HonorsCancellation_AndReleasesAdapterLock()
    {
        var tokenizer = CharacterTokenizer.CreateAscii();
        var script = tokenizer.Encode("abcdefghij", new EncodingOptions { AddSpecialTokens = false }).TokenIds.ToArray();
        var fakeLm = new CountingIncrementalCausalLm(tokenizer.VocabularySize, script);
        using var adapter = new CausalLanguageModelServableAdapter<double>("cancel-lm", fakeLm);

        var repo = new ModelRepository();
        Assert.True(repo.LoadModel("cancel-lm", adapter));
        var service = new TextGenerationService(repo, NullLogger<TextGenerationService>.Instance);

        using var cts = new CancellationTokenSource();
        var received = new List<int>();
        var request = new SpeculativeDecodingRequest
        {
            InputTokens = new[] { 1, 2 },
            MaxNewTokens = 10,
            Temperature = 0.0,
            EosTokenId = 999999
        };

        try
        {
            await foreach (int tok in service.GenerateStreamAsync("cancel-lm", NumericType.Double, request, cts.Token))
            {
                received.Add(tok);
                if (received.Count == 2)
                {
                    cts.Cancel();
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Either clean early termination or OperationCanceledException is valid on cancellation.
        }

        Assert.Equal(2, received.Count);

        // Adapter semaphore must have been released cleanly on cancellation so the next request succeeds.
        var followUp = await service.GenerateAsync("cancel-lm", NumericType.Double, new SpeculativeDecodingRequest
        {
            InputTokens = new[] { 1, 2 },
            MaxNewTokens = 4,
            Temperature = 0.0,
            EosTokenId = 999999
        });
        Assert.Null(followUp.Error);
        Assert.Equal(4, followUp.NumGenerated);
    }

    private static GenerationRequest<double> Request(int count = 1) => new()
    {
        PromptTokenIds = new List<int> { 0 },
        MaxNewTokens = count,
        Temperature = 0,
        EosTokenId = -1
    };

    private static async Task<List<int>> ReadStreamAsync(
        CausalLanguageModelServableAdapter<double> adapter, GenerationRequest<double> request)
    {
        var result = new List<int>();
        await foreach (int token in adapter.StreamGenerationAsync(request, -1))
        {
            result.Add(token);
        }
        return result;
    }

    [Fact]
    public async Task Adapter_StreamingRejectsInvalidRequestsButAllowsAnEmptyCompletion()
    {
        using var stateless = new CausalLanguageModelServableAdapter<double>("stateless", new StatelessLm());
        await Assert.ThrowsAsync<NotSupportedException>(() => ReadStreamAsync(stateless, Request()));

        using var adapter = new CausalLanguageModelServableAdapter<double>(
            "incremental", new CountingIncrementalCausalLm(2, new[] { 1 }));
        var emptyPrompt = Request();
        emptyPrompt.PromptTokenIds.Clear();
        await Assert.ThrowsAsync<ArgumentException>(() => ReadStreamAsync(adapter, emptyPrompt));
        Assert.Empty(await ReadStreamAsync(adapter, Request(0)));
    }

    [Fact(Timeout = 30000)]
    public async Task Adapter_DisposingStreamEarlyJoinsProducerAndReleasesCache()
    {
        var lm = new CountingIncrementalCausalLm(2, new[] { 1 });
        using var adapter = new CausalLanguageModelServableAdapter<double>("early-stop", lm);
        var request = Request(1000);
        var callbackStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var release = new ManualResetEventSlim();
        request.OnTokenGenerated = _ =>
        {
            callbackStarted.TrySetResult();
            if (!release.Wait(TimeSpan.FromSeconds(10))) throw new TimeoutException();
        };

        var iterator = adapter.StreamGenerationAsync(request, -1).GetAsyncEnumerator();
        Assert.True(await iterator.MoveNextAsync());
        await callbackStarted.Task;
        var dispose = iterator.DisposeAsync().AsTask();
        bool returnedBeforeCleanup = dispose.IsCompleted;
        release.Set();
        await dispose;

        Assert.False(returnedBeforeCleanup);
        Assert.Equal(2, lm.ResetCacheCalls);
        Assert.Equal(0, lm.AppendTokenCalls);
        Assert.Equal(new[] { 1 }, (await adapter.GenerateIncrementalAsync(Request())).GeneratedTokens);
    }

    [Fact(Timeout = 30000)]
    public async Task Adapter_DisposeAllowsActiveRequestToFinishAndRejectsQueuedRequest()
    {
        var lm = new CountingIncrementalCausalLm(2, new[] { 1 });
        using var adapter = new CausalLanguageModelServableAdapter<double>("dispose", lm);
        var activeRequest = Request();
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var release = new ManualResetEventSlim();
        activeRequest.OnTokenGenerated = _ =>
        {
            started.TrySetResult();
            if (!release.Wait(TimeSpan.FromSeconds(10))) throw new TimeoutException();
        };

        var active = adapter.GenerateIncrementalAsync(activeRequest);
        await started.Task;
        using var canceled = new CancellationTokenSource();
        await using var stream = adapter.StreamGenerationAsync(Request(), -1, canceled.Token).GetAsyncEnumerator();
        var read = stream.MoveNextAsync().AsTask();
        canceled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => read.WaitAsync(TimeSpan.FromSeconds(5)));

        var queued = adapter.GenerateIncrementalAsync(Request());
        adapter.Dispose();
        release.Set();

        Assert.Equal(new[] { 1 }, (await active).GeneratedTokens);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => queued.WaitAsync(TimeSpan.FromSeconds(10)));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => ReadStreamAsync(adapter, Request()));
        Assert.Equal(1, lm.StartSequenceCalls);
    }

    [Theory]
    [InlineData(0f, false)]
    [InlineData(1f, false)]
    [InlineData(0f, true)]
    [InlineData(1f, true)]
    public async Task Adapter_RejectsUnusableScoresWithoutEmittingTokenZero(float temperature, bool mask)
    {
        var lm = new CountingIncrementalCausalLm(2, new[] { 1 });
        using var adapter = new CausalLanguageModelServableAdapter<double>("invalid-logits", lm);
        var request = Request();
        request.Temperature = temperature;
        if (mask)
        {
            request.Constraint = new RejectAllConstraint();
        }
        else
        {
            request.LogitBias = new Dictionary<int, float> { [0] = float.NaN, [1] = float.NaN };
        }
        var emitted = new List<int>();
        request.OnTokenGenerated = emitted.Add;

        await Assert.ThrowsAsync<InvalidOperationException>(() => adapter.GenerateIncrementalAsync(request));
        await Assert.ThrowsAsync<InvalidOperationException>(() => ReadStreamAsync(adapter, request));
        Assert.Empty(emitted);
        Assert.Equal(4, lm.ResetCacheCalls);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Adapter_SeededSamplingAgreesBetweenStreamAndBatch(int topK)
    {
        using var adapter = new CausalLanguageModelServableAdapter<double>(
            "seeded", new CountingIncrementalCausalLm(3, new[] { 2 }));
        var request = Request(32);
        request.Temperature = 25;
        request.Seed = 17;
        request.TopK = topK;
        var result = await adapter.GenerateIncrementalAsync(request);
        Assert.Equal(result.GeneratedTokens, await ReadStreamAsync(adapter, request));
        if (topK == 1)
        {
            Assert.All(result.GeneratedTokens, id => Assert.Equal(2, id));
        }
        else
        {
            // Without a filter, sample in vocabulary order. Scaled logits [0, 0, 1]
            // have relative weights [1, 1, e], with the highest score deliberately last.
            var random = RandomHelper.CreateSeededRandom(request.Seed.Value);
            var expected = Enumerable.Range(0, request.MaxNewTokens)
                .Select(_ => Math.Min(2, (int)(random.NextDouble() * (2 + Math.E))));
            Assert.Equal(expected, result.GeneratedTokens);
        }
    }

    private sealed class StatelessLm : ICausalLanguageModel<double>
    {
        public int VocabularySize => 2;
        public Vector<double> NextTokenLogits(IReadOnlyList<int> tokenIds) => new(2);
    }

    private sealed class RejectAllConstraint : AiDotNet.Serving.StructuredOutput.ITokenConstraint
    {
        public void ApplyMask(Span<float> logits) => logits.Fill(float.NegativeInfinity);
        public void Accept(int tokenId) => throw new InvalidOperationException("No token can be accepted.");
        public bool IsComplete => false;
        public bool IsTerminal => false;
    }

    [Fact]
    public void StartupModel_And_LoadModelRequest_SupportGenerativeAndTokenizerFields()
    {
        var startup = new StartupModel
        {
            Name = "gen-model",
            Path = "gen.aidotnet",
            EnableTextGeneration = true,
            TokenizerPath = "tok/tokenizer.json",
            ChatTemplate = "chatml"
        };
        Assert.True(startup.EnableTextGeneration);
        Assert.Equal("tok/tokenizer.json", startup.TokenizerPath);
        Assert.Equal("chatml", startup.ChatTemplate);

        var loadRequest = new LoadModelRequest
        {
            Name = "gen-model",
            Path = "gen.aidotnet",
            TokenizerPath = "tok/tokenizer.json",
            EnableTextGeneration = true,
            QuantizeKvCacheWeights = true,
            EnablePagedKvCache = true,
            PagedKvCacheBlockSize = 32
        };
        Assert.True(loadRequest.EnableTextGeneration);
        Assert.True(loadRequest.QuantizeKvCacheWeights);
        Assert.True(loadRequest.EnablePagedKvCache);
        Assert.Equal(32, loadRequest.PagedKvCacheBlockSize);
    }

    [Fact(Timeout = 60000)]
    public async Task ModelStartupService_SkipsTokenizerWhenModelIsMissing()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), $"aidn-startup-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var repo = new ModelRepository();
            var tokenizers = new TokenizerRegistry();
            var options = Options.Create(new ServingOptions
            {
                ModelDirectory = tempDir,
                StartupModels = new List<StartupModel>
                {
                    new()
                    {
                        Name = "missing-model",
                        Path = "nonexistent.aidotnet",
                        TokenizerPath = "tokenizer.json"
                    }
                }
            });

            var startupService = new ModelStartupService(
                repo,
                NullLogger<ModelStartupService>.Instance,
                options,
                tokenizers);

            await startupService.StartAsync(CancellationToken.None);
            Assert.False(repo.ModelExists("missing-model"));
            Assert.False(tokenizers.TryGet("missing-model", out _));
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task ModelStartupService_RegistersAllowedTokenizerAndRejectsExistingOutsideFile()
    {
        var root = Directory.CreateTempSubdirectory();
        try
        {
            var models = root.CreateSubdirectory("models");
            var outside = root.CreateSubdirectory("outside");
            const string tokenizer = """
                {"model":{"type":"WordPiece","vocab":{"[UNK]":0,"[CLS]":1,"[SEP]":2,"[PAD]":3,"[MASK]":4,"hello":5}}}
                """;
            File.WriteAllText(Path.Combine(models.FullName, "tokenizer.json"), tokenizer);
            File.WriteAllText(Path.Combine(outside.FullName, "tokenizer.json"), tokenizer);

            // Load the same valid prediction model twice so both requests reach tokenizer registration.
            var regression = new SimpleRegression<double>();
            regression.Train(new Matrix<double>(new double[,] { { 1 }, { 2 }, { 3 } }),
                new Vector<double>(new double[] { 3, 5, 7 }));
            var result = new AiModelResult<double, Matrix<double>, Vector<double>> { Model = regression };
            result.OptimizationResult.BestSolution = regression;
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(Path.Combine(models.FullName, "model.bin"));
            }

            var repo = new ModelRepository();
            var tokenizers = new TokenizerRegistry();
            var options = Options.Create(new ServingOptions
            {
                ModelDirectory = models.FullName,
                StartupModels = new List<StartupModel>
                {
                    new() { Name = "allowed", Path = "model.bin", TokenizerPath = "tokenizer.json" },
                    new() { Name = "traversal", Path = "model.bin", TokenizerPath = "../outside/tokenizer.json" }
                }
            });
            var service = new ModelStartupService(repo, NullLogger<ModelStartupService>.Instance, options, tokenizers);
            await service.StartAsync(CancellationToken.None);

            Assert.True(repo.ModelExists("allowed"));
            Assert.True(repo.ModelExists("traversal"));
            Assert.True(tokenizers.TryGet("allowed", out _));
            Assert.False(tokenizers.TryGet("traversal", out _));
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    [Fact]
    public void IncrementalTokenDecoder_CommitsSentencePieceBoundariesAndPreservesStopText()
    {
        var tokenizer = SentencePieceTokenizer.Train(new[] { "a a b" }, vocabSize: 64);
        var pieces = tokenizer.ConvertTokensToIds(new List<string> { "\u2581a", "\u2581b" });
        var ids = Enumerable.Repeat(pieces[0], 120).ToList();
        ids.Add(pieces[1]);
        var expected = tokenizer.Decode(ids);
        Assert.Equal(string.Join(" ", Enumerable.Repeat("a", 120)) + " b", expected);

        var tracking = new WindowTrackingTokenizer(tokenizer);
        var decoder = new IncrementalTokenDecoder(tracking);
        var output = new StringBuilder();
        foreach (int id in ids)
        {
            output.Append(decoder.AppendAndGetDelta(id, Array.Empty<string>(), out bool stopped));
            Assert.False(stopped);
        }
        output.Append(decoder.FlushRemaining());
        Assert.Equal(expected, output.ToString());
        Assert.Equal(expected, decoder.FullText);
        Assert.True(tracking.MaxDecodeBatchLength <= 16);

        // The final fifteen words straddle the last committed boundary at token 108.
        var stop = string.Join(" ", Enumerable.Repeat("a", 14)) + " b";
        decoder = new IncrementalTokenDecoder(tracking);
        output.Clear();
        string? matched = null;
        foreach (int id in ids)
        {
            output.Append(decoder.AppendAndGetDelta(id, new[] { stop }, out bool stopped, out matched));
            if (stopped) break;
        }
        Assert.Equal(stop, matched);
        Assert.Equal(expected[..^stop.Length], output.ToString());
    }

    [Fact]
    public void IncrementalTokenDecoder_MatchesFullDecode_WithBoundedWindow_BpeSpacing_AndMultiByteUtf8()
    {
        // 1. Long 120-token ASCII sequence: verify exact parity and bounded O(1) decode window.
        var countingAscii = new WindowTrackingTokenizer(CharacterTokenizer.CreateAscii());
        var longText = string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog. ", 3));
        var longIds = countingAscii.Encode(longText).TokenIds;
        Assert.True(longIds.Count > 100);

        var decoder = new IncrementalTokenDecoder(countingAscii, skipSpecialTokens: true, windowSize: 16, keepTail: 4);
        var streamed = new StringBuilder();
        foreach (int id in longIds)
        {
            streamed.Append(decoder.AppendAndGetDelta(id, Array.Empty<string>(), out bool stopped));
            Assert.False(stopped);
        }
        streamed.Append(decoder.FlushRemaining());

        Assert.True(countingAscii.MaxDecodeBatchLength <= 16,
            $"Expected O(1) bounded decode batch <= 16 tokens, saw {countingAscii.MaxDecodeBatchLength}.");
        Assert.Equal(countingAscii.Decode(longIds, skipSpecialTokens: true), streamed.ToString());

        // 2. Multi-byte UTF-8 (4-byte rocket emoji split across 4 byte tokens) + BPE leading-space tokens.
        var byteTokenizer = new ByteLevelBpeTestTokenizer();
        // "Hi" + " world" + " 🚀" (4 UTF-8 bytes: F0 9F 9A 80) + "!" repeated across window commits.
        var mixedTokens = new List<int>();
        for (int rep = 0; rep < 6; rep++)
        {
            mixedTokens.AddRange(new[] { 1000, 1001, 0xF0, 0x9F, 0x9A, 0x80, 1002 });
        }

        var utf8Decoder = new IncrementalTokenDecoder(byteTokenizer, skipSpecialTokens: true, windowSize: 10, keepTail: 4);
        var utf8Streamed = new StringBuilder();
        foreach (int id in mixedTokens)
        {
            string delta = utf8Decoder.AppendAndGetDelta(id, Array.Empty<string>(), out bool stopped);
            Assert.False(stopped);
            // Incomplete multi-byte UTF-8 sequences must never leak U+FFFD prematurely into streamed deltas.
            Assert.DoesNotContain('\uFFFD', delta);
            utf8Streamed.Append(delta);
        }
        utf8Streamed.Append(utf8Decoder.FlushRemaining());

        string expectedUtf8 = byteTokenizer.Decode(mixedTokens, skipSpecialTokens: true);
        Assert.Equal(expectedUtf8, utf8Streamed.ToString());
        Assert.Contains("🚀", utf8Streamed.ToString());

        // 3. Stop sequence spanning a window boundary stops cleanly with zero stop chars leaked.
        var stopText = "alpha beta gamma delta STOP_HERE trailing";
        var stopIds = countingAscii.Encode(stopText).TokenIds;
        var stopDecoder = new IncrementalTokenDecoder(countingAscii, skipSpecialTokens: true, windowSize: 12, keepTail: 4);
        var stopOut = new StringBuilder();
        bool hitStop = false;
        string? matched = null;
        foreach (int id in stopIds)
        {
            stopOut.Append(stopDecoder.AppendAndGetDelta(id, new[] { "STOP_HERE" }, out hitStop, out matched));
            if (hitStop) break;
        }
        Assert.True(hitStop);
        Assert.Equal("STOP_HERE", matched);
        Assert.Equal("alpha beta gamma delta ", stopOut.ToString());
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path)) File.Delete(path);
        }
        catch (IOException)
        {
        }
    }

    private sealed class CountingIncrementalCausalLm : IIncrementalCausalLanguageModel<double>
    {
        private readonly int[] _script;
        private int _step;

        public CountingIncrementalCausalLm(int vocabularySize, int[] script)
        {
            VocabularySize = vocabularySize;
            _script = script;
        }

        public int VocabularySize { get; }
        public int ResetCacheCalls { get; private set; }
        public int StartSequenceCalls { get; private set; }
        public int AppendTokenCalls { get; private set; }
        public int NextTokenLogitsCalls { get; private set; }

        public void ResetCounters()
        {
            ResetCacheCalls = 0;
            StartSequenceCalls = 0;
            AppendTokenCalls = 0;
            NextTokenLogitsCalls = 0;
        }

        public void ResetCache()
        {
            ResetCacheCalls++;
            _step = 0;
        }

        public Vector<double> StartSequence(IReadOnlyList<int> promptTokenIds)
        {
            StartSequenceCalls++;
            _step = 0;
            return PeakAt(_script[_step++ % _script.Length]);
        }

        public Vector<double> AppendToken(int tokenId)
        {
            AppendTokenCalls++;
            return PeakAt(_script[_step++ % _script.Length]);
        }

        public Vector<double> NextTokenLogits(IReadOnlyList<int> tokenIds)
        {
            NextTokenLogitsCalls++;
            return PeakAt(_script[0]);
        }

        private Vector<double> PeakAt(int tokenId)
        {
            var logits = new Vector<double>(VocabularySize);
            logits[tokenId] = 25.0;
            return logits;
        }
    }

    private sealed class WindowTrackingTokenizer : ITokenizer
    {
        private readonly ITokenizer _inner;

        public WindowTrackingTokenizer(ITokenizer inner) => _inner = inner;

        public int MaxDecodeBatchLength { get; private set; }
        public IVocabulary Vocabulary => _inner.Vocabulary;
        public SpecialTokens SpecialTokens => _inner.SpecialTokens;
        public int VocabularySize => _inner.VocabularySize;

        public TokenizationResult Encode(string text, EncodingOptions? options = null) => _inner.Encode(text, options);
        public List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null) => _inner.EncodeBatch(texts, options);
        public List<string> Tokenize(string text) => _inner.Tokenize(text);
        public List<int> ConvertTokensToIds(List<string> tokens) => _inner.ConvertTokensToIds(tokens);
        public List<string> ConvertIdsToTokens(List<int> ids) => _inner.ConvertIdsToTokens(ids);

        public string Decode(List<int> tokenIds, bool skipSpecialTokens = true)
        {
            if (tokenIds.Count > MaxDecodeBatchLength)
            {
                MaxDecodeBatchLength = tokenIds.Count;
            }
            return _inner.Decode(tokenIds, skipSpecialTokens);
        }

        public List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true)
            => _inner.DecodeBatch(tokenIdsBatch, skipSpecialTokens);
    }

    /// <summary>
    /// Minimal byte-level BPE test tokenizer: IDs 0..255 decode as raw UTF-8 bytes (so a 4-byte emoji
    /// emits U+FFFD until all 4 byte tokens arrive), and IDs 1000..1002 decode as BPE pieces with leading space.
    /// </summary>
    private sealed class ByteLevelBpeTestTokenizer : ITokenizer
    {
        private readonly ITokenizer _fallback = CharacterTokenizer.CreateAscii();

        public IVocabulary Vocabulary => _fallback.Vocabulary;
        public SpecialTokens SpecialTokens => _fallback.SpecialTokens;
        public int VocabularySize => 1024;

        public TokenizationResult Encode(string text, EncodingOptions? options = null) => _fallback.Encode(text, options);
        public List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null) => _fallback.EncodeBatch(texts, options);
        public List<string> Tokenize(string text) => _fallback.Tokenize(text);
        public List<int> ConvertTokensToIds(List<string> tokens) => _fallback.ConvertTokensToIds(tokens);
        public List<string> ConvertIdsToTokens(List<int> ids) => _fallback.ConvertIdsToTokens(ids);

        public string Decode(List<int> tokenIds, bool skipSpecialTokens = true)
        {
            var bytes = new List<byte>(tokenIds.Count * 4);
            for (int i = 0; i < tokenIds.Count; i++)
            {
                int id = tokenIds[i];
                if (id >= 0 && id <= 255)
                {
                    bytes.Add((byte)id);
                }
                else if (id == 1000)
                {
                    bytes.AddRange(Encoding.UTF8.GetBytes("Hi"));
                }
                else if (id == 1001)
                {
                    bytes.AddRange(Encoding.UTF8.GetBytes(" world "));
                }
                else if (id == 1002)
                {
                    bytes.AddRange(Encoding.UTF8.GetBytes("! "));
                }
            }

            return Encoding.UTF8.GetString(bytes.ToArray());
        }

        public List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true)
            => tokenIdsBatch.Select(ids => Decode(ids, skipSpecialTokens)).ToList();
    }
}
