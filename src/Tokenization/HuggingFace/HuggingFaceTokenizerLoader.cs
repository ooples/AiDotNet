using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tokenization.HuggingFace
{
    /// <summary>
    /// Loads HuggingFace pretrained tokenizers.
    /// </summary>
    public static class HuggingFaceTokenizerLoader
    {
        private static readonly HttpClient _httpClient = new HttpClient();
        private const string HuggingFaceHubUrl = "https://huggingface.co";
        private const string SentencePieceModelFile = "spiece.model";
        // Llama, Llama 2, Mistral and other SentencePiece-BPE repositories name their model tokenizer.model.
        private const string LlamaSentencePieceModelFile = "tokenizer.model";
        private static readonly TimeSpan PipelineRegexTimeout = TimeSpan.FromSeconds(1);
        private const string EndoTextMarker = "<|" + "endoftext|>";
        private const string EndOfTextMarker = "<|" + "end_of_text|>";
        private const string BeginOfTextMarker = "<|" + "begin_of_text|>";
        private const string StartOfTextMarker = "<|" + "startoftext|>";
        private const string FallbackCausalBpeRegex =
            @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

        /// <summary>
        /// Loads a HuggingFace tokenizer from a directory.
        /// </summary>
        /// <param name="modelPath">The path to the tokenizer directory.</param>
        /// <returns>The loaded tokenizer.</returns>
        public static ITokenizer LoadFromDirectory(string modelPath)
        {
            if (!Directory.Exists(modelPath))
                throw new DirectoryNotFoundException($"Tokenizer directory not found: {modelPath}");

            // Check for tokenizer.json first (modern format)
            var tokenizerJsonPath = GetSafePath(modelPath, "tokenizer.json");
            if (File.Exists(tokenizerJsonPath))
            {
                return LoadFromTokenizerJson(tokenizerJsonPath);
            }

            // A SentencePiece model with no tokenizer.json is a "slow" tokenizer (T5, T5 v1.1, mT5): the .model file is
            // the vocabulary and the segmentation, so it is read as such rather than looking for a vocab file these
            // repositories do not have. Families that format the sequence otherwise (ALBERT, XLNet) are rejected there.
            var sentencePiecePath = GetSafePath(modelPath, SentencePieceModelFile);
            if (File.Exists(sentencePiecePath))
            {
                return LoadSentencePieceModel(sentencePiecePath, GetSafePath(modelPath, "tokenizer_config.json"));
            }

            // A tokenizer.model next to vocab.json / merges.txt is not the SentencePiece model the vocabulary is read from.
            var llamaSentencePiecePath = GetSafePath(modelPath, LlamaSentencePieceModelFile);
            if (File.Exists(llamaSentencePiecePath)
                && !File.Exists(GetSafePath(modelPath, "vocab.json"))
                && !File.Exists(GetSafePath(modelPath, "merges.txt")))
            {
                return LoadSentencePieceModel(llamaSentencePiecePath, GetSafePath(modelPath, "tokenizer_config.json"));
            }

            var configPath = GetSafePath(modelPath, "tokenizer_config.json");
            var vocabJsonPath = GetSafePath(modelPath, "vocab.json");
            var vocabTxtPath = GetSafePath(modelPath, "vocab.txt");
            var mergesPath = GetSafePath(modelPath, "merges.txt");

            // Determine which vocab file exists (BERT uses vocab.txt, GPT uses vocab.json)
            var vocabPath = File.Exists(vocabJsonPath) ? vocabJsonPath : vocabTxtPath;

            if (!File.Exists(configPath))
                throw new FileNotFoundException("tokenizer_config.json not found");

            // Load configuration resiliently (handles AddedToken objects and oversized model_max_length values)
            var configJson = File.ReadAllText(configPath);
            var config = ParseTokenizerConfig(configJson, out var addBosToken, out var decoderAddedTokens);

            // Determine tokenizer type and load
            var tokenizerClass = config.TokenizerClass?.ToLowerInvariant() ?? "";
            if (tokenizerClass.Length == 0)
            {
                // Some repositories (roberta-base) name no tokenizer class; the model type in config.json does.
                tokenizerClass = ReadModelTypeFromModelConfig(modelPath);
            }

            bool isBpe = tokenizerClass.Contains("gpt")
                || tokenizerClass.Contains("bpe")
                || tokenizerClass.Contains("roberta")
                || tokenizerClass.Contains("bart")
                || tokenizerClass.Contains("qwen")
                || tokenizerClass.Contains("llama")
                || File.Exists(mergesPath);

            if (isBpe)
            {
                var bpeSpecialTokens = CreateBpeSpecialTokens(config, decoderAddedTokens);

                // RoBERTa / BART / Longformer wrap a single sequence as <s> ... </s> (RobertaTokenizer
                // build_inputs_with_special_tokens), with those class defaults when the config names no tokens.
                BpePipelineOptions? pipeline = null;
                if (IsRobertaFamily(tokenizerClass))
                {
                    ApplyRobertaDefaults(bpeSpecialTokens);
                    pipeline = new BpePipelineOptions
                    {
                        PostProcessorPrefix = new[] { bpeSpecialTokens.ClsToken },
                        PostProcessorSuffix = new[] { bpeSpecialTokens.SepToken },
                        TrimOffsets = true
                    };
                }
                else if (tokenizerClass.Contains("clip"))
                {
                    return LoadClipTokenizer(vocabPath, mergesPath, decoderAddedTokens);
                }

                return LoadBpeTokenizer(
                    vocabPath,
                    mergesPath,
                    bpeSpecialTokens,
                    tokenizerClass,
                    addBosToken ?? false,
                    decoderAddedTokens,
                    pipeline);
            }

            // Create special tokens with encoder defaults for WordPiece / SentencePiece
            var specialTokens = new SpecialTokens
            {
                UnkToken = config.UnkToken ?? "[UNK]",
                PadToken = config.PadToken ?? "[PAD]",
                ClsToken = config.ClsToken ?? "[CLS]",
                SepToken = config.SepToken ?? "[SEP]",
                MaskToken = config.MaskToken ?? "[MASK]",
                BosToken = config.BosToken ?? "[BOS]",
                EosToken = config.EosToken ?? "[EOS]",
                AdditionalSpecialTokens = config.AdditionalSpecialTokens ?? new List<string>()
            };

            if (tokenizerClass.Contains("bert") || tokenizerClass.Contains("wordpiece"))
            {
                return LoadWordPieceTokenizer(vocabPath, specialTokens);
            }
            else if (tokenizerClass.Contains("sentencepiece") || tokenizerClass.Contains("t5"))
            {
                return LoadSentencePieceTokenizer(vocabPath, specialTokens);
            }
            else
            {
                // Default to WordPiece if type is unknown
                return LoadWordPieceTokenizer(vocabPath, specialTokens);
            }
        }

        /// <summary>
        /// Loads CLIP's tokenizer from its vocab.json and merges.txt, as Hugging Face's <c>CLIPTokenizer</c> builds it:
        /// lower-cased text in Unicode form C, byte-level BPE whose words end in <c>&lt;/w&gt;</c>, and the start and end
        /// tokens around the sequence. A vocabulary without that marker is read as plain BPE.
        /// </summary>
        internal static BpeTokenizer LoadClipTokenizer(
            string vocabPath, string mergesPath, List<(int Id, string Content, bool Special)>? addedTokens = null)
        {
            var specialTokens = SpecialTokens.Clip();
            var pipeline = new BpePipelineOptions
            {
                Normalizers = new TextNormalizerStep[]
                {
                    new UnicodeNormalizer(System.Text.NormalizationForm.FormC),
                    new ReplaceNormalizer(new Regex(@"\s+", RegexOptions.CultureInvariant, PipelineRegexTimeout), " "),
                    new LowercaseNormalizer(),
                },
                EndOfWordSuffix = "</w>",
                PostProcessorPrefix = new[] { specialTokens.BosToken },
                PostProcessorSuffix = new[] { specialTokens.EosToken },
            };
            return LoadBpeTokenizer(vocabPath, mergesPath, specialTokens, "clip", false, addedTokens, pipeline, ClipTokenizerFactory.ClipPattern);
        }

        /// <summary>
        /// Loads a BPE tokenizer from HuggingFace format.
        /// </summary>
        private static BpeTokenizer LoadBpeTokenizer(
            string vocabPath,
            string mergesPath,
            SpecialTokens specialTokens,
            string tokenizerClass = "",
            bool addBosToken = false,
            List<(int Id, string Content, bool Special)>? addedTokens = null,
            BpePipelineOptions? pipeline = null,
            string? pattern = null)
        {
            if (!File.Exists(vocabPath))
                throw new FileNotFoundException($"Vocabulary file not found: {vocabPath}");
            if (!File.Exists(mergesPath))
                throw new FileNotFoundException($"Merges file not found: {mergesPath}");

            // Load vocabulary
            var vocabJson = File.ReadAllText(vocabPath);
            var vocabDict = JsonConvert.DeserializeObject<Dictionary<string, int>>(vocabJson);

            if (vocabDict == null)
                throw new InvalidOperationException("Failed to parse vocabulary");

            // A vocabulary of the user's own without the end-of-word marker is plain BPE over CLIP's word pattern.
            if (pipeline is { EndOfWordSuffix.Length: > 0 } && !vocabDict.Keys.Any(k => k.EndsWith(pipeline.EndOfWordSuffix, StringComparison.Ordinal)))
            {
                pipeline = null;
                tokenizerClass = string.Empty;
            }

            var specialTokenStrings = new HashSet<string>(StringComparer.Ordinal);
            if (addedTokens != null)
            {
                foreach (var (id, content, _) in addedTokens)
                {
                    if (!string.IsNullOrEmpty(content))
                    {
                        if (!vocabDict.ContainsKey(content))
                            vocabDict[content] = id;
                        specialTokenStrings.Add(content);
                    }
                }
            }

            foreach (var st in specialTokens.GetAllSpecialTokens())
            {
                if (!string.IsNullOrEmpty(st) && vocabDict.ContainsKey(st))
                    specialTokenStrings.Add(st);
            }

            string unkToken = !string.IsNullOrEmpty(specialTokens.UnkToken)
                ? specialTokens.UnkToken
                : (!string.IsNullOrEmpty(specialTokens.EosToken) ? specialTokens.EosToken : "[UNK]");
            var vocabulary = new Vocabulary.Vocabulary(vocabDict, unkToken);

            // Load merges
            var merges = new Dictionary<(string, string), int>();
            var mergeLines = File.ReadAllLines(mergesPath);
            int order = 0;

            foreach (var line in mergeLines)
            {
                // Only the header is a comment: "# #" is a merge.
                if (string.IsNullOrWhiteSpace(line) || line.StartsWith("#version", StringComparison.Ordinal))
                    continue;

                int spaceIdx = line.IndexOf(' ');
                if (spaceIdx > 0 && spaceIdx < line.Length - 1)
                {
                    merges[(line.Substring(0, spaceIdx), line.Substring(spaceIdx + 1))] = order++;
                }
            }

            bool byteLevel = tokenizerClass.Contains("gpt")
                || tokenizerClass.Contains("roberta")
                || tokenizerClass.Contains("bart")
                || tokenizerClass.Contains("qwen")
                || tokenizerClass.Contains("llama")
                || tokenizerClass.Contains("clip")
                || vocabDict.Keys.Any(k => k.IndexOf('\u0120') >= 0);

            if (pipeline is not null)
            {
                return new BpeTokenizer(vocabulary, merges, specialTokens, pattern, byteLevel, specialTokenStrings, pipeline);
            }

            return new BpeTokenizer(
                vocabulary,
                merges,
                specialTokens,
                pattern: pattern,
                byteLevel: byteLevel,
                specialTokenStrings: specialTokenStrings,
                addBosToken: addBosToken,
                bosToken: specialTokens.BosToken);
        }

        private static bool IsRobertaFamily(string tokenizerClass)
            => tokenizerClass.Contains("roberta") || tokenizerClass.Contains("bart") || tokenizerClass.Contains("longformer");

        // RobertaTokenizer's defaults for the tokens its config leaves unnamed.
        private static void ApplyRobertaDefaults(SpecialTokens specialTokens)
        {
            if (string.IsNullOrEmpty(specialTokens.BosToken)) specialTokens.BosToken = "<s>";
            if (string.IsNullOrEmpty(specialTokens.EosToken)) specialTokens.EosToken = "</s>";
            if (string.IsNullOrEmpty(specialTokens.ClsToken)) specialTokens.ClsToken = "<s>";
            if (string.IsNullOrEmpty(specialTokens.SepToken)) specialTokens.SepToken = "</s>";
            if (string.IsNullOrEmpty(specialTokens.PadToken)) specialTokens.PadToken = "<pad>";
            if (string.IsNullOrEmpty(specialTokens.MaskToken)) specialTokens.MaskToken = "<mask>";
            if (string.IsNullOrEmpty(specialTokens.UnkToken) || specialTokens.UnkToken == specialTokens.EosToken)
                specialTokens.UnkToken = "<unk>";
        }

        // The lower-cased model_type of the repository's config.json, or empty.
        private static string ReadModelTypeFromModelConfig(string modelPath)
        {
            var configJsonPath = GetSafePath(modelPath, "config.json");
            if (!File.Exists(configJsonPath))
                return string.Empty;

            try
            {
                var modelConfig = JObject.Parse(File.ReadAllText(configJsonPath));
                return modelConfig["model_type"]?.Type == JTokenType.String
                    ? (modelConfig["model_type"]?.Value<string>() ?? string.Empty).ToLowerInvariant()
                    : string.Empty;
            }
            catch (JsonException ex)
            {
                // The model type only refines the family defaults, so an unreadable config.json keeps the empty-family
                // fallback (as before this file was read), but the failure is reported rather than swallowed.
                System.Diagnostics.Trace.TraceWarning(
                    $"HuggingFaceTokenizerLoader: could not read model_type from '{configJsonPath}': {ex.Message}");
                return string.Empty;
            }
        }

        /// <summary>
        /// Loads a WordPiece tokenizer from HuggingFace format.
        /// </summary>
        private static WordPieceTokenizer LoadWordPieceTokenizer(string vocabPath, SpecialTokens specialTokens)
        {
            if (!File.Exists(vocabPath))
                throw new FileNotFoundException($"Vocabulary file not found: {vocabPath}");

            // Try loading as JSON first
            var vocabJson = File.ReadAllText(vocabPath);
            Dictionary<string, int>? vocabDict = null;

            try
            {
                vocabDict = JsonConvert.DeserializeObject<Dictionary<string, int>>(vocabJson);
            }
            catch (JsonException)
            {
                // If JSON parsing fails, try as text file
                vocabDict = new Dictionary<string, int>();
                var lines = File.ReadAllLines(vocabPath);
                for (int i = 0; i < lines.Length; i++)
                {
                    if (!string.IsNullOrWhiteSpace(lines[i]))
                    {
                        vocabDict[lines[i].Trim()] = i;
                    }
                }
            }

            if (vocabDict == null || vocabDict.Count == 0)
                throw new InvalidOperationException("Failed to parse vocabulary");

            var vocabulary = new Vocabulary.Vocabulary(vocabDict, specialTokens.UnkToken);

            return new WordPieceTokenizer(vocabulary, specialTokens);
        }

        /// <summary>
        /// Loads a SentencePiece <c>.model</c> and the special tokens of its optional <c>tokenizer_config.json</c>, as
        /// the Hugging Face slow tokenizer built from them encodes.
        /// </summary>
        private static SentencePieceModelTokenizer LoadSentencePieceModel(string modelPath, string configPath)
        {
            var model = new SentencePieceModel(File.ReadAllBytes(modelPath));
            var configJson = File.Exists(configPath) ? File.ReadAllText(configPath) : "{}";
            var root = JObject.Parse(configJson);
            var config = ParseTokenizerConfig(configJson, out var addBosToken, out var decoderAddedTokens);

            string? Piece(int id) => id >= 0 && id < model.Count ? model.IdToPiece(id) : null;
            int extraIds = root["extra_ids"] is JValue { Type: JTokenType.Integer } extra ? extra.Value<int>() : 0;
            string tokenizerClass = config.TokenizerClass?.ToLowerInvariant() ?? string.Empty;
            // T5's tokenizer is recognised by its class or by its sentinels (the t5-v1_1 configs name no class).
            bool isT5 = tokenizerClass.Contains("t5") || extraIds > 0;
            // Llama / Llama 2 / Mistral (LlamaTokenizer) encode with the SentencePiece model alone, after a BOS
            // (add_bos_token defaults to true, add_eos_token to false), as the slow LlamaTokenizer does. A Llama
            // tokenizer.model is recognised by its file name when the config names no class.
            bool isLlama = tokenizerClass.Contains("llama")
                || (tokenizerClass.Length == 0 && !isT5
                    && string.Equals(Path.GetFileName(modelPath), LlamaSentencePieceModelFile, StringComparison.OrdinalIgnoreCase));
            // Other SentencePiece families need their own formatting this tokenizer does not apply: ALBERT and XLNet
            // wrap the text in [CLS]/[SEP] and lowercase it, Pegasus offsets every piece id. Their ids would be wrong,
            // so they are rejected rather than encoded as plain pieces.
            if (!isT5 && !isLlama && (tokenizerClass.Length > 0 || config.ClsToken is not null || config.SepToken is not null))
            {
                throw new NotSupportedException(
                    $"The SentencePiece tokenizer class '{config.TokenizerClass ?? "(none)"}' is not supported without a "
                    + "tokenizer.json; only the T5 (T5, T5 v1.1, mT5) and Llama (Llama, Llama 2, Mistral) families are. "
                    + "Load a repository that ships tokenizer.json.");
            }

            var specialTokens = new SpecialTokens
            {
                UnkToken = config.UnkToken ?? Piece(model.UnknownId) ?? "<unk>",
                PadToken = config.PadToken ?? Piece(model.PadId) ?? string.Empty,
                EosToken = config.EosToken ?? Piece(model.EosId) ?? string.Empty,
                BosToken = config.BosToken ?? (isT5 ? string.Empty : Piece(model.BosId) ?? string.Empty),
                ClsToken = config.ClsToken ?? string.Empty,
                SepToken = config.SepToken ?? string.Empty,
                MaskToken = config.MaskToken ?? string.Empty,
                AdditionalSpecialTokens = config.AdditionalSpecialTokens ?? new List<string>()
            };

            bool addEos = root["add_eos_token"] is JValue { Type: JTokenType.Boolean } eos ? eos.Value<bool>() : isT5;
            bool prependBos = addBosToken ?? isLlama;
            var addedTokens = decoderAddedTokens
                .Select(t => new SentencePieceAddedToken(t.Content, t.Id, t.Special))
                .ToList();
            return new SentencePieceModelTokenizer(
                model, specialTokens, extraIds, prependBos: prependBos, appendEos: addEos, addedTokens: addedTokens);
        }

        /// <summary>
        /// Loads a SentencePiece tokenizer from HuggingFace format.
        /// </summary>
        private static SentencePieceTokenizer LoadSentencePieceTokenizer(string vocabPath, SpecialTokens specialTokens)
        {
            if (!File.Exists(vocabPath))
                throw new FileNotFoundException($"Vocabulary file not found: {vocabPath}");

            // Load vocabulary
            var vocabJson = File.ReadAllText(vocabPath);
            var vocabDict = JsonConvert.DeserializeObject<Dictionary<string, int>>(vocabJson);

            if (vocabDict == null)
                throw new InvalidOperationException("Failed to parse vocabulary");

            var vocabulary = new Vocabulary.Vocabulary(vocabDict, specialTokens.UnkToken);

            // Create default scores based on token position as a proxy for frequency
            // Lower index = more common = higher score (less negative)
            // This approximates the log probability distribution of real tokenizers
            var pieceScores = new Dictionary<string, double>();
            int index = 0;
            int vocabSize = vocabDict.Count;
            foreach (var token in vocabDict.Keys)
            {
                // Use negative log of relative position to approximate frequency-based scores
                // Common tokens (lower index) get higher scores (closer to 0)
                // Rare tokens (higher index) get lower scores (more negative)
                double relativePosition = (double)(index + 1) / vocabSize;
                pieceScores[token] = Math.Log(1.0 / (relativePosition + 0.1));
                index++;
            }

            return new SentencePieceTokenizer(vocabulary, pieceScores, specialTokens);
        }

        /// <summary>
        /// Saves a tokenizer to HuggingFace format.
        /// </summary>
        /// <remarks>
        /// <para><b>Limitation:</b> This method saves vocabulary and configuration but does not save
        /// BPE merge rules. BPE tokenizers saved with this method will not fully round-trip -
        /// they will need to be retrained or loaded from a different source to recover merge information.</para>
        /// <para>For full BPE tokenizer serialization, consider using the original HuggingFace tokenizer files.</para>
        /// </remarks>
        /// <param name="tokenizer">The tokenizer to save.</param>
        /// <param name="outputPath">The output directory path.</param>
        public static void SaveToDirectory(ITokenizer tokenizer, string outputPath)
        {
            if (!Directory.Exists(outputPath))
                Directory.CreateDirectory(outputPath);

            // Save vocabulary
            var vocabPath = Path.Combine(outputPath, "vocab.json");
            var vocabDict = tokenizer.Vocabulary.TokenToId.ToDictionary(kv => kv.Key, kv => kv.Value);
            var vocabJson = JsonConvert.SerializeObject(vocabDict, Formatting.Indented);
            File.WriteAllText(vocabPath, vocabJson);

            // Save configuration
            var configPath = Path.Combine(outputPath, "tokenizer_config.json");
            var config = new TokenizerConfig
            {
                UnkToken = tokenizer.SpecialTokens.UnkToken,
                PadToken = tokenizer.SpecialTokens.PadToken,
                ClsToken = tokenizer.SpecialTokens.ClsToken,
                SepToken = tokenizer.SpecialTokens.SepToken,
                MaskToken = tokenizer.SpecialTokens.MaskToken,
                BosToken = tokenizer.SpecialTokens.BosToken,
                EosToken = tokenizer.SpecialTokens.EosToken,
                AdditionalSpecialTokens = tokenizer.SpecialTokens.AdditionalSpecialTokens
            };

            var configJson = JsonConvert.SerializeObject(config, Formatting.Indented);
            File.WriteAllText(configPath, configJson);
        }

        /// <summary>
        /// Loads a tokenizer from HuggingFace Hub by model name.
        /// </summary>
        /// <remarks>
        /// <para><b>Warning:</b> This method uses sync-over-async internally and may cause deadlocks
        /// in UI applications or ASP.NET contexts with synchronization contexts.
        /// Prefer using <see cref="LoadFromHubAsync"/> when possible.</para>
        /// <para>Files are cached locally, so subsequent calls will not make network requests.</para>
        /// </remarks>
        /// <param name="modelName">The model name (e.g., "bert-base-uncased", "gpt2").</param>
        /// <param name="cacheDir">Optional cache directory.</param>
        /// <returns>The loaded tokenizer.</returns>
        public static ITokenizer LoadFromHub(string modelName, string? cacheDir = null)
        {
            // Note: Using Task.Run to avoid deadlocks in contexts with synchronization contexts
            // This is a workaround for the sync-over-async pattern
            return Task.Run(() => LoadFromHubAsync(modelName, cacheDir)).GetAwaiter().GetResult();
        }

        /// <summary>
        /// Asynchronously loads a tokenizer from HuggingFace Hub.
        /// </summary>
        public static async Task<ITokenizer> LoadFromHubAsync(string modelName, string? cacheDir = null)
        {
            if (string.IsNullOrWhiteSpace(modelName))
                throw new ArgumentException("Model name cannot be empty", nameof(modelName));

            cacheDir ??= Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "huggingface", "tokenizers");
            var modelCacheDir = Path.Combine(cacheDir, modelName.Replace("/", "--"));

            if (!Directory.Exists(modelCacheDir))
                Directory.CreateDirectory(modelCacheDir);

            // A cached tokenizer that is already complete is loaded without asking the hub for the files its format
            // does not have (a SentencePiece repository has no tokenizer.json, vocab or merges).
            if (HasCompleteTokenizer(modelCacheDir))
                return LoadFromDirectory(modelCacheDir);

            var filesToDownload = new[]
            {
                "tokenizer.json", "tokenizer_config.json", SentencePieceModelFile, LlamaSentencePieceModelFile,
                "vocab.json", "vocab.txt", "merges.txt"
            };

            foreach (var fileName in filesToDownload)
            {
                var localPath = Path.Combine(modelCacheDir, fileName);
                if (!File.Exists(localPath))
                {
                    await DownloadFileAsync(modelName, fileName, localPath).ConfigureAwait(false);
                }
            }

            return LoadFromDirectory(modelCacheDir);
        }

        /// <summary>
        /// Whether <paramref name="directory"/> holds a tokenizer that needs no further file: a <c>tokenizer.json</c>
        /// or a SentencePiece model, each with its <c>tokenizer_config.json</c>.
        /// </summary>
        internal static bool HasCompleteTokenizer(string directory)
        {
            if (!File.Exists(Path.Combine(directory, "tokenizer_config.json")))
                return false;
            // The same rules LoadFromDirectory applies: tokenizer.model is the tokenizer only when no vocab.json /
            // merges.txt sits next to it (otherwise the BPE files are read, and must be present).
            return File.Exists(Path.Combine(directory, "tokenizer.json"))
                || File.Exists(Path.Combine(directory, SentencePieceModelFile))
                || (File.Exists(Path.Combine(directory, LlamaSentencePieceModelFile))
                    && !File.Exists(Path.Combine(directory, "vocab.json"))
                    && !File.Exists(Path.Combine(directory, "merges.txt")));
        }

        private static async Task DownloadFileAsync(string modelName, string fileName, string localPath)
        {
            var url = $"{HuggingFaceHubUrl}/{modelName}/resolve/main/{fileName}";
            try
            {
                var response = await _httpClient.GetAsync(url).ConfigureAwait(false);
                if (response.IsSuccessStatusCode)
                {
                    var content = await response.Content.ReadAsByteArrayAsync().ConfigureAwait(false);
                    File.WriteAllBytes(localPath, content);
                }
            }
            catch (HttpRequestException)
            {
                // Silently ignore - not all tokenizers have all files
            }
        }

        /// <summary>
        /// Loads a tokenizer from a tokenizer.json file.
        /// </summary>
        public static ITokenizer LoadFromTokenizerJson(string tokenizerJsonPath)
        {
            if (!File.Exists(tokenizerJsonPath))
                throw new FileNotFoundException($"tokenizer.json not found: {tokenizerJsonPath}");

            var json = File.ReadAllText(tokenizerJsonPath);
            var root = JObject.Parse(json);

            var model = root["model"] as JObject;
            if (model == null)
                throw new InvalidOperationException("Invalid tokenizer.json: missing 'model' section");

            TokenizerConfig? siblingConfig = null;
            bool? configAddBos = null;
            List<(int Id, string Content, bool Special)>? decoderAddedTokens = null;
            var parentDir = Path.GetDirectoryName(Path.GetFullPath(tokenizerJsonPath));
            if (!string.IsNullOrEmpty(parentDir))
            {
                var siblingConfigPath = GetSafePath(parentDir, "tokenizer_config.json");
                if (File.Exists(siblingConfigPath))
                {
                    try
                    {
                        siblingConfig = ParseTokenizerConfig(
                            File.ReadAllText(siblingConfigPath),
                            out configAddBos,
                            out decoderAddedTokens);
                    }
                    catch (JsonException)
                    {
                        // Ignore malformed optional sibling config; tokenizer.json remains authoritative.
                    }
                }
            }

            var modelType = InferModelType(model);
            bool isBpe = modelType == "bpe";

            if (isBpe)
            {
                var allAddedTokens = ExtractAddedTokensList(root, decoderAddedTokens);
                var bpeSpecialTokens = CreateBpeSpecialTokens(siblingConfig, allAddedTokens);
                ExtractBpeOptionsFromJson(root, configAddBos, bpeSpecialTokens, out var pattern, out var byteLevel, out _);
                var pipeline = BuildBpePipeline(root, model, configAddBos, bpeSpecialTokens);
                return LoadBpeFromTokenizerJson(model, bpeSpecialTokens, allAddedTokens, pattern, byteLevel, pipeline);
            }

            if (modelType == "unigram")
            {
                // Like BPE, a Unigram (SentencePiece) tokenizer must not inherit BERT's [CLS]/[SEP] defaults: the
                // specials added around a sequence come only from the tokenizer.json post-processor.
                var unigramSpecialTokens = CreateBpeSpecialTokens(siblingConfig, ExtractAddedTokensList(root, decoderAddedTokens));
                return LoadUnigramFromTokenizerJson(root, model, unigramSpecialTokens);
            }

            if (modelType == "wordlevel")
            {
                var wordLevelSpecialTokens = CreateBpeSpecialTokens(siblingConfig, ExtractAddedTokensList(root, decoderAddedTokens));
                return LoadWordLevelFromTokenizerJson(root, model, wordLevelSpecialTokens);
            }

            var specialTokens = ExtractSpecialTokensFromJson(root);
            return LoadWordPieceFromTokenizerJson(model, specialTokens);
        }

        /// <summary>
        /// The model type of a tokenizer.json <c>model</c> section. The <c>tokenizers</c> library reads the section as
        /// an untagged enum when <c>type</c> is missing (the official <c>t5-small/tokenizer.json</c>), so the type is
        /// inferred from the fields the same way: <c>merges</c> means BPE, a <c>vocab</c> list of <c>[piece, score]</c>
        /// pairs means Unigram, a <c>vocab</c> object with WordPiece's <c>max_input_chars_per_word</c> or
        /// <c>continuing_subword_prefix</c> means WordPiece, and any other <c>vocab</c> object means WordLevel.
        /// </summary>
        internal static string InferModelType(JObject model)
        {
            var declared = model["type"]?.Type == JTokenType.String ? model["type"]?.Value<string>() : null;
            if (!string.IsNullOrEmpty(declared))
                return (declared ?? string.Empty).ToLowerInvariant();

            if (model["merges"] != null)
                return "bpe";
            if (model["vocab"] is JArray)
                return "unigram";
            if (model["vocab"] is JObject)
            {
                return model["max_input_chars_per_word"] != null || model["continuing_subword_prefix"] != null
                    ? "wordpiece"
                    : "wordlevel";
            }

            return string.Empty;
        }

        /// <summary>
        /// Reads the tokenizer.json stages a BPE model runs inside: the normalizer (<c>Prepend</c>, <c>Replace</c>,
        /// <c>Lowercase</c>, <c>NF*</c>, <c>Strip</c>, possibly in a <c>Sequence</c>), the pre-tokenizer's splitting
        /// (none at all for Llama / Mistral, which BPE the whole normalized text), the model's <c>byte_fallback</c> and
        /// <c>fuse_unk</c>, the decoders, and the post-processor's specials and <c>trim_offsets</c>.
        /// </summary>
        private static BpePipelineOptions BuildBpePipeline(
            JObject root, JObject model, bool? configAddBos, SpecialTokens specialTokens)
        {
            var normalizers = new List<TextNormalizerStep>();
            var normalizerNodes = new List<JObject>();
            CollectStageNodes(root["normalizer"], "normalizers", normalizerNodes);
            foreach (var node in normalizerNodes)
            {
                normalizers.Add(CreateNormalizer(node));
            }

            var preNodes = new List<JObject>();
            CollectStageNodes(root["pre_tokenizer"], "pretokenizers", preNodes);
            var preTokenization = preNodes.Count == 0 ? BpePreTokenization.WholeText : BpePreTokenization.Regex;
            string metaspaceReplacement = "\u2581";
            bool hasSplit = preNodes.Any(node => IsType(node, "Split"));
            foreach (var node in preNodes)
            {
                if (IsType(node, "Metaspace"))
                {
                    var configured = node["replacement"]?.Type == JTokenType.String ? node["replacement"]?.Value<string>() : null;
                    metaspaceReplacement = string.IsNullOrEmpty(configured) ? "\u2581" : configured ?? "\u2581";
                    var scheme = ReadPrependScheme(node);
                    normalizers.Add(new ReplaceNormalizer(
                        new Regex(" ", RegexOptions.CultureInvariant, PipelineRegexTimeout), metaspaceReplacement));
                    if (!string.Equals(scheme, "never", StringComparison.OrdinalIgnoreCase))
                    {
                        normalizers.Add(new PrependNormalizer(
                            metaspaceReplacement,
                            onlyIfMissing: true,
                            firstSegmentOnly: string.Equals(scheme, "first", StringComparison.OrdinalIgnoreCase)));
                    }

                    bool split = node["split"]?.Type == JTokenType.Boolean ? node["split"]?.Value<bool>() ?? true : true;
                    if (!hasSplit)
                        preTokenization = split ? BpePreTokenization.MetaspaceSplit : BpePreTokenization.WholeText;
                }
                else if (IsType(node, "ByteLevel"))
                {
                    bool useRegex = node["use_regex"]?.Type == JTokenType.Boolean ? node["use_regex"]?.Value<bool>() ?? true : true;
                    if (!useRegex && !hasSplit)
                        preTokenization = BpePreTokenization.WholeText;
                    if (node["add_prefix_space"]?.Type == JTokenType.Boolean && (node["add_prefix_space"]?.Value<bool>() ?? false))
                        normalizers.Add(new PrependNormalizer(" ", onlyIfMissing: true));
                }
            }

            List<TokenDecoderStep>? decoders = null;
            var decoderNodes = new List<JObject>();
            CollectStageNodes(root["decoder"], "decoders", decoderNodes);
            foreach (var node in decoderNodes)
            {
                (decoders ??= new List<TokenDecoderStep>()).Add(CreateDecoder(node));
            }

            ExtractPostProcessorSpecials(root["post_processor"], out var prefix, out var suffix);
            // An explicit add_bos_token in tokenizer_config.json overrides the BOS of the post-processor template.
            var bos = specialTokens.BosToken;
            if (configAddBos.HasValue && !string.IsNullOrEmpty(bos))
            {
                bool hasBos = prefix.Count > 0 && string.Equals(prefix[0], bos, StringComparison.Ordinal);
                if (configAddBos.Value && !hasBos)
                    prefix.Insert(0, bos);
                else if (!configAddBos.Value && hasBos)
                    prefix.RemoveAt(0);
            }

            bool trimOffsets = false;
            var postNodes = new List<JObject>();
            CollectStageNodes(root["post_processor"], "processors", postNodes);
            foreach (var node in postNodes.Where(node => IsType(node, "RobertaProcessing") || IsType(node, "ByteLevel")))
            {
                trimOffsets = node["trim_offsets"]?.Type == JTokenType.Boolean ? node["trim_offsets"]?.Value<bool>() ?? true : true;
            }

            return new BpePipelineOptions
            {
                Normalizers = normalizers,
                PreTokenization = preTokenization,
                MetaspaceReplacement = metaspaceReplacement,
                ByteFallback = model["byte_fallback"]?.Type == JTokenType.Boolean && (model["byte_fallback"]?.Value<bool>() ?? false),
                EndOfWordSuffix = model["end_of_word_suffix"]?.Type == JTokenType.String ? model["end_of_word_suffix"]?.Value<string>() ?? string.Empty : string.Empty,
                FuseUnknown = model["fuse_unk"]?.Type == JTokenType.Boolean && (model["fuse_unk"]?.Value<bool>() ?? false),
                Decoders = decoders,
                PostProcessorPrefix = prefix,
                PostProcessorSuffix = suffix,
                TrimOffsets = trimOffsets
            };
        }

        private static bool IsType(JObject node, string type)
            => string.Equals(node["type"]?.Value<string>(), type, StringComparison.OrdinalIgnoreCase);

        private static string? ReadPrependScheme(JObject node)
        {
            if (node["prepend_scheme"]?.Type == JTokenType.String)
                return node["prepend_scheme"]?.Value<string>();
            if (node["add_prefix_space"]?.Type == JTokenType.Boolean)
                return node["add_prefix_space"]?.Value<bool>() ?? true ? "always" : "never";
            return "always";
        }

        // A Replace stage's pattern: {"String": "..."} literally, or {"Regex": "..."}. A stage whose pattern cannot be
        // read would silently do nothing, so it fails the load instead.
        private static Regex ReadPattern(JObject node, string stage)
        {
            if (node["pattern"] is JObject obj)
            {
                if (obj["String"]?.Type == JTokenType.String)
                {
                    var literal = obj["String"]?.Value<string>() ?? string.Empty;
                    if (literal.Length > 0)
                        return new Regex(Regex.Escape(literal), RegexOptions.CultureInvariant, PipelineRegexTimeout);
                }
                else if (obj["Regex"]?.Type == JTokenType.String)
                {
                    var expression = obj["Regex"]?.Value<string>() ?? string.Empty;
                    try
                    {
                        return new Regex(expression, RegexOptions.CultureInvariant, PipelineRegexTimeout);
                    }
                    catch (ArgumentException ex)
                    {
                        throw new NotSupportedException(
                            $"The tokenizer.json {stage} Replace pattern '{expression}' is not a supported regular expression.", ex);
                    }
                }
            }

            throw new InvalidOperationException($"Invalid tokenizer.json: the {stage} Replace stage has no usable pattern.");
        }

        private static string ReadContent(JObject node)
            => node["content"]?.Type == JTokenType.String ? node["content"]?.Value<string>() ?? string.Empty : string.Empty;

        private static bool ReadBool(JObject node, string name, bool fallback)
            => node[name]?.Type == JTokenType.Boolean ? node[name]?.Value<bool>() ?? fallback : fallback;

        /// <summary>
        /// Creates one normalizer stage. An unknown one is rejected rather than skipped: a skipped stage would load a
        /// tokenizer that silently encodes differently from Hugging Face.
        /// </summary>
        private static TextNormalizerStep CreateNormalizer(JObject node)
        {
            if (IsType(node, "Prepend"))
            {
                var prepend = node["prepend"]?.Type == JTokenType.String ? node["prepend"]?.Value<string>() ?? string.Empty : string.Empty;
                return new PrependNormalizer(prepend);
            }

            if (IsType(node, "Replace"))
                return new ReplaceNormalizer(ReadPattern(node, "normalizer"), ReadContent(node));
            if (IsType(node, "Lowercase"))
                return new LowercaseNormalizer();
            if (IsType(node, "NFC"))
                return new UnicodeNormalizer(System.Text.NormalizationForm.FormC);
            if (IsType(node, "NFD"))
                return new UnicodeNormalizer(System.Text.NormalizationForm.FormD);
            if (IsType(node, "NFKC"))
                return new UnicodeNormalizer(System.Text.NormalizationForm.FormKC);
            if (IsType(node, "NFKD"))
                return new UnicodeNormalizer(System.Text.NormalizationForm.FormKD);
            if (IsType(node, "Strip"))
                return new StripNormalizer(ReadBool(node, "strip_left", true), ReadBool(node, "strip_right", true));
            if (IsType(node, "StripAccents"))
                return new StripAccentsNormalizer();
            if (IsType(node, "Precompiled"))
                return new PrecompiledNormalizer(node["precompiled_charsmap"]?.Type == JTokenType.String
                    ? node["precompiled_charsmap"]?.Value<string>() ?? string.Empty
                    : string.Empty);
            if (IsType(node, "Nmt"))
                return new NmtNormalizer();
            if (IsType(node, "ByteLevel"))
                return new ByteLevelNormalizer();
            if (IsType(node, "BertNormalizer"))
            {
                bool? stripAccents = node["strip_accents"]?.Type == JTokenType.Boolean ? node["strip_accents"]?.Value<bool>() : null;
                return new BertNormalizer(
                    ReadBool(node, "clean_text", true),
                    ReadBool(node, "handle_chinese_chars", true),
                    stripAccents,
                    ReadBool(node, "lowercase", true));
            }

            throw new NotSupportedException(
                $"The tokenizer.json normalizer '{node["type"]?.Value<string>() ?? "(no type)"}' is not supported; "
                + "loading it without the stage would encode differently from Hugging Face.");
        }

        /// <summary>
        /// Creates one decoder stage: <c>ByteLevel</c>, <c>Replace</c>, <c>ByteFallback</c>, <c>Fuse</c>,
        /// <c>Strip</c>, <c>Metaspace</c>, <c>WordPiece</c> and <c>BPEDecoder</c>. Any other type is rejected rather
        /// than skipped.
        /// </summary>
        private static TokenDecoderStep CreateDecoder(JObject node)
        {
            if (IsType(node, "ByteLevel"))
                return new ByteLevelDecoder();
            if (IsType(node, "Replace"))
                return new ReplaceDecoder(ReadPattern(node, "decoder"), ReadContent(node));
            if (IsType(node, "ByteFallback"))
                return new ByteFallbackDecoder();
            if (IsType(node, "Fuse"))
                return new FuseDecoder();
            if (IsType(node, "Strip"))
            {
                var content = ReadContent(node);
                int start = node["start"]?.Type == JTokenType.Integer ? node["start"]?.Value<int>() ?? 0 : 0;
                int stop = node["stop"]?.Type == JTokenType.Integer ? node["stop"]?.Value<int>() ?? 0 : 0;
                return new StripDecoder(content.Length > 0 ? content[0] : ' ', start, stop);
            }

            if (IsType(node, "Metaspace"))
            {
                var configured = node["replacement"]?.Type == JTokenType.String ? node["replacement"]?.Value<string>() : null;
                var replacement = string.IsNullOrEmpty(configured) ? "\u2581" : configured ?? "\u2581";
                var scheme = ReadPrependScheme(node);
                return new MetaspaceDecoder(replacement, !string.Equals(scheme, "never", StringComparison.OrdinalIgnoreCase));
            }

            if (IsType(node, "WordPiece"))
            {
                var prefix = node["prefix"]?.Type == JTokenType.String ? node["prefix"]?.Value<string>() ?? "##" : "##";
                return new WordPieceDecoder(prefix, ReadBool(node, "cleanup", true));
            }

            if (IsType(node, "BPEDecoder"))
            {
                var suffix = node["suffix"]?.Type == JTokenType.String ? node["suffix"]?.Value<string>() ?? "</w>" : "</w>";
                return new BpeSuffixDecoder(suffix);
            }

            throw new NotSupportedException(
                $"The tokenizer.json decoder '{node["type"]?.Value<string>() ?? "(no type)"}' is not supported on the BPE path.");
        }

        private static TokenizerConfig ParseTokenizerConfig(
            string configJson,
            out bool? addBosToken,
            out List<(int Id, string Content, bool Special)> decoderAddedTokens)
        {
            var root = JObject.Parse(configJson);
            addBosToken = root["add_bos_token"]?.Type == JTokenType.Boolean
                ? root["add_bos_token"]!.Value<bool>()
                : null;

            decoderAddedTokens = new List<(int Id, string Content, bool Special)>();
            if (root["added_tokens_decoder"] is JObject decoderObj)
            {
                foreach (var prop in decoderObj.Properties().Where(prop => int.TryParse(prop.Name, out _) && prop.Value is JObject))
                {
                    int id = int.Parse(prop.Name);
                    var entry = (JObject)prop.Value;
                    var content = entry["content"]?.Value<string>();
                    bool special = entry["special"]?.Value<bool>() ?? false;
                    if (content is { Length: > 0 })
                        decoderAddedTokens.Add((id, content, special));
                }
            }

            List<string>? additionalSpecial = null;
            if (root["additional_special_tokens"] is JArray addArr)
            {
                additionalSpecial = addArr.Select(ReadTokenString)
                    .OfType<string>().Where(s => s.Length > 0).ToList();
            }

            int? maxLen = null;
            var maxLenToken = root["model_max_length"];
            if (maxLenToken != null
                && (maxLenToken.Type == JTokenType.Integer || maxLenToken.Type == JTokenType.Float)
                && long.TryParse(
                    maxLenToken.ToString(),
                    System.Globalization.NumberStyles.Integer,
                    System.Globalization.CultureInfo.InvariantCulture,
                    out long raw)
                && raw > 0
                && raw <= int.MaxValue)
            {
                maxLen = (int)raw;
            }

            return new TokenizerConfig
            {
                TokenizerClass = root["tokenizer_class"]?.Value<string>(),
                ModelType = root["model_type"]?.Value<string>(),
                VocabFile = root["vocab_file"]?.Value<string>(),
                MergesFile = root["merges_file"]?.Value<string>(),
                UnkToken = ReadTokenString(root["unk_token"]),
                PadToken = ReadTokenString(root["pad_token"]),
                ClsToken = ReadTokenString(root["cls_token"]),
                SepToken = ReadTokenString(root["sep_token"]),
                MaskToken = ReadTokenString(root["mask_token"]),
                BosToken = ReadTokenString(root["bos_token"]),
                EosToken = ReadTokenString(root["eos_token"]),
                DoLowerCase = root["do_lower_case"]?.Type == JTokenType.Boolean && root["do_lower_case"]!.Value<bool>(),
                ModelMaxLength = maxLen,
                AdditionalSpecialTokens = additionalSpecial
            };
        }

        private static string? ReadTokenString(JToken? token)
        {
            if (token == null || token.Type == JTokenType.Null)
                return null;
            if (token.Type == JTokenType.String)
                return token.Value<string>();
            if (token is JObject obj)
                return obj["content"]?.Value<string>();
            return null;
        }

        private static List<(int Id, string Content, bool Special)> ExtractAddedTokensList(
            JObject root,
            List<(int Id, string Content, bool Special)>? decoderAddedTokens)
        {
            var result = new List<(int Id, string Content, bool Special)>();
            var seen = new HashSet<string>(StringComparer.Ordinal);

            if (root["added_tokens"] is JArray addedTokens)
            {
                foreach (var token in addedTokens)
                {
                    var content = token["content"]?.Value<string>();
                    int? id = token["id"]?.Type == JTokenType.Integer ? token["id"]!.Value<int>() : null;
                    bool special = token["special"]?.Value<bool>() ?? false;
                    if (!string.IsNullOrEmpty(content) && id.HasValue && seen.Add(content!))
                    {
                        result.Add((id.Value, content!, special));
                    }
                }
            }

            if (decoderAddedTokens != null)
            {
                foreach (var entry in decoderAddedTokens.Where(entry => !string.IsNullOrEmpty(entry.Content) && seen.Add(entry.Content)))
                {
                    result.Add(entry);
                }
            }

            return result;
        }

        private static SpecialTokens CreateBpeSpecialTokens(
            TokenizerConfig? config,
            List<(int Id, string Content, bool Special)>? addedTokens)
        {
            // Causal / BPE tokenizers must NOT inherit BERT's [CLS]/[SEP]/[MASK] defaults unless explicitly configured,
            // otherwise AddSpecialTokensToSequence wraps prompts in out-of-vocabulary [CLS] ... [SEP] markers.
            var specialTokens = new SpecialTokens
            {
                UnkToken = config?.UnkToken ?? string.Empty,
                PadToken = config?.PadToken ?? string.Empty,
                ClsToken = config?.ClsToken ?? string.Empty,
                SepToken = config?.SepToken ?? string.Empty,
                MaskToken = config?.MaskToken ?? string.Empty,
                BosToken = config?.BosToken ?? string.Empty,
                EosToken = config?.EosToken ?? string.Empty,
                AdditionalSpecialTokens = config?.AdditionalSpecialTokens != null
                    ? new List<string>(config.AdditionalSpecialTokens)
                    : new List<string>()
            };

            if (addedTokens != null)
            {
                foreach (var (_, content, special) in addedTokens)
                {
                    if (!special || string.IsNullOrEmpty(content))
                        continue;

                    var lower = content.ToLowerInvariant();
                    if (string.IsNullOrEmpty(specialTokens.UnkToken) && lower.Contains("unk"))
                        specialTokens.UnkToken = content;
                    else if (string.IsNullOrEmpty(specialTokens.PadToken) && lower.Contains("pad"))
                        specialTokens.PadToken = content;
                    else if (string.IsNullOrEmpty(specialTokens.ClsToken) && lower.Contains("cls"))
                        specialTokens.ClsToken = content;
                    else if (string.IsNullOrEmpty(specialTokens.SepToken) && lower.Contains("sep"))
                        specialTokens.SepToken = content;
                    else if (string.IsNullOrEmpty(specialTokens.MaskToken) && lower.Contains("mask"))
                        specialTokens.MaskToken = content;
                    else if (string.IsNullOrEmpty(specialTokens.BosToken) &&
                             (lower.Contains("bos") || lower == "<s>" || lower == BeginOfTextMarker || lower == StartOfTextMarker))
                        specialTokens.BosToken = content;
                    else if (string.IsNullOrEmpty(specialTokens.EosToken) &&
                             (lower.Contains("eos") || lower == "</s>" || lower == EndoTextMarker || lower == EndOfTextMarker))
                        specialTokens.EosToken = content;
                    else if (!specialTokens.AdditionalSpecialTokens.Contains(content))
                        specialTokens.AdditionalSpecialTokens.Add(content);
                }
            }

            if (string.IsNullOrEmpty(specialTokens.UnkToken))
            {
                specialTokens.UnkToken = !string.IsNullOrEmpty(specialTokens.EosToken)
                    ? specialTokens.EosToken
                    : "[UNK]";
            }

            return specialTokens;
        }

        private static void ExtractBpeOptionsFromJson(
            JObject root,
            bool? configAddBos,
            SpecialTokens specialTokens,
            out string? pattern,
            out bool byteLevel,
            out bool addBosToken)
        {
            pattern = null;
            byteLevel = false;
            bool individualDigits = false;

            var preNodes = new List<JObject>();
            CollectStageNodes(root["pre_tokenizer"], "pretokenizers", preNodes);
            foreach (var node in preNodes)
            {
                var type = node["type"]?.Value<string>();
                if (string.Equals(type, "ByteLevel", StringComparison.OrdinalIgnoreCase))
                {
                    byteLevel = true;
                }
                else if (string.Equals(type, "Split", StringComparison.OrdinalIgnoreCase))
                {
                    var regexStr = node["pattern"]?["Regex"]?.Value<string>();
                    if (!string.IsNullOrEmpty(regexStr) && pattern == null)
                        pattern = regexStr;
                    var literal = node["pattern"]?["String"]?.Value<string>();
                    if (!string.IsNullOrEmpty(literal) && pattern == null)
                        pattern = LiteralSplitPattern(node, literal ?? string.Empty);
                }
                else if (string.Equals(type, "Digits", StringComparison.OrdinalIgnoreCase) &&
                         (node["individual_digits"]?.Value<bool>() ?? false))
                {
                    individualDigits = true;
                }
            }

            var decNodes = new List<JObject>();
            CollectStageNodes(root["decoder"], "decoders", decNodes);
            byteLevel |= decNodes.Any(node => string.Equals(node["type"]?.Value<string>(), "ByteLevel", StringComparison.OrdinalIgnoreCase));

            if (individualDigits && !string.IsNullOrEmpty(pattern))
            {
                pattern = pattern!.Replace(@"\p{N}+", @"\p{N}");
            }

            if (!string.IsNullOrEmpty(pattern))
            {
                try
                {
                    _ = new Regex(pattern!, RegexOptions.None, TimeSpan.FromSeconds(1));
                }
                catch (ArgumentException)
                {
                    pattern = FallbackCausalBpeRegex;
                }
            }

            addBosToken = configAddBos ?? DetectAddBosFromPostProcessor(root["post_processor"], specialTokens.BosToken);
        }

        // A Split stage on a literal, as the expression that matches the words it leaves (Gemma splits at spaces).
        private static string LiteralSplitPattern(JObject node, string literal)
        {
            if (ReadBool(node, "invert", false))
                throw new NotSupportedException("An inverted Split on a string is not supported in tokenizer.json.");
            string cut = string.Concat(literal.Select(c => $"\\u{(int)c:X4}"));
            string other = literal.Length == 1 ? $"[^{cut}]" : $"(?:(?!{cut})[\\s\\S])";
            string? behavior = node["behavior"]?.Type == JTokenType.String ? node["behavior"]?.Value<string>() : null;
            return behavior switch
            {
                "MergedWithPrevious" => $"{other}*{cut}|{other}+",
                "MergedWithNext" => $"{cut}{other}*|{other}+",
                "Isolated" => $"{cut}|{other}+",
                "Contiguous" => $"(?:{cut})+|{other}+",
                "Removed" => $"{other}+",
                _ => throw new NotSupportedException($"The tokenizer.json Split behavior '{behavior}' is not supported."),
            };
        }

        private static void CollectStageNodes(JToken? token, string sequenceKey, List<JObject> output)
        {
            if (token is not JObject obj)
                return;

            if (string.Equals(obj["type"]?.Value<string>(), "Sequence", StringComparison.OrdinalIgnoreCase) &&
                obj[sequenceKey] is JArray children)
            {
                foreach (var child in children)
                    CollectStageNodes(child, sequenceKey, output);
            }
            else
            {
                output.Add(obj);
            }
        }

        private static bool DetectAddBosFromPostProcessor(JToken? postProcessor, string? bosToken)
        {
            if (postProcessor is not JObject obj || string.IsNullOrEmpty(bosToken))
                return false;

            if (string.Equals(obj["type"]?.Value<string>(), "TemplateProcessing", StringComparison.OrdinalIgnoreCase) &&
                obj["single"] is JArray single &&
                single.Count >= 2 &&
                single[0] is JObject first &&
                first["SpecialToken"] is JObject stObj)
            {
                var id = stObj["id"]?.Value<string>();
                bool hasTrailingSpecial = single[single.Count - 1] is JObject last && last["SpecialToken"] != null;
                if (!hasTrailingSpecial && string.Equals(id, bosToken, StringComparison.Ordinal))
                    return true;
            }

            return false;
        }

        private static SpecialTokens ExtractSpecialTokensFromJson(JObject root)
        {
            var specialTokens = new SpecialTokens();
            var addedTokens = root["added_tokens"] as JArray;

            if (addedTokens != null)
            {
                foreach (var token in addedTokens)
                {
                    var content = token["content"]?.Value<string>();
                    var special = token["special"]?.Value<bool>() ?? false;

                    if (content != null && special)
                    {
                        var lower = content.ToLowerInvariant();
                        if (lower.Contains("unk")) specialTokens.UnkToken = content;
                        else if (lower.Contains("pad")) specialTokens.PadToken = content;
                        else if (lower.Contains("cls")) specialTokens.ClsToken = content;
                        else if (lower.Contains("sep")) specialTokens.SepToken = content;
                        else if (lower.Contains("mask")) specialTokens.MaskToken = content;
                        else if (lower.Contains("bos") || lower == "<s>") specialTokens.BosToken = content;
                        else if (lower.Contains("eos") || lower == "</s>") specialTokens.EosToken = content;
                    }
                }
            }

            if (string.IsNullOrEmpty(specialTokens.UnkToken)) specialTokens.UnkToken = "[UNK]";
            return specialTokens;
        }

        private static BpeTokenizer LoadBpeFromTokenizerJson(
            JObject model,
            SpecialTokens specialTokens,
            List<(int Id, string Content, bool Special)> addedTokens,
            string? pattern,
            bool byteLevel,
            BpePipelineOptions pipeline)
        {
            var vocabObj = model["vocab"] as JObject;
            if (vocabObj == null)
                throw new InvalidOperationException("Invalid tokenizer.json: missing 'vocab'");

            var vocabDict = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var prop in vocabObj.Properties())
                vocabDict[prop.Name] = prop.Value.Value<int>();

            var specialTokenStrings = new HashSet<string>(StringComparer.Ordinal);
            foreach (var (id, content, _) in addedTokens)
            {
                if (!string.IsNullOrEmpty(content))
                {
                    vocabDict[content] = id;
                    specialTokenStrings.Add(content);
                }
            }

            foreach (var st in specialTokens.GetAllSpecialTokens())
            {
                if (!string.IsNullOrEmpty(st) && vocabDict.ContainsKey(st))
                    specialTokenStrings.Add(st);
            }

            // The BPE model's own unk_token (Llama's "<unk>") is the piece unknown symbols map to.
            var modelUnk = model["unk_token"]?.Type == JTokenType.String ? model["unk_token"]?.Value<string>() : null;
            if (!string.IsNullOrEmpty(modelUnk) && vocabDict.ContainsKey(modelUnk ?? string.Empty))
                specialTokens.UnkToken = modelUnk ?? specialTokens.UnkToken;

            var vocabulary = new Vocabulary.Vocabulary(vocabDict, specialTokens.UnkToken);

            var merges = new Dictionary<(string, string), int>();
            var mergesArray = model["merges"] as JArray;
            if (mergesArray != null)
            {
                int order = 0;
                foreach (var entry in mergesArray)
                {
                    if (entry.Type == JTokenType.String)
                    {
                        var mergeStr = entry.Value<string>();
                        if (!string.IsNullOrEmpty(mergeStr))
                        {
                            int spaceIdx = mergeStr!.IndexOf(' ');
                            if (spaceIdx > 0 && spaceIdx < mergeStr.Length - 1)
                            {
                                merges[(mergeStr.Substring(0, spaceIdx), mergeStr.Substring(spaceIdx + 1))] = order++;
                            }
                        }
                    }
                    else if (entry is JArray pair && pair.Count >= 2)
                    {
                        var first = pair[0]?.Value<string>();
                        var second = pair[1]?.Value<string>();
                        if (first != null && second != null)
                        {
                            merges[(first, second)] = order++;
                        }
                    }
                }
            }

            return new BpeTokenizer(vocabulary, merges, specialTokens, pattern, byteLevel, specialTokenStrings, pipeline);
        }

        /// <summary>
        /// Loads a WordLevel model: each pre-tokenized word is looked up whole. The word split follows the
        /// pre-tokenizer (<c>Whitespace</c>: <c>\w+|[^\w\s]+</c>; <c>WhitespaceSplit</c>: runs of non-space;
        /// <c>BertPreTokenizer</c>: words and single punctuation characters; <c>Split</c>: its regex matches; none:
        /// the whole text), and the specials come from the post-processor.
        /// </summary>
        private static WordLevelTokenizer LoadWordLevelFromTokenizerJson(JObject root, JObject model, SpecialTokens specialTokens)
        {
            if (model["vocab"] is not JObject vocabObj)
                throw new InvalidOperationException("Invalid tokenizer.json: missing 'vocab' in word-level model");

            var vocabDict = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var prop in vocabObj.Properties())
                vocabDict[prop.Name] = prop.Value.Value<int>();

            var modelUnk = model["unk_token"]?.Type == JTokenType.String ? model["unk_token"]?.Value<string>() : null;
            if (!string.IsNullOrEmpty(modelUnk))
                specialTokens.UnkToken = modelUnk ?? specialTokens.UnkToken;

            string? wordPattern = null;
            var preNodes = new List<JObject>();
            CollectStageNodes(root["pre_tokenizer"], "pretokenizers", preNodes);
            foreach (var node in preNodes)
            {
                if (IsType(node, "Whitespace"))
                    wordPattern = @"\w+|[^\w\s]+";
                else if (IsType(node, "WhitespaceSplit"))
                    wordPattern = @"\S+";
                else if (IsType(node, "BertPreTokenizer"))
                    wordPattern = @"\w+|[^\w\s]";
                else if (IsType(node, "Split") && node["pattern"]?["Regex"]?.Type == JTokenType.String)
                    wordPattern = node["pattern"]?["Regex"]?.Value<string>();
            }

            ExtractPostProcessorSpecials(root["post_processor"], out var prefix, out var suffix);
            var vocabulary = new Vocabulary.Vocabulary(vocabDict, specialTokens.UnkToken);
            return new WordLevelTokenizer(vocabulary, specialTokens, wordPattern, prefix, suffix);
        }

        private static WordPieceTokenizer LoadWordPieceFromTokenizerJson(JObject model, SpecialTokens specialTokens)
        {
            var vocabObj = model["vocab"] as JObject;
            if (vocabObj == null)
                throw new InvalidOperationException("Invalid tokenizer.json: missing 'vocab'");

            var vocabDict = new Dictionary<string, int>();
            foreach (var prop in vocabObj.Properties())
                vocabDict[prop.Name] = prop.Value.Value<int>();

            var vocabulary = new Vocabulary.Vocabulary(vocabDict, specialTokens.UnkToken);
            return new WordPieceTokenizer(vocabulary, specialTokens);
        }

        private static UnigramTokenizer LoadUnigramFromTokenizerJson(JObject root, JObject model, SpecialTokens specialTokens)
        {
            var vocabArray = model["vocab"] as JArray;
            if (vocabArray == null)
                throw new InvalidOperationException("Invalid tokenizer.json: missing 'vocab' in unigram model");

            var vocabDict = new Dictionary<string, int>();
            var tokenScores = new Dictionary<string, double>();
            int id = 0;

            var validPairs = vocabArray
                .OfType<JArray>()
                .Where(pair => pair.Count >= 2 && pair[0].Value<string>() != null);

            var pieces = new List<string>();
            foreach (var pair in validPairs)
            {
                var token = pair[0].Value<string>();
                var score = pair[1].Value<double>();
                if (token != null)
                {
                    vocabDict[token] = id++;
                    tokenScores[token] = score;
                    pieces.Add(token);
                }
            }

            // The model's unk_id names the unknown piece (e.g. "<unk>"), which overrides any guess from added tokens.
            var unkIdToken = model["unk_id"];
            if (unkIdToken != null && unkIdToken.Type == JTokenType.Integer)
            {
                int unkId = unkIdToken.Value<int>();
                if (unkId >= 0 && unkId < pieces.Count)
                    specialTokens.UnkToken = pieces[unkId];
            }

            // Hugging Face matches pieces of any length, so do not cap them below the longest vocabulary piece.
            int maxPieceLength = Math.Max(16, pieces.Count > 0 ? pieces.Max(piece => piece.Length) : 0);

            ExtractMetaspaceFromJson(root, out var replacement, out var prependPrefix, out var split);
            ExtractPostProcessorSpecials(root["post_processor"], out var prefix, out var suffix);

            var normalizerNodes = new List<JObject>();
            CollectStageNodes(root["normalizer"], "normalizers", normalizerNodes);

            var vocabulary = new Vocabulary.Vocabulary(vocabDict, specialTokens.UnkToken);
            return new UnigramTokenizer(
                vocabulary, tokenScores, specialTokens, maxPieceLength, replacement, prependPrefix, split, prefix, suffix,
                normalizerNodes.Select(CreateNormalizer).ToArray(), ReadBool(model, "byte_fallback", false));
        }

        /// <summary>
        /// Reads the Metaspace pre-tokenizer (possibly inside a Sequence): its replacement character, whether it
        /// prepends it (prepend_scheme "always"/"first", or the legacy add_prefix_space; Hugging Face defaults to
        /// "always") and whether it splits words. <paramref name="replacement"/> is null when there is no Metaspace.
        /// </summary>
        private static void ExtractMetaspaceFromJson(JObject root, out string? replacement, out bool prependPrefix, out bool split)
        {
            replacement = null;
            prependPrefix = false;
            split = false;

            var preNodes = new List<JObject>();
            CollectStageNodes(root["pre_tokenizer"], "pretokenizers", preNodes);
            var metaspace = preNodes.FirstOrDefault(node =>
                string.Equals(node["type"]?.Value<string>(), "Metaspace", StringComparison.OrdinalIgnoreCase));
            if (metaspace == null)
                return;

            var configuredReplacement = metaspace["replacement"]?.Type == JTokenType.String
                ? metaspace["replacement"]!.Value<string>()
                : null;
            replacement = string.IsNullOrEmpty(configuredReplacement) ? "\u2581" : configuredReplacement;

            var scheme = metaspace["prepend_scheme"]?.Type == JTokenType.String
                ? metaspace["prepend_scheme"]!.Value<string>()
                : null;
            if (scheme != null)
                prependPrefix = !string.Equals(scheme, "never", StringComparison.OrdinalIgnoreCase);
            else if (metaspace["add_prefix_space"]?.Type == JTokenType.Boolean)
                prependPrefix = metaspace["add_prefix_space"]!.Value<bool>();
            else
                prependPrefix = true;

            split = metaspace["split"]?.Type == JTokenType.Boolean ? metaspace["split"]!.Value<bool>() : true;
        }

        /// <summary>
        /// Reads the specials a tokenizer.json post-processor puts around a single sequence: TemplateProcessing's
        /// "single" template, BertProcessing / RobertaProcessing's cls and sep, or a Sequence of these. No
        /// post-processor means no specials, as in Hugging Face.
        /// </summary>
        private static void ExtractPostProcessorSpecials(JToken? postProcessor, out List<string> prefix, out List<string> suffix)
        {
            prefix = new List<string>();
            suffix = new List<string>();

            var nodes = new List<JObject>();
            CollectStageNodes(postProcessor, "processors", nodes);
            foreach (var node in nodes)
            {
                var type = node["type"]?.Value<string>();
                if (string.Equals(type, "TemplateProcessing", StringComparison.OrdinalIgnoreCase) &&
                    node["single"] is JArray single)
                {
                    bool seenSequence = false;
                    foreach (var item in single.OfType<JObject>())
                    {
                        if (item["Sequence"] != null)
                        {
                            seenSequence = true;
                            continue;
                        }

                        var special = item["SpecialToken"]?["id"]?.Value<string>();
                        if (string.IsNullOrEmpty(special))
                            continue;

                        (seenSequence ? suffix : prefix).Add(special!);
                    }
                }
                else if (string.Equals(type, "BertProcessing", StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(type, "RobertaProcessing", StringComparison.OrdinalIgnoreCase))
                {
                    var cls = node["cls"] is JArray clsPair && clsPair.Count > 0 ? clsPair[0].Value<string>() : null;
                    var sep = node["sep"] is JArray sepPair && sepPair.Count > 0 ? sepPair[0].Value<string>() : null;
                    if (!string.IsNullOrEmpty(cls))
                        prefix.Add(cls!);
                    if (!string.IsNullOrEmpty(sep))
                        suffix.Add(sep!);
                }
            }
        }

        /// <summary>
        /// Safely combines a base path with a filename, preventing path traversal attacks.
        /// </summary>
        /// <param name="basePath">The base directory path.</param>
        /// <param name="fileName">The filename to combine.</param>
        /// <returns>The combined path, guaranteed to be within basePath.</returns>
        private static string GetSafePath(string basePath, string fileName)
        {
            // Validate filename doesn't contain path traversal characters
            if (fileName.Contains("..") || fileName.Contains('/') || fileName.Contains('\\'))
            {
                throw new ArgumentException($"Invalid file path: {fileName} contains path traversal characters");
            }

            var normalizedBase = Path.GetFullPath(basePath);
            // Ensure base path ends with directory separator for proper concatenation
            if (!normalizedBase.EndsWith(Path.DirectorySeparatorChar.ToString()))
            {
                normalizedBase += Path.DirectorySeparatorChar;
            }

            var combined = Path.GetFullPath(normalizedBase + fileName);

            // Double-check the resulting path is within the base directory
            if (!combined.StartsWith(normalizedBase, StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"Invalid file path: {fileName} attempts path traversal");
            }

            return combined;
        }
    }
}
