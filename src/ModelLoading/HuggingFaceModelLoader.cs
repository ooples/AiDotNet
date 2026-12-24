using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.Interfaces;
using Newtonsoft.Json.Linq;

namespace AiDotNet.ModelLoading;

/// <summary>
/// Downloads and caches models from HuggingFace Hub.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> HuggingFace Hub is like a library of pretrained AI models.
///
/// Instead of training models yourself (which requires huge amounts of data and compute),
/// you can download models that others have already trained. This class handles:
///
/// 1. Downloading model files from HuggingFace
/// 2. Caching them locally so you don't re-download every time
/// 3. Loading the weights into your model
///
/// Example usage:
/// ```csharp
/// var loader = new HuggingFaceModelLoader&lt;float&gt;();
///
/// // Download and cache a pretrained VAE
/// var files = await loader.DownloadModelAsync("stabilityai/sd-vae-ft-mse");
///
/// // Load weights into your model
/// var vae = new VAEEncoder&lt;float&gt;();
/// loader.LoadWeights(vae, files["diffusion_pytorch_model.safetensors"]);
/// ```
/// </para>
/// </remarks>
public class HuggingFaceModelLoader<T> : IDisposable
{
    /// <summary>
    /// Default HuggingFace Hub API URL.
    /// </summary>
    private const string HF_API_URL = "https://huggingface.co";

    /// <summary>
    /// HTTP client for API requests.
    /// </summary>
    private readonly HttpClient _httpClient;

    /// <summary>
    /// Local cache directory for downloaded models.
    /// </summary>
    private readonly string _cacheDir;

    /// <summary>
    /// Optional HuggingFace API token for accessing private/gated models.
    /// </summary>
    private readonly string? _apiToken;

    /// <summary>
    /// Whether to log download progress.
    /// </summary>
    private readonly bool _verbose;

    /// <summary>
    /// SafeTensors loader for loading weights.
    /// </summary>
    private readonly SafeTensorsLoader<T> _safeTensorsLoader;

    /// <summary>
    /// Pretrained model loader for applying weights.
    /// </summary>
    private readonly PretrainedModelLoader<T> _pretrainedLoader;

    /// <summary>
    /// Initializes a new instance of the HuggingFaceModelLoader class.
    /// </summary>
    /// <param name="cacheDir">Directory to cache downloaded models. Uses ~/.cache/huggingface/hub by default.</param>
    /// <param name="apiToken">Optional HuggingFace API token for private models.</param>
    /// <param name="verbose">Whether to log download progress.</param>
    public HuggingFaceModelLoader(
        string? cacheDir = null,
        string? apiToken = null,
        bool verbose = false)
        : this(cacheDir, apiToken, verbose, new HttpClientHandler())
    {
    }

    internal HuggingFaceModelLoader(string? cacheDir, string? apiToken, bool verbose, HttpMessageHandler handler)
    {
        _cacheDir = cacheDir ?? GetDefaultCacheDir();
        _apiToken = apiToken ?? Environment.GetEnvironmentVariable("HF_TOKEN");
        _verbose = verbose;
        _safeTensorsLoader = new SafeTensorsLoader<T>();
        _pretrainedLoader = new PretrainedModelLoader<T>(verbose);

        _httpClient = new HttpClient(handler);
        _httpClient.DefaultRequestHeaders.UserAgent.Add(
            new ProductInfoHeaderValue("AiDotNet", "1.0"));

        if (!string.IsNullOrEmpty(_apiToken))
        {
            _httpClient.DefaultRequestHeaders.Authorization =
                new AuthenticationHeaderValue("Bearer", _apiToken);
        }

        // Ensure cache directory exists
        Directory.CreateDirectory(_cacheDir);
    }

    /// <summary>
    /// Gets the default cache directory.
    /// </summary>
    private static string GetDefaultCacheDir()
    {
        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        return Path.Combine(home, ".cache", "huggingface", "hub");
    }

    /// <summary>
    /// Downloads a model from HuggingFace Hub.
    /// </summary>
    /// <param name="repoId">Repository ID (e.g., "stabilityai/sd-vae-ft-mse").</param>
    /// <param name="revision">Git revision/branch (default: "main").</param>
    /// <param name="filePatterns">Optional patterns to filter files (e.g., "*.safetensors").</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Dictionary mapping file names to local paths.</returns>
    public async Task<Dictionary<string, string>> DownloadModelAsync(
        string repoId,
        string revision = "main",
        IEnumerable<string>? filePatterns = null,
        CancellationToken cancellationToken = default)
        => await DownloadFolderAsync(repoId, revision, null, filePatterns, cancellationToken).ConfigureAwait(false);

    /// <summary>Downloads the matching files that lie directly in <paramref name="folder"/>, or in the root when null. The
    /// patterns and the returned names include the folder.</summary>
    internal async Task<Dictionary<string, string>> DownloadFolderAsync(
        string repoId, string revision, string? folder, IEnumerable<string>? filePatterns, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(repoId))
            throw new ArgumentNullException(nameof(repoId));

        var result = new Dictionary<string, string>();
        var patterns = filePatterns?.ToList() ?? new List<string> { "*.safetensors", "*.json" };

        if (_verbose)
        {
            Console.WriteLine($"Downloading model: {repoId}@{revision}");
        }

        // Get list of files in repository
        var files = await GetRepoFilesAsync(repoId, revision, folder, cancellationToken).ConfigureAwait(false);

        // Filter files by patterns
        var filteredFiles = files.Where(f => (string?)f["type"] == "file" && f["path"]?.Type == JTokenType.String
            && MatchesAnyPattern((string)f["path"]!, patterns)).ToList();

        if (_verbose)
        {
            Console.WriteLine($"  Found {filteredFiles.Count} files to download");
        }

        // Download each file
        foreach (var file in filteredFiles)
        {
            var fileName = (string)file["path"]!;
            result[fileName] = await DownloadVerifiedAsync(repoId, revision, fileName, HubFileDigest.FromEntry(file), cancellationToken).ConfigureAwait(false);
        }

        return result;
    }

    /// <summary>
    /// Gets the list of files in a HuggingFace repository.
    /// </summary>
    private async Task<JArray> GetRepoFilesAsync(string repoId, string revision, string? folder, CancellationToken cancellationToken)
    {
        ValidateHubPath(repoId);
        if (folder is not null) ValidateHubPath(folder);
        var url = $"{HF_API_URL}/api/models/{EscapeHubPath(repoId)}/tree/{Uri.EscapeDataString(revision)}{(folder is null ? string.Empty : "/" + EscapeHubPath(folder))}";
        try
        {
            using var response = await _httpClient.GetAsync(url, cancellationToken).ConfigureAwait(false);
            response.EnsureSuccessStatusCode();
            return JArray.Parse(await response.Content.ReadAsStringAsync().ConfigureAwait(false));
        }
        catch (HttpRequestException ex)
        {
            throw new InvalidOperationException($"Failed to get file list for {repoId}: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Downloads a single file from HuggingFace Hub.
    /// </summary>
    /// <param name="repoId">Repository ID.</param>
    /// <param name="revision">Git revision.</param>
    /// <param name="fileName">File name within the repository.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Local path to the downloaded file.</returns>
    public async Task<string> DownloadFileAsync(
        string repoId,
        string revision,
        string fileName,
        CancellationToken cancellationToken = default)
    {
        ValidateHubPath(repoId);
        ValidateHubPath(fileName);
        var localPath = Path.Combine(GetCachePath(repoId, revision), fileName);
        var metadataPath = GetMetadataPath(repoId, revision, fileName);
        cancellationToken.ThrowIfCancellationRequested();
        if (File.Exists(localPath) && File.Exists(metadataPath))
        {
            // A previously verified download remains usable offline. Old caches acquire trusted
            // metadata from the hub before their bytes can be returned.
            using var receipt = File.Open(metadataPath, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            using var reader = new StreamReader(receipt);
            if (HubFileDigest.ParseReceipt(reader.ReadToEnd()) is { } cached
                && await cached.MatchesFileAsync(localPath, cancellationToken).ConfigureAwait(false))
                return localPath;
        }

        var url = $"{HF_API_URL}/api/models/{EscapeHubPath(repoId)}/paths-info/{Uri.EscapeDataString(revision)}";
        using var request = new FormUrlEncodedContent(new[] { new KeyValuePair<string, string>("paths", fileName) });
        using var response = await _httpClient.PostAsync(url, request, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        var entries = JArray.Parse(await response.Content.ReadAsStringAsync().ConfigureAwait(false));
        var file = entries.FirstOrDefault(entry => (string?)entry["path"] == fileName && (string?)entry["type"] == "file")
            ?? throw new InvalidDataException($"The hub returned no file metadata for {fileName}.");
        return await DownloadVerifiedAsync(repoId, revision, fileName, HubFileDigest.FromEntry(file), cancellationToken).ConfigureAwait(false);
    }

    private async Task<string> DownloadVerifiedAsync(string repoId, string revision, string fileName, HubFileDigest digest, CancellationToken cancellationToken)
    {
        ValidateHubPath(fileName);
        var localPath = Path.Combine(GetCachePath(repoId, revision), fileName);
        if (!await digest.MatchesFileAsync(localPath, cancellationToken).ConfigureAwait(false))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(localPath)!);
            string temporary = localPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                var resource = EscapeHubPath(fileName);
                var url = $"{HF_API_URL}/{EscapeHubPath(repoId)}/resolve/{Uri.EscapeDataString(revision)}/{resource}";
                using var response = await _httpClient.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
                response.EnsureSuccessStatusCode();
                using (var source = await response.Content.ReadAsStreamAsync().ConfigureAwait(false))
                using (var destination = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None, 81920, true))
                {
                    if (!await digest.VerifyAsync(source, destination, _verbose ? fileName : null, cancellationToken).ConfigureAwait(false))
                        throw new InvalidDataException($"The downloaded content of {fileName} does not match its published hub digest.");
                }
                await PublishAsync(temporary, localPath, cancellationToken).ConfigureAwait(false);
            }
            catch (HttpRequestException ex)
            {
                throw new InvalidOperationException($"Failed to download {fileName}: {ex.Message}", ex);
            }
            finally
            {
                File.Delete(temporary);
            }
        }

        var metadataPath = GetMetadataPath(repoId, revision, fileName);
        Directory.CreateDirectory(Path.GetDirectoryName(metadataPath)!);
        var receipt = metadataPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(receipt, digest.Receipt);
            await PublishAsync(receipt, metadataPath, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            File.Delete(receipt);
        }
        return localPath;
    }

    private string GetMetadataPath(string repoId, string revision, string fileName)
        => Path.Combine(_cacheDir, $"models--{repoId.Replace("/", "--")}", "verified", ComputeHash($"{repoId}@{revision}"), fileName);

    private static string EscapeHubPath(string path) => string.Join("/", path.Split('/').Select(Uri.EscapeDataString));

    private static void ValidateHubPath(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || path.Contains('\\') || path.Contains(':')
            || path.Split('/').Any(segment => segment.Length == 0 || segment == "." || segment == ".."))
            throw new ArgumentException("Expected a relative hub path.", nameof(path));
    }

    private static async Task PublishAsync(string source, string destination, CancellationToken cancellationToken)
    {
        for (int attempt = 1; ; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                // Verify and close the temporary file before the same-volume atomic rename.
                // Recheck destination existence on retries when independent writers race.
                if (File.Exists(destination)) File.Replace(source, destination, null);
                else File.Move(source, destination);
                return;
            }
            catch (Exception ex) when (attempt < 5 && (ex is IOException || ex is UnauthorizedAccessException))
            {
                await Task.Delay(200 * attempt, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    /// <summary>
    /// Loads weights from a downloaded SafeTensors file into a model.
    /// </summary>
    /// <param name="model">The model to load weights into.</param>
    /// <param name="weightsPath">Path to the .safetensors file.</param>
    /// <param name="mapping">Optional weight mapping.</param>
    /// <param name="strict">If true, fails when weights can't be loaded.</param>
    /// <returns>Load result with statistics.</returns>
    public LoadResult LoadWeights(
        IWeightLoadable<T> model,
        string weightsPath,
        Func<string, string?>? mapping = null,
        bool strict = false)
    {
        return _pretrainedLoader.LoadWeights(model, weightsPath, mapping, strict);
    }

    /// <summary>
    /// Loads weights using a WeightMapping instance.
    /// </summary>
    public LoadResult LoadWeights(
        IWeightLoadable<T> model,
        string weightsPath,
        WeightMapping mapping,
        bool strict = false)
    {
        return _pretrainedLoader.LoadWeights(model, weightsPath, mapping, strict);
    }

    /// <summary>
    /// Downloads a model and loads its weights in one operation.
    /// </summary>
    /// <param name="model">The model to load weights into.</param>
    /// <param name="repoId">HuggingFace repository ID.</param>
    /// <param name="weightsFile">Name of the weights file (e.g., "diffusion_pytorch_model.safetensors").</param>
    /// <param name="mapping">Optional weight mapping.</param>
    /// <param name="revision">Git revision (default: "main").</param>
    /// <param name="strict">If true, fails when weights can't be loaded.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Load result with statistics.</returns>
    public async Task<LoadResult> DownloadAndLoadAsync(
        IWeightLoadable<T> model,
        string repoId,
        string weightsFile = "diffusion_pytorch_model.safetensors",
        Func<string, string?>? mapping = null,
        string revision = "main",
        bool strict = false,
        CancellationToken cancellationToken = default)
    {
        var localPath = await DownloadFileAsync(repoId, revision, weightsFile, cancellationToken).ConfigureAwait(false);
        return LoadWeights(model, localPath, mapping, strict);
    }

    /// <summary>
    /// Gets the local cache path for a repository.
    /// </summary>
    /// <param name="repoId">Repository ID.</param>
    /// <param name="revision">Git revision.</param>
    /// <returns>Local cache directory path.</returns>
    public string GetCachePath(string repoId, string revision = "main")
    {
        var repoHash = ComputeHash($"{repoId}@{revision}");
        return Path.Combine(_cacheDir, $"models--{repoId.Replace("/", "--")}", "snapshots", repoHash);
    }

    /// <summary>
    /// Checks if a model is already cached locally.
    /// </summary>
    /// <param name="repoId">Repository ID.</param>
    /// <param name="weightsFile">Name of the weights file to check.</param>
    /// <param name="revision">Git revision.</param>
    /// <returns>True if the weights file exists in cache.</returns>
    public bool IsCached(string repoId, string weightsFile, string revision = "main")
    {
        var cachePath = GetCachePath(repoId, revision);
        return File.Exists(Path.Combine(cachePath, weightsFile));
    }

    /// <summary>
    /// Clears the cache for a specific model.
    /// </summary>
    /// <param name="repoId">Repository ID.</param>
    public void ClearCache(string repoId)
    {
        var cacheDir = Path.Combine(_cacheDir, $"models--{repoId.Replace("/", "--")}");
        if (Directory.Exists(cacheDir))
        {
            Directory.Delete(cacheDir, recursive: true);

            if (_verbose)
            {
                Console.WriteLine($"Cleared cache for {repoId}");
            }
        }
    }

    /// <summary>
    /// Clears all cached models.
    /// </summary>
    public void ClearAllCache()
    {
        if (Directory.Exists(_cacheDir))
        {
            Directory.Delete(_cacheDir, recursive: true);
            Directory.CreateDirectory(_cacheDir);

            if (_verbose)
            {
                Console.WriteLine("Cleared all model cache");
            }
        }
    }

    /// <summary>
    /// Computes a short hash for cache directory naming.
    /// </summary>
    private static string ComputeHash(string input)
    {
        var bytes = Encoding.UTF8.GetBytes(input);
        // Note: SHA256.HashData and Convert.ToHexString not available in .NET Framework 4.7.1
        using (var sha256 = SHA256.Create())
        {
            var hashBytes = sha256.ComputeHash(bytes);
            // Convert to hex string manually (BitConverter adds dashes)
            var sb = new StringBuilder(hashBytes.Length * 2);
            foreach (var b in hashBytes)
            {
                sb.AppendFormat("{0:x2}", b);
            }
            return sb.ToString().Substring(0, 12);
        }
    }

    /// <summary>
    /// Checks if a file name matches any of the given patterns.
    /// </summary>
    private static bool MatchesAnyPattern(string fileName, List<string> patterns)
    {
        foreach (var pattern in patterns)
        {
            if (MatchesWildcard(fileName, pattern))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Simple wildcard matching (supports * only).
    /// </summary>
    private static bool MatchesWildcard(string input, string pattern)
    {
        if (pattern == "*")
            return true;

        if (pattern.StartsWith("*"))
        {
            var suffix = pattern.Substring(1);
            return input.EndsWith(suffix, StringComparison.OrdinalIgnoreCase);
        }

        if (pattern.EndsWith("*"))
        {
            var prefix = pattern.Substring(0, pattern.Length - 1);
            return input.StartsWith(prefix, StringComparison.OrdinalIgnoreCase);
        }

        return string.Equals(input, pattern, StringComparison.OrdinalIgnoreCase);
    }

    private bool _disposed;

    /// <summary>Releases the HTTP client this loader created.</summary>
    public void Dispose()
    {
        if (_disposed)
            return;
        _httpClient.Dispose();
        _disposed = true;
        GC.SuppressFinalize(this);
    }
}
