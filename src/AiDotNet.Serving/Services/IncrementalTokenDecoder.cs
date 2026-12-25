using System.Text;
using AiDotNet.Serving.Controllers;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Incremental O(1)-per-token detokenizer for streaming LLM responses that preserves exact
/// character-for-character parity with full-sequence <see cref="ITokenizer.Decode"/> across BPE
/// spacing prefixes, multi-byte UTF-8 sequences, and multi-character stop strings.
/// </summary>
/// <remarks>
/// <para>
/// Naive streaming loops call <c>tokenizer.Decode(allIds)</c> on every emitted token, which is
/// O(T²) over a generation of length T. This decoder commits a prefix only when decoding
/// both sides reproduces the window exactly, allowing for a boundary space removed by
/// SentencePiece. A prefix ending with the UTF-8 replacement character (<c>'\uFFFD'</c>)
/// remains in the window until its bytes are complete.
/// </para>
/// </remarks>
public sealed class IncrementalTokenDecoder
{
    private const int DefaultWindowSize = 16;
    private const int DefaultKeepTail = 4;

    private readonly ITokenizer _tokenizer;
    private readonly bool _skipSpecialTokens;
    private readonly int _windowSize;
    private readonly int _keepTail;
    private readonly List<int> _windowIds = new();
    private readonly StringBuilder _committed = new();
    private string _currentWindowText = string.Empty;
    private int _committedLength;
    private int _emittedLength;
    private string _committedTail = string.Empty;

    /// <summary>
    /// Initializes a new incremental decoder over <paramref name="tokenizer"/>.
    /// </summary>
    /// <param name="tokenizer">The tokenizer used to decode token IDs.</param>
    /// <param name="skipSpecialTokens">Whether special tokens are omitted during decoding.</param>
    /// <param name="windowSize">Maximum active window length before attempting to commit a prefix.</param>
    /// <param name="keepTail">Trailing tokens retained in the window to preserve BPE/UTF-8 context.</param>
    public IncrementalTokenDecoder(
        ITokenizer tokenizer,
        bool skipSpecialTokens = true,
        int windowSize = DefaultWindowSize,
        int keepTail = DefaultKeepTail)
    {
        Guard.NotNull(tokenizer);
        if (windowSize < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(windowSize), "Window size must be at least 2.");
        }
        if (keepTail < 1 || keepTail >= windowSize)
        {
            throw new ArgumentOutOfRangeException(nameof(keepTail), "Keep tail must be in [1, windowSize - 1].");
        }

        _tokenizer = tokenizer;
        _skipSpecialTokens = skipSpecialTokens;
        _windowSize = windowSize;
        _keepTail = keepTail;
    }

    /// <summary>Gets the total number of tokens appended so far.</summary>
    public int TokenCount { get; private set; }

    /// <summary>Gets the full decoded text produced so far.</summary>
    public string FullText => _committed.Length == 0
        ? _currentWindowText
        : _committed.ToString() + _currentWindowText;

    /// <summary>
    /// Appends a newly generated token ID in O(1) amortized decode work and computes the newly
    /// safe-to-emit text delta while honoring <paramref name="stops"/> and holding back incomplete
    /// trailing UTF-8 replacement characters (<c>'\uFFFD'</c>).
    /// </summary>
    /// <param name="tokenId">The generated token ID.</param>
    /// <param name="stops">Optional stop sequences.</param>
    /// <param name="stopped">Set to <c>true</c> if a stop sequence matched.</param>
    /// <returns>The newly safe text delta to emit (empty if held back or no new characters).</returns>
    public string AppendAndGetDelta(int tokenId, IReadOnlyList<string> stops, out bool stopped)
        => AppendAndGetDelta(tokenId, stops, out stopped, out _);

    /// <summary>
    /// Appends a newly generated token ID in O(1) amortized decode work and computes the newly
    /// safe-to-emit text delta while honoring <paramref name="stops"/>, reporting which stop
    /// sequence matched when <paramref name="stopped"/> is <c>true</c>.
    /// </summary>
    /// <param name="tokenId">The generated token ID.</param>
    /// <param name="stops">Optional stop sequences.</param>
    /// <param name="stopped">Set to <c>true</c> if a stop sequence matched.</param>
    /// <param name="matchedStop">The matched stop sequence when <paramref name="stopped"/> is <c>true</c>, or <c>null</c>.</param>
    /// <returns>The newly safe text delta to emit (empty if held back or no new characters).</returns>
    public string AppendAndGetDelta(int tokenId, IReadOnlyList<string> stops, out bool stopped, out string? matchedStop)
    {
        _windowIds.Add(tokenId);
        TokenCount++;
        _currentWindowText = _tokenizer.Decode(_windowIds, skipSpecialTokens: _skipSpecialTokens) ?? string.Empty;

        int maxStopLen = GetMaxStopLength(stops);

        // Combine only the bounded committed tail + active window text (O(1) characters).
        int tailStartOffset = _committedLength - _committedTail.Length;
        string inspect = _committedTail.Length == 0
            ? _currentWindowText
            : _committedTail + _currentWindowText;

        int totalLen = _committedLength + _currentWindowText.Length;
        int stopAtLocal = StopSequenceMatcher.FindStop(inspect, stops, out matchedStop);
        if (stopAtLocal >= 0)
        {
            int stopAtGlobal = tailStartOffset + stopAtLocal;
            string delta = stopAtGlobal > _emittedLength
                ? inspect.Substring(_emittedLength - tailStartOffset, stopAtGlobal - _emittedLength)
                : string.Empty;
            _emittedLength = Math.Max(_emittedLength, stopAtGlobal);
            stopped = true;
            return delta;
        }

        int pendingStop = StopSequenceMatcher.PendingPrefixLength(inspect, stops);
        int pendingUtf8 = CountTrailingReplacementChars(_currentWindowText);
        int holdBack = Math.Max(pendingStop, pendingUtf8);
        int safeGlobal = Math.Max(_emittedLength, totalLen - holdBack);

        string emitted = string.Empty;
        if (safeGlobal > _emittedLength)
        {
            int localStart = _emittedLength - tailStartOffset;
            int count = safeGlobal - _emittedLength;
            if (localStart >= 0 && localStart + count <= inspect.Length)
            {
                emitted = inspect.Substring(localStart, count);
                _emittedLength = safeGlobal;
            }
        }

        if (_windowIds.Count >= _windowSize)
        {
            TryCommitPrefix(maxStopLen);
        }

        stopped = false;
        return emitted;
    }

    /// <summary>
    /// Flushes any remaining held-back tail characters once generation finishes without hitting a
    /// stop sequence.
    /// </summary>
    /// <returns>The remaining unemitted text, or empty if all text has been emitted.</returns>
    public string FlushRemaining()
    {
        int totalLen = _committedLength + _currentWindowText.Length;
        if (totalLen <= _emittedLength)
        {
            return string.Empty;
        }

        int tailStartOffset = _committedLength - _committedTail.Length;
        string inspect = _committedTail.Length == 0
            ? _currentWindowText
            : _committedTail + _currentWindowText;

        int localStart = _emittedLength - tailStartOffset;
        int count = totalLen - _emittedLength;
        if (localStart < 0 || localStart + count > inspect.Length)
        {
            string full = FullText;
            string fallback = _emittedLength < full.Length ? full.Substring(_emittedLength) : string.Empty;
            _emittedLength = full.Length;
            return fallback;
        }

        string remaining = inspect.Substring(localStart, count);
        _emittedLength = totalLen;
        return remaining;
    }

    private void TryCommitPrefix(int maxStopLen)
    {
        int maxSplit = _windowIds.Count - _keepTail;
        int minSplit = Math.Max(1, maxSplit - 3);

        for (int split = maxSplit; split >= minSplit; split--)
        {
            var leftIds = _windowIds.GetRange(0, split);
            string leftText = _tokenizer.Decode(leftIds, skipSpecialTokens: _skipSpecialTokens) ?? string.Empty;
            if (leftText.Length > 0 && leftText[leftText.Length - 1] == '\uFFFD')
            {
                continue;
            }

            var rightIds = _windowIds.GetRange(split, _windowIds.Count - split);
            string rightText = _tokenizer.Decode(rightIds, skipSpecialTokens: _skipSpecialTokens) ?? string.Empty;

            // SentencePiece removes the dummy leading space when decoding the right
            // half independently. Commit that space with the left half only if the
            // complete window proves it was present and both sides match exactly.
            if (leftText.Length + rightText.Length + 1 == _currentWindowText.Length
                && _currentWindowText[leftText.Length] == ' ')
            {
                leftText += " ";
            }

            if (leftText.Length + rightText.Length == _currentWindowText.Length
                && _currentWindowText.StartsWith(leftText, StringComparison.Ordinal)
                && _currentWindowText.EndsWith(rightText, StringComparison.Ordinal))
            {
                _committed.Append(leftText);
                _committedLength += leftText.Length;
                _windowIds.RemoveRange(0, split);
                _currentWindowText = rightText;

                // Keep enough committed tail to cover both any unemitted held-back bytes and maxStopLen.
                int neededTail = Math.Max(maxStopLen, Math.Max(0, _committedLength - _emittedLength));
                if (neededTail == 0)
                {
                    _committedTail = string.Empty;
                }
                else
                {
                    string combined = _committedTail + leftText;
                    _committedTail = combined.Length > neededTail
                        ? combined.Substring(combined.Length - neededTail)
                        : combined;
                }
                return;
            }
        }
    }

    private static int GetMaxStopLength(IReadOnlyList<string> stops)
    {
        int max = 0;
        for (int i = 0; i < stops.Count; i++)
        {
            if (stops[i] is { Length: > 0 } s && s.Length > max)
            {
                max = s.Length;
            }
        }
        return max;
    }

    private static int CountTrailingReplacementChars(string text)
    {
        int count = 0;
        for (int i = text.Length - 1; i >= 0 && text[i] == '\uFFFD'; i--)
        {
            count++;
        }
        return count;
    }
}
