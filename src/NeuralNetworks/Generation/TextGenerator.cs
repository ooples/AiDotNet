using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>A generated token sequence, the end token included.</summary>
/// <param name="Tokens">The token ids.</param>
/// <param name="LogProbabilities">Each token's log-probability from the model's unchanged scores.</param>
/// <param name="Alternatives">For each token the likeliest other ones, when asked for.</param>
/// <param name="Rows">For each step the decoder row whose scores the token was chosen from.</param>
/// <param name="StopReason">Why the sequence ended.</param>
/// <param name="EndsWithStopToken">Whether the last token is an end token, which carries no text.</param>
internal sealed record GeneratedSequence(int[] Tokens, double[] LogProbabilities, (int Id, double LogProbability)[][] Alternatives,
    int[] Rows, StopReason StopReason, bool EndsWithStopToken);

/// <summary>
/// Writes text with any <see cref="IDecodingState"/>: the likeliest token, sampling, or beam search, as Hugging Face's
/// <c>generate</c> does them (<c>_sample</c> and <c>_beam_search</c>, with the score processors in the same order).
/// </summary>
internal sealed class TextGenerator
{
    // How many draws a requested text may cost before giving up on finding a different one.
    private const int DrawsPerText = 10;

    // The score of the beams that have not started yet, as in Hugging Face's _beam_search.
    private const double InactiveBeamScore = -1e9;

    private readonly IDecodingState _state;
    private readonly TextDecoding _decoding;
    private readonly IReadOnlyList<int> _prompt;
    private readonly IReadOnlyCollection<int> _ends;
    private readonly IReadOnlyCollection<int> _modelEnds;
    private readonly Func<IReadOnlyList<int>, string> _decode;
    private readonly Random _random;
    private readonly CancellationToken _cancellation;

    /// <param name="state">The decoder, which has read the prompt.</param>
    /// <param name="decoding">How to write.</param>
    /// <param name="prompt">The prompt ids the repetition rules count as already written; empty when the model's official
    /// code does not show them the prompt.</param>
    /// <param name="modelEnds">The model's own end tokens, to tell them from the caller's.</param>
    /// <param name="decode">Turns token ids into text, special tokens left out. Only used for stop sequences.</param>
    /// <param name="random">Draws the samples.</param>
    /// <param name="cancellation">Checked before every token.</param>
    public TextGenerator(IDecodingState state, TextDecoding decoding, IReadOnlyList<int> prompt, IReadOnlyCollection<int> modelEnds,
        Func<IReadOnlyList<int>, string> decode, Random random, CancellationToken cancellation = default)
    {
        _state = state;
        _decoding = decoding;
        _prompt = prompt;
        _ends = decoding.StopTokenIds;
        _modelEnds = modelEnds;
        _decode = decode;
        _random = random;
        _cancellation = cancellation;
    }

    /// <summary>The generator's random source for a seed: the seed's own sequence, or an unpredictable one.</summary>
    public static Random RandomFor(int? seed) =>
        seed is { } value ? Tensors.Helpers.RandomHelper.CreateSeededRandom(value) : Tensors.Helpers.RandomHelper.CreateSecureRandom();

    /// <summary>
    /// Writes <paramref name="count"/> distinct texts, best first for beam search and in drawing order otherwise.
    /// The caller supplies the decoded <paramref name="text"/> used to compare completed sequences.
    /// </summary>
    public IReadOnlyList<GeneratedSequence> Generate(int count, Func<GeneratedSequence, string> text)
    {
        if (_decoding.BeamCount > 1)
        {
            var results = SearchBeams(count > 1 ? text : null);
            if (results.Count < count)
                throw new InvalidOperationException(
                    $"Beam search found {results.Count} distinct texts for {count} requested. Increase the beam count or ask for fewer.");
            return results.Take(count).ToList();
        }
        if (count == 1) return new[] { Write(1)[0] };

        var found = new List<GeneratedSequence>();
        var texts = new HashSet<string>(StringComparer.Ordinal);
        int drawn = 0, limit = checked(DrawsPerText * count);
        while (found.Count < count && drawn < limit)
        {
            int rows = Math.Min(count - found.Count, limit - drawn);
            drawn += rows;
            foreach (var sequence in Write(rows))
                if (texts.Add(text(sequence))) found.Add(sequence);
        }
        if (found.Count < count)
            throw new InvalidOperationException(
                $"Only {found.Count} different texts were found in {drawn} draws, not {count}. Raise {nameof(TextGenerationOptions.Temperature)}, "
                + $"{nameof(TextGenerationOptions.TopP)} or {nameof(TextGenerationOptions.TopK)}, or ask for fewer.");
        return found;
    }

    /// <summary>Writes one sequence without beam search, handing out each state of it as soon as its last token is known.
    /// The last one has a stop reason.</summary>
    public IEnumerable<(int Token, StopReason? Ended)> Stream()
    {
        if (_decoding.BeamCount > 1) throw new InvalidOperationException("Beam search knows its text only at the end.");
        _state.Restart();
        var draft = new Draft();
        while (true)
        {
            var ended = Extend(draft, _state.Logits[0], row: 0);
            yield return (draft.Tokens[draft.Tokens.Count - 1], ended);
            if (ended is not null) yield break;
            _state.Advance(new[] { 0 }, new[] { draft.Tokens[draft.Tokens.Count - 1] });
        }
    }

    // Independent sequences side by side; a finished one leaves its row.
    private GeneratedSequence[] Write(int count)
    {
        _state.Restart();
        var finished = new GeneratedSequence[count];
        var drafts = Enumerable.Range(0, count).Select(_ => new Draft()).ToArray();
        var open = Enumerable.Range(0, count).ToList();
        while (true)
        {
            bool first = drafts[open[0]].Tokens.Count == 0;
            var sources = new List<int>();
            var continuing = new List<int>();
            for (int i = 0; i < open.Count; i++)
            {
                int row = first ? 0 : i;
                var draft = drafts[open[i]];
                if (Extend(draft, _state.Logits[row], row) is { } reason)
                {
                    finished[open[i]] = draft.Finish(reason, EndsWithStopToken(draft.Tokens));
                }
                else
                {
                    sources.Add(row);
                    continuing.Add(open[i]);
                }
            }
            if (continuing.Count == 0) return finished;
            _state.Advance(sources, continuing.Select(d => drafts[d].Tokens[drafts[d].Tokens.Count - 1]).ToArray());
            open = continuing;
        }
    }

    // Chooses a draft's next token; returns why the draft ends with it, or null.
    private StopReason? Extend(Draft draft, double[] logits, int row)
    {
        _cancellation.ThrowIfCancellationRequested();
        var log = LogSoftmax(logits);
        var scores = (double[])logits.Clone();
        Restrict(scores, draft.Tokens);
        int token;
        if (_decoding.Sample)
        {
            // Below one, division can overflow. Above one, divide first so opposite
            // finite extremes shrink before Draw subtracts their maximum.
            if (_decoding.Temperature < 1.0) Center(scores);
            Warp(scores, keepAtLeast: 1);
            var picked = Draw(scores, 1);
            token = picked.Length > 0 ? picked[0] : throw NothingLeft();
        }
        else
        {
            token = Top(scores, 1)[0];
            if (double.IsNegativeInfinity(scores[token])) throw NothingLeft();
        }
        draft.Add(token, log[token], Others(log, token), row);
        return Ending(draft.Tokens);
    }

    private static InvalidOperationException NothingLeft() =>
        new($"No token is allowed next. Relax {nameof(TextGenerationOptions.NoRepeatNGramSize)} or {nameof(TextGenerationOptions.MinNewTokens)}.");

    private List<GeneratedSequence> SearchBeams(Func<GeneratedSequence, string>? text)
    {
        int beams = _decoding.BeamCount;
        // At least one continuation per beam stays, even when every end token is among the best.
        int keep = checked(Math.Max(2, 1 + _ends.Count) * beams);
        _state.Restart();
        var running = Enumerable.Range(0, beams).Select(b => (Score: b == 0 ? 0.0 : InactiveBeamScore, Draft: new Draft())).ToList();
        var finished = new List<(double Score, GeneratedSequence Sequence, string? Text)>();
        double[] totals = Array.Empty<double>();
        for (int length = 1; ; length++)
        {
            _cancellation.ThrowIfCancellationRequested();
            var logits = _state.Logits;
            // After the prompt there is one row, which every beam reads.
            int RowOf(int beam) => length == 1 ? 0 : beam;
            int vocabulary = logits[0].Length;
            var logs = logits.Select(LogSoftmax).ToArray();
            if (totals.Length != running.Count * vocabulary) totals = new double[running.Count * vocabulary];
            for (int b = 0; b < running.Count; b++)
            {
                var scores = (double[])logs[RowOf(b)].Clone();
                Restrict(scores, running[b].Draft.Tokens);
                if (_decoding.Sample) Warp(scores, keepAtLeast: _ends.Count + 1);
                for (int t = 0; t < vocabulary; t++) totals[b * vocabulary + t] = scores[t] + running[b].Score;
            }
            int[] picked = _decoding.Sample
                ? Draw(totals, keep).OrderByDescending(i => totals[i]).ToArray()
                : Top(totals, keep);

            var next = new List<(double Score, Draft Draft)>();
            var sources = new List<int>();
            for (int rank = 0; rank < picked.Length; rank++)
            {
                double score = totals[picked[rank]];
                if (double.IsNegativeInfinity(score)) break;
                int beam = picked[rank] / vocabulary, token = picked[rank] % vocabulary;
                var log = logs[RowOf(beam)];
                bool open = next.Count < beams;
                // Only the best continuations may finish a text; the others only replace the ones that did.
                if (rank >= beams && !open) break;
                var tokens = new List<int>(running[beam].Draft.Tokens) { token };
                if (Ending(tokens) is { } reason)
                {
                    if (rank >= beams && (text is null || length < _decoding.MaxNewTokens)) continue;
                    var ended = running[beam].Draft.With(token, log[token], Others(log, token), RowOf(beam)).Finish(reason, EndsWithStopToken(tokens));
                    finished.Add((score / Math.Pow(length, _decoding.LengthPenalty), ended, text?.Invoke(ended)));
                }
                else if (open)
                {
                    next.Add((score, running[beam].Draft.With(token, log[token], Others(log, token), RowOf(beam))));
                    sources.Add(RowOf(beam));
                }
            }
            // Equal scores keep their order, so an earlier text stays ahead.
            // Different end tokens can produce identical text. Keep the best
            // scoring copy before pruning or deciding to stop the search.
            var seen = new HashSet<string>(StringComparer.Ordinal);
            finished = finished.OrderByDescending(f => f.Score)
                .Where(f => f.Text is null || seen.Add(f.Text)).Take(beams).ToList();
            running = next;
            if (running.Count == 0) break;
            if (finished.Count == beams)
            {
                if (_decoding.StopBeamsEarly) break;
                // The best running text, as if it ended here, against the worst finished one.
                if (running[0].Score / Math.Pow(length, _decoding.LengthPenalty) <= finished[beams - 1].Score) break;
            }
            _state.Advance(sources, running.Select(r => r.Draft.Tokens[length - 1]).ToArray());
        }
        if (finished.Count == 0) throw NothingLeft();
        return finished.Select(f => f.Sequence).ToList();
    }

    private bool EndsWithStopToken(IReadOnlyList<int> tokens) => _ends.Contains(tokens[tokens.Count - 1]);

    private StopReason? Ending(IReadOnlyList<int> tokens)
    {
        int last = tokens[tokens.Count - 1];
        if (_ends.Contains(last)) return _modelEnds.Contains(last) ? StopReason.EndOfSequence : StopReason.StopToken;
        if (_decoding.StopSequences.Count > 0 && FirstStop(_decode(tokens), _decoding.StopSequences) >= 0) return StopReason.StopToken;
        return tokens.Count >= _decoding.MaxNewTokens ? StopReason.MaxLength : null;
    }

    /// <summary>Where the first stop sequence starts in a text, or -1.</summary>
    public static int FirstStop(string text, IReadOnlyList<string> stops)
    {
        int first = -1;
        foreach (var stop in stops)
        {
            int at = text.IndexOf(stop, StringComparison.Ordinal);
            if (at >= 0 && (first < 0 || at < first)) first = at;
        }
        return first;
    }

    // Hugging Face's processors, in its order: repetition penalty, no repeated n-gram, minimum length.
    internal void Restrict(double[] scores, IReadOnlyList<int> written)
    {
        if (_decoding.RepetitionPenalty != 1.0)
            foreach (int id in new HashSet<int>(_prompt.Concat(written)))
                if (id >= 0 && id < scores.Length)
                    scores[id] = scores[id] < 0 ? scores[id] * _decoding.RepetitionPenalty : scores[id] / _decoding.RepetitionPenalty;

        int n = _decoding.NoRepeatNGramSize;
        int total = _prompt.Count + written.Count;
        if (n > 0 && total + 1 >= n)
        {
            int At(int i) => i < _prompt.Count ? _prompt[i] : written[i - _prompt.Count];
            for (int start = 0; start + n <= total; start++)
            {
                int k = 0;
                while (k < n - 1 && At(start + k) == At(total - n + 1 + k)) k++;
                if (k < n - 1) continue;
                int banned = At(start + n - 1);
                if (banned >= 0 && banned < scores.Length) scores[banned] = double.NegativeInfinity;
            }
        }
        if (written.Count < _decoding.MinNewTokens)
            foreach (int id in _ends)
                if (id < scores.Length) scores[id] = double.NegativeInfinity;
    }

    // Moves the highest score to 0, which changes no probability but keeps a tiny temperature from turning every score
    // infinite. Not for beams: their scores are compared with each other.
    private static void Center(double[] scores)
    {
        double max = scores.Max();
        if (double.IsInfinity(max)) return;
        for (int t = 0; t < scores.Length; t++) scores[t] -= max;
    }

    // Temperature, then top-k, then top-p.
    internal void Warp(double[] scores, int keepAtLeast)
    {
        if (_decoding.Temperature != 1.0)
            for (int t = 0; t < scores.Length; t++) scores[t] /= _decoding.Temperature;
        if (_decoding.TopK > 0)
        {
            int k = Math.Min(Math.Max(_decoding.TopK, keepAtLeast), scores.Length);
            double threshold = scores[Top(scores, k)[k - 1]];
            for (int t = 0; t < scores.Length; t++)
                if (scores[t] < threshold) scores[t] = double.NegativeInfinity;
        }
        if (_decoding.TopP < 1.0)
        {
            var order = Enumerable.Range(0, scores.Length).Where(t => !double.IsNegativeInfinity(scores[t])).OrderBy(t => scores[t]).ToArray();
            if (order.Length == 0) return;
            double max = scores[order[order.Length - 1]], total = 0, cumulative = 0;
            foreach (int t in order) total += Math.Exp(scores[t] - max);
            for (int i = 0; i < order.Length - keepAtLeast; i++)
            {
                cumulative += Math.Exp(scores[order[i]] - max) / total;
                if (cumulative > 1 - _decoding.TopP) break;
                scores[order[i]] = double.NegativeInfinity;
            }
        }
    }

    private (int Id, double LogProbability)[] Others(double[] log, int chosen)
    {
        int count = Math.Min(_decoding.AlternativeTokenCount, log.Length - 1);
        if (count <= 0) return Array.Empty<(int, double)>();
        return Top(log, count + 1).Where(id => id != chosen).Take(count).Select(id => (id, log[id])).ToArray();
    }

    private static double[] LogSoftmax(double[] logits)
    {
        double max = double.NegativeInfinity, sum = 0;
        foreach (double v in logits)
        {
            if (double.IsNaN(v)) throw new InvalidOperationException("The model's token scores are not numbers (NaN), so no text can be written.");
            if (v > max) max = v;
        }
        if (double.IsInfinity(max)) throw new InvalidOperationException("The model's token scores are infinite, so no text can be written.");
        foreach (double v in logits) sum += Math.Exp(v - max);
        double logSum = Math.Log(sum);
        var log = new double[logits.Length];
        // The maximum first: added to a large one, the sum's logarithm would be rounded away.
        for (int i = 0; i < log.Length; i++) log[i] = logits[i] - max - logSum;
        return log;
    }

    // The indices of the highest scores, best first; among equal scores the lowest index first.
    private static int[] Top(double[] scores, int count)
    {
        count = Math.Min(count, scores.Length);
        var top = new int[count];
        int held = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            double score = scores[i];
            if (held == count && score <= scores[top[count - 1]]) continue;
            // The place after every held score that is at least this one.
            int low = 0, high = held;
            while (low < high)
            {
                int middle = (low + high) / 2;
                if (scores[top[middle]] >= score) low = middle + 1; else high = middle;
            }
            if (held < count) held++;
            Array.Copy(top, low, top, low + 1, held - low - 1);
            top[low] = i;
        }
        return top;
    }

    // Draws without putting back, each token by its share of the softmax of the scores.
    private int[] Draw(double[] scores, int count)
    {
        double max = double.NegativeInfinity;
        foreach (double v in scores) if (v > max) max = v;
        if (double.IsNegativeInfinity(max)) return Array.Empty<int>();
        var weights = new double[scores.Length];
        for (int i = 0; i < weights.Length; i++) weights[i] = Math.Exp(scores[i] - max);
        var picked = new List<int>(count);
        for (int n = 0; n < count; n++)
        {
            double total = 0;
            foreach (double w in weights) total += w;
            if (total <= 0) break;
            double u = _random.NextDouble() * total, reached = 0;
            int chosen = -1;
            for (int i = 0; i < weights.Length; i++)
            {
                if (weights[i] <= 0) continue;
                reached += weights[i];
                chosen = i;
                if (reached > u) break;
            }
            picked.Add(chosen);
            weights[chosen] = 0;
        }
        return picked.ToArray();
    }

    // A sequence being written.
    private sealed class Draft
    {
        private readonly List<double> _logProbabilities;
        private readonly List<(int Id, double LogProbability)[]> _alternatives;
        private readonly List<int> _rows;

        public Draft()
        {
            Tokens = new List<int>();
            _logProbabilities = new List<double>();
            _alternatives = new List<(int, double)[]>();
            _rows = new List<int>();
        }

        private Draft(Draft source)
        {
            Tokens = new List<int>(source.Tokens);
            _logProbabilities = new List<double>(source._logProbabilities);
            _alternatives = new List<(int, double)[]>(source._alternatives);
            _rows = new List<int>(source._rows);
        }

        public List<int> Tokens { get; }

        public void Add(int token, double logProbability, (int, double)[] alternatives, int row)
        {
            Tokens.Add(token);
            _logProbabilities.Add(logProbability);
            _alternatives.Add(alternatives);
            _rows.Add(row);
        }

        public Draft With(int token, double logProbability, (int, double)[] alternatives, int row)
        {
            var copy = new Draft(this);
            copy.Add(token, logProbability, alternatives, row);
            return copy;
        }

        public GeneratedSequence Finish(StopReason reason, bool endsWithStopToken) =>
            new(Tokens.ToArray(), _logProbabilities.ToArray(), _alternatives.ToArray(), _rows.ToArray(), reason, endsWithStopToken);
    }
}

/// <summary>Turns generated token sequences into text.</summary>
internal static class GeneratedTextBuilder
{
    // How many tokens are decoded together to find what each one adds, and between how many and how many of them stay as the
    // overlap when the window is full. An overlap that starts inside a character is lengthened, up to the most.
    private const int WindowTokens = 16;
    private const int LeastOverlapTokens = 4;
    private const int MostOverlapTokens = 8;

    // What a decoder writes for bytes that are not, or not yet, a character.
    private const char Replacement = '\uFFFD';

    /// <summary>The text of a sequence: end token and special tokens left out, cut before the first stop sequence, and
    /// without the white space around it when <paramref name="trim"/> is set.</summary>
    public static string Text(GeneratedSequence sequence, ITokenizer tokenizer, IReadOnlyList<string> stops, bool trim)
    {
        var (full, start, length) = Range(sequence, tokenizer, stops, trim);
        return full.Substring(start, length);
    }

    /// <summary>The text with its tokens and probabilities.</summary>
    public static GeneratedText Build(GeneratedSequence sequence, ITokenizer tokenizer, IReadOnlyList<string> stops, bool trim)
    {
        var (full, start, length) = Range(sequence, tokenizer, stops, trim);
        int count = sequence.Tokens.Length, spoken = sequence.EndsWithStopToken ? count - 1 : count;
        var tokens = new GeneratedToken[count];
        var window = new List<int>(WindowTokens);
        int consumed = 0, matched = 0, covered = 0, nextVisible = 0;
        for (int i = 0; i < count; i++)
        {
            int reached = length;
            if (i < nextVisible)
            {
                reached = covered;
            }
            else if (i < spoken - 1 && covered < length)
            {
                // Retain overlap for word boundaries and split UTF-8 characters. The
                // overlap can start mid-character, so measure it in the new window.
                if (window.Count == WindowTokens)
                {
                    int kept = LeastOverlapTokens;
                    while (kept < MostOverlapTokens && StartsInsideCharacter(tokenizer, window.GetRange(WindowTokens - kept, kept))) kept++;
                    window.RemoveRange(0, WindowTokens - kept);
                    consumed = Settled(tokenizer, window, sequence.Tokens, i, spoken).Text.Length;
                }
                window.Add(sequence.Tokens[i]);
                // The token completing a character owns it. Match only new characters
                // against the final decode, including text later removed by trimming.
                string part;
                (part, nextVisible) = Settled(tokenizer, window, sequence.Tokens, i + 1, spoken);
                while (consumed < part.Length && matched < full.Length && part[consumed] == full[matched])
                {
                    consumed++;
                    matched++;
                }
                reached = Math.Min(Math.Max(matched - start, 0), length);
            }
            tokens[i] = new GeneratedToken(sequence.Tokens[i], sequence.LogProbabilities[i], covered, reached - covered,
                sequence.Alternatives[i].Select(a => new AlternativeToken(a.Id,
                    tokenizer.Decode(new List<int> { a.Id }, skipSpecialTokens: false), a.LogProbability)).ToArray());
            covered = reached;
        }
        return new GeneratedText(full.Substring(start, length), sequence.StopReason, tokens);
    }

    private static bool StartsInsideCharacter(ITokenizer tokenizer, List<int> ids)
    {
        string text = tokenizer.Decode(ids, skipSpecialTokens: true);
        return text.Length > 0 && text[0] == Replacement;
    }

    // A trailing U+FFFD can be a literal or the prefix of a character. Look ahead to the next
    // token that contributes bytes. Skip invisible tokens in Build too, so they cannot claim a
    // span, split the byte sequence across windows or cause repeated scans of the same run.
    private static (string Text, int Next) Settled(ITokenizer tokenizer, List<int> ids, int[] tokens, int next, int spoken)
    {
        string text = tokenizer.Decode(ids, skipSpecialTokens: true);
        int certain = text.TrimEnd(Replacement).Length;
        if (certain == text.Length) return (text, next);
        for (; next < spoken; next++)
        {
            string longer = tokenizer.Decode(new List<int>(ids) { tokens[next] }, skipSpecialTokens: true);
            if (longer == text && tokenizer.Decode(new List<int> { tokens[next] }, skipSpecialTokens: true).Length == 0)
                continue;
            int same = 0;
            while (same < text.Length && same < longer.Length && text[same] == longer[same]) same++;
            // The longer text's last character may itself still change.
            return (text.Substring(0, Math.Max(certain, Math.Min(same, longer.Length - 1))), next);
        }
        return (text, next);
    }

    private static (string Full, int Start, int Length) Range(GeneratedSequence sequence, ITokenizer tokenizer, IReadOnlyList<string> stops, bool trim)
    {
        var ids = sequence.EndsWithStopToken ? sequence.Tokens.Take(sequence.Tokens.Length - 1) : sequence.Tokens;
        string full = tokenizer.Decode(ids.ToList(), skipSpecialTokens: true);
        int start = 0, end = full.Length;
        if (TextGenerator.FirstStop(full, stops) is >= 0 and var stop) end = stop;
        if (trim)
        {
            while (start < end && char.IsWhiteSpace(full[start])) start++;
            while (end > start && char.IsWhiteSpace(full[end - 1])) end--;
        }
        return (full, start, end - start);
    }
}
